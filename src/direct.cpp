#include "adrce/direct.hpp"
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include "adrce/kernels.hpp"
#include "bitpack.hpp"

namespace adrce {
namespace {

// Every predicate is an inclusive interval [lo, hi], possibly empty.
template <class T>
struct Interval {
    T lo{}, hi{};
    bool empty = false;
    bool has(T x) const { return !empty && x >= lo && x <= hi; }
};

template <class T>
Interval<T> interval(const Query<T>& q) {
    constexpr T low = std::numeric_limits<T>::min();
    switch (q.op) {
        case Op::CountEqual: return {q.a, q.a};
        case Op::CountLess:
            if (q.a == low) return {low, low, true};
            return {low, static_cast<T>(q.a - 1)};
        case Op::CountRange: return {q.a, q.b, q.a > q.b};
        default: throw std::invalid_argument("not a predicate");
    }
}

// Calls fn(row, value) for each row of a block, rebuilding one value at a time.
template <class T, class F>
void for_each_value(const Block<T>& b, F&& fn) {
    using U = std::make_unsigned_t<T>;
    switch (b.encoding) {
        case Encoding::Raw:
            for (std::size_t i = 0; i < b.count; ++i) fn(i, b.values[i]);
            break;
        case Encoding::Rle: {
            std::size_t row = 0;
            for (std::size_t r = 0; r < b.values.size(); ++r)
                for (std::uint32_t k = 0; k < b.lengths[r]; ++k) fn(row++, b.values[r]);
            break;
        }
        case Encoding::BitPack:
            for (std::size_t i = 0; i < b.count; ++i)
                fn(i, static_cast<T>(static_cast<U>(b.base) + static_cast<U>(detail::unpack(b.words, i, b.width))));
            break;
        case Encoding::Delta: {
            U current = static_cast<U>(b.base);
            fn(std::size_t{0}, b.base);
            for (std::size_t i = 1; i < b.count; ++i) {
                current += static_cast<U>(b.step) + static_cast<U>(detail::unpack(b.words, i - 1, b.width));
                fn(i, static_cast<T>(current));
            }
            break;
        }
        case Encoding::Dictionary:
            for (std::size_t i = 0; i < b.count; ++i) fn(i, b.values[detail::unpack(b.words, i, b.width)]);
            break;
    }
}

// Calls emit(first_row, length) for rows matching the interval, comparing in the
// encoded domain where the encoding allows it.
template <class T, class F>
void for_each_match(const Block<T>& b, const Interval<T>& in, F&& emit) {
    using U = std::make_unsigned_t<T>;
    if (in.empty) return;
    switch (b.encoding) {
        case Encoding::Rle: {
            std::size_t row = 0;
            for (std::size_t r = 0; r < b.values.size(); ++r) {
                if (in.has(b.values[r])) emit(row, std::size_t{b.lengths[r]});
                row += b.lengths[r];
            }
            break;
        }
        case Encoding::BitPack: {
            if (in.hi < b.base) return;
            const U lo = in.lo <= b.base ? U{0} : static_cast<U>(static_cast<U>(in.lo) - static_cast<U>(b.base));
            const U hi = static_cast<U>(static_cast<U>(in.hi) - static_cast<U>(b.base));
            for (std::size_t i = 0; i < b.count; ++i) {
                const U x = static_cast<U>(detail::unpack(b.words, i, b.width));
                if (x >= lo && x <= hi) emit(i, std::size_t{1});
            }
            break;
        }
        case Encoding::Dictionary: {
            // The dictionary is sorted, so a value interval is a code interval.
            const auto first = std::lower_bound(b.values.begin(), b.values.end(), in.lo) - b.values.begin();
            const auto end = std::upper_bound(b.values.begin(), b.values.end(), in.hi) - b.values.begin();
            if (first >= end) return;
            if (first == 0 && end == std::ssize(b.values)) { emit(std::size_t{0}, std::size_t{b.count}); return; }
            for (std::size_t i = 0; i < b.count; ++i) {
                const auto code = static_cast<std::ptrdiff_t>(detail::unpack(b.words, i, b.width));
                if (code >= first && code < end) emit(i, std::size_t{1});
            }
            break;
        }
        default:
            if (b.encoding == Encoding::Delta && b.sorted) {
                if (in.hi < b.base || in.lo > b.last) return;
                if (in.lo <= b.base && in.hi >= b.last) { emit(std::size_t{0}, std::size_t{b.count}); return; }
            }
            for_each_value(b, [&](std::size_t i, T x) { if (in.has(x)) emit(i, std::size_t{1}); });
    }
}

// Bit-pack and dictionary blocks with AVX2: unpack a small stack buffer, then run the
// SIMD kernels on offsets or codes. The block is never decoded to values.
template <class F>
void for_each_chunk(const std::vector<std::uint64_t>& words, std::size_t count, unsigned width, F&& fn) {
    constexpr std::size_t kChunk = 1024;
    std::uint64_t buffer[kChunk];
    for (std::size_t i = 0; i < count; i += kChunk) {
        const std::size_t n = std::min(kChunk, count - i);
        detail::unpack_range(words, i, n, width, buffer, true);
        fn(std::span<const std::uint64_t>(buffer, n));
    }
}

template <class T>
Result packed_simd(const Block<T>& b, const Query<T>& q) {
    using U = std::make_unsigned_t<T>;
    const bool dict = b.encoding == Encoding::Dictionary;
    if (dict && (q.op == Op::Min || q.op == Op::Max))
        return {true, q.op == Op::Min ? b.values.front() : b.values.back()};
    if (q.op == Op::Min) return {true, b.base};
    if (q.op == Op::Sum) {
        i128 total = 0;
        if (dict) {
            std::vector<std::uint32_t> freq(b.values.size(), 0);
            for_each_chunk(b.words, b.count, b.width, [&](auto chunk) { for (auto c : chunk) ++freq[c]; });
            for (std::size_t j = 0; j < freq.size(); ++j) total += static_cast<i128>(b.values[j]) * freq[j];
        } else {
            total = static_cast<i128>(b.base) * b.count;
            for_each_chunk(b.words, b.count, b.width, [&](auto chunk) {
                total += run_simd(chunk, Query<std::uint64_t>{Op::Sum}).value;
            });
        }
        return {true, total};
    }
    if (q.op == Op::Max) {
        Result top;
        for_each_chunk(b.words, b.count, b.width, [&](auto chunk) {
            merge(Op::Max, top, run_simd(chunk, Query<std::uint64_t>{Op::Max}));
        });
        return {true, static_cast<T>(static_cast<U>(b.base) + static_cast<U>(top.value))};
    }
    // Counts: translate the value interval into an interval of offsets or codes.
    const Interval<T> in = interval(q);
    Query<std::uint64_t> packed{Op::CountRange};
    if (in.empty) return {true, 0};
    if (dict) {
        const auto first = std::lower_bound(b.values.begin(), b.values.end(), in.lo) - b.values.begin();
        const auto end = std::upper_bound(b.values.begin(), b.values.end(), in.hi) - b.values.begin();
        if (first >= end) return {true, 0};
        if (first == 0 && end == std::ssize(b.values)) return {true, b.count};
        packed.a = static_cast<std::uint64_t>(first);
        packed.b = static_cast<std::uint64_t>(end - 1);
    } else {
        if (in.hi < b.base) return {true, 0};
        packed.a = in.lo <= b.base ? 0 : static_cast<U>(static_cast<U>(in.lo) - static_cast<U>(b.base));
        packed.b = static_cast<U>(static_cast<U>(in.hi) - static_cast<U>(b.base));
    }
    Result n{true, 0};
    for_each_chunk(b.words, b.count, b.width,
                   [&](auto chunk) { merge(Op::CountRange, n, run_simd(chunk, packed)); });
    return n;
}

template <class T>
Result sum_block(const Block<T>& b) {
    i128 total = 0;
    switch (b.encoding) {
        case Encoding::Rle:
            for (std::size_t r = 0; r < b.values.size(); ++r)
                total += static_cast<i128>(b.values[r]) * b.lengths[r];
            break;
        case Encoding::BitPack:
            // base is the block minimum, so x = base + offset holds without wrapping.
            total = static_cast<i128>(b.base) * b.count;
            for (std::size_t i = 0; i < b.count; ++i) total += detail::unpack(b.words, i, b.width);
            break;
        case Encoding::Dictionary: {
            std::vector<std::uint32_t> freq(b.values.size(), 0);
            for (std::size_t i = 0; i < b.count; ++i) ++freq[detail::unpack(b.words, i, b.width)];
            for (std::size_t j = 0; j < freq.size(); ++j) total += static_cast<i128>(b.values[j]) * freq[j];
            break;
        }
        default:  // Delta: stored differences may wrap, so accumulate rebuilt values.
            for_each_value(b, [&](std::size_t, T x) { total += x; });
    }
    return {true, total};
}

template <class T>
Result extreme_block(const Block<T>& b, bool want_min) {
    const auto pick = [&](T x, T y) { return want_min ? std::min(x, y) : std::max(x, y); };
    if (b.encoding == Encoding::Rle) {
        T best = b.values[0];
        for (T x : b.values) best = pick(best, x);
        return {true, best};
    }
    if (b.encoding == Encoding::Dictionary) return {true, want_min ? b.values.front() : b.values.back()};
    if (b.encoding == Encoding::BitPack && want_min) return {true, b.base};
    if (b.encoding == Encoding::Delta && b.sorted) return {true, want_min ? b.base : b.last};
    T best{};
    for_each_value(b, [&](std::size_t i, T x) { best = i == 0 ? x : pick(best, x); });
    return {true, best};
}

}  // namespace

const char* to_string(Access a) { return a == Access::Direct ? "direct" : "streaming"; }

Access capability(Encoding e, Op op) {
    if (e == Encoding::Raw || e == Encoding::Rle) return Access::Direct;
    if (e == Encoding::BitPack && op == Op::Min) return Access::Direct;
    if (e == Encoding::Dictionary && (op == Op::Min || op == Op::Max)) return Access::Direct;
    return Access::Streaming;
}

template <class T>
Result run_encoded(const EncodedArray<T>& a, const Query<T>& q) {
    Result r;
    if (q.op != Op::Min && q.op != Op::Max) r = {true, 0};
    const bool simd = simd_available();
    for (const auto& b : a.blocks) {
        Result part;
        if (b.encoding == Encoding::Raw) {
            // Block minimum and maximum answer or skip whole blocks (a zone map).
            const std::span<const T> d(b.values);
            if (q.op == Op::Min || q.op == Op::Max) {
                part = {true, q.op == Op::Min ? b.base : b.last};
            } else if (q.op == Op::Sum) {
                part = simd ? run_simd(d, q) : run_scalar(d, q);
            } else {
                const auto in = interval(q);
                if (in.empty || in.hi < b.base || in.lo > b.last) part = {true, 0};
                else if (in.lo <= b.base && in.hi >= b.last) part = {true, b.count};
                else part = simd ? run_simd(d, q) : run_scalar(d, q);
            }
        } else if (simd && (b.encoding == Encoding::BitPack || b.encoding == Encoding::Dictionary)) {
            part = packed_simd(b, q);
        } else if (q.op == Op::Sum) {
            part = sum_block(b);
        } else if (q.op == Op::Min || q.op == Op::Max) {
            part = extreme_block(b, q.op == Op::Min);
        } else {
            std::uint64_t n = 0;
            for_each_match(b, interval(q), [&](std::size_t, std::size_t len) { n += len; });
            part = {true, n};
        }
        merge(q.op, r, part);
    }
    return r;
}

template <class T>
Bitmap filter(const EncodedArray<T>& a, const Query<T>& predicate) {
    const auto in = interval(predicate);
    Bitmap out{a.count, std::vector<std::uint64_t>((a.count + 63) / 64, 0)};
    std::size_t offset = 0;
    for (const auto& b : a.blocks) {
        for_each_match(b, in, [&](std::size_t row, std::size_t len) {
            for (std::size_t i = offset + row; i < offset + row + len; ++i)
                out.words[i / 64] |= std::uint64_t{1} << (i % 64);
        });
        offset += b.count;
    }
    return out;
}

template <class T>
Result aggregate(const EncodedArray<T>& a, const Bitmap& selected, Op op) {
    if (op != Op::Sum && op != Op::Min && op != Op::Max) throw std::invalid_argument("op must be sum, min or max");
    if (selected.rows != a.count || selected.words.size() != (a.count + 63) / 64)
        throw std::invalid_argument("bitmap does not match the column");
    Result r;
    if (op == Op::Sum) r = {true, 0};
    std::size_t offset = 0;
    for (const auto& b : a.blocks) {
        bool any = false;
        for (std::size_t i = offset; i < offset + b.count && !any; ++i) any = selected.test(i);
        if (any)
            for_each_value(b, [&](std::size_t i, T x) {
                if (selected.test(offset + i)) merge(op, r, {true, x});
            });
        offset += b.count;
    }
    return r;
}

#define ADRCE_INSTANTIATE(T)                                              \
    template Result run_encoded<T>(const EncodedArray<T>&, const Query<T>&); \
    template Bitmap filter<T>(const EncodedArray<T>&, const Query<T>&);      \
    template Result aggregate<T>(const EncodedArray<T>&, const Bitmap&, Op);
ADRCE_INSTANTIATE(std::int32_t)
ADRCE_INSTANTIATE(std::uint32_t)
ADRCE_INSTANTIATE(std::int64_t)
ADRCE_INSTANTIATE(std::uint64_t)

}  // namespace adrce
