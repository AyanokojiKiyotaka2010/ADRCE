#include "adrce/encoding.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>
#include <type_traits>
#include "bitpack.hpp"

namespace adrce {
namespace {

constexpr const char* kNames[] = {"raw", "rle", "bitpack", "delta", "dict"};

// Stores items in the fewest bits that hold the largest one.
template <class T>
void store(Block<T>& b, const std::vector<std::uint64_t>& items) {
    std::uint64_t all = 0;
    for (auto v : items) all |= v;
    b.width = static_cast<std::uint8_t>(std::bit_width(all));
    b.words = detail::pack(items, b.width);
}

}  // namespace

const char* to_string(Encoding e) { return kNames[static_cast<int>(e)]; }

Encoding parse_encoding(const std::string& name) {
    for (Encoding e : kEncodings)
        if (name == to_string(e)) return e;
    throw std::invalid_argument("unknown encoding: " + name);
}

template <class T>
Block<T> encode_block(std::span<const T> d, Encoding e) {
    if (d.empty() || d.size() > kMaxBlock) throw std::invalid_argument("bad block size");
    using U = std::make_unsigned_t<T>;
    using S = std::make_signed_t<T>;
    Block<T> b;
    b.encoding = e;
    b.count = static_cast<std::uint32_t>(d.size());
    switch (e) {
        case Encoding::Raw: {
            b.values.assign(d.begin(), d.end());
            const auto [lo, hi] = std::minmax_element(d.begin(), d.end());
            b.base = *lo;
            b.last = *hi;
        }
            break;
        case Encoding::Rle:
            for (T x : d) {
                if (!b.values.empty() && b.values.back() == x) ++b.lengths.back();
                else { b.values.push_back(x); b.lengths.push_back(1); }
            }
            break;
        case Encoding::BitPack: {
            b.base = *std::min_element(d.begin(), d.end());
            std::vector<std::uint64_t> items;
            items.reserve(d.size());
            for (T x : d) items.push_back(static_cast<U>(static_cast<U>(x) - static_cast<U>(b.base)));
            store(b, items);
            break;
        }
        case Encoding::Delta: {
            b.base = d[0];
            b.last = d.back();
            b.sorted = std::is_sorted(d.begin(), d.end());
            std::vector<S> deltas;
            deltas.reserve(d.size() - 1);
            for (std::size_t i = 1; i < d.size(); ++i)
                deltas.push_back(static_cast<S>(static_cast<U>(d[i]) - static_cast<U>(d[i - 1])));
            const S low = deltas.empty() ? S{0} : *std::min_element(deltas.begin(), deltas.end());
            b.step = static_cast<T>(low);
            std::vector<std::uint64_t> items;
            items.reserve(deltas.size());
            for (S x : deltas) items.push_back(static_cast<U>(static_cast<U>(x) - static_cast<U>(low)));
            store(b, items);
            break;
        }
        case Encoding::Dictionary: {
            b.values.assign(d.begin(), d.end());
            std::sort(b.values.begin(), b.values.end());
            b.values.erase(std::unique(b.values.begin(), b.values.end()), b.values.end());
            b.values.shrink_to_fit();
            std::vector<std::uint64_t> codes;
            codes.reserve(d.size());
            for (T x : d)
                codes.push_back(static_cast<std::uint64_t>(
                    std::lower_bound(b.values.begin(), b.values.end(), x) - b.values.begin()));
            store(b, codes);
            break;
        }
    }
    return b;
}

template <class T>
void decode_block(const Block<T>& b, std::span<T> out) {
    if (out.size() != b.count) throw std::invalid_argument("output size does not match block");
    using U = std::make_unsigned_t<T>;
    switch (b.encoding) {
        case Encoding::Raw:
            std::copy(b.values.begin(), b.values.end(), out.begin());
            break;
        case Encoding::Rle: {
            auto it = out.begin();
            for (std::size_t r = 0; r < b.values.size(); ++r) it = std::fill_n(it, b.lengths[r], b.values[r]);
            break;
        }
        case Encoding::BitPack:
            for (std::size_t i = 0; i < out.size(); ++i)
                out[i] = static_cast<T>(static_cast<U>(b.base) +
                                        static_cast<U>(detail::unpack(b.words, i, b.width)));
            break;
        case Encoding::Delta: {
            U current = static_cast<U>(b.base);
            out[0] = b.base;
            for (std::size_t i = 1; i < out.size(); ++i) {
                current += static_cast<U>(b.step) + static_cast<U>(detail::unpack(b.words, i - 1, b.width));
                out[i] = static_cast<T>(current);
            }
            break;
        }
        case Encoding::Dictionary:
            for (std::size_t i = 0; i < out.size(); ++i)
                out[i] = b.values[detail::unpack(b.words, i, b.width)];
            break;
    }
}

template <class T>
EncodedArray<T> encode(std::span<const T> d, Encoding e, std::size_t block_size) {
    if (block_size == 0 || block_size > kMaxBlock) throw std::invalid_argument("bad block size");
    EncodedArray<T> a;
    a.count = d.size();
    a.blocks.reserve(d.size() / block_size + (d.size() % block_size != 0));
    for (std::size_t i = 0; i < d.size(); i += block_size)
        a.blocks.push_back(encode_block(d.subspan(i, std::min(block_size, d.size() - i)), e));
    return a;
}

template <class T>
std::vector<T> decode(const EncodedArray<T>& a) {
    std::vector<T> out(a.count);
    std::size_t at = 0;
    for (const auto& b : a.blocks) {
        decode_block(b, std::span<T>(out).subspan(at, b.count));
        at += b.count;
    }
    return out;
}

#define ADRCE_INSTANTIATE(T)                                                     \
    template Block<T> encode_block<T>(std::span<const T>, Encoding);              \
    template void decode_block<T>(const Block<T>&, std::span<T>);                 \
    template EncodedArray<T> encode<T>(std::span<const T>, Encoding, std::size_t); \
    template std::vector<T> decode<T>(const EncodedArray<T>&);
ADRCE_INSTANTIATE(std::int32_t)
ADRCE_INSTANTIATE(std::uint32_t)
ADRCE_INSTANTIATE(std::int64_t)
ADRCE_INSTANTIATE(std::uint64_t)

}  // namespace adrce
