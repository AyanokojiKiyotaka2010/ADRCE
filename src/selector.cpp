#include "adrce/selector.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <limits>
#include <stdexcept>
#include "adrce/dataset.hpp"
#include "adrce/direct.hpp"
#include "adrce/kernels.hpp"

namespace adrce {
namespace {

using T = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr const char* kNames[] = {"flat", "zonemap", "rle", "bitpack", "delta", "dict"};
constexpr Op kOps[] = {Op::Sum, Op::Min, Op::Max, Op::CountEqual, Op::CountLess, Op::CountRange};

Encoding encoding_of(Method m) { return kEncodings[static_cast<int>(m) - 1]; }

std::string key(Method m, Op op) { return std::string(to_string(m)) + '.' + to_string(op); }

// What a kernel has to touch in one block. This mirrors the shortcuts in direct.cpp.
struct Work { double units = 0, bytes = 0; };

Work work(Method m, const BlockStats& b, const Query<T>& q) {
    const bool extreme = q.op == Op::Min || q.op == Op::Max;
    bool disjoint = false, covers = false, below = false;
    if (!extreme && q.op != Op::Sum) {
        T lo = std::numeric_limits<T>::min(), hi = q.b;
        bool empty = false;
        if (q.op == Op::CountEqual) lo = hi = q.a;
        else if (q.op == Op::CountLess) {
            empty = q.a == lo;
            hi = empty ? lo : q.a - 1;
        } else {
            lo = q.a;
            empty = q.a > q.b;
        }
        below = empty || hi < b.min;
        disjoint = below || lo > b.max;
        covers = !empty && lo <= b.min && hi >= b.max;
    }
    const double n = b.count;
    const auto packed = [n](unsigned bits) { return Work{n, n * bits / 8}; };
    switch (m) {
        case Method::Flat: return {n, n * 8};
        case Method::ZoneMap: return extreme || disjoint || covers ? Work{} : Work{n, n * 8};
        case Method::Rle: return {double(b.runs), b.runs * 12.0};
        case Method::BitPack:
            if (q.op == Op::Min || below) return {};
            return packed(b.range_bits);
        case Method::Delta:
            if (b.sorted && (extreme || disjoint || covers)) return {};
            return packed(b.delta_bits);
        default:
            if (extreme || disjoint || covers) return {};
            return packed(std::bit_width(std::max(b.distinct, 1u) - 1u));
    }
}

template <class F>
double best_ns(F&& f) {
    double best = 1e18;
    for (int rep = 0; rep < 5; ++rep) {
        std::size_t loops = 0;
        const auto t0 = Clock::now();
        double elapsed = 0;
        do {
            f();
            ++loops;
            elapsed = std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
        } while (elapsed < 1e6);
        best = std::min(best, elapsed / static_cast<double>(loops));
    }
    return best;
}

void keep(const Result& r) { asm volatile("" : : "r"(&r) : "memory"); }

Result flat(std::span<const T> d, const Query<T>& q) {
    return simd_available() ? run_simd(d, q) : run_scalar(d, q);
}

}  // namespace

const char* to_string(Method m) { return kNames[static_cast<int>(m)]; }

Analysis analyze(std::span<const T> d, std::size_t sample_blocks) {
    if (d.empty() || sample_blocks == 0) throw std::invalid_argument("nothing to analyze");
    Analysis a;
    a.rows = d.size();
    a.blocks = (d.size() + kDefaultBlock - 1) / kDefaultBlock;
    const std::size_t take = std::min(sample_blocks, a.blocks);
    std::vector<T> copy;
    for (std::size_t i = 0; i < take; ++i) {
        const std::size_t begin = i * a.blocks / take * kDefaultBlock;
        const auto block = d.subspan(begin, std::min(kDefaultBlock, d.size() - begin));
        BlockStats s;
        s.count = static_cast<std::uint32_t>(block.size());
        s.runs = 1;
        std::int64_t low = 0, high = 0;  // delta range, modular like the codec
        for (std::size_t j = 1; j < block.size(); ++j) {
            const T x = block[j], prev = block[j - 1];
            const auto delta = static_cast<T>(static_cast<std::uint64_t>(x) - static_cast<std::uint64_t>(prev));
            if (j == 1) low = high = delta;
            low = std::min(low, delta);
            high = std::max(high, delta);
            s.runs += x != prev;
            s.sorted = s.sorted && x >= prev;
        }
        s.delta_bits = std::bit_width(static_cast<std::uint64_t>(high) - static_cast<std::uint64_t>(low));
        copy.assign(block.begin(), block.end());
        std::sort(copy.begin(), copy.end());
        s.min = copy.front();
        s.max = copy.back();
        s.range_bits = std::bit_width(static_cast<std::uint64_t>(s.max) - static_cast<std::uint64_t>(s.min));
        s.distinct = static_cast<std::uint32_t>(std::unique(copy.begin(), copy.end()) - copy.begin());
        a.sample.push_back(s);
    }
    return a;
}

double Profile::at(const std::string& k) const {
    const auto it = values.find(k);
    if (it == values.end()) throw std::runtime_error("profile is missing " + k + "; run calibrate again");
    return it->second;
}

Profile calibrate(bool quick) {
    Profile p;
    const std::size_t n = std::size_t{1} << 16;  // fits in cache: measures compute cost
    // Small random values: every method must scan every block.
    const auto d = generate<T>(Distribution::SmallRange, n, 7, 10);
    const std::size_t blocks = n / kDefaultBlock;
    for (Method m : kMethods) {
        EncodedArray<T> e;
        if (m != Method::Flat) {
            p.values[std::string(to_string(m)) + ".encode"] =
                best_ns([&] { e = encode<T>(d, encoding_of(m)); }) / n;
        }
        const Analysis stats = analyze(d, blocks);
        for (Op op : kOps) {
            const Query<T> q{op, op == Op::CountRange ? T{100} : T{512}, T{900}};
            const double t = best_ns([&] { keep(m == Method::Flat ? flat(d, q) : run_encoded(e, q)); });
            double units = 0;
            for (const auto& b : stats.sample) units += work(m, b, q).units;
            // Header-only cases have no units; their cost comes from header_ns.
            p.values[key(m, op)] = units > 0 ? t / units : 0;
        }
    }
    const auto headers = encode<T>(d, Encoding::BitPack);
    p.values["header_ns"] = best_ns([&] { keep(run_encoded(headers, {Op::Min})); }) / blocks;

    const auto big = generate<T>(Distribution::Uniform, std::size_t{1} << (quick ? 18 : 23), 3);
    p.values["bytes_per_ns"] = big.size() * sizeof(T) / best_ns([&] { keep(flat(big, {Op::Sum})); });
    return p;
}

void save(const Profile& p, const std::string& path) {
    std::ofstream out(path);
    for (const auto& [k, v] : p.values) out << k << ',' << v << '\n';
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + path);
}

Profile load_profile(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path + "; run calibrate first");
    Profile p;
    for (std::string line; std::getline(in, line);) {
        const auto comma = line.find(',');
        if (comma == std::string::npos) throw std::runtime_error("bad profile line: " + line);
        p.values[line.substr(0, comma)] = std::stod(line.substr(comma + 1));
    }
    return p;
}

double predict_query_ns(const Profile& p, const Analysis& a, Method m, const Query<T>& q) {
    Work total;
    for (const auto& b : a.sample) {
        const Work w = work(m, b, q);
        total.units += w.units;
        total.bytes += w.bytes;
    }
    const double scale = static_cast<double>(a.blocks) / static_cast<double>(a.sample.size());
    const double headers = m == Method::Flat ? 0 : a.blocks * p.at("header_ns");
    return headers + scale * std::max(total.units * p.at(key(m, q.op)), total.bytes / p.at("bytes_per_ns"));
}

double predict_encode_ns(const Profile& p, const Analysis& a, Method m) {
    return m == Method::Flat ? 0 : a.rows * p.at(std::string(to_string(m)) + ".encode");
}

Choice choose(const Profile& p, const Analysis& a, const Query<T>& q, double queries,
              double analysis_ns, double margin) {
    Choice c;
    for (Method m : kMethods) {
        const double encode_ns = predict_encode_ns(p, a, m), query_ns = predict_query_ns(p, a, m, q);
        const double overhead = m == Method::Flat ? 0 : analysis_ns + encode_ns;
        c.estimates.push_back({m, encode_ns, query_ns, overhead + queries * query_ns});
    }
    const double limit = c.estimates[0].total_ns * (1 - margin);
    double best = limit;
    for (const auto& e : c.estimates)
        if (e.method != Method::Flat && e.total_ns < best) { best = e.total_ns; c.method = e.method; }
    return c;
}

}  // namespace adrce
