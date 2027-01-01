#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include "adrce/dataset.hpp"
#include "adrce/direct.hpp"
#include "adrce/encoding.hpp"
#include "adrce/kernels.hpp"

using namespace adrce;
using Options = std::map<std::string, std::string>;

namespace {

constexpr Op kOps[] = {Op::Sum, Op::Min, Op::Max, Op::CountEqual, Op::CountLess, Op::CountRange};
constexpr const char* kUsage = R"(usage: adrce <inspect|run|verify|bench|encode|capabilities> [--option value]...
  data:   --type i32|u32|i64|u64 (i64)  --data <distribution> (uniform)  --n (1000000)  --seed (1)
          or --csv FILE  --column 0  --header 0|1
  run:    --op sum|min|max|count-eq|count-lt|count-range  --a  --b
          --backend scalar|simd|parallel (scalar)  --threads N
          --encoding raw|rle|bitpack|delta|dict: query the encoded form instead (--block 4096)
  encode: --encoding all|raw|rle|bitpack|delta|dict (all)  --block 4096
  bench:  --sizes 1000,100000  --reps 11  --max-mad 0.05  --out results.csv
)";

std::string get(const Options& o, const std::string& key, const std::string& fallback) {
    const auto it = o.find(key);
    return it == o.end() ? fallback : it->second;
}

template <class T>
T number(const std::string& s) {
    T v{};
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || p != s.data() + s.size()) throw std::invalid_argument("bad number: " + s);
    return v;
}

Op parse_op(const std::string& s) {
    for (Op op : kOps)
        if (s == to_string(op)) return op;
    throw std::invalid_argument("unknown op: " + s);
}

Backend parse_backend(const std::string& s) {
    for (Backend b : {Backend::Scalar, Backend::Simd, Backend::Parallel})
        if (s == to_string(b)) return b;
    throw std::invalid_argument("unknown backend: " + s);
}

std::vector<Backend> backends() {
    if (simd_available()) return {Backend::Scalar, Backend::Simd, Backend::Parallel};
    return {Backend::Scalar, Backend::Parallel};
}

// Query constants are taken from the data so that counts are non-trivial.
template <class T>
Query<T> sample_query(Op op, const std::vector<T>& d) {
    if (d.empty()) return {op, T{}, T{}};
    const std::size_t n = d.size();
    if (op == Op::CountEqual) return {op, d[n / 2], T{}};
    return {op, std::min(d[n / 4], d[n / 3]), std::max(d[n / 4], d[n / 3])};
}

template <class T>
std::vector<T> load(const Options& o, std::size_t n) {
    if (o.count("csv"))
        return load_csv<T>(o.at("csv"), number<std::size_t>(get(o, "column", "0")), get(o, "header", "0") == "1");
    return generate<T>(parse_distribution(get(o, "data", "uniform")), n,
                       number<std::uint64_t>(get(o, "seed", "1")));
}

// Compares every backend with the scalar reference on every operation.
template <class T>
bool verify(const std::vector<T>& d, ThreadPool& pool) {
    bool ok = true;
    for (Op op : kOps) {
        const auto q = sample_query(op, d);
        const Result expected = run_scalar<T>(d, q);
        for (Backend b : backends()) {
            const Result got = run<T>(d, q, b, pool);
            const bool same = got == expected;
            ok = ok && same;
            std::cout << (same ? "ok   " : "FAIL ") << to_string(op) << ' ' << to_string(b)
                      << ' ' << to_string(got) << '\n';
        }
    }
    for (Encoding e : kEncodings) {
        const auto encoded = encode<T>(d, e);
        for (Op op : kOps) {
            const auto q = sample_query(op, d);
            const Result got = run_encoded(encoded, q);
            const bool same = got == run_scalar<T>(d, q);
            ok = ok && same;
            std::cout << (same ? "ok   " : "FAIL ") << to_string(op) << ' ' << to_string(e)
                      << ' ' << to_string(got) << '\n';
        }
    }
    return ok;
}

// Encodes, decodes and checks the round trip. Times are single runs, not benchmarks.
template <class T>
int encode_report(const Options& o, const std::vector<T>& d) {
    using Ms = std::chrono::duration<double, std::milli>;
    const std::string which = get(o, "encoding", "all");
    const auto block = number<std::size_t>(get(o, "block", std::to_string(kDefaultBlock)));
    std::vector<Encoding> list(std::begin(kEncodings), std::end(kEncodings));
    if (which != "all") list = {parse_encoding(which)};
    bool ok = true;
    std::cout << "encoding,raw_bytes,encoded_bytes,memory_bytes,ratio,encode_ms,decode_ms,roundtrip\n";
    for (Encoding e : list) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto a = encode<T>(d, e, block);
        const auto t1 = std::chrono::steady_clock::now();
        const auto back = decode(a);
        const auto t2 = std::chrono::steady_clock::now();
        const bool same = back == d;
        ok = ok && same;
        const std::size_t raw = d.size() * sizeof(T), enc = a.encoded_bytes();
        std::cout << to_string(e) << ',' << raw << ',' << enc << ',' << a.memory_bytes() << ','
                  << (enc ? static_cast<double>(raw) / static_cast<double>(enc) : 0.0) << ','
                  << Ms(t1 - t0).count() << ',' << Ms(t2 - t1).count() << ',' << (same ? "ok" : "FAIL") << '\n';
    }
    return ok ? 0 : 2;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

template <class T>
int bench(const Options& o, ThreadPool& pool) {
    using Clock = std::chrono::steady_clock;
    const int reps = number<int>(get(o, "reps", "11"));
    if (reps < 3) throw std::invalid_argument("--reps must be at least 3");
    const double max_mad = std::stod(get(o, "max-mad", "0.05"));
    std::ofstream file;
    if (o.count("out")) {
        file.open(o.at("out"));
        if (!file) throw std::runtime_error("cannot write " + o.at("out"));
    }
    std::ostream& out = file.is_open() ? file : std::cout;
    out << "type,data,seed,n,op,backend,threads,median_ns,mad_ns,min_ns,logical_bytes_read,result\n";

    int noisy = 0;
    std::stringstream sizes(get(o, "sizes", "1000,100000,10000000"));
    for (std::string item; std::getline(sizes, item, ',');) {
        const std::vector<T> d = load<T>(o, number<std::size_t>(item));
        for (Op op : kOps) {
            const auto q = sample_query(op, d);
            const Result expected = run_scalar<T>(d, q);
            for (Backend b : backends()) {
                Result r;
                const auto sample = [&](std::size_t loops) {
                    const auto t0 = Clock::now();
                    for (std::size_t i = 0; i < loops; ++i) {
                        r = run<T>(d, q, b, pool);
                        asm volatile("" : : "r"(&r) : "memory");  // keep every call
                    }
                    return std::chrono::duration<double, std::nano>(Clock::now() - t0).count();
                };
                std::size_t loops = 1;
                while (sample(loops) < 2e6 && loops < (1u << 24)) loops *= 2;  // also warms up
                std::vector<double> t, dev;
                for (int i = 0; i < reps; ++i) t.push_back(sample(loops) / static_cast<double>(loops));
                if (!(r == expected)) throw std::runtime_error("result mismatch: " + std::string(to_string(op)));
                const double med = median(t);
                for (double x : t) dev.push_back(std::abs(x - med));
                const double mad = median(dev);
                if (mad > max_mad * med) ++noisy;
                out << get(o, "type", "i64") << ','
                    << (o.count("csv") ? "csv" : get(o, "data", "uniform")) << ','
                    << get(o, "seed", "1") << ',' << d.size() << ',' << to_string(op) << ','
                    << to_string(b) << ',' << (b == Backend::Parallel ? pool.size() : 1) << ','
                    << med << ',' << mad << ',' << *std::min_element(t.begin(), t.end()) << ','
                    << d.size() * sizeof(T) << ',' << to_string(r) << '\n';
            }
        }
        if (o.count("csv")) break;  // a file has one size
    }
    if (noisy) std::cerr << noisy << " measurements exceeded the MAD tolerance\n";
    return noisy ? 3 : 0;
}

template <class T>
int command(const std::string& cmd, const Options& o) {
    const auto hw = std::max(1u, std::thread::hardware_concurrency());
    const auto threads = number<std::size_t>(get(o, "threads", std::to_string(hw)));
    if (threads < 1 || threads > 1024) throw std::invalid_argument("--threads must be 1 to 1024");
    ThreadPool pool(threads);
    if (cmd == "bench") return bench<T>(o, pool);

    const std::vector<T> d = load<T>(o, number<std::size_t>(get(o, "n", "1000000")));
    if (cmd == "inspect") {
        const Descriptor x = describe<T>(d);
        std::cout << "count " << x.count << "\nbytes " << x.bytes << "\nmin " << x.min << "\nmax " << x.max
                  << "\nsorted " << (x.sorted ? "yes" : "no") << "\nchecksum " << x.checksum << '\n';
        return 0;
    }
    if (cmd == "encode") return encode_report<T>(o, d);
    if (cmd == "verify") return verify(d, pool) ? 0 : 2;
    if (cmd == "run") {
        const Query<T> q{parse_op(get(o, "op", "sum")), number<T>(get(o, "a", "0")), number<T>(get(o, "b", "0"))};
        if (o.count("encoding") && o.count("backend"))
            throw std::invalid_argument("use --encoding or --backend, not both");
        const Result r = o.count("encoding")
            ? run_encoded(encode<T>(d, parse_encoding(o.at("encoding")),
                                    number<std::size_t>(get(o, "block", std::to_string(kDefaultBlock)))), q)
            : run<T>(d, q, parse_backend(get(o, "backend", "scalar")), pool);
        std::cout << to_string(r) << '\n';
        if (q.op == Op::Sum && !narrow<T>(r.value))
            std::cerr << "note: exact sum does not fit the element type\n";
        return 0;
    }
    throw std::invalid_argument("unknown command: " + cmd);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << kUsage; return 1; }
    try {
        const std::vector<std::string> known = {"type", "data", "n", "seed", "csv", "column", "header",
            "op", "a", "b", "backend", "threads", "sizes", "reps", "max-mad", "out", "encoding", "block"};
        Options o;
        for (int i = 2; i < argc; i += 2) {
            const std::string key = argv[i];
            if (key.rfind("--", 0) != 0 || i + 1 >= argc ||
                std::find(known.begin(), known.end(), key.substr(2)) == known.end())
                throw std::invalid_argument("bad option: " + key);
            o[key.substr(2)] = argv[i + 1];
        }
        if (std::string(argv[1]) == "capabilities") {
            std::cout << "op";
            for (Encoding e : kEncodings) std::cout << ',' << to_string(e);
            std::cout << '\n';
            for (Op op : kOps) {
                std::cout << to_string(op);
                for (Encoding e : kEncodings) std::cout << ',' << to_string(capability(e, op));
                std::cout << '\n';
            }
            return 0;
        }
        const std::string type = get(o, "type", "i64");
        if (type == "i32") return command<std::int32_t>(argv[1], o);
        if (type == "u32") return command<std::uint32_t>(argv[1], o);
        if (type == "i64") return command<std::int64_t>(argv[1], o);
        if (type == "u64") return command<std::uint64_t>(argv[1], o);
        throw std::invalid_argument("unknown type: " + type);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n' << kUsage;
        return 1;
    }
}
