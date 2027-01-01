// Sweeps data shape and size, times every method on every operation, writes one CSV.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include "adrce/dataset.hpp"
#include "adrce/direct.hpp"
#include "adrce/kernels.hpp"

using namespace adrce;
using T = std::int64_t;
using Clock = std::chrono::steady_clock;

namespace {

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double since(Clock::time_point t0) { return std::chrono::duration<double, std::nano>(Clock::now() - t0).count(); }

struct Timing { double median_ns, mad_ns; };

template <class F>
Timing measure(F&& run, const Result& expected, int reps) {
    Result r;
    const auto sample = [&](std::size_t loops) {
        const auto t0 = Clock::now();
        for (std::size_t i = 0; i < loops; ++i) {
            r = run();
            asm volatile("" : : "r"(&r) : "memory");
        }
        return since(t0);
    };
    std::size_t loops = 1;
    while (sample(loops) < 1e6 && loops < (1u << 22)) loops *= 2;
    std::vector<double> t, dev;
    for (int i = 0; i < reps; ++i) t.push_back(sample(loops) / static_cast<double>(loops));
    if (!(r == expected)) throw std::runtime_error("a method returned a wrong result");
    const double m = median(t);
    for (double x : t) dev.push_back(std::abs(x - m));
    return {m, median(dev)};
}

void survey(std::ostream& out, const std::string& sweep, std::uint64_t param, const std::vector<T>& d,
            int reps, ThreadPool& pool) {
    if (d.empty()) throw std::invalid_argument("empty dataset");
    const bool simd = simd_available();
    const std::string baseline = simd ? "raw-simd" : "raw-scalar";
    struct Method { std::string name; EncodedArray<T> data; double encode_ns; };
    std::vector<Method> methods;
    for (Encoding e : kEncodings) {
        if (e == Encoding::Raw) continue;
        Method m{to_string(e), {}, 0};
        std::vector<double> t;
        for (int i = 0; i < 3; ++i) {
            const auto t0 = Clock::now();
            m.data = encode<T>(d, e);
            t.push_back(since(t0));
        }
        m.encode_ns = median(t);
        methods.push_back(std::move(m));
    }
    T low = d[d.size() / 4], high = d[d.size() / 3];
    if (low > high) std::swap(low, high);
    for (Op op : {Op::Sum, Op::Min, Op::Max, Op::CountEqual, Op::CountLess, Op::CountRange}) {
        const Query<T> q{op, op == Op::CountEqual ? d[d.size() / 2] : low, high};
        const Result expected = run_scalar<T>(d, q);
        const Timing raw = measure([&] { return simd ? run_simd<T>(d, q) : run_scalar<T>(d, q); }, expected, reps);
        const auto row = [&](const std::string& method, std::size_t bytes, double encode_ns, Timing t) {
            out << sweep << ',' << param << ',' << d.size() << ',' << to_string(op) << ',' << method << ','
                << bytes << ',' << encode_ns << ',' << t.median_ns << ',' << t.mad_ns << ','
                << raw.median_ns / t.median_ns << ',';
            // Queries needed before encoding once pays for itself against the raw baseline.
            if (encode_ns == 0) out << "";
            else if (t.median_ns >= raw.median_ns) out << "never";
            else out << std::ceil(encode_ns / (raw.median_ns - t.median_ns));
            out << '\n';
        };
        row(baseline, d.size() * sizeof(T), 0, raw);
        row("raw-parallel", d.size() * sizeof(T), 0,
            measure([&] { return run_parallel<T>(d, q, pool); }, expected, reps));
        for (const auto& m : methods)
            row(m.name, m.data.encoded_bytes(), m.encode_ns,
                measure([&] { return run_encoded(m.data, q); }, expected, reps));
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> o = {{"quick", "0"}, {"n", "1000000"}, {"reps", "7"},
            {"out", "survey.csv"}, {"csv", ""}, {"column", "0"}, {"header", "0"}};
        for (int i = 1; i < argc; i += 2) {
            const std::string key = argv[i];
            if (key.rfind("--", 0) != 0 || i + 1 >= argc || !o.count(key.substr(2)))
                throw std::invalid_argument("options: --quick 0|1 --n --reps --out --csv --column --header");
            o[key.substr(2)] = argv[i + 1];
        }
        const bool quick = o["quick"] == "1";
        const std::size_t n = quick ? 20000 : std::stoull(o["n"]);
        const int reps = quick ? 3 : std::stoi(o["reps"]);
        if (reps < 1 || n == 0) throw std::invalid_argument("--n and --reps must be positive");
        std::ofstream out(o["out"]);
        if (!out) throw std::runtime_error("cannot write " + o["out"]);
        out << "sweep,param,n,op,method,bytes,encode_ns,median_ns,mad_ns,speedup,breakeven_queries\n";
        ThreadPool pool(std::max(1u, std::thread::hardware_concurrency()));

        if (!o["csv"].empty()) {
            const auto d = load_csv<T>(o["csv"], std::stoull(o["column"]), o["header"] == "1");
            survey(out, "csv", 0, d, reps, pool);
        } else {
            struct Sweep { const char* name; Distribution dist; std::vector<std::uint64_t> params; };
            const std::vector<Sweep> sweeps = {
                {"max_run_length", Distribution::Repetitive, {1, 4, 16, 64, 256, 1024}},
                {"cardinality", Distribution::LowCardinality, {2, 16, 256, 4096, 65536}},
                {"value_bits", Distribution::SmallRange, {1, 4, 8, 16, 31}},
                {"sorted_step", Distribution::Sorted, {1, 4, 64, 1024}}};
            for (const auto& s : sweeps)
                for (auto p : s.params) {
                    std::cerr << s.name << ' ' << p << '\n';
                    survey(out, s.name, p, generate<T>(s.dist, n, 1, p), reps, pool);
                }
            const std::vector<std::size_t> sizes = quick ? std::vector<std::size_t>{1000, 20000}
                                                          : std::vector<std::size_t>{1000, 10000, 100000, 1000000, 10000000};
            const std::pair<const char*, Distribution> shapes[] = {{"size_repetitive", Distribution::Repetitive},
                {"size_sorted", Distribution::Sorted}, {"size_uniform", Distribution::Uniform}};
            for (auto [name, dist] : shapes)
                for (auto size : sizes) {
                    std::cerr << name << ' ' << size << '\n';
                    survey(out, name, size, generate<T>(dist, size, 1), reps, pool);
                }
        }
        out.flush();
        if (!out) throw std::runtime_error("write failed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
