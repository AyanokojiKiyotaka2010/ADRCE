// calibrate: measure this machine. explain: predicted and measured cost for one column
// and query. evaluate: model error and selector regret on data not used to calibrate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include "adrce/dataset.hpp"
#include "adrce/direct.hpp"
#include "adrce/kernels.hpp"
#include "adrce/selector.hpp"

using namespace adrce;
using T = std::int64_t;
using Clock = std::chrono::steady_clock;

namespace {

constexpr Op kOps[] = {Op::Sum, Op::Min, Op::Max, Op::CountEqual, Op::CountLess, Op::CountRange};

double since(Clock::time_point t0) { return std::chrono::duration<double, std::nano>(Clock::now() - t0).count(); }

template <class F>
double median_ns(F&& f, int reps) {
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        std::size_t loops = 0;
        const auto t0 = Clock::now();
        do { f(); ++loops; } while (since(t0) < 1e6);
        t.push_back(since(t0) / static_cast<double>(loops));
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Built { double encode_ns[6] = {}; EncodedArray<T> data[6]; };

Built build(const std::vector<T>& d) {
    Built b;
    for (int m = 1; m < 6; ++m) {
        const auto t0 = Clock::now();
        b.data[m] = encode<T>(d, kEncodings[m - 1]);
        b.encode_ns[m] = since(t0);
    }
    return b;
}

double measured_query(const Built& b, const std::vector<T>& d, int m, const Query<T>& q, int reps) {
    const Result expected = run_scalar<T>(d, q);
    Result r;
    const double t = median_ns([&] {
        r = m == 0 ? (simd_available() ? run_simd<T>(d, q) : run_scalar<T>(d, q)) : run_encoded(b.data[m], q);
        asm volatile("" : : "r"(&r) : "memory");
    }, reps);
    if (!(r == expected)) throw std::runtime_error("a method returned a wrong result");
    return t;
}

Query<T> sample_query(Op op, const std::vector<T>& d) {
    T lo = d[d.size() / 5], hi = d[d.size() / 2];
    if (lo > hi) std::swap(lo, hi);
    return {op, op == Op::CountEqual ? d[d.size() / 3] : (op == Op::CountLess ? hi : lo), hi};
}

void explain(const Profile& p, const std::vector<T>& d, const Query<T>& q, double queries) {
    const auto t0 = Clock::now();
    const Analysis a = analyze(d);
    const double analysis_ns = since(t0);
    const Choice c = choose(p, a, q, queries, analysis_ns);
    const Built b = build(d);
    std::cout << "rows " << d.size() << ", op " << to_string(q.op) << ", queries " << queries
              << ", analysis " << analysis_ns / 1e6 << " ms (" << a.sample.size() << " of " << a.blocks
              << " blocks)\n" << std::left << std::setw(9) << "method" << std::right;
    for (const char* h : {"pred_ms", "meas_ms", "pred_enc", "meas_enc", "pred_total"}) std::cout << std::setw(12) << h;
    std::cout << '\n';
    for (int m = 0; m < 6; ++m) {
        const auto& e = c.estimates[m];
        std::cout << std::left << std::setw(9) << to_string(e.method) << std::right << std::fixed
                  << std::setprecision(4) << std::setw(12) << e.query_ns / 1e6
                  << std::setw(12) << measured_query(b, d, m, q, 5) / 1e6 << std::setw(12) << e.encode_ns / 1e6
                  << std::setw(12) << b.encode_ns[m] / 1e6 << std::setw(12) << e.total_ns / 1e6 << '\n';
    }
    std::cout << "chosen: " << to_string(c.method)
              << (c.method == Method::Flat ? " (no alternative is predicted to win by 10%)" : "") << '\n';
}

void evaluate(const Profile& p, bool quick, double queries, std::ostream& out) {
    // Shapes, parameters and seed differ from those used by calibrate().
    const std::pair<Distribution, std::uint64_t> shapes[] = {
        {Distribution::Repetitive, 8}, {Distribution::Repetitive, 128}, {Distribution::Repetitive, 700},
        {Distribution::LowCardinality, 8}, {Distribution::LowCardinality, 1000}, {Distribution::SmallRange, 3},
        {Distribution::SmallRange, 24}, {Distribution::Sorted, 2}, {Distribution::Sorted, 200},
        {Distribution::Uniform, 0}, {Distribution::Adversarial, 0}};
    const std::vector<std::size_t> sizes = quick ? std::vector<std::size_t>{30000}
                                                 : std::vector<std::size_t>{300000, 5000000};
    std::map<std::string, std::vector<double>> errors;
    std::vector<double> regret, flat_regret;
    out << "data,param,n,op,chosen,best,chosen_total_ns,best_total_ns,flat_total_ns\n";
    for (std::size_t n : sizes)
        for (auto [dist, param] : shapes) {
            std::cerr << to_string(dist) << ' ' << param << ' ' << n << '\n';
            const auto d = generate<T>(dist, n, 99, param);
            const auto t0 = Clock::now();
            const Analysis a = analyze(d);
            const double analysis_ns = since(t0);
            const Built b = build(d);
            for (Op op : kOps) {
                const auto q = sample_query(op, d);
                const Choice c = choose(p, a, q, queries, analysis_ns);
                double total[6];
                int best = 0;
                for (int m = 0; m < 6; ++m) {
                    const double t = measured_query(b, d, m, q, 3);
                    // Errors of very short header-only queries would swamp the relative figure.
                    if (t > 2000) errors[to_string(kMethods[m])].push_back(std::abs(c.estimates[m].query_ns - t) / t);
                    total[m] = (m ? analysis_ns + b.encode_ns[m] : 0) + queries * t;
                    if (total[m] < total[best]) best = m;
                }
                const int chosen = static_cast<int>(c.method);
                regret.push_back(total[chosen] / total[best] - 1);
                flat_regret.push_back(total[0] / total[best] - 1);
                out << to_string(dist) << ',' << param << ',' << n << ',' << to_string(op) << ','
                    << to_string(c.method) << ',' << to_string(kMethods[best]) << ',' << total[chosen] << ','
                    << total[best] << ',' << total[0] << '\n';
            }
        }
    const auto summary = [&](const char* name, const std::vector<double>& r) {
        double sum = 0;
        std::size_t good = 0;
        for (double x : r) { sum += x; good += x <= 0.10; }
        std::cout << name << ": median regret " << median(r) * 100 << "%, mean " << sum / r.size() * 100
                  << "%, worst " << *std::max_element(r.begin(), r.end()) * 100 << "%, within 10% of best "
                  << good << '/' << r.size() << '\n';
    };
    std::cout << "queries per column: " << queries << '\n';
    summary("selector  ", regret);
    summary("always-flat", flat_regret);
    for (const auto& [name, e] : errors)
        std::cout << "prediction error " << name << ": median " << median(e) * 100 << "% (" << e.size() << " cases)\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> o = {{"profile", "profile.csv"}, {"quick", "0"}, {"queries", "100"},
            {"data", "uniform"}, {"param", "0"}, {"n", "1000000"}, {"seed", "1"}, {"op", "sum"},
            {"csv", ""}, {"column", "0"}, {"header", "0"}, {"out", "evaluation.csv"}};
        const std::string cmd = argc > 1 ? argv[1] : "";
        for (int i = 2; i < argc; i += 2) {
            const std::string k = argv[i];
            if (k.rfind("--", 0) != 0 || i + 1 >= argc || !o.count(k.substr(2)))
                throw std::invalid_argument("bad option: " + k);
            o[k.substr(2)] = argv[i + 1];
        }
        const bool quick = o["quick"] == "1";
        const double queries = std::stod(o["queries"]);
        if (!(queries >= 1)) throw std::invalid_argument("--queries must be at least 1");
        if (cmd == "calibrate") {
            save(calibrate(quick), o["profile"]);
            std::cout << "wrote " << o["profile"] << '\n';
        } else if (cmd == "explain") {
            const auto d = o["csv"].empty()
                ? generate<T>(parse_distribution(o["data"]), std::stoull(o["n"]), std::stoull(o["seed"]),
                              std::stoull(o["param"]))
                : load_csv<T>(o["csv"], std::stoull(o["column"]), o["header"] == "1");
            if (d.empty()) throw std::invalid_argument("empty dataset");
            const Op* op = std::find_if(std::begin(kOps), std::end(kOps),
                                        [&](Op x) { return o["op"] == to_string(x); });
            if (op == std::end(kOps)) throw std::invalid_argument("unknown op: " + o["op"]);
            explain(load_profile(o["profile"]), d, sample_query(*op, d), queries);
        } else if (cmd == "evaluate") {
            std::ofstream out(o["out"]);
            if (!out) throw std::runtime_error("cannot write " + o["out"]);
            evaluate(load_profile(o["profile"]), quick, queries, out);
        } else {
            std::cerr << "usage: adrce_plan <calibrate|explain|evaluate> [--profile FILE] [--queries K]\n";
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
