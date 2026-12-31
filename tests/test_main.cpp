#include <gtest/gtest.h>
#include <cstdio>
#include <fstream>
#include "adrce/dataset.hpp"
#include "adrce/kernels.hpp"

using namespace adrce;

// Independent reference, deliberately naive.
template <class T>
Result reference(const std::vector<T>& d, const Query<T>& q) {
    Result r;
    if (q.op != Op::Min && q.op != Op::Max) r = {true, 0};
    for (T x : d) {
        if (q.op == Op::Sum) r.value += x;
        else if (q.op == Op::Min) merge(q.op, r, {true, x});
        else if (q.op == Op::Max) merge(q.op, r, {true, x});
        else if (q.op == Op::CountEqual) r.value += x == q.a;
        else if (q.op == Op::CountLess) r.value += x < q.a;
        else r.value += x >= q.a && x <= q.b;
    }
    return r;
}

template <class T> class Kernels : public ::testing::Test {};
using Types = ::testing::Types<std::int32_t, std::uint32_t, std::int64_t, std::uint64_t>;
TYPED_TEST_SUITE(Kernels, Types);

template <class T>
void check(const std::vector<T>& d, ThreadPool& pool) {
    const T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
    const T mid = d.empty() ? T{} : d[d.size() / 2];
    const std::pair<T, T> constants[] = {{lo, hi}, {hi, lo}, {mid, mid}, {T{0}, mid}, {mid, hi}};
    for (int op = 0; op < 6; ++op)
        for (auto [a, b] : constants) {
            const Query<T> q{static_cast<Op>(op), a, b};
            const Result want = reference(d, q);
            ASSERT_EQ(run_scalar<T>(d, q), want) << "scalar op " << op << " n " << d.size();
            if (simd_available()) { ASSERT_EQ(run_simd<T>(d, q), want) << "simd op " << op << " n " << d.size(); }
            ASSERT_EQ(run_parallel<T>(d, q, pool), want) << "parallel op " << op << " n " << d.size();
        }
}

TYPED_TEST(Kernels, AllBackendsMatchReference) {
    ThreadPool pool(3);
    for (int dist = 0; dist < 6; ++dist) {
        for (std::size_t n = 0; n <= 40; ++n)
            check(generate<TypeParam>(static_cast<Distribution>(dist), n, n + 7), pool);
        check(generate<TypeParam>(static_cast<Distribution>(dist), 100003, 42), pool);
    }
}

TYPED_TEST(Kernels, SumBeyondElementTypeIsExact) {
    ThreadPool pool(4);
    for (TypeParam edge : {std::numeric_limits<TypeParam>::max(), std::numeric_limits<TypeParam>::min()}) {
        const std::vector<TypeParam> d(1001, edge);
        const i128 want = static_cast<i128>(edge) * 1001;
        check(d, pool);
        const auto r = run_parallel<TypeParam>(d, {Op::Sum}, pool);
        EXPECT_EQ(r.value, want);
        EXPECT_EQ(narrow<TypeParam>(r.value).has_value(), edge == 0);
    }
}

TEST(Dataset, GeneratorIsDeterministic) {
    const auto a = generate<std::int64_t>(Distribution::Uniform, 500, 9);
    EXPECT_EQ(a, generate<std::int64_t>(Distribution::Uniform, 500, 9));
    EXPECT_NE(a, generate<std::int64_t>(Distribution::Uniform, 500, 10));
    EXPECT_TRUE(describe<std::int64_t>(generate<std::int64_t>(Distribution::Sorted, 500, 1)).sorted);
}

TEST(Dataset, CsvLoadsAndRejectsBadInput) {
    const std::string path = ::testing::TempDir() + "adrce_test.csv";
    std::ofstream(path) << "id,v\r\n1, -5\r\n\r\n2,7\r\n";
    EXPECT_EQ(load_csv<std::int32_t>(path, 1, true), (std::vector<std::int32_t>{-5, 7}));
    EXPECT_THROW(load_csv<std::uint32_t>(path, 1, true), std::runtime_error);  // negative
    EXPECT_THROW(load_csv<std::int32_t>(path, 2, true), std::runtime_error);   // no column
    EXPECT_THROW(load_csv<std::int32_t>(path, 0, false), std::runtime_error);  // header as data
    std::ofstream(path) << "3000000000\n";
    EXPECT_THROW(load_csv<std::int32_t>(path, 0, false), std::runtime_error);  // out of range
    std::remove(path.c_str());
}
