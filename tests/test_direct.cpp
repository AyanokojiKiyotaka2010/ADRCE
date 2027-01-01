#include <gtest/gtest.h>
#include <limits>
#include "adrce/dataset.hpp"
#include "adrce/direct.hpp"
#include "adrce/kernels.hpp"

using namespace adrce;

template <class T> class Direct : public ::testing::Test {};
using Types = ::testing::Types<std::int32_t, std::uint32_t, std::int64_t, std::uint64_t>;
TYPED_TEST_SUITE(Direct, Types);

template <class T>
void check(const std::vector<T>& d, std::size_t block) {
    const T lo = std::numeric_limits<T>::min(), hi = std::numeric_limits<T>::max();
    const T mid = d.empty() ? T{} : d[d.size() / 2];
    const T other = d.empty() ? T{} : d[d.size() / 3];
    const std::pair<T, T> constants[] = {{lo, hi}, {hi, lo}, {mid, mid}, {std::min(mid, other), std::max(mid, other)},
                                         {hi, hi}, {T{0}, T{31}}};
    for (Encoding e : kEncodings) {
        const auto a = encode<T>(d, e, block);
        for (int op = 0; op < 6; ++op)
            for (auto [x, y] : constants) {
                const Query<T> q{static_cast<Op>(op), x, y};
                ASSERT_EQ(run_encoded(a, q), run_scalar<T>(d, q))
                    << to_string(e) << " op " << op << " n " << d.size() << " block " << block;
            }
    }
}

TYPED_TEST(Direct, MatchesRawOnAllDistributions) {
    for (int dist = 0; dist < 6; ++dist)
        for (std::size_t n : {0, 1, 2, 65, 5000})
            for (std::size_t block : {1, 7, 4096})
                check(generate<TypeParam>(static_cast<Distribution>(dist), n, n + 5), block);
}

TYPED_TEST(Direct, MatchesRawAtTheLimits) {
    const auto lo = std::numeric_limits<TypeParam>::min(), hi = std::numeric_limits<TypeParam>::max();
    check<TypeParam>({lo, hi, lo, hi, 0, hi, hi, lo}, 4096);
    check<TypeParam>({lo, lo, 0, hi, hi}, 4096);  // sorted, with wrapping deltas
    check(std::vector<TypeParam>(1001, hi), 256);
    check(std::vector<TypeParam>(1001, lo), 256);
}

TYPED_TEST(Direct, FilterThenAggregateAcrossEncodings) {
    const auto keys = generate<TypeParam>(Distribution::SmallRange, 3000, 1);
    const auto vals = generate<TypeParam>(Distribution::Uniform, 3000, 2);
    const Query<TypeParam> preds[] = {{Op::CountEqual, 5}, {Op::CountLess, 9}, {Op::CountRange, 3, 20},
                                      {Op::CountRange, 20, 3}};
    for (const auto& p : preds)
        for (Encoding ke : kEncodings)
            for (Encoding ve : kEncodings) {
                // Different block sizes: the columns need not share boundaries.
                const auto bits = filter(encode<TypeParam>(keys, ke, 128), p);
                const auto column = encode<TypeParam>(vals, ve, 300);
                for (Op op : {Op::Sum, Op::Min, Op::Max}) {
                    Result want;
                    if (op == Op::Sum) want = {true, 0};
                    for (std::size_t i = 0; i < keys.size(); ++i)
                        if (run_scalar<TypeParam>(std::span(&keys[i], 1), p).value == 1)
                            merge(op, want, {true, vals[i]});
                    ASSERT_EQ(aggregate(column, bits, op), want) << to_string(ke) << '/' << to_string(ve);
                }
            }
}

TEST(Direct, RejectsMisuse) {
    const auto a = encode<std::int32_t>(std::vector<std::int32_t>(10, 1), Encoding::Rle);
    EXPECT_THROW(filter<std::int32_t>(a, {Op::Sum}), std::invalid_argument);
    EXPECT_THROW(aggregate<std::int32_t>(a, Bitmap{}, Op::Sum), std::invalid_argument);
}

// Covers the SIMD unpack path at every width, including buffer ends and chunk edges.
TYPED_TEST(Direct, MatchesRawAtEveryPackedWidth) {
    using U = std::make_unsigned_t<TypeParam>;
    constexpr unsigned bits = sizeof(TypeParam) * 8;
    for (unsigned w = 1; w <= bits; ++w)
        for (std::size_t n : {3, 4, 5, 63, 1025}) {
            auto d = generate<TypeParam>(Distribution::Uniform, n, w + n);
            for (auto& x : d) x = static_cast<TypeParam>(static_cast<U>(x) >> (bits - w));
            check(d, 4096);
        }
}

TEST(Generator, ParameterControlsTheData) {
    for (auto x : generate<std::int64_t>(Distribution::SmallRange, 1000, 1, 3)) ASSERT_LT(x, 8);
    EXPECT_EQ(generate<std::int64_t>(Distribution::Sorted, 100, 1),
              generate<std::int64_t>(Distribution::Sorted, 100, 1, 4));
    EXPECT_THROW(generate<std::int64_t>(Distribution::SmallRange, 1, 1, 64), std::invalid_argument);
}
