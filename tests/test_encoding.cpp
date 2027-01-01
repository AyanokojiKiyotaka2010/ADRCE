#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include "adrce/dataset.hpp"
#include "adrce/encoding.hpp"

using namespace adrce;

template <class T> class Codecs : public ::testing::Test {};
using Types = ::testing::Types<std::int32_t, std::uint32_t, std::int64_t, std::uint64_t>;
TYPED_TEST_SUITE(Codecs, Types);

template <class T>
void round_trip(const std::vector<T>& d, std::size_t block) {
    for (Encoding e : kEncodings) {
        const auto a = encode<T>(d, e, block);
        ASSERT_EQ(decode(a), d) << to_string(e) << " n " << d.size() << " block " << block;
    }
}

TYPED_TEST(Codecs, RoundTripsAllDistributions) {
    for (int dist = 0; dist < 6; ++dist)
        for (std::size_t n : {0, 1, 2, 63, 64, 65, 4095, 4096, 4097, 20000})
            for (std::size_t block : {1, 7, 4096})
                round_trip(generate<TypeParam>(static_cast<Distribution>(dist), n, n + 3), block);
}

TYPED_TEST(Codecs, RoundTripsEveryPackedWidth) {
    using U = std::make_unsigned_t<TypeParam>;
    for (unsigned w = 0; w <= sizeof(TypeParam) * 8; ++w) {
        const U top = w == 0 ? U{0} : static_cast<U>(~U{0} >> (sizeof(TypeParam) * 8 - w));
        std::vector<TypeParam> d;
        for (int i = 0; i < 130; ++i) d.push_back(static_cast<TypeParam>(i % 2 ? top : U{0}));
        round_trip(d, 4096);
    }
}

TYPED_TEST(Codecs, RoundTripsExtremes) {
    const auto lo = std::numeric_limits<TypeParam>::min(), hi = std::numeric_limits<TypeParam>::max();
    round_trip<TypeParam>({lo, hi, lo, hi, 0, hi, hi, lo}, 4096);
    round_trip(std::vector<TypeParam>(1000, lo), 256);
}

TEST(Codecs, CompressesSuitableData) {
    std::vector<std::int64_t> ascending(4096);
    std::iota(ascending.begin(), ascending.end(), 1'000'000);
    const std::vector<std::int64_t> constant(4096, 7);
    EXPECT_EQ(encode<std::int64_t>(ascending, Encoding::Delta).blocks[0].width, 0);
    EXPECT_EQ(encode<std::int64_t>(ascending, Encoding::BitPack).blocks[0].width, 12);
    EXPECT_EQ(encode<std::int64_t>(constant, Encoding::Rle).blocks[0].values.size(), 1u);
    EXPECT_EQ(encode<std::int64_t>(constant, Encoding::Dictionary).blocks[0].width, 0);
}

TEST(Codecs, RejectsBadSizes) {
    const std::vector<std::int32_t> d(10, 1);
    EXPECT_THROW(encode<std::int32_t>(d, Encoding::Raw, 0), std::invalid_argument);
    const auto b = encode_block<std::int32_t>(d, Encoding::Raw);
    std::vector<std::int32_t> small(3);
    EXPECT_THROW(decode_block<std::int32_t>(b, small), std::invalid_argument);
}
