#include <gtest/gtest.h>
#include <cstdio>
#include "adrce/dataset.hpp"
#include "adrce/selector.hpp"

using namespace adrce;

// A made-up machine, so these tests do not depend on timing.
static Profile unit_profile() {
    Profile p;
    for (Method m : kMethods) {
        const std::string name = to_string(m);
        if (m != Method::Flat) p.values[name + ".encode"] = 2;
        for (const char* op : {"sum", "min", "max", "count-eq", "count-lt", "count-range"}) p.values[name + "." + op] = 1;
    }
    p.values["header_ns"] = 5;
    for (const char* size : {"262144", "2097152", "8388608", "67108864"}) p.values[std::string("bw.") + size] = 10;
    return p;
}

TEST(Selector, AnalysisDescribesBlocks) {
    std::vector<std::int64_t> d(10000);
    for (std::size_t i = 0; i < d.size(); ++i) d[i] = static_cast<std::int64_t>(i);
    const Analysis a = analyze(d);
    EXPECT_EQ(a.blocks, 3u);
    EXPECT_EQ(a.sample.size(), 3u);
    EXPECT_TRUE(a.sample[0].sorted);
    EXPECT_EQ(a.sample[0].delta_bits, 0);
    EXPECT_EQ(a.sample[0].range_bits, 12);
    EXPECT_EQ(a.sample[0].runs, 4096u);
}

TEST(Selector, KeepsRawForOneQueryAndEncodesForMany) {
    const std::vector<std::int64_t> d(100000, 3);  // one long run
    const Analysis a = analyze(d);
    EXPECT_EQ(choose(unit_profile(), a, {Op::Sum}, 1, 0).method, Method::Flat);
    EXPECT_EQ(choose(unit_profile(), a, {Op::Sum}, 1000, 0).method, Method::Rle);
}

TEST(Selector, KeepsRawWhenNothingCompresses) {
    const auto d = generate<std::int64_t>(Distribution::Uniform, 100000, 1);
    EXPECT_EQ(choose(unit_profile(), analyze(d), {Op::Sum}, 1000, 0).method, Method::Flat);
}

TEST(Selector, ProfileRoundTripsAndRejectsGaps) {
    const std::string path = ::testing::TempDir() + "adrce_profile.csv";
    save(unit_profile(), path);
    EXPECT_EQ(load_profile(path).values, unit_profile().values);
    std::remove(path.c_str());
    EXPECT_THROW(Profile{}.at("header_ns"), std::runtime_error);
    EXPECT_THROW(analyze({}), std::invalid_argument);
}

TEST(Selector, MemoryLimitDependsOnWhereTheDataFits) {
    Profile p = unit_profile();
    p.values["bw.262144"] = 100;  // cache: compute bound, 1 ns per value
    p.values["bw.67108864"] = 1;  // RAM: 8 bytes per value take 8 ns
    const auto time_per_value = [&](std::size_t n) {
        const auto d = generate<std::int64_t>(Distribution::Uniform, n, 1);
        return predict_query_ns(p, analyze(d), Method::Flat, {Op::Sum}) / static_cast<double>(n);
    };
    EXPECT_NEAR(time_per_value(1 << 14), 1.0, 1e-9);
    EXPECT_NEAR(time_per_value(1 << 23), 8.0, 1e-9);
}
