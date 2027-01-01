// Cost model and representation selector for int64 columns, single-threaded kernels.
#pragma once
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>
#include "adrce/types.hpp"

namespace adrce {

// Candidates: flat raw array, then the block formats in kEncodings order.
// "zonemap" is raw blocks with per-block min and max.
enum class Method { Flat, ZoneMap, Rle, BitPack, Delta, Dictionary };
inline constexpr Method kMethods[] = {Method::Flat, Method::ZoneMap, Method::Rle,
                                      Method::BitPack, Method::Delta, Method::Dictionary};
const char* to_string(Method m);

struct BlockStats {
    std::int64_t min = 0, max = 0;
    std::uint32_t count = 0, runs = 0, distinct = 0;
    std::uint8_t range_bits = 0, delta_bits = 0;
    bool sorted = true;
};

struct Analysis {
    std::size_t rows = 0, blocks = 0;
    std::vector<BlockStats> sample;  // evenly spaced blocks
};

Analysis analyze(std::span<const std::int64_t> data, std::size_t sample_blocks = 16);

// Machine constants in nanoseconds. Keys are listed by calibrate().
struct Profile {
    std::map<std::string, double> values;
    double at(const std::string& key) const;  // throws if missing
};

Profile calibrate(bool quick);
void save(const Profile& p, const std::string& path);
Profile load_profile(const std::string& path);

double predict_query_ns(const Profile& p, const Analysis& a, Method m, const Query<std::int64_t>& q);
double predict_encode_ns(const Profile& p, const Analysis& a, Method m);

struct Estimate {
    Method method;
    double encode_ns, query_ns, total_ns;
};

struct Choice {
    Method method = Method::Flat;
    std::vector<Estimate> estimates;  // in kMethods order
};

// total = analysis + encode + queries * query. Anything but Flat must win by `margin`.
Choice choose(const Profile& p, const Analysis& a, const Query<std::int64_t>& q, double queries,
              double analysis_ns, double margin = 0.10);

}  // namespace adrce
