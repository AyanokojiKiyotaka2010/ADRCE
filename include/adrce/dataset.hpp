#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace adrce {

enum class Distribution { Repetitive, Sorted, LowCardinality, SmallRange, Uniform, Adversarial };

const char* to_string(Distribution d);
Distribution parse_distribution(const std::string& name);

// Same seed gives the same data on every platform. param = 0 keeps the default:
// repetitive: longest run (1000); sorted: step is below this (4); lowcard: distinct
// values (16); smallrange: value bits, up to 31 (5). Other distributions ignore it.
template <class T>
std::vector<T> generate(Distribution d, std::size_t n, std::uint64_t seed, std::uint64_t param = 0);

// Comma-separated, unquoted fields. Blank lines are skipped. Throws on bad input.
template <class T>
std::vector<T> load_csv(const std::string& path, std::size_t column, bool header);

struct Descriptor {
    std::size_t count = 0, bytes = 0;
    std::string min = "none", max = "none";
    bool sorted = true;
    std::uint64_t checksum = 0;  // FNV-1a over the value bytes (host byte order)
};

template <class T>
Descriptor describe(std::span<const T> data);

}  // namespace adrce
