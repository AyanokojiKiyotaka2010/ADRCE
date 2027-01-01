#include "adrce/dataset.hpp"
#include <charconv>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace adrce {
namespace {

constexpr const char* kNames[] = {"repetitive", "sorted", "lowcard", "smallrange", "uniform", "adversarial"};

// SplitMix64: std:: distributions differ between standard libraries, this does not.
struct Rng {
    std::uint64_t state;
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    std::uint64_t below(std::uint64_t n) { return next() % n; }
};

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r");
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
}

}  // namespace

const char* to_string(Distribution d) { return kNames[static_cast<int>(d)]; }

Distribution parse_distribution(const std::string& name) {
    for (int i = 0; i < 6; ++i)
        if (name == kNames[i]) return static_cast<Distribution>(i);
    throw std::invalid_argument("unknown distribution: " + name);
}

template <class T>
std::vector<T> generate(Distribution d, std::size_t n, std::uint64_t seed, std::uint64_t param) {
    const auto or_default = [param](std::uint64_t v) { return param ? param : v; };
    if (d == Distribution::SmallRange && param > 31) throw std::invalid_argument("smallrange bits must be 1..31");
    Rng rng{seed};
    std::vector<T> v(n);
    std::vector<T> table(d == Distribution::LowCardinality ? or_default(16) : 16);
    for (T& x : table) x = static_cast<T>(rng.next());
    std::uint64_t run = 0;
    T current = 0, ascending = 100;
    for (T& x : v) {
        switch (d) {
            case Distribution::Repetitive:
                if (run == 0) { run = 1 + rng.below(or_default(1000)); current = static_cast<T>(rng.below(100)); }
                --run;
                x = current;
                break;
            case Distribution::Sorted: ascending += static_cast<T>(rng.below(or_default(4))); x = ascending; break;
            case Distribution::LowCardinality: x = table[rng.below(table.size())]; break;
            case Distribution::SmallRange: x = static_cast<T>(rng.below(std::uint64_t{1} << or_default(5))); break;
            case Distribution::Uniform: x = static_cast<T>(rng.next()); break;
            case Distribution::Adversarial: {
                const T edge[] = {std::numeric_limits<T>::min(), std::numeric_limits<T>::max(),
                                  T{0}, static_cast<T>(-1)};
                x = rng.below(2) ? edge[rng.below(4)] : static_cast<T>(rng.next());
                break;
            }
        }
    }
    return v;
}

template <class T>
std::vector<T> load_csv(const std::string& path, std::size_t column, bool header) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<T> out;
    std::string line;
    for (std::size_t number = 1; std::getline(in, line); ++number) {
        if ((header && number == 1) || trim(line).empty()) continue;
        const std::string where = path + " line " + std::to_string(number) + ": ";
        if (line.find('"') != std::string::npos) throw std::runtime_error(where + "quoted fields are not supported");
        std::size_t start = 0;
        for (std::size_t c = 0; c < column; ++c) {
            start = line.find(',', start);
            if (start == std::string::npos) throw std::runtime_error(where + "missing column");
            ++start;
        }
        const std::string field = trim(line.substr(start, line.find(',', start) - start));
        T value{};
        const char* end = field.data() + field.size();
        const auto [ptr, ec] = std::from_chars(field.data(), end, value);
        if (field.empty() || ec != std::errc{} || ptr != end)
            throw std::runtime_error(where + "invalid or out-of-range integer '" + field + "'");
        out.push_back(value);
    }
    if (in.bad()) throw std::runtime_error("read error in " + path);
    return out;
}

template <class T>
Descriptor describe(std::span<const T> d) {
    Descriptor out;
    out.count = d.size();
    out.bytes = d.size_bytes();
    std::uint64_t h = 0xCBF29CE484222325ULL;
    T lo{}, hi{};
    for (std::size_t i = 0; i < d.size(); ++i) {
        unsigned char bytes[sizeof(T)];
        std::memcpy(bytes, &d[i], sizeof(T));
        for (unsigned char b : bytes) h = (h ^ b) * 0x100000001B3ULL;
        if (i == 0 || d[i] < lo) lo = d[i];
        if (i == 0 || d[i] > hi) hi = d[i];
        if (i > 0 && d[i] < d[i - 1]) out.sorted = false;
    }
    out.checksum = h;
    if (!d.empty()) { out.min = std::to_string(lo); out.max = std::to_string(hi); }
    return out;
}

#define ADRCE_INSTANTIATE(T)                                                   \
    template std::vector<T> generate<T>(Distribution, std::size_t, std::uint64_t, std::uint64_t); \
    template std::vector<T> load_csv<T>(const std::string&, std::size_t, bool);    \
    template Descriptor describe<T>(std::span<const T>);
ADRCE_INSTANTIATE(std::int32_t)
ADRCE_INSTANTIATE(std::uint32_t)
ADRCE_INSTANTIATE(std::int64_t)
ADRCE_INSTANTIATE(std::uint64_t)

}  // namespace adrce
