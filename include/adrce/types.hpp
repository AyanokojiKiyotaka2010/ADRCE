#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace adrce {

__extension__ using i128 = __int128;  // GCC and Clang only

enum class Op { Sum, Min, Max, CountEqual, CountLess, CountRange };

// CountEqual uses a. CountLess counts x < a. CountRange counts a <= x <= b.
template <class T>
struct Query {
    Op op;
    T a{};
    T b{};
};

// Wide enough to hold every supported result exactly (sums need n < 2^63).
// has_value is false only for min/max of an empty array.
struct Result {
    bool has_value = false;
    i128 value = 0;
    friend bool operator==(const Result&, const Result&) = default;
};

inline void merge(Op op, Result& into, const Result& part) {
    if (!part.has_value) return;
    if (!into.has_value) { into = part; return; }
    if (op == Op::Min) into.value = std::min(into.value, part.value);
    else if (op == Op::Max) into.value = std::max(into.value, part.value);
    else into.value += part.value;
}

// Checked narrowing: empty when the exact result does not fit in T.
template <class T>
std::optional<T> narrow(i128 v) {
    if (v < static_cast<i128>(std::numeric_limits<T>::min()) ||
        v > static_cast<i128>(std::numeric_limits<T>::max())) return std::nullopt;
    return static_cast<T>(v);
}

std::string to_string(const Result& r);
const char* to_string(Op op);

}  // namespace adrce
