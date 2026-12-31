#include "adrce/kernels.hpp"
#include <algorithm>

namespace adrce {

std::string to_string(const Result& r) {
    if (!r.has_value) return "none";
    __extension__ using u128 = unsigned __int128;
    u128 m = r.value < 0 ? -static_cast<u128>(r.value) : static_cast<u128>(r.value);
    std::string s;
    do { s += static_cast<char>('0' + static_cast<int>(m % 10)); m /= 10; } while (m);
    if (r.value < 0) s += '-';
    std::reverse(s.begin(), s.end());
    return s;
}

const char* to_string(Op op) {
    static constexpr const char* n[] = {"sum", "min", "max", "count-eq", "count-lt", "count-range"};
    return n[static_cast<int>(op)];
}

const char* to_string(Backend b) {
    static constexpr const char* n[] = {"scalar", "simd", "parallel"};
    return n[static_cast<int>(b)];
}

}  // namespace adrce
