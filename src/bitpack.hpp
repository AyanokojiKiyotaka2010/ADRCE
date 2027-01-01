// Fixed-width packing into 64-bit words. Shared by the bit-pack, delta and dictionary codecs.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace adrce::detail {

inline std::vector<std::uint64_t> pack(const std::vector<std::uint64_t>& items, unsigned width) {
    std::vector<std::uint64_t> words((items.size() * width + 63) / 64, 0);
    if (width == 0) return words;
    for (std::size_t i = 0; i < items.size(); ++i) {
        const std::size_t bit = i * width, w = bit / 64;
        const unsigned shift = bit % 64;
        words[w] |= items[i] << shift;
        if (shift + width > 64) words[w + 1] |= items[i] >> (64 - shift);
    }
    return words;
}

inline std::uint64_t unpack(const std::vector<std::uint64_t>& words, std::size_t i, unsigned width) {
    if (width == 0) return 0;
    const std::size_t bit = i * width, w = bit / 64;
    const unsigned shift = bit % 64;
    std::uint64_t v = words[w] >> shift;
    if (shift + width > 64) v |= words[w + 1] << (64 - shift);
    return width == 64 ? v : v & ((std::uint64_t{1} << width) - 1);
}

}  // namespace adrce::detail
