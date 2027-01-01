// Fixed-width packing into 64-bit words. Shared by the bit-pack, delta and dictionary codecs.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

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

#if defined(__x86_64__)
// Unpacks whole groups of four while the 8-byte reads stay inside the buffer.
// Returns how many items were written. width must be 1..56; the CPU must have AVX2.
__attribute__((target("avx2"))) inline std::size_t unpack_avx2(const std::vector<std::uint64_t>& words,
        std::size_t start, std::size_t n, unsigned width, std::uint64_t* out) {
    const std::size_t bytes = words.size() * 8;
    const auto* base = reinterpret_cast<const long long*>(words.data());
    const __m256i mask = _mm256_set1_epi64x(static_cast<long long>((std::uint64_t{1} << width) - 1));
    const __m256i step = _mm256_set1_epi64x(4LL * width);
    const long long first = static_cast<long long>(start * width), w = width;
    __m256i bit = _mm256_set_epi64x(first + 3 * w, first + 2 * w, first + w, first);
    std::size_t i = 0;
    for (; i + 4 <= n && (start + i + 3) * width / 8 + 8 <= bytes; i += 4) {
        __m256i v = _mm256_i64gather_epi64(base, _mm256_srli_epi64(bit, 3), 1);
        v = _mm256_srlv_epi64(v, _mm256_and_si256(bit, _mm256_set1_epi64x(7)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_and_si256(v, mask));
        bit = _mm256_add_epi64(bit, step);
    }
    return i;
}
#endif

// Writes items [start, start + n) to out. Uses AVX2 when the caller says it is available.
inline void unpack_range(const std::vector<std::uint64_t>& words, std::size_t start, std::size_t n,
                         unsigned width, std::uint64_t* out, bool avx2) {
    std::size_t done = 0;
#if defined(__x86_64__)
    if (avx2 && width >= 1 && width <= 56) done = unpack_avx2(words, start, n, width, out);
#else
    (void)avx2;
#endif
    for (; done < n; ++done) out[done] = unpack(words, start + done, width);
}

}  // namespace adrce::detail
