// AVX2 kernels. Only these functions are compiled for AVX2; callers check the CPU first.
#include <stdexcept>
#include <type_traits>
#include "adrce/kernels.hpp"

#if defined(__x86_64__)
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2")))
#endif

namespace adrce {

bool simd_available() {
#if defined(__x86_64__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

#if defined(__x86_64__)
namespace {

template <class T> constexpr std::size_t lanes = 32 / sizeof(T);
// Blocks are short enough that no 64-bit lane accumulator can overflow.
constexpr std::size_t kBlock = std::size_t{1} << 28;

AVX2 inline __m256i load(const void* p) {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}
template <class T> AVX2 inline __m256i splat(T v) {
    if constexpr (sizeof(T) == 4) return _mm256_set1_epi32(static_cast<int>(v));
    else return _mm256_set1_epi64x(static_cast<long long>(v));
}
// Flipping the sign bit lets signed compares order unsigned values.
template <class T> AVX2 inline __m256i bias(__m256i x) {
    if constexpr (std::is_signed_v<T>) return x;
    else if constexpr (sizeof(T) == 4) return _mm256_xor_si256(x, _mm256_set1_epi32(INT32_MIN));
    else return _mm256_xor_si256(x, _mm256_set1_epi64x(INT64_MIN));
}
template <class T> AVX2 inline __m256i eq(__m256i a, __m256i b) {
    if constexpr (sizeof(T) == 4) return _mm256_cmpeq_epi32(a, b);
    else return _mm256_cmpeq_epi64(a, b);
}
template <class T> AVX2 inline __m256i gt(__m256i a, __m256i b) {
    if constexpr (sizeof(T) == 4) return _mm256_cmpgt_epi32(bias<T>(a), bias<T>(b));
    else return _mm256_cmpgt_epi64(bias<T>(a), bias<T>(b));
}
template <class T> AVX2 inline unsigned set_lanes(__m256i mask) {
    if constexpr (sizeof(T) == 4)
        return static_cast<unsigned>(__builtin_popcount(_mm256_movemask_ps(_mm256_castsi256_ps(mask))));
    else
        return static_cast<unsigned>(__builtin_popcount(_mm256_movemask_pd(_mm256_castsi256_pd(mask))));
}
AVX2 inline i128 add_u64_lanes(__m256i v) {
    alignas(32) std::uint64_t a[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(a), v);
    return static_cast<i128>(a[0]) + a[1] + a[2] + a[3];
}

template <class T> AVX2 i128 sum_block(const T* p, std::size_t n) {
    __m256i lo = _mm256_setzero_si256(), hi = lo, neg = lo;
    for (std::size_t i = 0; i < n; i += lanes<T>) {
        const __m256i x = load(p + i);
        if constexpr (sizeof(T) == 4) {
            const __m128i a = _mm256_castsi256_si128(x), b = _mm256_extracti128_si256(x, 1);
            if constexpr (std::is_signed_v<T>) {
                lo = _mm256_add_epi64(lo, _mm256_cvtepi32_epi64(a));
                lo = _mm256_add_epi64(lo, _mm256_cvtepi32_epi64(b));
            } else {
                lo = _mm256_add_epi64(lo, _mm256_cvtepu32_epi64(a));
                lo = _mm256_add_epi64(lo, _mm256_cvtepu32_epi64(b));
            }
        } else {
            // Sum 32-bit halves separately, then correct for negative values.
            lo = _mm256_add_epi64(lo, _mm256_and_si256(x, _mm256_set1_epi64x(0xFFFFFFFFLL)));
            hi = _mm256_add_epi64(hi, _mm256_srli_epi64(x, 32));
            if constexpr (std::is_signed_v<T>) neg = _mm256_add_epi64(neg, _mm256_srli_epi64(x, 63));
        }
    }
    if constexpr (sizeof(T) == 4) {
        if constexpr (std::is_signed_v<T>) {
            alignas(32) std::int64_t a[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(a), lo);
            return static_cast<i128>(a[0]) + a[1] + a[2] + a[3];
        }
        return add_u64_lanes(lo);
    } else {
        return add_u64_lanes(lo) + add_u64_lanes(hi) * (static_cast<i128>(1) << 32)
             - add_u64_lanes(neg) * (static_cast<i128>(1) << 64);
    }
}

template <class T> AVX2 T extreme(const T* p, std::size_t n, bool want_min) {
    __m256i best = load(p);
    for (std::size_t i = lanes<T>; i < n; i += lanes<T>) {
        const __m256i x = load(p + i);
        const __m256i take = want_min ? gt<T>(best, x) : gt<T>(x, best);
        best = _mm256_blendv_epi8(best, x, take);
    }
    alignas(32) T a[lanes<T>];
    _mm256_store_si256(reinterpret_cast<__m256i*>(a), best);
    T out = a[0];
    for (T v : a) out = want_min ? std::min(out, v) : std::max(out, v);
    return out;
}

template <class T> AVX2 std::uint64_t count(const T* p, std::size_t n, const Query<T>& q) {
    const __m256i a = splat<T>(q.a), b = splat<T>(q.b);
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < n; i += lanes<T>) {
        const __m256i x = load(p + i);
        if (q.op == Op::CountEqual) total += set_lanes<T>(eq<T>(x, a));
        else if (q.op == Op::CountLess) total += set_lanes<T>(gt<T>(a, x));
        else total += lanes<T> - set_lanes<T>(_mm256_or_si256(gt<T>(a, x), gt<T>(x, b)));
    }
    return total;
}

}  // namespace
#endif

template <class T>
Result run_simd(std::span<const T> d, const Query<T>& q) {
    if (!simd_available()) throw std::runtime_error("SIMD backend needs an x86-64 CPU with AVX2");
#if defined(__x86_64__)
    const std::size_t body = d.size() - d.size() % lanes<T>;
    Result r;
    if (body != 0) {
        if (q.op == Op::Sum) {
            r = {true, 0};
            for (std::size_t i = 0; i < body; i += kBlock)
                r.value += sum_block(d.data() + i, std::min(kBlock, body - i));
        } else if (q.op == Op::Min || q.op == Op::Max) {
            r = {true, extreme(d.data(), body, q.op == Op::Min)};
        } else {
            r = {true, count(d.data(), body, q)};
        }
    }
    merge(q.op, r, run_scalar(d.subspan(body), q));  // tail
    return r;
#else
    return {};
#endif
}

template Result run_simd(std::span<const std::int32_t>, const Query<std::int32_t>&);
template Result run_simd(std::span<const std::uint32_t>, const Query<std::uint32_t>&);
template Result run_simd(std::span<const std::int64_t>, const Query<std::int64_t>&);
template Result run_simd(std::span<const std::uint64_t>, const Query<std::uint64_t>&);

}  // namespace adrce
