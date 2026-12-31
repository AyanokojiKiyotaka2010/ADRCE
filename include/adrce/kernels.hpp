#pragma once
#include <span>
#include "adrce/thread_pool.hpp"
#include "adrce/types.hpp"

namespace adrce {

enum class Backend { Scalar, Simd, Parallel };

const char* to_string(Backend b);
bool simd_available();

template <class T>
Result run_scalar(std::span<const T> data, const Query<T>& q);

// Throws std::runtime_error if AVX2 is not available. Never falls back silently.
template <class T>
Result run_simd(std::span<const T> data, const Query<T>& q);

// Splits the data across the pool. Uses AVX2 when available, else scalar.
template <class T>
Result run_parallel(std::span<const T> data, const Query<T>& q, ThreadPool& pool);

template <class T>
Result run(std::span<const T> data, const Query<T>& q, Backend b, ThreadPool& pool) {
    switch (b) {
        case Backend::Scalar: return run_scalar(data, q);
        case Backend::Simd: return run_simd(data, q);
        default: return run_parallel(data, q, pool);
    }
}

}  // namespace adrce
