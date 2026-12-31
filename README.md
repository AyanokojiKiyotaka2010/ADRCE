# ADRCE: Adaptive Data Representation and Computation Engine

Phase 1 (v0.1.0): raw, uncompressed baseline. No encodings yet.

## Requirements
Linux, GCC 13+ or recent Clang, CMake 3.20+. SIMD kernels need x86-64 with AVX2.
GoogleTest is used if installed, otherwise downloaded at configure time.

## Build and test
    cmake -S . -B build
    cmake --build build -j
    ctest --test-dir build --output-on-failure

## Use
    ./build/adrce inspect --data sorted --n 1000000
    ./build/adrce run --op sum --backend simd --n 1000000
    ./build/adrce run --csv data.csv --column 1 --header 1 --op count-range --a 10 --b 20
    ./build/adrce verify --type u32 --data adversarial
    ./build/adrce bench --data uniform --out results.csv

Distributions: repetitive, sorted, lowcard, smallrange, uniform, adversarial.

## Guarantees and limits
- Sums are exact (128-bit) for fewer than 2^63 elements. The CLI notes when a sum exceeds the element type.
- `scalar` is built without auto-vectorization; `simd` is hand-written AVX2; `parallel` splits SIMD work over a persistent pool.
- `bench` exits with code 3 if any measurement's MAD exceeds `--max-mad` (default 5% of the median).
  Set the tolerance before measuring. Shared VMs and CI runners are noisy.
- `logical_bytes_read` is the input size, not measured memory traffic. Hardware counters are not collected yet.
- CSV fields must be unquoted.
