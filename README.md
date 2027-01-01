# ADRCE: Adaptive Data Representation and Computation Engine

Phase 3 (v0.3.0): queries run directly on RLE, bit-pack, delta and dictionary blocks,
including filter-then-aggregate over selection bitmaps (library API in `adrce/direct.hpp`).

| Operation | Raw | RLE | Bit-pack | Delta | Dictionary |
|---|---|---|---|---|---|
| sum | direct | direct | streaming | streaming | streaming |
| min | direct | direct | direct | streaming* | direct |
| max | direct | direct | streaming | streaming* | direct |
| counts | direct | direct | streaming | streaming* | streaming |

## Measuring (Phase 4, v0.4.0)
    ./build/adrce_survey --out survey.csv
    python3 tools/plot.py survey.csv failure_map.png

See `docs/MEASUREMENT.md`. Bit-pack and dictionary kernels now use AVX2 unpacking when available.

## Choosing a representation (Phase 5, v0.5.0)
    ./build/adrce_plan calibrate --profile profile.csv
    ./build/adrce_plan explain --profile profile.csv --data repetitive --op sum --queries 100
    ./build/adrce_plan evaluate --profile profile.csv --out evaluation.csv

The model predicts `headers + max(compute time, bytes read / memory bandwidth)` from sampled
block statistics, where bandwidth depends on how much data the scan touches (cache or RAM). An encoding is chosen only if its predicted total (analysis, encoding and all
queries) beats flat raw by 10%. It covers `i64` and single-threaded kernels. Profiles are
machine-specific. Raw blocks keep min and max and appear as `zonemap`.

`direct` does not rebuild individual values. `streaming` reads each packed item in turn, with no
decode buffer. \* Sorted delta blocks answer min and max directly, and counts directly when the
block is entirely inside or outside the range. Encoded kernels are single-threaded and, apart
from raw blocks, not SIMD, so smaller does not mean faster.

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

    ./build/adrce encode --data sorted --n 1000000 --block 4096

    ./build/adrce run --data sorted --encoding delta --op max
    ./build/adrce capabilities

`encode` reports size, one-off encode and decode times and a round-trip check. A ratio below 1
means the encoding is larger than the raw data. Nothing falls back to raw automatically.

Distributions: repetitive, sorted, lowcard, smallrange, uniform, adversarial.

## Guarantees and limits
- Sums are exact (128-bit) for fewer than 2^63 elements. The CLI notes when a sum exceeds the element type.
- `scalar` is built without auto-vectorization; `simd` is hand-written AVX2; `parallel` splits SIMD work over a persistent pool.
- `bench` exits with code 3 if any measurement's MAD exceeds `--max-mad` (default 5% of the median).
  Set the tolerance before measuring. Shared VMs and CI runners are noisy.
- `logical_bytes_read` is the input size, not measured memory traffic. Hardware counters are not collected yet.
- CSV fields must be unquoted.
