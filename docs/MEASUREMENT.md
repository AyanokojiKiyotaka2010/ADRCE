# Measurement guide

## Run
    cmake -S . -B build && cmake --build build -j
    ./build/adrce_survey --out survey.csv
    python3 tools/plot.py survey.csv failure_map.png     # needs matplotlib

Use a Release build, close other programs and keep a laptop plugged in. Record CPU, RAM,
compiler and whether you ran under WSL next to every result file.

## Reading the CSV
- `speedup`: raw single-threaded SIMD time divided by this method's time. Below 1 is a loss.
- `breakeven_queries`: repeats of the same query needed before one encoding pays off.
- `mad_ns`: dispersion. Do not trust differences of similar size.
- The map excludes `raw-parallel`, because encoded kernels are single-threaded.

## Real data
    ./build/adrce_survey --csv trips.csv --column 3 --header 1 --out trips.csv.results.csv

Values must be integers in unquoted CSV fields. Scale decimals first (for example, store
money in cents) and convert timestamps to epoch seconds. Candidates: public taxi trip
records, sensor logs and your own machine telemetry. Record source and conversion steps.

## Hardware counters and energy (native Linux)
    perf stat -e cycles,instructions,cache-misses,LLC-load-misses ./build/adrce bench --sizes 10000000
    sudo perf stat -a -e power/energy-pkg/ ./build/adrce bench --sizes 10000000

These count the whole process, including data generation and encoding, not one kernel.
Event availability depends on the CPU and kernel. WSL and virtual machines often expose
none of them; report that as a limitation.
