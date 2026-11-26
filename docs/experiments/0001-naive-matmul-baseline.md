# 0001: Naive matmul baseline

- Date: 2026-11-26
- Code: [`src/matmul.cpp`](../../src/matmul.cpp), [`bench/matmul_bench.cpp`](../../bench/matmul_bench.cpp)
- Decision record: [0002 matmul API](../decisions/0002-matmul-api.md)

This is the reference point for every later matmul optimization (loop reordering, cache blocking,
threads). Later reports compare against these numbers, measured on the same machine.

## Hypothesis

The kernel is the textbook i-j-k loop. Its inner loop reads a row of `a` with stride 1 and a column
of `b` with stride `n` floats:

```cpp
for (i) for (j) { sum = 0; for (p) sum += a[i*k + p] * b[p*n + j]; c[i*n + j] = sum; }
```

Each step through `b` lands on a different 64-byte cache line and uses 1 of its 16 floats. The
next output element, `c[i][j+1]`, needs the neighbouring float in the same `n` lines, so it is fast
only while those lines are still cached. Expectation: GFLOPS falls as `n` grows, because the kernel
spends more of its time waiting for `b` (memory-bound) rather than doing arithmetic.

## Environment

| Item | Value |
|---|---|
| Machine | Apple M4 Pro, 14 cores (10 performance, 4 efficiency), 48 GB |
| Caches (performance core) | L1d 128 KB per core, L2 16 MB shared per cluster |
| OS | macOS 27.2.1 |
| Compiler | Apple clang 21.0.0, C++20 |
| Flags | `release` preset: `-O3 -DNDEBUG -g`, no `-march`/`-ffast-math` |
| Benchmark | Google Benchmark 1.9.1, 5 repetitions, 0.5 s warm-up, median reported |
| Threads | 1 |

Google Benchmark's header reports `L1 Data 64 KiB, L2 4096 KiB`. Those are the efficiency-core
values (`hw.perflevel1`); the table above uses the performance-core values from `hw.perflevel0`.

Inputs are square `n x n` matrices filled with uniform random floats in [-1, 1). Inputs and output
are allocated once, outside the timed loop, so the numbers cover the arithmetic only.

Reproduce:

```sh
cmake --workflow --preset release
./build/release/bench/llm_bench --benchmark_filter=Matmul \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_min_warmup_time=0.5
```

## Results

| n | Data (a + b + c) | Median time | GFLOPS (median) | CV |
|---:|---:|---:|---:|---:|
| 64 | 48 KB | 0.085 ms | 6.16 | 0.2% |
| 128 | 192 KB | 0.99 ms | 4.24 | 1.3% |
| 256 | 768 KB | 9.50 ms | 3.53 | 0.2% |
| 512 | 3 MB | 88.6 ms | 3.03 | 0.2% |
| 1024 | 12 MB | 842 ms | 2.55 | 0.4% |

GFLOPS = 2·n³ / time / 10⁹. CV is the coefficient of variation across the 5 repetitions. An earlier
single-repetition run gave the same numbers within 1%.

## Correctness

All matmul tests pass in the ASan+UBSan and Release builds: hand-computed cases compared exactly,
and random inputs of several odd shapes compared against a double-precision reference within a
float rounding bound.

## Interpretation

Throughput drops by 2.4x from n = 64 to n = 1024, which matches the hypothesis that the column walk
through `b` gets more expensive as `n` grows. The `n` cache lines touched per output element take
`n x 64 B`: 4 KB at n = 64, 64 KB at n = 1024.

That alone does not explain the slowdown. Even at n = 1024 the 64 KB fits in a performance core's
128 KB L1, so plain capacity is not the whole story. Two candidates fit the access pattern and need
measurement to separate:

- **Cache set conflicts.** Successive elements of a column are exactly `4n` bytes apart, a power of
  two. Addresses that far apart map to the same few cache sets, so the lines evict each other long
  before L1 is full.
- **TLB misses.** At n = 1024 every 4 steps down a column cross into a new 16 KB page, so one column
  walk touches 256 pages.

## Open questions

- At n = 64 all data fits in L1, yet the kernel reaches only 6 GFLOPS, far below what one core can
  do. The small sizes are therefore not memory-bound. The likely limit is the inner loop's single
  accumulator: each addition waits for the previous one to finish, and without `-ffast-math` the
  compiler may not reorder the additions to break that chain.
- Which of conflicts, TLB misses, or capacity dominates at large `n`.

Both are for the next stage (loop reordering), which will use Instruments' CPU counters to check
cache and TLB misses directly.

## Limitations

- Single thread, square power-of-two sizes only. Power-of-two strides may exaggerate conflicts
  compared with sizes such as 1000.
- The scheduler chooses the core; the run is assumed to land on a performance core, which the
  stable numbers support but do not prove.
- No hardware counter data yet: the interpretation above is reasoning from the access pattern, not
  measured miss rates.
