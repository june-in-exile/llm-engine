# 0002: Loop reordering (i-k-j)

- Date: 2026-11-27
- Code: [`src/matmul.cpp`](../../src/matmul.cpp) (`kernels::matmul_ikj`),
  [`bench/matmul_bench.cpp`](../../bench/matmul_bench.cpp)
- Decision record: [0003 keep every kernel side by side](../decisions/0003-matmul-kernel-versions.md)
- Baseline: [0001 naive matmul](0001-naive-matmul-baseline.md)

## Hypothesis

The baseline left two problems in the naive i-j-k kernel:

1. The inner loop walks a column of `b`, so each 64-byte cache line it loads yields 1 useful float
   out of 16 (memory side, large `n`).
2. The inner loop adds into a single `sum`, so every addition waits for the previous one
   (arithmetic side, visible even at n = 64 where everything fits in L1).

Swapping the two inner loops gives i-k-j:

```cpp
for (i) { out[i][:] = 0; for (p) { a_ip = a[i][p]; for (j) out[i][j] += a_ip * b[p][j]; } }
```

The inner loop now walks row `p` of `b` and row `i` of `out`, both with stride 1, so every float of
every loaded cache line is used and the hardware prefetcher can fetch ahead. Each `j` updates its
own element of `out`, so there is no chain of dependent additions, and the loop is contiguous and
independent, which is what the auto-vectorizer needs. The order of additions into each `out[i][j]`
is unchanged (still p = 0, 1, …), so the compiler needs no permission to reassociate floats.

Expectation: much higher GFLOPS at every size, and little or no drop as `n` grows.

## Environment

Same machine, compiler, flags and benchmark settings as [0001](0001-naive-matmul-baseline.md#environment):
Apple M4 Pro, macOS 27.2.1, Apple clang 21.0.0, `-O3 -DNDEBUG -g` with no `-march` or `-ffast-math`,
Google Benchmark 1.9.1, 5 repetitions, 0.5 s warm-up, median reported, one thread. Both kernels run
in the same benchmark process.

```sh
cmake --workflow --preset release
./build/release/bench/llm_bench --benchmark_filter=Matmul \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_min_warmup_time=0.5
```

## Results

| n | naive time | naive GFLOPS | ikj time | ikj GFLOPS | Speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.087 ms | 6.05 | 0.022 ms | 24.3 | 4.0x |
| 128 | 0.997 ms | 4.21 | 0.107 ms | 39.2 | 9.3x |
| 256 | 9.58 ms | 3.51 | 1.04 ms | 32.3 | 9.2x |
| 512 | 89.4 ms | 3.00 | 8.13 ms | 33.0 | 11.0x |
| 1024 | 849 ms | 2.53 | 65.0 ms | 33.0 | 13.1x |
| 2048 | — | — | 511 ms | 33.6 | — |

Rows 64 to 1024 come from one run of both kernels; the CV of every entry is at most 1.6%. The naive
numbers are within 2% of the baseline report. Row 2048 comes from a second run of `ikj` only, in
which n = 1024 measured 63.1 ms (34.0 GFLOPS), within 3% of the first run. The naive kernel is not
run at 2048 (about 7 s per call).

## Correctness

Every matmul test now runs against every kernel and the public entry point (value-parameterized
tests). All 36 tests pass in the ASan+UBSan and Release builds. `ikj` sums each output element in
the same order as `naive`, and the reference comparison bounds rounding for any order.

## Evidence from the generated code

Compiling `src/matmul.cpp` with `-Rpass=loop-vectorize` reports both inner loops as vectorized
(width 4, interleave 4), but the instructions show they are vectorized very differently. Inner-loop
excerpts from `objdump -d`:

```
naive (p loop)                         ikj (j loop)
fmul.4s  v1, v1, v2                    fmla.4s  v5,  v1, v0[0]
fadd     s1, s1, s0                    fmla.4s  v6,  v2, v0[0]
fadd     s1, s1, s4                    fmla.4s  v7,  v3, v0[0]
fadd     s1, s1, s3                    fmla.4s  v16, v4, v0[0]
fadd     s1, s1, s2
```

- **naive**: the four products are computed in one vector multiply, but they are then added one at
  a time into the same scalar register `s1`. Each `fadd` reads the `s1` the previous one wrote, so
  the additions form a single dependency chain. The compiler keeps them in source order because
  reordering float additions changes the rounded result.
- **ikj**: each `fmla.4s` is a fused multiply-add on 4 floats, `v5 += v1 * a_ip`. The four
  instructions write four different registers and only share the read-only `v0`, so they can run
  at the same time: 16 multiply-adds in flight per iteration.

## Interpretation

**Why ikj is faster at every size.** It removes both baseline problems at once. At n = 64, where the
data sits in L1 for both kernels, ikj is 4x faster: that gap is the dependency chain and the
missing SIMD additions, not memory. As `n` grows the naive kernel also loses more and more time to
the column walk through `b`, so the speedup widens to 13x at n = 1024.

**Why ikj does not slow down with n.** Every cache line ikj loads is used in full, and its loads are
sequential, so the prefetcher brings lines in before they are needed. The cost of memory traffic
per floating-point operation is therefore the same at every size.

**The step from n = 128 to n = 256.** ikj peaks at 39 GFLOPS at n = 128 and settles at 33 from
n = 256 on. At n = 128, `b` is 64 KB and stays in the 128 KB L1 while the kernel loops over `i`; at
n = 256 it is 256 KB, so every new row of `out` streams all of `b` from L2 again. This fits the
numbers but has not been measured.

**n = 64 is slower than n = 128** (24 vs 39 GFLOPS). Each inner loop covers only 64 floats, four
passes of the 16-wide vector body, so loop setup and the zeroing of `out` take a larger share of
the time. Also unmeasured.

## A prediction that failed

Before running n = 2048 the expectation was a drop: `b` alone is 16 MB, as large as the
performance cluster's L2, so each new row of `out` would have to stream `b` from beyond L2. Instead
ikj held at 33.6 GFLOPS. Two explanations fit and are not yet separated:

- **Bandwidth is not the limit.** ikj performs 2 flops per 4-byte float of `b` it reads, so 33 GFLOPS
  needs about 67 GB/s. Apple quotes 273 GB/s of memory bandwidth for the M4 Pro. With sequential
  access and the prefetcher, streaming `b` from further out may cost no extra time.
- **The inner loop is the limit.** Each `fmla.4s` needs a load from `b`, a load from `out`, and a
  store back to `out`. If the core's load/store throughput caps the loop at about 33 GFLOPS, the
  location of `b` would not show in the timing.

Either way, ikj at n ≥ 256 no longer looks bound by cache capacity, which changes what cache
blocking (the next stage) can be expected to gain. Blocking that also keeps a block of `out` in
registers across several `p` would attack the second explanation.

## Limitations

- **No hardware counter data.** The plan was to measure cache and TLB misses with Instruments' CPU
  Counters, but recording fails on this machine (Instruments cannot connect to its own service on
  the installed Xcode 26.2 under macOS 27.2.1). Every statement above about cache residency is
  inferred from data sizes and timing, not measured. Counters will be added once the tool works.
- The baseline's open question about cache set conflicts versus TLB misses in the naive kernel is
  still open for the same reason.
- Single thread, power-of-two square sizes only; the scheduler is assumed to place the run on a
  performance core.
