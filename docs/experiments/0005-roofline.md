# 0005: Roofline analysis of the matmul kernels

- Date: 2026-12-02
- Code: [`bench/roofline/`](../../bench/roofline/) (`fma_peak.cpp`, `bandwidth.cpp`, `inner_loop.cpp`),
  [`bench/matmul_bench.cpp`](../../bench/matmul_bench.cpp), [`src/matmul.cpp`](../../src/matmul.cpp)
- Previous: [0004 multithreading](0004-multithreading.md)

## Question

Reports 0001 to 0004 took matmul from 2.5 to 340 GFLOPS. They show how much each step gained, but
not how far each kernel is from what this machine can do, or what holds it back. This report
measures the machine's limits and places every kernel against them.

## The roofline model

A kernel's speed is capped by two limits of the machine:

- **Compute roof:** the most floating-point operations per second the cores can execute.
- **Memory roof:** bandwidth times arithmetic intensity. Arithmetic intensity is the number of FLOPs
  a kernel does per byte it moves from memory. Memory delivers a fixed number of bytes per second,
  and each byte buys only `intensity` FLOPs.

The attainable speed is the lower of the two. On a log-log plot the memory roof is a sloped line and
the compute roof a flat one. They meet at the **ridge point**. A kernel left of the ridge is
memory-bound and right of it is compute-bound. The vertical gap between a kernel and the roof above
it is performance the kernel leaves unused.

## Hypothesis

An `n x n` matmul does `2n³` FLOPs and must at least read `a` and `b` and write `out`: `3n²` floats,
or `12n²` bytes. Its intensity is therefore at most `n / 6` FLOP/byte, 333 at n = 2000, because
every element of `a` and `b` is used `n` times. A real kernel moves more than this minimum (`ikj`
reads `b` once per row of `out`), so its intensity is lower; how much lower is not measured (see
Limitations).

A CPU's ridge point is typically a few FLOP/byte. Matmul should sit far to its right, so memory
bandwidth should limit none of the kernels. Whatever keeps a kernel below the compute roof should be
inside the core.

## Environment

Same machine, compiler, flags and benchmark protocol as [0001](0001-naive-matmul-baseline.md#environment).
The roof benchmarks run on 1, 10 and 14 threads through the engine's `ThreadPool` and are timed in
wall-clock time, the same way `BM_MatmulParallel` measures `matmul_parallel`. They are built only on
ARM, since they use NEON.

Everything below comes from one session with the browser closed, in this order: roofs, kernels,
roofs again.

```sh
./build/release/bench/roofline/llm_roofline \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_min_warmup_time=0.5
./build/release/bench/llm_bench --benchmark_filter=Matmul \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_min_warmup_time=0.5
```

Two runs were discarded. A first full run right after a reboot had a CV of up to 60% in the roof
benchmarks. In the run used here, the closing pass of the roof benchmarks overlapped with background
activity (CV up to 8%) and was repeated.

## Measuring the roofs

- **Compute roof** ([`fma_peak.cpp`](../../bench/roofline/fma_peak.cpp)): 20 independent chains of
  NEON fp32 FMAs on values held in registers, so nothing waits on memory. An FMA's result is ready
  only several cycles after it starts, so a single chain would leave the FMA units idle.
  The first version reported about twice the real peak, because the compiler merged the chains into
  one. An empty `asm volatile` statement now hides each chain from the optimizer, and the assembly
  was checked to contain all 20.
- **Memory roof** ([`bandwidth.cpp`](../../bench/roofline/bandwidth.cpp)): a sum over a 512 MB array,
  far larger than the 16 MB L2, with 8 independent partial sums so the adds do not wait on each
  other. Read bandwidth is the roof because matmul's traffic is almost all reads.
- **In-core ceiling** ([`inner_loop.cpp`](../../bench/roofline/inner_loop.cpp)): `matmul_blocked`'s
  inner loop run alone on a 64 KB block of `b`, with all its data in L1, so memory cannot slow it.
  A second version keeps 64 floats of `out` in registers through the whole block. Both are called
  through a function pointer, so the compiler cannot specialize the loop for constant sizes; the
  plain version compiles to the same vector loop as `matmul_blocked`.

## Results

Medians of 5 repetitions. The CV is at most 2.6% for the roofs and at most 3% for the kernels.

### Roofs

| | 1 thread | 10 threads | 14 threads |
|---|---:|---:|---:|
| Compute roof (GFLOPS) | 127.5 | 1189 | 1059 |
| Memory roof (GB/s) | 85.2 | 220.2 | 216.5 |
| Ridge point (FLOP/byte) | 1.5 | 5.4 | 4.9 |

The repeated closing pass matched within 4%. A later session measured 138.5 / 1178.5 / 1070.5
GFLOPS and 90.4 / 234.6 / 215.9 GB/s (ridge points 1.5 / 5.0 / 5.0), so the roofs move by up to
about 9% between sessions. None of the conclusions below depend on that difference. Apple specifies 273 GB/s for the M4 Pro, which is the
whole chip including the GPU; the CPU cores reach about 220 GB/s.

From 1 to 10 threads the compute roof grows 9.3x and the memory roof only 2.6x, so the ridge point
moves right. The more cores a kernel uses, the more FLOPs it must get from each byte to stay
compute-bound.

### Kernels against the roofs

| Kernel | n | Intensity (FLOP/byte) | GFLOPS | Compute roof | Share |
|---|---:|---:|---:|---:|---:|
| `matmul_naive` | 1024 | 171 | 2.3 | 127.5 | 2% |
| `matmul_ikj` | 2000 | 333 | 31.9 | 127.5 | 25% |
| `matmul_blocked` | 2000 | 333 | 43.2 | 127.5 | 34% |
| `matmul_parallel`, 10 threads | 2000 | 333 | 330.0 | 1189 | 28% |
| `matmul_parallel`, 14 threads | 2000 | 333 | 316.1 | 1059 | 30% |

Single-threaded view, log-log:

```text
GFLOPS
  127 |        *-----------------------------  compute roof
      |       /
   42 |      / . . . . . . . . . . . ● . . .  in-core ceiling of the blocked loop
      |     /                        blocked 43.2
      |    /                         ● ikj 31.9
      |   /
      |  /                         ● naive 2.3 (n = 1024)
      +-------|------------------------------>  intensity (FLOP/byte)
             1.5                 171  333
            ridge
```

### In-core ceiling

| | 1 thread | 10 threads |
|---|---:|---:|
| Inner loop, data in L1 | 42.1 | 349.7 |
| Inner loop, `out` kept in registers | 84.9 | 701.1 |
| Kernel with this loop | `matmul_blocked` 43.2 | `matmul_parallel` 330.0 |

## Correctness

The kernels did not change. All 60 tests pass in the ASan+UBSan and Release builds.

## Interpretation

**Memory bandwidth limits none of the kernels.** All of them sit at 171 to 333 FLOP/byte, far right
of the ridge at 1.5 (1 thread) or 5.4 (10 threads). The data agree. `ikj` runs at about 32 GFLOPS
from n = 256 to 2048, whether its three matrices fit in L2 (3 MB at n = 512) or are three times its
size (48 MB at n = 2000). `blocked` runs at the same speed at n = 1000 (12 MB) and n = 2000 (48 MB).

**`matmul_blocked` is at the ceiling of its own inner loop.** With every byte in L1, the loop runs at
42.1 GFLOPS; the full kernel runs at 43.2. Moving data from memory into L1 costs it nothing
measurable, so the remaining two thirds of the compute roof are lost inside the core.

**That ceiling is set by traffic between L1 and registers.** For every vector FMA, the loop
`out[j] += a_ip * b_row[j]` loads `b`, loads `out` and stores `out` back. FMAs can only operate on
registers, so each one waits for that traffic. Keeping `out` in registers removes a load and a
store per FMA and doubles the speed to 84.9 GFLOPS. The rest of the gap to 127.5 is presumably the load of
`b` that every FMA still needs; without hardware counters this is not measured.

**`matmul_ikj` runs the same inner loop without reusing `b`.** Each row of `out` walks the whole of
`b` (16 MB at n = 2000), which cannot stay in L1, so `b` keeps coming from L2 or memory. It
reaches 31.9 GFLOPS, three quarters of the ceiling. `matmul_blocked` reuses a 64 KB block of `b`
across 64 rows while it is in L1.

**`matmul_naive` is latency-bound, which the roofline cannot show.** Its inner loop walks down a
column of `b`, and every step lands on a different cache line, so the core spends most of its time
waiting for each value to arrive. The roofs describe how many bytes and FLOPs per second the
machine can sustain, not how long a single access takes. A kernel far below both roofs at high
intensity is a sign of this kind of waiting.

**`matmul_parallel` on 10 threads reaches its in-core ceiling.** In this session it ran at 330.0
GFLOPS against a ceiling of 349.7 (94%); two later sessions measured 348 against 340 (102%) and 336
against 327 (103%). The difference is within run-to-run noise, so splitting the rows across threads
costs nothing measurable. The ceiling itself drops
with all cores busy: 349.7 GFLOPS on 10 threads is 83% of ten times the single-thread 42.1, and the
compute roof shows a similar 93%. The likely causes are a lower clock with every core busy and the
L2 shared by each cluster (see Limitations). On 14 threads the even split leaves the performance
cores waiting for the slower efficiency cores ([0004](0004-multithreading.md#interpretation)). The
compute roof itself shows this load imbalance: 1059 GFLOPS on 14 threads against 1189 on 10.

## Next steps

- **Register blocking.** Compute a small tile of `out`, for example 4 x 4, keeping the whole tile in
  registers. Each value of `a` and `b` loaded into a register is then used several times: a 4 x 4
  tile needs 8 loads for 16 FMAs, against 2 loads and a store per FMA today. This is the step that
  moves a kernel from the in-core ceiling toward the compute roof. Usually combined with packing
  (copying blocks of `a` and `b` into contiguous buffers), deferred in [0003](0003-cache-blocking.md).
- **Dynamic scheduling**, from [0004](0004-multithreading.md#next-steps), to use the 4 efficiency
  cores without waiting for them.
- After either change, rerun `llm_roofline` with the kernels and update the position of each kernel.

## Limitations

- **No hardware counters.** Instruments does not currently work on this machine, so the bytes each
  kernel actually moves are not measured. The intensity above is the minimum the algorithm needs,
  not measured traffic. An estimate of each kernel's traffic from its loop structure was tried and
  dropped: for `naive` at n = 1024 it predicted a speed limit below the measured speed, because it
  assumed every cache line of `b` comes from memory while `b` (4 MB) fits in L2.
- **Read bandwidth only.** Write bandwidth is not measured. `out` is a small share of matmul's
  traffic.
- **The compute roof is NEON fp32 FMA on the CPU cores.** The M4 also has a matrix unit reachable
  through SME instructions. These kernels do not use it, and it is not part of the roof.
- **Clock and shared caches are not measured.** The causes given for the 10-thread drop are
  hypotheses.
- **Thread placement is up to the macOS scheduler**, as in 0004.
