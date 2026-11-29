# 0004: Multithreaded matmul

- Date: 2026-11-29
- Code: [`src/thread_pool.cpp`](../../src/thread_pool.cpp), [`src/matmul.cpp`](../../src/matmul.cpp)
  (`kernels::matmul_parallel`), [`bench/matmul_bench.cpp`](../../bench/matmul_bench.cpp)
- Decision record: [0005 thread pool](../decisions/0005-thread-pool.md)
- Previous: [0003 cache blocking](0003-cache-blocking.md)

## Hypothesis

`matmul_parallel` splits the rows of `out` into one contiguous range per worker, and each worker
runs the cache-blocked loops of `matmul_blocked` on its own rows. Rows are independent: each worker
writes only its own rows of `out` and only reads `a` and `b`, so the workers never need a lock.

With no shared writes, the work should scale with the number of cores until something they share
runs out. Expectations:

- Close to linear speedup up to the 10 performance cores.
- Little or no gain from 10 to 14 threads. The extra 4 threads land on the slower efficiency cores,
  and every range has the same number of rows, so the call waits for the slowest range.

## Environment

Same machine, compiler, flags and benchmark protocol as [0001](0001-naive-matmul-baseline.md#environment),
except for the thread count and the timer:

- Thread counts 1, 2, 4, 8, 10 and 14. The pool is created outside the timed loop.
- Wall-clock time (`UseRealTime`). Google Benchmark's CPU time counts only the calling thread, which
  waits while the workers compute.
- Sizes n = 1000 and 2000, where the blocked kernel is not affected by the power-of-two set
  conflicts described in [0003](0003-cache-blocking.md#interpretation).

```sh
./build/release/bench/llm_bench --benchmark_filter=MatmulParallel \
  --benchmark_repetitions=5 --benchmark_report_aggregates_only=true --benchmark_min_warmup_time=0.5
```

## Results

GFLOPS, median of 5 repetitions, CV at most 3%. Speedup is relative to 1 thread at the same size.

| Threads | n = 1000 | Speedup | n = 2000 | Speedup |
|---:|---:|---:|---:|---:|
| 1 | 43.0 | 1.00x | 42.3 | 1.00x |
| 2 | 84.7 | 1.97x | 84.6 | 2.00x |
| 4 | 170.0 | 3.95x | 168.0 | 3.97x |
| 8 | 312.9 | 7.27x | 304.7 | 7.20x |
| 10 | 344.8 | 8.01x | 340.4 | 8.04x |
| 14 | 293.1 | 6.81x | 310.2 | 7.33x |

With 1 thread, `matmul_parallel` matches `matmul_blocked` (43.5 and 42.2 GFLOPS in
[0003](0003-cache-blocking.md#results)), so the pool adds no measurable overhead at these sizes.

An earlier run of the same benchmark, with a web browser using about half a core, measured 10 and
14 threads about 3% lower and the other thread counts within 1%. Background load matters most once
every core is busy.

## Correctness

All 60 tests pass in the ASan+UBSan, Release and TSan builds. The parameterized matmul tests run
`matmul_parallel` on a 3-worker pool, which splits most test shapes unevenly and leaves workers with
no rows in the 1-row cases. ThreadSanitizer reports no data race in the pool, `parallel_for` or the
kernel.

## Interpretation

**Up to 4 threads the speedup is linear.** The workers share nothing they write, and each still
runs the blocked loops at full single-core speed.

**From 8 to 10 threads it falls below linear: 8.0x on 10 cores.** The cause was not measured (see
Limitations). The likely contributors are resources the performance cores share (the L2 cache of
each cluster and memory bandwidth), a lower clock when many cores are busy, and the background
processes, which took about half a core even in the second run.

**At 14 threads it is slower than at 10, as predicted.** `parallel_for` gives every thread the same
number of rows and returns only when the last range is done. The efficiency cores are slower, so
their ranges finish last while the performance cores sit idle:

```text
10 threads: P0..P9 |████████████|                 all done together
14 threads: P0..P9 |█████████|  idle
            E0..E3 |████████████████|             the call ends here
```

This is load imbalance: an even split of work over workers of uneven speed. At n = 2000 each thread
gets about 143 rows instead of 200. The results imply that an efficiency core takes longer on its
143 rows than a performance core takes on 200, so adding them makes the call slower.

## Next steps

- **Dynamic scheduling.** Cut the rows into many small chunks and let each worker take the next
  chunk when it finishes. Fast cores then do more of the work, which should make 14 threads at
  least as fast as 10. OpenMP calls this `schedule(dynamic)`.
- **Default thread count.** Until then, the performance-core count (10 here) is the right default
  for this kernel.

## Limitations

- No hardware counter or per-core data: the causes of the sublinear 8-to-10-thread scaling are
  hypotheses. Instruments does not currently work on this machine.
- Only two sizes. Small matrices, where splitting into 10 ranges leaves little work per thread, are
  not measured yet.
- Thread placement is up to the macOS scheduler. The interpretation assumes 10 threads run on the
  performance cores and the extra 4 on the efficiency cores.
