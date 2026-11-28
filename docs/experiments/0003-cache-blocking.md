# 0003: Cache blocking

- Date: 2026-11-28
- Code: [`src/matmul.cpp`](../../src/matmul.cpp) (`kernels::matmul_blocked`),
  [`bench/matmul_bench.cpp`](../../bench/matmul_bench.cpp)
- Decision record: [0004 blocking in two steps](../decisions/0004-blocking-in-two-steps.md)
- Previous: [0002 loop reordering](0002-loop-reorder.md)

## Hypothesis

In i-k-j, each row of `out` reads all of `b` before the next row reads it again, so at n = 1024 a row
of `b` is reused only after 4 MB of other data has passed through the cache. Tiling the loops so a
64 x 256 block of `b` (64 KB, half of L1) is reused by 64 rows of `a` in a row cuts that reuse
distance to 64 KB. Report 0002 suggested i-k-j is not limited by cache capacity, so the expected
gain was small.

## Environment

Same machine, compiler, flags and benchmark protocol as [0001](0001-naive-matmul-baseline.md#environment).
Load average during the runs was about 3, higher than for 0002, so naive and i-k-j measured 2–6%
lower than in 0002. Only numbers from the same run are compared below.

## Results

GFLOPS, median of 5 repetitions, CV at most 0.73%:

| n | naive | ikj | blocked | blocked / ikj |
|---:|---:|---:|---:|---:|
| 64 | 6.0 | 23.9 | 30.0 | 1.26x |
| 128 | 4.2 | 38.8 | 38.6 | 0.99x |
| 256 | 3.3 | 31.9 | 44.4 | 1.39x |
| 512 | 2.9 | 32.6 | 36.2 | 1.11x |
| 1024 | 2.5 | 32.6 | 29.7 | 0.91x |
| 2048 | — | 32.4 | 27.0 | 0.83x |

Blocked got slower as `n` grew, the opposite of what blocking should do. A second run reproduced it
within 2%. A follow-up run added sizes that are not powers of two:

| n | ikj | blocked | blocked / ikj |
|---:|---:|---:|---:|
| 1000 | 32.4 | 43.5 | 1.34x |
| 1024 | 33.1 | 29.8 | 0.90x |
| 2000 | 32.1 | 42.2 | 1.32x |
| 2048 | 32.8 | 27.1 | 0.83x |

## Correctness

All 43 tests pass in the ASan+UBSan and Release builds. A new random case (100 x 130 x 300) is larger
than one block in every dimension and not a multiple of the block sizes, so full and partial blocks
are both covered.

## Interpretation

**Blocking works; power-of-two sizes defeat it.** At n = 1000 and 2000 blocked is about 1.3x faster
than i-k-j. At n = 1024 and 2048, sizes within 2–3% of those, it is 10–17% slower.

The cause is cache set conflicts. A cache line can only be stored in a small set of slots chosen by
its address. When `n` is a power of two, the rows of the `b` block are a power-of-two distance apart
and land in the same few sets, so they evict each other and the block never stays in L1. When `n`
is not a power of two, the rows land on different sets and the whole L1 is usable. i-k-j does not
rely on keeping a block in L1, which is why it is unaffected.

The usual fix is **packing**: copy each block of `b` into a contiguous buffer before using it, so
the original row distance no longer matters. BLAS libraries (GotoBLAS, BLIS, OpenBLAS) pack, and
pair it with register blocking.

## Decision on the second step

[0004](../decisions/0004-blocking-in-two-steps.md) planned register blocking as a second kernel.
It is deferred to the advanced stage together with packing: both push the same idea (reuse data
closer to the core) further, and the project's next priority is multithreading.

## Limitations

- No hardware counter data: the set-conflict explanation rests on the power-of-two versus
  non-power-of-two comparison, not on measured miss counts.
- Block sizes were chosen once from the L1 size, not tuned.
- Single thread.
