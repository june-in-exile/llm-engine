# 0004: Add cache blocking and register blocking as separate kernels

- Status: accepted; step 2 (register blocking) deferred to the advanced stage, see
  [experiment 0003](../experiments/0003-cache-blocking.md#decision-on-the-second-step)
- Date: 2026-11-27
- Code: [`src/matmul.cpp`](../../src/matmul.cpp)
- Evidence: [experiment 0002](../experiments/0002-loop-reorder.md#a-prediction-that-failed)

## Context

The i-k-j kernel holds about 33 GFLOPS from n = 256 to 2048, even when `b` (16 MB at n = 2048) no
longer fits in L2. Two explanations fit: memory bandwidth is not the limit, or the inner loop is
limited by its loads and stores (each 4-wide multiply-add loads `b`, loads `out` and stores `out`).

The textbook next step, cache blocking, only helps with the first kind of problem. Register
blocking, which keeps a small tile of `out` in registers across the whole `p` loop, attacks the
second.

## Decision

Do the two optimizations as two kernels, measured one after the other:

1. `matmul_blocked`: the i-k-j loops tiled so a block of `b` stays in L1 while it is reused across a
   block of rows. No change to the inner loop.
2. A register-blocked kernel built on top of it.

Each kernel is kept next to the others ([0003](0003-matmul-kernel-versions.md)), so one benchmark run
shows the gain of each step separately.

## Alternatives considered

- **Cache blocking only.** The standard first step, but the evidence above predicts little gain on
  its own, and stopping there would leave the suspected bottleneck untouched.
- **Register blocking only.** Targets the suspected bottleneck directly, but if it is faster there
  is no way to tell how much came from reusing cache and how much from fewer loads and stores.

High-performance BLAS libraries (GotoBLAS, BLIS) use both layers: cache blocks on the outside and a
small register-blocked micro-kernel on the inside.

## Consequences

- If `matmul_blocked` is no faster than `matmul_ikj`, that supports the claim that i-k-j is not
  limited by cache capacity at these sizes.
- Two more kernels to keep tested; the parameterized tests make that one line each.
