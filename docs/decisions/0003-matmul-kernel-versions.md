# 0003: Keep every matmul kernel side by side

- Status: accepted
- Date: 2026-11-27
- Code: [`include/llm/matmul.h`](../../include/llm/matmul.h), [`src/matmul.cpp`](../../src/matmul.cpp)

## Context

Stage 1 optimizes matmul in steps: loop reordering, cache blocking, then multithreading. Each step
has to be measured against the ones before it, on the same machine and in the same benchmark run,
and each has to pass the same correctness tests.

## Decision

Every kernel version stays in the code as its own function in `llm::kernels`, with the same
signature and contract as `llm::matmul`:

```cpp
namespace llm::kernels {
void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out);
void matmul_ikj(const Tensor& a, const Tensor& b, Tensor& out);
}
```

- `llm::matmul` forwards to the fastest kernel. Callers in the engine only ever use `llm::matmul`.
- All kernels share one argument check, so they reject exactly the same inputs.
- The tests run every case against every kernel, and the benchmark registers every kernel, so one
  run reports all versions together.

## Alternatives considered

- **Replace the kernel in place.** Least code, but the old version survives only in git history.
  Comparing two versions would mean checking out and building two commits, and the numbers would
  come from different runs.

Keeping kernel versions next to each other is what llm.c does (`matmul_forward1`, `matmul_forward2`,
… in its `dev/cuda` kernels, each benchmarked against the others), and BLAS libraries keep several
kernels internally and pick one at run time.

## Consequences

- Adding an optimization means adding a function and registering it in the tests and the benchmark,
  not editing a working one.
- Slow kernels stay compiled into the library. They are small, and they are the baseline every
  later report compares against.
