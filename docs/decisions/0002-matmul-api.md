# 0002: matmul writes into a caller-allocated output

- Status: accepted
- Date: 2026-11-26
- Code: [`include/llm/matmul.h`](../../include/llm/matmul.h), [`src/matmul.cpp`](../../src/matmul.cpp)

## Context

Matrix multiplication is the hottest kernel in the engine: every layer of the forward pass calls it,
once per token. It is also the kernel the first stage of the project measures and optimizes, so the
API has to let a benchmark time the arithmetic alone.

## Decision

```cpp
void matmul(const Tensor& a, const Tensor& b, Tensor& out);
```

- The caller allocates `out` with shape `{M, N}`. `matmul` overwrites every element of `out` and
  never allocates, so `out` does not need to be zeroed first and can be reused across calls.
- Inputs are taken by `const Tensor&`. Taking a `Tensor` by value would deep-copy it (see
  [0001](0001-tensor-storage.md)).
- Shape errors throw `std::invalid_argument`. The check is O(1) per call against O(M·N·K) work, so it
  stays on in Release builds, unlike the per-element `assert` in `Tensor::operator()`.
- `out` must not be `a` or `b`. The kernel reads its inputs while writing `out`, so writing into an
  input corrupts elements that are still to be read. With no views yet, two tensors share memory
  only if they are the same object, so the check compares object addresses rather than `data()`
  pointers (every empty tensor has a null `data()`).

## Alternatives considered

- **`Tensor matmul(const Tensor& a, const Tensor& b)`** (NumPy, PyTorch default). Simplest to call,
  but every call allocates and zero-fills a new result, and a benchmark would time that allocation
  together with the arithmetic.
- **Both: the out-parameter form as the kernel, plus a returning wrapper** (PyTorch's
  `torch.matmul(a, b, out=c)`). Convenient, but nothing in the engine needs the wrapper yet. It can
  be added later without changing the kernel.

Keeping allocation and computation separate matches BLAS `sgemm`, which writes into a caller-owned
`C`, and llama.cpp, which allocates its tensors before running the graph.

## Consequences

- Benchmarks allocate `out` once, outside the timed loop.
- The forward pass will have to plan where each intermediate result lives.
- Views (forward-pass stage) will let two different tensors overlap, and the aliasing check will
  then have to compare memory ranges instead of object addresses.
