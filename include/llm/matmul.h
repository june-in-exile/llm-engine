#pragma once

#include "llm/tensor.h"

namespace llm {

class ThreadPool;

// out = a * b for 2-D tensors: a is M x K, b is K x N, out is M x N.
//
// The caller allocates `out` with shape {M, N}; matmul overwrites every element and never
// allocates. Throws std::invalid_argument if a shape does not match or if `out` is the same
// tensor as `a` or `b`. Forwards to the fastest kernel below.
void matmul(const Tensor& a, const Tensor& b, Tensor& out);

// Every kernel version, kept side by side so tests and benchmarks can compare them
// (docs/decisions/0003). Each has exactly the same contract as matmul.
namespace kernels {

// i-j-k loop order: one dot product per output element.
void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out);

// i-k-j loop order: the inner loop walks rows of b and out with stride 1.
void matmul_ikj(const Tensor& a, const Tensor& b, Tensor& out);

// i-k-j loop order, tiled so a block of b stays in L1 while a block of rows reuses it.
void matmul_blocked(const Tensor& a, const Tensor& b, Tensor& out);

// matmul_blocked with the rows of out split across the workers of `pool` (docs/decisions/0005).
// The same contract otherwise. Like ThreadPool::parallel_for, it throws std::logic_error if called
// from a task of the same pool.
void matmul_parallel(const Tensor& a, const Tensor& b, Tensor& out, ThreadPool& pool);

}  // namespace kernels

}  // namespace llm
