#pragma once

#include "llm/tensor.h"

namespace llm {

// out = a * b for 2-D tensors: a is M x K, b is K x N, out is M x N.
//
// The caller allocates `out` with shape {M, N}; matmul overwrites every element and never
// allocates. Throws std::invalid_argument if a shape does not match or if `out` is the same
// tensor as `a` or `b`.
void matmul(const Tensor& a, const Tensor& b, Tensor& out);

}  // namespace llm
