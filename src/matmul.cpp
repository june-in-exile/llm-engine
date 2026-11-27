#include "llm/matmul.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace llm {

namespace {

struct MatmulDims {
  std::size_t m;
  std::size_t k;
  std::size_t n;
};

// The argument check every kernel runs first, so all kernels reject the same inputs.
MatmulDims check_matmul_args(const Tensor& a, const Tensor& b, const Tensor& out) {
  if (a.shape().size() != 2 || b.shape().size() != 2 || out.shape().size() != 2) {
    throw std::invalid_argument("matmul: all tensors must be 2-D");
  }
  const MatmulDims d{a.shape()[0], a.shape()[1], b.shape()[1]};
  if (b.shape()[0] != d.k) {
    throw std::invalid_argument("matmul: inner dimensions of a and b differ");
  }
  if (out.shape()[0] != d.m || out.shape()[1] != d.n) {
    throw std::invalid_argument("matmul: out must have shape {M, N}");
  }
  if (&out == &a || &out == &b) {
    throw std::invalid_argument("matmul: out must not be an input");
  }
  return d;
}

}  // namespace

namespace kernels {

void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out) {
  const auto [m, k, n] = check_matmul_args(a, b, out);
  const float* pa = a.data();
  const float* pb = b.data();
  float* pc = out.data();

  // The inner loop walks a row of `a` (stride 1) and a column of `b` (stride n), so every step
  // through `b` lands on a different cache line once n is large.
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (std::size_t p = 0; p < k; ++p) {
        sum += pa[i * k + p] * pb[p * n + j];
      }
      pc[i * n + j] = sum;
    }
  }
}

void matmul_ikj(const Tensor& a, const Tensor& b, Tensor& out) {
  const auto [m, k, n] = check_matmul_args(a, b, out);
  const float* pa = a.data();
  const float* pb = b.data();
  float* pc = out.data();

  // Row i of out is the sum over p of a[i][p] times row p of b. The inner loop therefore walks
  // row p of `b` and row i of `out`, both with stride 1, and each j updates its own element.
  for (std::size_t i = 0; i < m; ++i) {
    float* out_row = pc + i * n;
    std::fill(out_row, out_row + n, 0.0f);
    for (std::size_t p = 0; p < k; ++p) {
      const float a_ip = pa[i * k + p];
      const float* b_row = pb + p * n;
      for (std::size_t j = 0; j < n; ++j) {
        out_row[j] += a_ip * b_row[j];
      }
    }
  }
}

}  // namespace kernels

void matmul(const Tensor& a, const Tensor& b, Tensor& out) { kernels::matmul_ikj(a, b, out); }

}  // namespace llm
