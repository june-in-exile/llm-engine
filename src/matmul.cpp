#include "llm/matmul.h"

#include <cstddef>
#include <stdexcept>

namespace llm {

void matmul(const Tensor& a, const Tensor& b, Tensor& out) {
  if (a.shape().size() != 2 || b.shape().size() != 2 || out.shape().size() != 2) {
    throw std::invalid_argument("matmul: all tensors must be 2-D");
  }
  const std::size_t m = a.shape()[0];
  const std::size_t k = a.shape()[1];
  const std::size_t n = b.shape()[1];
  if (b.shape()[0] != k) {
    throw std::invalid_argument("matmul: inner dimensions of a and b differ");
  }
  if (out.shape()[0] != m || out.shape()[1] != n) {
    throw std::invalid_argument("matmul: out must have shape {M, N}");
  }
  if (&out == &a || &out == &b) {
    throw std::invalid_argument("matmul: out must not be an input");
  }

  const float* pa = a.data();
  const float* pb = b.data();
  float* pc = out.data();

  // Naive i-j-k order: the inner loop walks a row of `a` (stride 1) and a column of `b`
  // (stride n), so every step through `b` lands on a different cache line once n is large.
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

}  // namespace llm
