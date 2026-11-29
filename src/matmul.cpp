#include "llm/matmul.h"

#include "llm/thread_pool.h"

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

// Block sizes for matmul_blocked. One block of b is kBlockK x kBlockN floats = 64 KB, half of a
// performance core's 128 KB L1, leaving room for the rows of a and out that stream past it.
constexpr std::size_t kBlockM = 64;
constexpr std::size_t kBlockK = 64;
constexpr std::size_t kBlockN = 256;

// Rows [i_begin, i_end) of out = a * b with the blocked i-k-j loops. Reads all of a's rows in the
// range and all of b, and writes only those rows of out.
void blocked_rows(const float* pa, const float* pb, float* pc, std::size_t k, std::size_t n,
                  std::size_t i_begin, std::size_t i_end) {
  // The same i-k-j inner loop, run one block at a time. For a fixed (p0, j0), the block of b is
  // reused by every row in the i block while it is still in L1, instead of being read once per row.
  std::fill(pc + i_begin * n, pc + i_end * n, 0.0f);
  for (std::size_t i0 = i_begin; i0 < i_end; i0 += kBlockM) {
    const std::size_t i_block_end = std::min(i0 + kBlockM, i_end);
    for (std::size_t p0 = 0; p0 < k; p0 += kBlockK) {
      const std::size_t p_end = std::min(p0 + kBlockK, k);
      for (std::size_t j0 = 0; j0 < n; j0 += kBlockN) {
        const std::size_t j_end = std::min(j0 + kBlockN, n);
        for (std::size_t i = i0; i < i_block_end; ++i) {
          float* out_row = pc + i * n;
          for (std::size_t p = p0; p < p_end; ++p) {
            const float a_ip = pa[i * k + p];
            const float* b_row = pb + p * n;
            for (std::size_t j = j0; j < j_end; ++j) {
              out_row[j] += a_ip * b_row[j];
            }
          }
        }
      }
    }
  }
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

void matmul_blocked(const Tensor& a, const Tensor& b, Tensor& out) {
  const auto [m, k, n] = check_matmul_args(a, b, out);
  const float* pa = a.data();
  const float* pb = b.data();
  float* pc = out.data();
  blocked_rows(pa, pb, pc, k, n, 0, m);
}

void matmul_parallel(const Tensor& a, const Tensor& b, Tensor& out, ThreadPool& pool) {
  const auto [m, k, n] = check_matmul_args(a, b, out);
  const float* pa = a.data();
  const float* pb = b.data();
  float* pc = out.data();

  // Each range writes only its own rows of out, so no two workers write the same element. a and b
  // are only read.
  pool.parallel_for(m, [=](std::size_t i_begin, std::size_t i_end) {
    blocked_rows(pa, pb, pc, k, n, i_begin, i_end);
  });
}

}  // namespace kernels

void matmul(const Tensor& a, const Tensor& b, Tensor& out) { kernels::matmul_ikj(a, b, out); }

}  // namespace llm
