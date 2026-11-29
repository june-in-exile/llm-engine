#include "llm/matmul.h"

#include "llm/thread_pool.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace llm {
namespace {

// Builds a 2-D tensor from row-major values.
Tensor make(std::size_t rows, std::size_t cols, const std::vector<float>& values) {
  Tensor t({rows, cols});
  for (std::size_t i = 0; i < values.size(); ++i) t.data()[i] = values[i];
  return t;
}

void expect_equal(const Tensor& actual, const Tensor& expected) {
  ASSERT_EQ(actual.shape(), expected.shape());
  for (std::size_t i = 0; i < actual.size(); ++i) {
    EXPECT_EQ(actual.data()[i], expected.data()[i]) << "at index " << i;
  }
}

// Uniform values in [-1, 1) from a fixed seed, so a failure reproduces.
Tensor random_tensor(std::size_t rows, std::size_t cols, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Tensor t({rows, cols});
  for (std::size_t i = 0; i < t.size(); ++i) t.data()[i] = dist(rng);
  return t;
}

// Compares out against a reference accumulated in double. Summing k float products in any
// order is off by at most about k * epsilon * sum(|a*b|), so the bound also holds for the
// reordered, blocked and threaded kernels that come later.
void expect_matches_reference(const Tensor& a, const Tensor& b, const Tensor& out) {
  const std::size_t m = a.shape()[0];
  const std::size_t k = a.shape()[1];
  const std::size_t n = b.shape()[1];
  constexpr double kEpsilon = std::numeric_limits<float>::epsilon();
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double reference = 0.0;
      double magnitude = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        const double product = static_cast<double>(a(i, p)) * b(p, j);
        reference += product;
        magnitude += std::abs(product);
      }
      const double tolerance = 2.0 * static_cast<double>(k) * kEpsilon * magnitude;
      EXPECT_NEAR(out(i, j), reference, tolerance) << "at (" << i << ", " << j << ")";
    }
  }
}

// Every kernel, plus the public entry point, runs every test below (docs/decisions/0003).
using MatmulFn = void (*)(const Tensor&, const Tensor&, Tensor&);

struct Kernel {
  const char* name;
  MatmulFn fn;
};

// matmul_parallel on a fixed pool, so it fits MatmulFn. Three workers split most test shapes
// unevenly, and the 1-row cases leave workers with no rows at all.
void matmul_parallel_3(const Tensor& a, const Tensor& b, Tensor& out) {
  static ThreadPool pool(3);
  kernels::matmul_parallel(a, b, out, pool);
}

// Names the kernel in test output instead of dumping the struct's bytes.
void PrintTo(const Kernel& kernel, std::ostream* os) { *os << kernel.name; }

class MatmulTest : public testing::TestWithParam<Kernel> {
 protected:
  void run(const Tensor& a, const Tensor& b, Tensor& out) { GetParam().fn(a, b, out); }
};

INSTANTIATE_TEST_SUITE_P(AllKernels, MatmulTest,
                         testing::Values(Kernel{"naive", &kernels::matmul_naive},
                                         Kernel{"ikj", &kernels::matmul_ikj},
                                         Kernel{"blocked", &kernels::matmul_blocked},
                                         Kernel{"parallel", &matmul_parallel_3},
                                         Kernel{"matmul", &matmul}),
                         [](const testing::TestParamInfo<Kernel>& info) {
                           return std::string(info.param.name);
                         });

// Small integers are exact in float, so these results are compared exactly.
TEST_P(MatmulTest, SquareByHand) {
  Tensor a = make(2, 2, {1, 2,
                         3, 4});
  Tensor b = make(2, 2, {5, 6,
                         7, 8});
  Tensor out({2, 2});
  run(a, b, out);
  expect_equal(out, make(2, 2, {19, 22,
                                43, 50}));
}

TEST_P(MatmulTest, RectangularByHand) {
  Tensor a = make(2, 3, {1, 2, 3,
                         4, 5, 6});
  Tensor b = make(3, 2, { 7,  8,
                          9, 10,
                         11, 12});
  Tensor out({2, 2});
  run(a, b, out);
  expect_equal(out, make(2, 2, { 58,  64,
                                139, 154}));
}

TEST_P(MatmulTest, OverwritesOut) {
  Tensor a = make(1, 1, {2});
  Tensor b = make(1, 1, {3});
  Tensor out = make(1, 1, {100});
  run(a, b, out);
  EXPECT_EQ(out(0, 0), 6.0f);
}

TEST_P(MatmulTest, EmptyInnerDimensionGivesZeros) {
  Tensor a({2, 0});
  Tensor b({0, 3});
  Tensor out = make(2, 3, {1, 1, 1, 1, 1, 1});
  run(a, b, out);
  expect_equal(out, Tensor({2, 3}));
}

TEST_P(MatmulTest, MatchesReferenceOnRandomInputs) {
  struct Dims { std::size_t m, k, n; };
  // Odd sizes catch indexing that only works for square or power-of-two shapes. The last case is
  // larger than one block in every dimension and not a multiple of the block size, so blocked
  // kernels run both full and partial blocks.
  const Dims cases[] = {{1, 1, 1}, {3, 5, 7}, {17, 33, 9}, {1, 128, 1}, {64, 64, 64}, {100, 130, 300}};
  unsigned seed = 0;
  for (const Dims& d : cases) {
    SCOPED_TRACE(testing::Message() << d.m << "x" << d.k << " * " << d.k << "x" << d.n);
    Tensor a = random_tensor(d.m, d.k, ++seed);
    Tensor b = random_tensor(d.k, d.n, ++seed);
    Tensor out({d.m, d.n});
    run(a, b, out);
    expect_matches_reference(a, b, out);
  }
}

TEST_P(MatmulTest, RejectsMismatchedShapes) {
  Tensor a({2, 3});
  Tensor b({4, 2});  // inner dimension 4 != 3
  Tensor out({2, 2});
  EXPECT_THROW(run(a, b, out), std::invalid_argument);

  Tensor b_ok({3, 2});
  Tensor wrong_out({2, 3});
  EXPECT_THROW(run(a, b_ok, wrong_out), std::invalid_argument);

  Tensor not_2d({2, 3, 1});
  EXPECT_THROW(run(not_2d, b_ok, out), std::invalid_argument);
}

TEST_P(MatmulTest, RejectsOutAliasingAnInput) {
  Tensor a = make(2, 2, {1, 2, 3, 4});
  Tensor b = make(2, 2, {5, 6, 7, 8});
  EXPECT_THROW(run(a, b, a), std::invalid_argument);
  EXPECT_THROW(run(a, b, b), std::invalid_argument);
}

}  // namespace
}  // namespace llm
