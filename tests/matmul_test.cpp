#include "llm/matmul.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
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

// Small integers are exact in float, so these results are compared exactly.
TEST(MatmulTest, SquareByHand) {
  Tensor a = make(2, 2, {1, 2,
                         3, 4});
  Tensor b = make(2, 2, {5, 6,
                         7, 8});
  Tensor out({2, 2});
  matmul(a, b, out);
  expect_equal(out, make(2, 2, {19, 22,
                                43, 50}));
}

TEST(MatmulTest, RectangularByHand) {
  Tensor a = make(2, 3, {1, 2, 3,
                         4, 5, 6});
  Tensor b = make(3, 2, { 7,  8,
                          9, 10,
                         11, 12});
  Tensor out({2, 2});
  matmul(a, b, out);
  expect_equal(out, make(2, 2, { 58,  64,
                                139, 154}));
}

TEST(MatmulTest, OverwritesOut) {
  Tensor a = make(1, 1, {2});
  Tensor b = make(1, 1, {3});
  Tensor out = make(1, 1, {100});
  matmul(a, b, out);
  EXPECT_EQ(out(0, 0), 6.0f);
}

TEST(MatmulTest, EmptyInnerDimensionGivesZeros) {
  Tensor a({2, 0});
  Tensor b({0, 3});
  Tensor out = make(2, 3, {1, 1, 1, 1, 1, 1});
  matmul(a, b, out);
  expect_equal(out, Tensor({2, 3}));
}

TEST(MatmulTest, RejectsMismatchedShapes) {
  Tensor a({2, 3});
  Tensor b({4, 2});  // inner dimension 4 != 3
  Tensor out({2, 2});
  EXPECT_THROW(matmul(a, b, out), std::invalid_argument);

  Tensor b_ok({3, 2});
  Tensor wrong_out({2, 3});
  EXPECT_THROW(matmul(a, b_ok, wrong_out), std::invalid_argument);

  Tensor not_2d({2, 3, 1});
  EXPECT_THROW(matmul(not_2d, b_ok, out), std::invalid_argument);
}

TEST(MatmulTest, RejectsOutAliasingAnInput) {
  Tensor a = make(2, 2, {1, 2, 3, 4});
  Tensor b = make(2, 2, {5, 6, 7, 8});
  EXPECT_THROW(matmul(a, b, a), std::invalid_argument);
  EXPECT_THROW(matmul(a, b, b), std::invalid_argument);
}

}  // namespace
}  // namespace llm
