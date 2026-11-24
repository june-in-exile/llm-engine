#include "llm/tensor.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace llm {
namespace {

TEST(TensorTest, DefaultConstructedIsEmpty) {
  Tensor t;
  EXPECT_TRUE(t.shape().empty());
  EXPECT_EQ(t.size(), 0u);
  EXPECT_EQ(t.data(), nullptr);
}

TEST(TensorTest, SizeIsProductOfShape) {
  Tensor t({2, 3, 4});
  EXPECT_EQ(t.shape(), (std::vector<std::size_t>{2, 3, 4}));
  EXPECT_EQ(t.size(), 24u);
}

TEST(TensorTest, StorageIsAligned) {
  Tensor t({3, 5});
  auto address = reinterpret_cast<std::uintptr_t>(t.data());
  EXPECT_EQ(address % Tensor::kAlignment, 0u);
}

TEST(TensorTest, StorageIsZeroInitialized) {
  Tensor t({4, 4});
  for (std::size_t k = 0; k < t.size(); ++k) {
    EXPECT_EQ(t.data()[k], 0.0f) << "at index " << k;
  }
}

TEST(TensorTest, ZeroSizedDimensionHasNoStorage) {
  Tensor t({0, 8});
  EXPECT_EQ(t.size(), 0u);
  EXPECT_EQ(t.data(), nullptr);
}

TEST(TensorTest, ElementAccessIsRowMajor) {
  Tensor t({2, 3});
  t(1, 2) = 7.0f;
  EXPECT_EQ(t.data()[1 * 3 + 2], 7.0f);
}

TEST(TensorTest, CopyConstructorMakesIndependentCopy) {
  Tensor a({2, 2});
  a(0, 1) = 3.0f;

  Tensor b(a);
  EXPECT_EQ(b.shape(), a.shape());
  EXPECT_NE(b.data(), a.data());
  EXPECT_EQ(b(0, 1), 3.0f);

  a(0, 1) = 5.0f;  // Changing the original must not affect the copy.
  EXPECT_EQ(b(0, 1), 3.0f);
}

TEST(TensorTest, CopyOfEmptyTensorIsEmpty) {
  Tensor a;
  Tensor b(a);
  EXPECT_EQ(b.size(), 0u);
  EXPECT_EQ(b.data(), nullptr);
}

TEST(TensorTest, CopyAssignmentReplacesContents) {
  Tensor a({2, 3});
  a(1, 2) = 4.0f;
  Tensor b({5, 5});

  b = a;
  EXPECT_EQ(b.shape(), (std::vector<std::size_t>{2, 3}));
  EXPECT_EQ(b.size(), 6u);
  EXPECT_NE(b.data(), a.data());
  EXPECT_EQ(b(1, 2), 4.0f);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(b.data()) % Tensor::kAlignment, 0u);
}

TEST(TensorTest, SelfCopyAssignmentKeepsContents) {
  Tensor a({2, 2});
  a(1, 1) = 9.0f;
  const float* before = a.data();

  Tensor& same = a;  // Through a reference, so the compiler doesn't warn about `a = a`.
  a = same;
  EXPECT_EQ(a.data(), before);
  EXPECT_EQ(a(1, 1), 9.0f);
}

}  // namespace
}  // namespace llm
