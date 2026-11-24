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

}  // namespace
}  // namespace llm
