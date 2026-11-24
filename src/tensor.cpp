#include "llm/tensor.h"

#include <algorithm>
#include <functional>
#include <new>
#include <numeric>
#include <utility>

namespace llm {

namespace {

// Number of elements in a tensor of the given shape: the product of its dimensions.
std::size_t element_count(const std::vector<std::size_t>& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
}

}  // namespace

Tensor::Tensor(std::vector<std::size_t> shape)
    : shape_(std::move(shape)), size_(element_count(shape_)) {
  if (size_ == 0) return;  // Some dimension is 0: nothing to store, data_ stays null.
  data_ = static_cast<float*>(
      ::operator new(size_ * sizeof(float), std::align_val_t{kAlignment}));
  std::fill_n(data_, size_, 0.0f);
}

Tensor::~Tensor() {
  ::operator delete(data_, std::align_val_t{kAlignment});
}

}  // namespace llm
