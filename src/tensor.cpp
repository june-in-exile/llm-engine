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

// Uninitialized, 64-byte aligned storage for `count` floats; null when count is 0.
float* allocate(std::size_t count) {
  if (count == 0) return nullptr;
  return static_cast<float*>(
      ::operator new(count * sizeof(float), std::align_val_t{Tensor::kAlignment}));
}

void deallocate(float* data) noexcept {
  ::operator delete(data, std::align_val_t{Tensor::kAlignment});
}

}  // namespace

Tensor::Tensor(std::vector<std::size_t> shape)
    : shape_(std::move(shape)), size_(element_count(shape_)) {
  data_ = allocate(size_);
  std::fill_n(data_, size_, 0.0f);
}

Tensor::~Tensor() { deallocate(data_); }

Tensor::Tensor(const Tensor& other) : shape_(other.shape_), size_(other.size_) {
  data_ = allocate(size_);
  std::copy_n(other.data_, size_, data_);
}

Tensor& Tensor::operator=(const Tensor& other) {
  if (this == &other) return *this;

  // Everything that can throw happens first, while *this is still untouched.
  std::vector<std::size_t> new_shape = other.shape_;
  float* new_data = allocate(other.size_);
  std::copy_n(other.data_, other.size_, new_data);

  // Nothing below can throw.
  deallocate(data_);
  data_ = new_data;
  shape_ = std::move(new_shape);
  size_ = other.size_;
  return *this;
}

}  // namespace llm
