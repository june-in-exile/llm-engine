#pragma once

#include <cassert>
#include <cstddef>
#include <vector>

namespace llm {

// A dense, row-major tensor of floats that owns its storage.
// Storage is 64-byte aligned (one cache line) and zero-initialized.
class Tensor {
 public:
  static constexpr std::size_t kAlignment = 64;

  Tensor() noexcept = default;  // Empty: no shape, no storage.
  explicit Tensor(std::vector<std::size_t> shape);

  ~Tensor();
  Tensor(const Tensor& other);
  Tensor& operator=(const Tensor& other);
  Tensor(Tensor&& other) noexcept;
  Tensor& operator=(Tensor&& other) noexcept;

  const std::vector<std::size_t>& shape() const noexcept { return shape_; }
  std::size_t size() const noexcept { return size_; }

  float* data() noexcept { return data_; }
  const float* data() const noexcept { return data_; }

  // Element (i, j) of a 2-D tensor. Bounds are checked only in debug builds.
  float& operator()(std::size_t i, std::size_t j) noexcept {
    assert(shape_.size() == 2 && i < shape_[0] && j < shape_[1]);
    return data_[i * shape_[1] + j];
  }
  const float& operator()(std::size_t i, std::size_t j) const noexcept {
    assert(shape_.size() == 2 && i < shape_[0] && j < shape_[1]);
    return data_[i * shape_[1] + j];
  }

 private:
  float* data_ = nullptr;
  std::vector<std::size_t> shape_;
  std::size_t size_ = 0;
};

}  // namespace llm
