# 0001: Tensor owns 64-byte aligned storage

- Status: accepted
- Date: 2026-11-25
- Code: [`include/llm/tensor.h`](../../include/llm/tensor.h), [`src/tensor.cpp`](../../src/tensor.cpp)

## Context

`Tensor` is the container every kernel in the engine reads and writes, starting with matrix
multiplication. Two properties matter for those kernels:

- **Alignment.** A 64-byte aligned buffer starts on a cache-line boundary, so a row never begins
  partway through a line and SIMD loads can use aligned addresses. `std::vector<float>` and
  `new float[n]` only guarantee the alignment of `float` (or the allocator's default of 16 bytes),
  not 64.
- **Clear ownership.** Exactly one `Tensor` owns a buffer, and it is obvious from the type whether an
  operation copies data or hands it over.

## Decision

`Tensor` allocates its own storage with aligned `::operator new(bytes, std::align_val_t{64})`,
releases it with the matching aligned `::operator delete`, and defines all five special member
functions (rule of five):

| Operation | Behavior |
|---|---|
| `Tensor(shape)` | Allocates `product(shape)` floats, zero-initialized. A zero dimension allocates nothing and leaves `data()` null. |
| Destructor | Releases the storage. |
| Copy constructor / assignment | Allocates fresh storage and copies the elements, so a copy never shares memory with its source. Assignment does everything that can throw before modifying `*this` (strong exception guarantee). |
| Move constructor / assignment | Transfers the pointer and leaves the source empty, as if default-constructed. Both are `noexcept`, so `std::vector<Tensor>` moves rather than copies when it grows. `static_assert`s in the tests keep this from regressing. |

Element access `t(i, j)` is defined inline in the header so it can be inlined into kernel inner
loops. Its bounds check is an `assert`, active in debug and sanitizer builds and compiled out in
Release.

Storage is dense and row-major. There are no views or strides yet.

## Alternatives considered

- **`std::vector<float>` with the default allocator.** Rule of zero and no hand-written resource
  code, but no 64-byte alignment guarantee.
- **`std::vector<float, AlignedAllocator>`.** Aligned and still rule of zero, at the cost of a custom
  allocator type that leaks into the `Tensor` interface and its copies.
- **`std::unique_ptr<float[], AlignedDeleter>`.** Gets the destructor and moves for free, but copy
  still has to be written by hand, so most of the rule-of-five work remains.

Writing the five members directly keeps every allocation, copy and release in one short file. The
project is also an exercise in writing resource-owning C++ from first principles, and this choice
makes that code explicit rather than hidden behind a library type.

## Consequences

- Kernels can rely on `data()` being 64-byte aligned.
- Passing a `Tensor` by value copies its data. Kernels take `const Tensor&` or `Tensor&`.
- Views and strides are deferred to the forward-pass stage, where attention needs to split
  tensors into heads without copying. That change will need a separate decision about who owns
  shared storage.
