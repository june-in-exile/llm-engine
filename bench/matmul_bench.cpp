#include "llm/matmul.h"
#include "llm/tensor.h"

#include <benchmark/benchmark.h>

#include <cstddef>
#include <random>

namespace {

llm::Tensor random_tensor(std::size_t rows, std::size_t cols, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  llm::Tensor t({rows, cols});
  for (std::size_t i = 0; i < t.size(); ++i) t.data()[i] = dist(rng);
  return t;
}

// Square n x n matmul. Inputs and output are allocated once, outside the timed loop.
void BM_MatmulNaive(benchmark::State& state) {
  const auto n = static_cast<std::size_t>(state.range(0));
  const llm::Tensor a = random_tensor(n, n, 1);
  const llm::Tensor b = random_tensor(n, n, 2);
  llm::Tensor out({n, n});

  for (auto _ : state) {
    llm::matmul(a, b, out);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  // 2 * n^3 floating-point operations per call; the rate counter divides by elapsed time.
  const double gflop = 2.0 * static_cast<double>(n) * static_cast<double>(n) *
                       static_cast<double>(n) * 1e-9;
  state.counters["GFLOPS"] = benchmark::Counter(gflop, benchmark::Counter::kIsIterationInvariantRate);
}
BENCHMARK(BM_MatmulNaive)->RangeMultiplier(2)->Range(64, 1024)->Unit(benchmark::kMillisecond);

}  // namespace
