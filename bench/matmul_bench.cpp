#include "llm/matmul.h"
#include "llm/tensor.h"
#include "llm/thread_pool.h"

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

using MatmulFn = void (*)(const llm::Tensor&, const llm::Tensor&, llm::Tensor&);

// Square n x n matmul with the given kernel. Inputs and output are allocated once, outside the
// timed loop.
void BM_Matmul(benchmark::State& state, MatmulFn kernel) {
  const auto n = static_cast<std::size_t>(state.range(0));
  const llm::Tensor a = random_tensor(n, n, 1);
  const llm::Tensor b = random_tensor(n, n, 2);
  llm::Tensor out({n, n});

  for (auto _ : state) {
    kernel(a, b, out);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  // 2 * n^3 floating-point operations per call; the rate counter divides by elapsed time.
  const double gflop = 2.0 * static_cast<double>(n) * static_cast<double>(n) *
                       static_cast<double>(n) * 1e-9;
  state.counters["GFLOPS"] = benchmark::Counter(gflop, benchmark::Counter::kIsIterationInvariantRate);
}

// Every kernel in one run, so the numbers are directly comparable (docs/decisions/0003).
BENCHMARK_CAPTURE(BM_Matmul, naive, &llm::kernels::matmul_naive)
    ->RangeMultiplier(2)->Range(64, 1024)->Unit(benchmark::kMillisecond);
// ikj also runs n = 2048, where b alone (16 MB) fills the performance cluster's L2. n = 1000 and
// 2000 are not powers of two, so rows of b do not map to the same L1 cache sets.
BENCHMARK_CAPTURE(BM_Matmul, ikj, &llm::kernels::matmul_ikj)
    ->RangeMultiplier(2)->Range(64, 2048)->Arg(1000)->Arg(2000)->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(BM_Matmul, blocked, &llm::kernels::matmul_blocked)
    ->RangeMultiplier(2)->Range(64, 2048)->Arg(1000)->Arg(2000)->Unit(benchmark::kMillisecond);

// matmul_parallel at size range(0) on range(1) threads. The pool is created outside the timed
// loop, as a caller would keep it.
void BM_MatmulParallel(benchmark::State& state) {
  const auto n = static_cast<std::size_t>(state.range(0));
  llm::ThreadPool pool(static_cast<std::size_t>(state.range(1)));
  const llm::Tensor a = random_tensor(n, n, 1);
  const llm::Tensor b = random_tensor(n, n, 2);
  llm::Tensor out({n, n});

  for (auto _ : state) {
    llm::kernels::matmul_parallel(a, b, out, pool);
    benchmark::DoNotOptimize(out.data());
    benchmark::ClobberMemory();
  }

  const double gflop = 2.0 * static_cast<double>(n) * static_cast<double>(n) *
                       static_cast<double>(n) * 1e-9;
  state.counters["GFLOPS"] = benchmark::Counter(gflop, benchmark::Counter::kIsIterationInvariantRate);
}
// Real time, not CPU time: the CPU time Google Benchmark measures is the calling thread's, which
// only waits while the workers compute. 1 thread is the baseline; 10 uses every performance core,
// 14 adds the 4 efficiency cores.
BENCHMARK(BM_MatmulParallel)
    ->ArgNames({"n", "threads"})
    ->ArgsProduct({{1000, 2000}, {1, 2, 4, 8, 10, 14}})
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);

}  // namespace
