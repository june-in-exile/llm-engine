// Compute roof: the most fp32 FLOPs per second the cores can do, using NEON FMAs on values that
// stay in registers, so nothing waits on memory.
#include "llm/thread_pool.h"

#include <arm_neon.h>
#include <benchmark/benchmark.h>

#include <cstddef>

namespace {

// An FMA's result is ready only several cycles after it starts, so one chain of dependent FMAs
// leaves the FMA units idle. 20 independent chains keep them all busy (16-28 were tried; 20 was
// the fastest and most stable).
constexpr int kChains = 20;
constexpr long kStepsPerCall = 10'000'000;

float fma_chains(long steps) {
  float32x4_t acc[kChains];
  for (int i = 0; i < kChains; ++i) acc[i] = vdupq_n_f32(static_cast<float>(i));
  const float32x4_t x = vdupq_n_f32(1e-7f);
  for (long s = 0; s < steps; ++s) {
#pragma clang loop unroll(full)
    for (int i = 0; i < kChains; ++i) {
      acc[i] = vfmaq_f32(acc[i], x, x);
      // Emits nothing, but tells the compiler acc[i] may have changed. Without it the compiler
      // merged the chains into one, and the benchmark reported about twice the real peak.
      asm volatile("" : "+w"(acc[i]));
    }
  }
  float32x4_t sum = acc[0];
  for (int i = 1; i < kChains; ++i) sum = vaddq_f32(sum, acc[i]);
  return vaddvq_f32(sum);
}

// range(0) threads, each running the FMA chains on its own core. Uses the engine's ThreadPool and
// real time, the same way BM_MatmulParallel measures matmul_parallel.
void BM_FmaPeak(benchmark::State& state) {
  const auto threads = static_cast<std::size_t>(state.range(0));
  llm::ThreadPool pool(threads);
  for (auto _ : state) {
    pool.parallel_for(threads, [](std::size_t, std::size_t) {
      benchmark::DoNotOptimize(fma_chains(kStepsPerCall));
    });
  }
  // Each FMA on a 4-float vector is 4 multiplies + 4 adds.
  const double gflop = 8.0 * kChains * kStepsPerCall * static_cast<double>(threads) * 1e-9;
  state.counters["GFLOPS"] = benchmark::Counter(gflop, benchmark::Counter::kIsIterationInvariantRate);
}
// 1 core for the single-threaded kernels, 10 performance cores for matmul_parallel's best run,
// and all 14 cores.
BENCHMARK(BM_FmaPeak)->ArgName("threads")->Arg(1)->Arg(10)->Arg(14)->UseRealTime()->Unit(
    benchmark::kMillisecond);

}  // namespace
