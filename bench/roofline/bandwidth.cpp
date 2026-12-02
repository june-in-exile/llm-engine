// Memory roof: how many bytes per second the cores can read from main memory.
#include "llm/thread_pool.h"

#include <arm_neon.h>
#include <benchmark/benchmark.h>

#include <cstddef>
#include <vector>

namespace {

// 512 MB, far larger than the 16 MB L2, so every pass reads from main memory. An array that fits
// in a cache would measure that cache instead.
constexpr std::size_t kFloats = std::size_t{1} << 27;
constexpr std::size_t kBlock = 32;  // floats read per loop step

// Sums p[0, n), n a multiple of kBlock. Eight independent sums: with one, each add would wait for
// the previous add, and the loop would measure add latency instead of bandwidth.
float read_sum(const float* p, std::size_t n) {
  float32x4_t s[8];
  for (auto& v : s) v = vdupq_n_f32(0.0f);
  for (std::size_t i = 0; i < n; i += kBlock) {
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; ++k) s[k] = vaddq_f32(s[k], vld1q_f32(p + i + 4 * k));
  }
  for (int k = 1; k < 8; ++k) s[0] = vaddq_f32(s[0], s[k]);
  return vaddvq_f32(s[0]);
}

// range(0) threads, each summing its own contiguous slice of one shared array. The array is
// allocated and filled once, outside the timed loop.
void BM_ReadBandwidth(benchmark::State& state) {
  const auto threads = static_cast<std::size_t>(state.range(0));
  llm::ThreadPool pool(threads);
  const std::vector<float> data(kFloats, 1.0f);
  for (auto _ : state) {
    // Split by blocks, not floats, so every slice is a whole number of blocks.
    pool.parallel_for(kFloats / kBlock, [&](std::size_t begin, std::size_t end) {
      benchmark::DoNotOptimize(read_sum(data.data() + begin * kBlock, (end - begin) * kBlock));
    });
  }
  const double gb = static_cast<double>(kFloats * sizeof(float)) * 1e-9;
  state.counters["GB/s"] = benchmark::Counter(gb, benchmark::Counter::kIsIterationInvariantRate);
}
BENCHMARK(BM_ReadBandwidth)->ArgName("threads")->Arg(1)->Arg(10)->Arg(14)->UseRealTime()->Unit(
    benchmark::kMillisecond);

}  // namespace
