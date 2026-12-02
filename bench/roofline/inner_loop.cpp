// In-core ceilings: matmul_blocked's inner loop run alone with all its data in L1, so memory cannot
// be what limits it. A second version keeps part of out in registers, to show what the first one
// spends its time on.
#include "llm/thread_pool.h"

#include <arm_neon.h>
#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace {

// One block of b, as in matmul_blocked: 64 x 256 floats = 64 KB, half of a performance core's L1.
constexpr std::size_t kK = 64;
constexpr std::size_t kN = 256;
constexpr int kCallsPerIteration = 2000;

// matmul_blocked's inner loops for one row of out: every FMA loads b[p][j], loads out[j], and
// stores out[j] back to L1.
void row_plain(const float* a, const float* b, float* out, std::size_t k, std::size_t n) {
  for (std::size_t p = 0; p < k; ++p) {
    const float a_p = a[p];
    const float* b_row = b + p * n;
    for (std::size_t j = 0; j < n; ++j) out[j] += a_p * b_row[j];
  }
}

// The same FLOPs on the same data, but 64 floats of out stay in 16 vector registers for all k
// steps and are stored once. Every FMA loads only b. n must be a multiple of 64.
void row_registers(const float* a, const float* b, float* out, std::size_t k, std::size_t n) {
  constexpr int kVecs = 16;
  for (std::size_t j = 0; j < n; j += 4 * kVecs) {
    float32x4_t acc[kVecs];
    for (int v = 0; v < kVecs; ++v) acc[v] = vld1q_f32(out + j + 4 * v);
    for (std::size_t p = 0; p < k; ++p) {
      const float* b_row = b + p * n + j;
#pragma clang loop unroll(full)
      for (int v = 0; v < kVecs; ++v) acc[v] = vfmaq_n_f32(acc[v], vld1q_f32(b_row + 4 * v), a[p]);
    }
    for (int v = 0; v < kVecs; ++v) vst1q_f32(out + j + 4 * v, acc[v]);
  }
}

using RowFn = void (*)(const float*, const float*, float*, std::size_t, std::size_t);

// One thread's data. Aligned to 128 bytes, the cache line size, so no two threads' arrays share a
// cache line.
struct alignas(128) Buffers {
  float a[kK];
  float b[kK * kN];
  float out[kN];
};

// range(0) threads, each running `row` on its own Buffers.
void BM_InnerLoop(benchmark::State& state, RowFn row) {
  const auto threads = static_cast<std::size_t>(state.range(0));
  llm::ThreadPool pool(threads);
  std::vector<Buffers> bufs(threads);
  for (Buffers& buf : bufs) {
    std::fill(std::begin(buf.a), std::end(buf.a), 1e-7f);
    std::fill(std::begin(buf.b), std::end(buf.b), 1e-7f);
  }
  for (auto _ : state) {
    // n == threads, so range [t, t + 1) is thread t's.
    pool.parallel_for(threads, [&](std::size_t t, std::size_t) {
      Buffers& buf = bufs[t];
      // Called through a pointer, so the compiler cannot treat k and n as constants and reshape
      // the loop into something matmul_blocked does not run.
      for (int c = 0; c < kCallsPerIteration; ++c) row(buf.a, buf.b, buf.out, kK, kN);
      benchmark::DoNotOptimize(buf.out);
    });
  }
  const double gflop = 2.0 * kK * kN * kCallsPerIteration * static_cast<double>(threads) * 1e-9;
  state.counters["GFLOPS"] = benchmark::Counter(gflop, benchmark::Counter::kIsIterationInvariantRate);
}
BENCHMARK_CAPTURE(BM_InnerLoop, plain, &row_plain)
    ->ArgName("threads")->Arg(1)->Arg(10)->UseRealTime()->Unit(benchmark::kMillisecond);
BENCHMARK_CAPTURE(BM_InnerLoop, registers, &row_registers)
    ->ArgName("threads")->Arg(1)->Arg(10)->UseRealTime()->Unit(benchmark::kMillisecond);

}  // namespace
