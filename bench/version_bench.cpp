#include "llm/version.h"

#include <benchmark/benchmark.h>

static void BM_Version(benchmark::State& state) {
  for (auto _ : state) {
    benchmark::DoNotOptimize(llm::version());
  }
}
BENCHMARK(BM_Version);
