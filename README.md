# llm-engine

An LLM inference engine written from scratch in C++20, with no ML framework dependencies.

> **Status:** early development. The build, test and benchmark infrastructure is in place; the engine itself is not yet implemented.

## Roadmap

1. Tensor and matrix multiplication (naive → cache blocking → multithreading)
2. GPT-2 forward pass, verified layer by layer against a PyTorch reference
3. Text generation with a KV cache
4. Memory-mapped weight loading and an arena allocator
5. Multi-request serving with a thread pool and batching

## Build

Requirements: CMake 3.25+, Ninja, and a C++20 compiler.

```sh
scripts/check.sh                 # ASan/UBSan build + tests, then Release build + tests + benchmarks
scripts/check.sh debug           # configure, build and test a single preset
scripts/bench_table.py build/release/bench/llm_bench --benchmark_filter=Matmul
                                 # median and CV of each benchmark, 5 repetitions
```

| Preset    | Purpose                                                  |
|-----------|----------------------------------------------------------|
| `debug`   | No optimization; for the debugger                        |
| `release` | `-O3` with debug symbols; for benchmarks and profiling   |
| `asan`    | AddressSanitizer + UndefinedBehaviorSanitizer            |
| `tsan`    | ThreadSanitizer                                          |

Build output goes to `build/<preset>/`.

## Layout

```
include/llm/   public headers
src/           engine implementation
tests/         unit tests (GoogleTest)
bench/         benchmarks (Google Benchmark)
cmake/         third-party dependencies, fetched at pinned versions
scripts/       developer scripts
```
