#!/usr/bin/env bash
# Build, test and benchmark in one command.
#
#   scripts/check.sh           ASan/UBSan build + tests, then Release build + tests + one pass of the benchmarks
#   scripts/check.sh <preset>  configure, build and test a single preset (debug, release, asan, tsan)
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -gt 0 ]]; then
  cmake --workflow --preset "$1"
  exit
fi

cmake --workflow --preset asan
cmake --workflow --preset release
# One iteration per benchmark: a smoke run that the benchmarks still work. Formal numbers use the
# command in docs/experiments.
./build/release/bench/llm_bench --benchmark_min_time=1x
# The roofline benchmarks are built only on ARM (they use NEON).
if [[ -x ./build/release/bench/roofline/llm_roofline ]]; then
  ./build/release/bench/roofline/llm_roofline --benchmark_min_time=1x
fi
