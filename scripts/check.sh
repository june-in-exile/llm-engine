#!/usr/bin/env bash
# Build, test and benchmark in one command.
#
#   scripts/check.sh           ASan/UBSan build + tests, then Release build + tests + benchmarks
#   scripts/check.sh <preset>  configure, build and test a single preset (debug, release, asan, tsan)
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# -gt 0 ]]; then
  cmake --workflow --preset "$1"
  exit
fi

cmake --workflow --preset asan
cmake --workflow --preset release
./build/release/bench/llm_bench
