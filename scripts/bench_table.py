#!/usr/bin/env python3
"""Run a benchmark binary and print one line per benchmark: its median and CV.

    scripts/bench_table.py build/release/bench/llm_bench --benchmark_filter='BM_Matmul/naive/'

Runs the benchmarks with the protocol used in docs/experiments (5 repetitions, 0.5 s warm-up),
reads Google Benchmark's JSON output, and prints the median of the GFLOPS or GB/s counter with the
coefficient of variation across the repetitions. Arguments after the binary are passed through,
so a later flag overrides a default one.
"""
import json
import subprocess
import sys

PROTOCOL = [
    "--benchmark_repetitions=5",
    "--benchmark_report_aggregates_only=true",
    "--benchmark_min_warmup_time=0.5",
]
COUNTERS = ("GFLOPS", "GB/s")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    cmd = [sys.argv[1], *PROTOCOL, *sys.argv[2:], "--benchmark_format=json"]
    # Google Benchmark prints warnings about clock rate and thread affinity on macOS to stderr;
    # show them only if the run fails.
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode != 0 or not run.stdout.strip():
        sys.stderr.write(run.stderr)
        return run.returncode or 1

    rows = {}
    for bench in json.loads(run.stdout)["benchmarks"]:
        if bench.get("run_type") != "aggregate":
            continue
        counter = next((c for c in COUNTERS if c in bench), None)
        if counter is None:
            continue
        name = bench["run_name"].removesuffix("/real_time")
        row = rows.setdefault(name, {"unit": counter})
        row[bench["aggregate_name"]] = bench[counter]

    if not rows:
        print("no benchmark matched", file=sys.stderr)
        return 1
    width = max(len(name) for name in rows)
    print(f"{'benchmark':<{width}}  {'median':>17}  {'CV':>6}")
    for name, row in rows.items():
        median = f"{row['median']:.1f} {row['unit']}"
        print(f"{name:<{width}}  {median:>17}  {row['cv'] * 100:>5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
