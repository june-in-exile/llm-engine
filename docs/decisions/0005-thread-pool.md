# 0005: Run parallel kernels on a reusable thread pool

- Status: accepted
- Date: 2026-11-28
- Code: [`include/llm/thread_pool.h`](../../include/llm/thread_pool.h), [`src/thread_pool.cpp`](../../src/thread_pool.cpp)

## Context

Stage 1-5 splits matmul across CPU cores. The kernels so far run on one thread, and the development
machine (Apple M4 Pro) has 10 performance and 4 efficiency cores.

Matmul is not the only caller that will need worker threads. A forward pass calls matmul many times
per token, often on small matrices, and the serving stage (stage 5) needs workers that take requests
from a queue. Whatever runs the threads has to be cheap to call repeatedly and usable outside
matmul.

## Decision

Write a small `ThreadPool` on top of `std::thread`, `std::mutex` and `std::condition_variable`:

- The worker threads are created once, in the constructor, and wait on a condition variable for
  tasks.
- `submit` queues a task under the mutex and wakes one worker.
- The destructor lets the workers finish every queued task, then joins them (RAII: a pool cannot
  outlive its threads, and no thread is left running).
- A `parallel_for` built on the pool hands out blocks of work and waits for all of them.
  `matmul_parallel` uses it to split the rows of `out`.
- `matmul_parallel` takes the pool as a parameter instead of using a hidden global pool. The
  dependency is visible in the signature, the caller decides how many threads to use and how long
  they live, and a benchmark can sweep thread counts by passing different pools. PyTorch takes the
  other route: a global pool resized with `torch.set_num_threads`, which keeps every kernel's
  signature the same at the cost of global state shared by all callers.

Every change that touches the pool is run under ThreadSanitizer (`scripts/check.sh tsan`).

## Alternatives considered

- **A. A new `std::thread` per call.** The simplest code: start N threads, give each a range of
  rows, join them. But every matmul then pays for creating and joining N threads, which costs
  system calls each time. That cost matters most for the small matrices of a forward pass, and the
  serving stage would need a pool anyway.
- **C. OpenMP (`#pragma omp parallel for`).** One line, the usual choice in HPC code, with a mature
  runtime. But Apple Clang ships without the OpenMP runtime (it needs a separate `libomp`), which
  adds a dependency, and the pragma hides the threading this project is meant to show. It does not
  help with the request queue of stage 5 either.

Prior art: llama.cpp's tensor library ggml can be built with OpenMP (`GGML_OPENMP`) and otherwise
uses its own thread pool, which it keeps between graph computations rather than creating threads
per operation.

## Consequences

- The pool and `parallel_for` are shared code with their own tests, and any data race in them would
  affect every kernel that uses them. TSan runs are part of each change.
- Handing out work under a mutex costs a lock per block. The blocks are coarse (many rows of
  `out`), so this should be small; the scaling curve in the stage 1-5 report will show it.
- Waking a sleeping worker through a condition variable adds latency that a spinning worker would
  not. The scaling measurements decide whether that is worth revisiting.
- Tasks must not throw: an exception escaping a worker thread calls `std::terminate`.
