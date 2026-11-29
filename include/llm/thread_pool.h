#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace llm {

// A fixed set of worker threads that run submitted tasks in FIFO order (docs/decisions/0005).
//
// The workers start in the constructor and live as long as the pool. The destructor lets them finish
// every task already submitted, then joins them. A task must not throw: an exception escaping a
// worker thread calls std::terminate.
class ThreadPool {
 public:
  // Throws std::invalid_argument if num_threads is 0.
  explicit ThreadPool(std::size_t num_threads);
  ~ThreadPool();

  // Each worker holds a pointer to its pool, so the pool can be neither copied nor moved.
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ThreadPool(ThreadPool&&) = delete;
  ThreadPool& operator=(ThreadPool&&) = delete;

  std::size_t size() const { return workers_.size(); }

  // Queues a task for the next idle worker. Safe to call from any thread, tasks included.
  void submit(std::function<void()> task);

  // Splits [0, n) into at most size() contiguous, disjoint ranges, runs fn(begin, end) for each on
  // the workers, and returns once every call has finished. fn must not throw. Throws
  // std::logic_error if called from a task of the same pool: a worker waiting here could not run
  // the tasks it waits for, and the pool could deadlock.
  void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

 private:
  void worker_loop();
  void stop_and_join();

  std::mutex mutex_;
  std::condition_variable cv_;
  std::queue<std::function<void()>> tasks_;  // guarded by mutex_
  bool stopping_ = false;                    // guarded by mutex_
  std::vector<std::thread> workers_;
};

}  // namespace llm
