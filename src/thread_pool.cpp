#include "llm/thread_pool.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llm {
namespace {

// The pool whose worker_loop runs on this thread, or nullptr on any other thread.
thread_local const ThreadPool* current_pool = nullptr;

}  // namespace

ThreadPool::ThreadPool(std::size_t num_threads) {
  if (num_threads == 0) {
    throw std::invalid_argument("ThreadPool: num_threads must be at least 1");
  }
  workers_.reserve(num_threads);
  try {
    for (std::size_t i = 0; i < num_threads; ++i) {
      workers_.emplace_back([this] { worker_loop(); });
    }
  } catch (...) {
    // A constructor that throws never runs the destructor, so stop the threads started so far here.
    stop_and_join();
    throw;
  }
}

ThreadPool::~ThreadPool() { stop_and_join(); }

void ThreadPool::submit(std::function<void()> task) {
  {
    std::lock_guard lock(mutex_);
    tasks_.push(std::move(task));
  }
  cv_.notify_one();
}

void ThreadPool::parallel_for(std::size_t n,
                              const std::function<void(std::size_t, std::size_t)>& fn) {
  if (current_pool == this) {
    throw std::logic_error("ThreadPool::parallel_for called from a task of the same pool");
  }
  const std::size_t num_ranges = std::min(n, workers_.size());
  if (num_ranges == 0) {
    return;
  }

  // Local to this call. Safe because this function does not return until every task is done.
  std::mutex done_mutex;
  std::condition_variable done_cv;
  std::size_t remaining = num_ranges;  // guarded by done_mutex

  for (std::size_t r = 0; r < num_ranges; ++r) {
    const std::size_t begin = n * r / num_ranges;
    const std::size_t end = n * (r + 1) / num_ranges;
    submit([&, begin, end] {
      fn(begin, end);
      std::lock_guard lock(done_mutex);
      if (--remaining == 0) {
        // Notify before releasing the lock: once it is released, the caller may return and
        // destroy done_cv.
        done_cv.notify_one();
      }
    });
  }

  std::unique_lock lock(done_mutex);
  done_cv.wait(lock, [&] { return remaining == 0; });
}

void ThreadPool::stop_and_join() {
  {
    std::lock_guard lock(mutex_);
    stopping_ = true;
  }
  cv_.notify_all();
  for (auto& worker : workers_) {
    worker.join();
  }
}

void ThreadPool::worker_loop() {
  current_pool = this;
  for (;;) {
    std::function<void()> task;
    {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
      if (tasks_.empty()) {
        return;  // stopping_ is set and nothing is left to run
      }
      task = std::move(tasks_.front());
      tasks_.pop();
    }
    task();
  }
}

}  // namespace llm
