#include "llm/thread_pool.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

namespace llm {
namespace {

static_assert(!std::is_copy_constructible_v<ThreadPool>);
static_assert(!std::is_copy_assignable_v<ThreadPool>);
static_assert(!std::is_move_constructible_v<ThreadPool>);
static_assert(!std::is_move_assignable_v<ThreadPool>);

TEST(ThreadPoolTest, ZeroThreadsThrows) {
  EXPECT_THROW(ThreadPool(0), std::invalid_argument);
}

TEST(ThreadPoolTest, SizeIsNumberOfWorkers) {
  ThreadPool pool(4);
  EXPECT_EQ(pool.size(), 4u);
}

TEST(ThreadPoolTest, IdlePoolShutsDown) {
  // Passes if the destructor returns: no worker is left waiting forever.
  ThreadPool pool(4);
}

TEST(ThreadPoolTest, DestructorRunsEverySubmittedTask) {
  constexpr int kTasks = 1000;
  // Each task writes only its own element, so tasks never touch the same memory.
  std::vector<int> results(kTasks, 0);
  {
    ThreadPool pool(4);
    for (int i = 0; i < kTasks; ++i) {
      pool.submit([&results, i] { results[i] = i + 1; });
    }
  }  // The destructor joins the workers, so every write is visible after this line.
  for (int i = 0; i < kTasks; ++i) {
    EXPECT_EQ(results[i], i + 1) << "task " << i;
  }
}

TEST(ThreadPoolTest, TasksRunOnWorkerThreads) {
  constexpr int kTasks = 100;
  std::vector<std::thread::id> ran_on(kTasks);
  {
    ThreadPool pool(2);
    for (int i = 0; i < kTasks; ++i) {
      pool.submit([&ran_on, i] { ran_on[i] = std::this_thread::get_id(); });
    }
  }
  for (int i = 0; i < kTasks; ++i) {
    EXPECT_NE(ran_on[i], std::thread::id()) << "task " << i << " never ran";
    EXPECT_NE(ran_on[i], std::this_thread::get_id()) << "task " << i << " ran on the caller";
  }
}

TEST(ThreadPoolTest, ParallelForWithNoItemsCallsNothing) {
  ThreadPool pool(4);
  bool called = false;
  pool.parallel_for(0, [&called](std::size_t, std::size_t) { called = true; });
  EXPECT_FALSE(called);
}

// Each index has its own counter, so ranges never write the same element. Reading the counters
// right after parallel_for is only safe if it waited for every range: TSan reports it otherwise.
void ExpectEveryIndexOnce(std::size_t num_threads, std::size_t n) {
  ThreadPool pool(num_threads);
  std::vector<int> hits(n, 0);
  pool.parallel_for(n, [&hits](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      ++hits[i];
    }
  });
  for (std::size_t i = 0; i < n; ++i) {
    EXPECT_EQ(hits[i], 1) << "index " << i;
  }
}

TEST(ThreadPoolTest, ParallelForCoversEveryIndexOnce) { ExpectEveryIndexOnce(4, 1000); }

TEST(ThreadPoolTest, ParallelForWithFewerItemsThanWorkers) { ExpectEveryIndexOnce(8, 3); }

TEST(ThreadPoolTest, ParallelForCanBeCalledRepeatedly) {
  constexpr int kCalls = 100;
  constexpr std::size_t kItems = 64;
  ThreadPool pool(4);
  std::vector<int> hits(kItems, 0);
  for (int call = 0; call < kCalls; ++call) {
    pool.parallel_for(kItems, [&hits](std::size_t begin, std::size_t end) {
      for (std::size_t i = begin; i < end; ++i) {
        ++hits[i];
      }
    });
  }
  for (std::size_t i = 0; i < kItems; ++i) {
    EXPECT_EQ(hits[i], kCalls) << "index " << i;
  }
}

TEST(ThreadPoolTest, ParallelForFromOwnTaskThrows) {
  bool threw = false;
  {
    ThreadPool pool(2);
    pool.submit([&pool, &threw] {
      try {
        pool.parallel_for(4, [](std::size_t, std::size_t) {});
      } catch (const std::logic_error&) {
        threw = true;
      }
    });
  }  // Joining the workers makes the write to threw visible here.
  EXPECT_TRUE(threw);
}

}  // namespace
}  // namespace llm
