add_executable(llm_bench
  matmul_bench.cpp
  version_bench.cpp
)
target_link_libraries(llm_bench PRIVATE llm::engine llm_warnings benchmark::benchmark_main)
