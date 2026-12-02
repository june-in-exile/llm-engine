add_executable(llm_bench
  matmul_bench.cpp
  version_bench.cpp
)
target_link_libraries(llm_bench PRIVATE llm::engine llm_warnings benchmark::benchmark_main)

# Machine ceilings for the roofline analysis (docs/experiments/0005). The kernels use NEON.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  add_subdirectory(roofline)
endif()
