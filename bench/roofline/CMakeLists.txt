add_executable(llm_roofline
  bandwidth.cpp
  fma_peak.cpp
  inner_loop.cpp
)
target_link_libraries(llm_roofline PRIVATE llm::engine llm_warnings benchmark::benchmark_main)
