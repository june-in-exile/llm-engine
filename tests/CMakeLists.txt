add_executable(llm_tests
  matmul_test.cpp
  tensor_test.cpp
  thread_pool_test.cpp
  version_test.cpp
)
target_link_libraries(llm_tests PRIVATE llm::engine llm_warnings GTest::gtest_main)

include(GoogleTest)
# A deadlocked thread test would otherwise hang until CTest's default 1500 s timeout.
gtest_discover_tests(llm_tests PROPERTIES TIMEOUT 60)
