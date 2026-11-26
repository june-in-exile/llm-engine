add_executable(llm_tests
  matmul_test.cpp
  tensor_test.cpp
  version_test.cpp
)
target_link_libraries(llm_tests PRIVATE llm::engine llm_warnings GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(llm_tests)
