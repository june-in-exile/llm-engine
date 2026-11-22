add_executable(llm_tests
  version_test.cpp
)
target_link_libraries(llm_tests PRIVATE llm::engine llm_warnings GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(llm_tests)
