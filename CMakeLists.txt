cmake_minimum_required(VERSION 3.25)
project(llm_engine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(LLM_BUILD_TESTS "Build unit tests" ON)
option(LLM_BUILD_BENCH "Build benchmarks" ON)
set(LLM_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. 'address,undefined' or 'thread'")

# Sanitizers apply to every target, third-party ones included:
# TSan in particular reports false positives on uninstrumented code.
if(LLM_SANITIZE)
  add_compile_options(-fsanitize=${LLM_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${LLM_SANITIZE})
endif()

# Warnings apply to our own targets only.
add_library(llm_warnings INTERFACE)
target_compile_options(llm_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow)

include(cmake/Dependencies.cmake)

add_subdirectory(src)

if(LLM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(LLM_BUILD_BENCH)
  add_subdirectory(bench)
endif()
