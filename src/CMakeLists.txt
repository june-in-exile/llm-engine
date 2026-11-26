add_library(llm_engine
  matmul.cpp
  tensor.cpp
  version.cpp
)
add_library(llm::engine ALIAS llm_engine)

target_include_directories(llm_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_definitions(llm_engine PRIVATE LLM_VERSION="${PROJECT_VERSION}")
target_link_libraries(llm_engine PRIVATE llm_warnings)
