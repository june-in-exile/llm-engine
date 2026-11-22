#pragma once

#include <string_view>

namespace llm {

// Engine version as "MAJOR.MINOR.PATCH", taken from the CMake project version.
std::string_view version() noexcept;

}  // namespace llm
