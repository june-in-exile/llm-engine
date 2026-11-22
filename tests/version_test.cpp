#include "llm/version.h"

#include <gtest/gtest.h>

TEST(Version, IsNotEmpty) { EXPECT_FALSE(llm::version().empty()); }
