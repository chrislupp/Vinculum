#include "vinculum.h"

#include <gtest/gtest.h>

TEST(VinculumTest, VersionIsNotEmpty) {
    EXPECT_FALSE(vinculum::GetVersion().empty());
}

TEST(VinculumTest, AddPositive) {
    EXPECT_EQ(vinculum::Add(2, 3), 5);
}

TEST(VinculumTest, AddNegative) {
    EXPECT_EQ(vinculum::Add(-1, -2), -3);
}

TEST(VinculumTest, AddZero) {
    EXPECT_EQ(vinculum::Add(0, 0), 0);
}
