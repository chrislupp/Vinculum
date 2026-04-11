#include "vinculum/system.h"

#include <gtest/gtest.h>

using namespace vinculum;

TEST(SystemTest, AddDisciplineAndSetup) {
    System sys;
    sys.add_discipline("A", {{"x", 2}}, {{"y", 3}});
    sys.add_discipline("B", {{"y", 3}}, {{"z", 1}});
    sys.connect("A", "y", "B", "y");
    sys.add_design_variable("A", "x");
    sys.add_response("B", "z");

    EXPECT_NO_THROW(sys.setup());
}

TEST(SystemTest, DuplicateDisciplineThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    EXPECT_THROW(
        sys.add_discipline("A", {{"x", 1}}, {{"y", 1}}),
        std::runtime_error);
}

TEST(SystemTest, InvalidConnectionThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("B", {{"y", 1}}, {{"z", 1}});
    sys.connect("A", "NONEXISTENT", "B", "y");
    EXPECT_THROW(sys.setup(), std::runtime_error);
}

TEST(SystemTest, SizeMismatchConnectionThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 2}});
    sys.add_discipline("B", {{"y", 3}}, {{"z", 1}});
    sys.connect("A", "y", "B", "y");
    sys.add_design_variable("A", "x");
    sys.add_response("B", "z");
    EXPECT_THROW(sys.setup(), std::runtime_error);
}

TEST(SystemTest, SetPartialBeforeSetupThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    SparseMat m(1, 1);
    m.insert(0, 0) = 1.0;
    m.makeCompressed();
    EXPECT_THROW(sys.set_partial("A", "y", "x", m),
                 std::runtime_error);
}

TEST(SystemTest, PartialDimensionMismatchThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 2}}, {{"y", 3}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();

    // Wrong size: should be 3x2, providing 2x2
    SparseMat m(2, 2);
    m.insert(0, 0) = 1.0;
    m.makeCompressed();
    EXPECT_THROW(sys.set_partial("A", "y", "x", m),
                 std::runtime_error);
}

TEST(SystemTest, DoubleSetupThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();
    EXPECT_THROW(sys.setup(), std::runtime_error);
}

TEST(SystemTest, ModifyAfterSetupThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();

    EXPECT_THROW(
        sys.add_discipline("B", {{"a", 1}}, {{"b", 1}}),
        std::runtime_error);
    EXPECT_THROW(sys.connect("A", "y", "A", "x"),
                 std::runtime_error);
    EXPECT_THROW(sys.add_design_variable("A", "x"),
                 std::runtime_error);
    EXPECT_THROW(sys.add_response("A", "y"),
                 std::runtime_error);
}

TEST(SystemTest, ComputeTotalsBeforeSetupThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");

    EXPECT_THROW(sys.compute_totals("A", "y", "A", "x"),
                 std::runtime_error);
}

TEST(SystemTest, ZeroPartialGivesZeroTotal) {
    // No partial set for the connection path -> zero total
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();

    // Don't set any partials
    auto result = sys.compute_totals("A", "y", "A", "x");
    EXPECT_EQ(result.rows(), 1);
    EXPECT_EQ(result.cols(), 1);
    EXPECT_DOUBLE_EQ(result(0, 0), 0.0);
}
