/*
    Project Vinculum
    Version 0.1.0

    Copyright 2026, Christopher A. Lupp

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    Distribution A: This work has been cleared for public release,
    distribution unlimited, case number: AFRL-2026-XXXX.

    The views expressed are those of the authors and do not reflect the
    official guidance or position of the United States Government, the
    Department of Defense or of the United States Air Force.

    This work was created completely outside the author's government
    employment.

    Unit Tests for System API and Error Handling
*/
#include "vinculum/derivative_system.h"
#include "vinculum/types.h"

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

TEST(SystemTest, ConnectedInputAsDesignVariableThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("B", {{"y", 1}}, {{"z", 1}});
    sys.connect("A", "y", "B", "y");
    sys.add_design_variable("B", "y");  // B.y is driven by A.y
    sys.add_response("B", "z");

    EXPECT_THROW(sys.setup(), std::runtime_error);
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

TEST(SystemTest, InvalidTargetInputConnectionThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("B", {{"y", 1}}, {{"z", 1}});
    sys.connect("A", "y", "B", "NONEXISTENT");
    EXPECT_THROW(sys.setup(), std::runtime_error);
}

TEST(SystemTest, TripletLengthMismatchThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();

    // row_indices has 2 elements, col_indices has 1
    EXPECT_THROW(
        sys.set_partial("A", "y", "x", 1, 1, {0, 0}, {0}, {1.0}),
        std::runtime_error);
}

TEST(SystemTest, ComputeTotalsForResponseBeforeSetupThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");

    EXPECT_THROW(sys.compute_totals_for_response("A", "y"),
                 std::runtime_error);
}

TEST(SystemTest, ComputeTotalsForwardBeforeSetupThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");

    EXPECT_THROW(sys.compute_totals_forward("A", "y", "A", "x"),
                 std::runtime_error);
}

TEST(SystemTest, ComputeTotalsForDesignVarBeforeSetupThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");

    EXPECT_THROW(sys.compute_totals_for_design_var("A", "x"),
                 std::runtime_error);
}

TEST(SystemTest, UnknownDisciplineThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();

    EXPECT_THROW(sys.compute_totals("BADDISC", "y", "A", "x"),
                 std::runtime_error);
}

TEST(SystemTest, UnknownOutputVariableThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();

    EXPECT_THROW(sys.compute_totals("A", "BADVAR", "A", "x"),
                 std::runtime_error);
}

TEST(SystemTest, UnknownInputVariableThrows) {
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "y");
    sys.setup();

    EXPECT_THROW(sys.compute_totals("A", "y", "A", "BADVAR"),
                 std::runtime_error);
}

TEST(SystemTest, NonDesignVarReturnsZero) {
    // Query a non-design-variable input: should return zeros
    System sys;
    sys.add_discipline("A", {{"x", 1}, {"y", 1}}, {{"f", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "f");
    sys.setup();

    SparseMat m(1, 1);
    m.insert(0, 0) = 3.0;
    m.makeCompressed();
    sys.set_partial("A", "f", "x", m);

    // y is NOT a design variable, so compute_totals returns zero
    auto result = sys.compute_totals("A", "f", "A", "y");
    EXPECT_DOUBLE_EQ(result(0, 0), 0.0);

    // Same for forward mode
    auto fwd_result = sys.compute_totals_forward("A", "f", "A", "y");
    EXPECT_DOUBLE_EQ(fwd_result(0, 0), 0.0);
}

TEST(SystemTest, NonResponseForwardReturnsZero) {
    // Query an output that is not a registered response: should return
    // zeros in forward mode.
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"f", 1}, {"g", 1}});
    sys.add_design_variable("A", "x");
    sys.add_response("A", "f");  // Only f, not g
    sys.setup();

    SparseMat m(1, 1);
    m.insert(0, 0) = 3.0;
    m.makeCompressed();
    sys.set_partial("A", "f", "x", m);

    auto result = sys.compute_totals_forward("A", "g", "A", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 0.0);
}

TEST(SystemTest, PartialKeyEquality) {
    // Exercise PartialKey::operator==
    PartialKey a{.out_var_id = 1, .in_var_id = 2};
    PartialKey b{.out_var_id = 1, .in_var_id = 2};
    PartialKey c{.out_var_id = 1, .in_var_id = 3};
    PartialKey d{.out_var_id = 2, .in_var_id = 2};

    EXPECT_TRUE(a == b);
    EXPECT_FALSE(a == c);
    EXPECT_FALSE(a == d);
}
