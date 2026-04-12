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

    Unit Tests for Adjoint Computation on Feed-Forward Systems
*/
#include "vinculum/derivative_system.h"

#include <cmath>

#include <gtest/gtest.h>

using namespace vinculum;

TEST(AdjointFeedforwardTest, ScalarChainTwoDisc) {
    // D1: input x(1), output y(1). dy/dx = 3.0
    // D2: input y(1), output f(1). df/dy = 2.0
    // Total: df/dx = 2.0 * 3.0 = 6.0
    System sys;
    sys.add_discipline("D1", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D2", {{"y", 1}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");
    sys.setup();

    // dy/dx = 3.0
    SparseMat dy_dx(1, 1);
    dy_dx.insert(0, 0) = 3.0;
    dy_dx.makeCompressed();
    sys.set_partial("D1", "y", "x", dy_dx);

    // df/dy = 2.0
    SparseMat df_dy(1, 1);
    df_dy.insert(0, 0) = 2.0;
    df_dy.makeCompressed();
    sys.set_partial("D2", "f", "y", df_dy);

    auto result = sys.compute_totals("D2", "f", "D1", "x");
    EXPECT_EQ(result.rows(), 1);
    EXPECT_EQ(result.cols(), 1);
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(AdjointFeedforwardTest, ScalarChainThreeDisc) {
    // D1: x -> y, dy/dx = 2.0
    // D2: y -> z, dz/dy = 3.0
    // D3: z -> f, df/dz = 4.0
    // Total: df/dx = 4 * 3 * 2 = 24
    System sys;
    sys.add_discipline("D1", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D2", {{"y", 1}}, {{"z", 1}});
    sys.add_discipline("D3", {{"z", 1}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.connect("D2", "z", "D3", "z");
    sys.add_design_variable("D1", "x");
    sys.add_response("D3", "f");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };

    sys.set_partial("D1", "y", "x", make_scalar(2.0));
    sys.set_partial("D2", "z", "y", make_scalar(3.0));
    sys.set_partial("D3", "f", "z", make_scalar(4.0));

    auto result = sys.compute_totals("D3", "f", "D1", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 24.0);
}

TEST(AdjointFeedforwardTest, VectorChain) {
    // D1: x(2) -> y(3), dy/dx is 3x2
    // D2: y(3) -> f(1), df/dy is 1x3
    // Total: df/dx = (1x3)(3x2) = 1x2
    System sys;
    sys.add_discipline("D1", {{"x", 2}}, {{"y", 3}});
    sys.add_discipline("D2", {{"y", 3}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");
    sys.setup();

    // dy/dx: 3x2 dense
    DenseMat dy_dx_d(3, 2);
    dy_dx_d << 1, 2, 3, 4, 5, 6;
    SparseMat dy_dx = dy_dx_d.sparseView();
    sys.set_partial("D1", "y", "x", dy_dx);

    // df/dy: 1x3 dense
    DenseMat df_dy_d(1, 3);
    df_dy_d << 1, 0.5, 0.25;
    SparseMat df_dy = df_dy_d.sparseView();
    sys.set_partial("D2", "f", "y", df_dy);

    auto result = sys.compute_totals("D2", "f", "D1", "x");

    // Expected: df/dx = df/dy * dy/dx
    DenseMat expected = df_dy_d * dy_dx_d;
    EXPECT_EQ(result.rows(), 1);
    EXPECT_EQ(result.cols(), 2);
    EXPECT_NEAR(result(0, 0), expected(0, 0), 1e-12);
    EXPECT_NEAR(result(0, 1), expected(0, 1), 1e-12);
}

TEST(AdjointFeedforwardTest, Diamond) {
    // A: x(1) -> y(1), dy/dx = 2.0
    // B: y(1) -> z1(1), dz1/dy = 3.0
    // C: y(1) -> z2(1), dz2/dy = 4.0
    // D: z1(1), z2(1) -> f(1), df/dz1 = 1.0, df/dz2 = 1.0
    // Total: df/dx = df/dz1 * dz1/dy * dy/dx
    //              + df/dz2 * dz2/dy * dy/dx
    //       = (1*3*2) + (1*4*2) = 6 + 8 = 14
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("B", {{"y", 1}}, {{"z1", 1}});
    sys.add_discipline("C", {{"y", 1}}, {{"z2", 1}});
    sys.add_discipline("D", {{"z1", 1}, {"z2", 1}}, {{"f", 1}});
    sys.connect("A", "y", "B", "y");
    sys.connect("A", "y", "C", "y");
    sys.connect("B", "z1", "D", "z1");
    sys.connect("C", "z2", "D", "z2");
    sys.add_design_variable("A", "x");
    sys.add_response("D", "f");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };

    sys.set_partial("A", "y", "x", make_scalar(2.0));
    sys.set_partial("B", "z1", "y", make_scalar(3.0));
    sys.set_partial("C", "z2", "y", make_scalar(4.0));
    sys.set_partial("D", "f", "z1", make_scalar(1.0));
    sys.set_partial("D", "f", "z2", make_scalar(1.0));

    auto result = sys.compute_totals("D", "f", "A", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 14.0);
}

TEST(AdjointFeedforwardTest, MultipleDesignVars) {
    // D: inputs x(1), y(1), output f(1)
    // df/dx = 3.0, df/dy = 5.0
    System sys;
    sys.add_discipline("D", {{"x", 1}, {"y", 1}}, {{"f", 1}});
    sys.add_design_variable("D", "x");
    sys.add_design_variable("D", "y");
    sys.add_response("D", "f");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };

    sys.set_partial("D", "f", "x", make_scalar(3.0));
    sys.set_partial("D", "f", "y", make_scalar(5.0));

    auto result_x = sys.compute_totals("D", "f", "D", "x");
    auto result_y = sys.compute_totals("D", "f", "D", "y");
    EXPECT_DOUBLE_EQ(result_x(0, 0), 3.0);
    EXPECT_DOUBLE_EQ(result_y(0, 0), 5.0);
}

TEST(AdjointFeedforwardTest, TripletOverload) {
    // Same as ScalarChainTwoDisc but using triplet API
    System sys;
    sys.add_discipline("D1", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D2", {{"y", 1}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");
    sys.setup();

    sys.set_partial("D1", "y", "x", 1, 1, {0}, {0}, {3.0});
    sys.set_partial("D2", "f", "y", 1, 1, {0}, {0}, {2.0});

    auto result = sys.compute_totals("D2", "f", "D1", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(AdjointFeedforwardTest, CallbackWithUpstreamRouting) {
    // U -> D1 (callback) -> D2
    // Tests adjoint callback routing contribution to upstream output
    System sys;
    sys.add_discipline("U", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D1", {{"y", 1}}, {{"z", 1}});
    sys.add_discipline("D2", {{"z", 1}}, {{"f", 1}});
    sys.connect("U", "y", "D1", "y");
    sys.connect("D1", "z", "D2", "z");
    sys.add_design_variable("U", "x");
    sys.add_response("D2", "f");
    sys.setup();

    // dy/dx = 2
    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };
    sys.set_partial("U", "y", "x", make_scalar(2.0));

    // D1: dz/dy = 3.0. Callback: J^T * seed = 3 * seed
    // Input y is connected from U.y, so contribution routes upstream
    sys.set_adjoint_solver(
        "D1", [](const DenseVec& seed) -> DenseVec {
            return 3.0 * seed;
        });

    // df/dz = 4
    sys.set_partial("D2", "f", "z", make_scalar(4.0));

    auto result = sys.compute_totals("D2", "f", "U", "x");
    // df/dx = 4 * 3 * 2 = 24
    EXPECT_DOUBLE_EQ(result(0, 0), 24.0);
}

TEST(AdjointFeedforwardTest, CallbackMultiInputSameSource) {
    // D1 has two inputs both connected from the same upstream output.
    // The callback routes contributions to the same upstream seed twice,
    // testing the s += path in callback routing.
    //
    // U: x → y (dy/dx = 1)
    // D1: [y1, y2] → z (callback: J^T*seed = [2*s, 3*s])
    // D2: z → f (df/dz = 1)
    System sys;
    sys.add_discipline("U", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D1", {{"y1", 1}, {"y2", 1}}, {{"z", 1}});
    sys.add_discipline("D2", {{"z", 1}}, {{"f", 1}});
    sys.connect("U", "y", "D1", "y1");
    sys.connect("U", "y", "D1", "y2");
    sys.connect("D1", "z", "D2", "z");
    sys.add_design_variable("U", "x");
    sys.add_response("D2", "f");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };
    sys.set_partial("U", "y", "x", make_scalar(1.0));

    // Callback: input size = 2 (y1 + y2), output size = 1 (z)
    // J = [[2], [3]] so J^T * seed = [2*s, 3*s]
    sys.set_adjoint_solver(
        "D1", [](const DenseVec& seed) -> DenseVec {
            DenseVec result(2);
            result(0) = 2.0 * seed(0);
            result(1) = 3.0 * seed(0);
            return result;
        });

    sys.set_partial("D2", "f", "z", make_scalar(1.0));

    auto result = sys.compute_totals("D2", "f", "U", "x");
    // df/dx = (2 + 3) * 1 = 5
    EXPECT_DOUBLE_EQ(result(0, 0), 5.0);
}

TEST(AdjointFeedforwardTest, MultiOutputPartialSkip) {
    // A has two outputs y1, y2 but only y1 is connected downstream.
    // Tests that outputs with no seed are skipped.
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y1", 1}, {"y2", 1}});
    sys.add_discipline("B", {{"y1", 1}}, {{"f", 1}});
    sys.connect("A", "y1", "B", "y1");
    sys.add_design_variable("A", "x");
    sys.add_response("B", "f");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };
    sys.set_partial("A", "y1", "x", make_scalar(3.0));
    sys.set_partial("B", "f", "y1", make_scalar(2.0));

    auto result = sys.compute_totals("B", "f", "A", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(AdjointFeedforwardTest, IrrelevantDisciplineSkipped) {
    // A -> B plus standalone discipline C (not on path).
    // Tests that irrelevant super-nodes are skipped in sweep.
    System sys;
    sys.add_discipline("A", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("B", {{"y", 1}}, {{"f", 1}});
    sys.add_discipline("C", {{"a", 1}}, {{"b", 1}});
    sys.connect("A", "y", "B", "y");
    sys.add_design_variable("A", "x");
    sys.add_response("B", "f");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };
    sys.set_partial("A", "y", "x", make_scalar(3.0));
    sys.set_partial("B", "f", "y", make_scalar(2.0));

    auto result = sys.compute_totals("B", "f", "A", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(AdjointFeedforwardTest, ComputeTotalsForResponse) {
    // D1: x(1) -> y(1), dy/dx = 3.0
    // D2: y(1), z(1) -> f(1), df/dy = 2.0, df/dz = 4.0
    // desvars: x and z
    // df/dx = 2*3 = 6, df/dz = 4
    System sys;
    sys.add_discipline("D1", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D2", {{"y", 1}, {"z", 1}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_design_variable("D2", "z");
    sys.add_response("D2", "f");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };

    sys.set_partial("D1", "y", "x", make_scalar(3.0));
    sys.set_partial("D2", "f", "y", make_scalar(2.0));
    sys.set_partial("D2", "f", "z", make_scalar(4.0));

    auto result =
        sys.compute_totals_for_response("D2", "f");

    auto it_x = result.find({"D1", "x"});
    auto it_z = result.find({"D2", "z"});
    ASSERT_NE(it_x, result.end());
    ASSERT_NE(it_z, result.end());
    EXPECT_DOUBLE_EQ(it_x->second(0, 0), 6.0);
    EXPECT_DOUBLE_EQ(it_z->second(0, 0), 4.0);
}
