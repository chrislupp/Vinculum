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

    Unit Tests for Forward Computation on Feed-Forward Systems
*/
#include "vinculum/derivative_system.h"

#include <cmath>

#include <gtest/gtest.h>

using namespace vinculum;

TEST(ForwardFeedforwardTest, ScalarChainTwoDisc) {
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

    auto result = sys.compute_totals_forward("D2", "f", "D1", "x");
    EXPECT_EQ(result.rows(), 1);
    EXPECT_EQ(result.cols(), 1);
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(ForwardFeedforwardTest, ScalarChainThreeDisc) {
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

    auto result = sys.compute_totals_forward("D3", "f", "D1", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 24.0);
}

TEST(ForwardFeedforwardTest, VectorChain) {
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

    auto result = sys.compute_totals_forward("D2", "f", "D1", "x");

    // Expected: df/dx = df/dy * dy/dx
    DenseMat expected = df_dy_d * dy_dx_d;
    EXPECT_EQ(result.rows(), 1);
    EXPECT_EQ(result.cols(), 2);
    EXPECT_NEAR(result(0, 0), expected(0, 0), 1e-12);
    EXPECT_NEAR(result(0, 1), expected(0, 1), 1e-12);
}

TEST(ForwardFeedforwardTest, Diamond) {
    // A: x(1) -> y(1), dy/dx = 2.0
    // B: y(1) -> z1(1), dz1/dy = 3.0
    // C: y(1) -> z2(1), dz2/dy = 4.0
    // D: z1(1), z2(1) -> f(1), df/dz1 = 1.0, df/dz2 = 1.0
    // Total: df/dx = (1*3*2) + (1*4*2) = 14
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

    auto result = sys.compute_totals_forward("D", "f", "A", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 14.0);
}

TEST(ForwardFeedforwardTest, MultipleDesignVars) {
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

    auto result_x =
        sys.compute_totals_forward("D", "f", "D", "x");
    auto result_y =
        sys.compute_totals_forward("D", "f", "D", "y");
    EXPECT_DOUBLE_EQ(result_x(0, 0), 3.0);
    EXPECT_DOUBLE_EQ(result_y(0, 0), 5.0);
}

TEST(ForwardFeedforwardTest, TripletOverload) {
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

    auto result = sys.compute_totals_forward("D2", "f", "D1", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(ForwardFeedforwardTest, ComputeTotalsForDesignVar) {
    // D1: x(1) -> y(1), dy/dx = 3.0
    // D2: y(1) -> f1(1), f2(1). df1/dy = 2.0, df2/dy = 4.0
    // desvars: x.  responses: f1 and f2
    // df1/dx = 2*3 = 6, df2/dx = 4*3 = 12
    System sys;
    sys.add_discipline("D1", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D2", {{"y", 1}}, {{"f1", 1}, {"f2", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f1");
    sys.add_response("D2", "f2");
    sys.setup();

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };

    sys.set_partial("D1", "y", "x", make_scalar(3.0));
    sys.set_partial("D2", "f1", "y", make_scalar(2.0));
    sys.set_partial("D2", "f2", "y", make_scalar(4.0));

    auto result = sys.compute_totals_for_design_var("D1", "x");

    auto it_f1 = result.find({"D2", "f1"});
    auto it_f2 = result.find({"D2", "f2"});
    ASSERT_NE(it_f1, result.end());
    ASSERT_NE(it_f2, result.end());
    EXPECT_DOUBLE_EQ(it_f1->second(0, 0), 6.0);
    EXPECT_DOUBLE_EQ(it_f2->second(0, 0), 12.0);
}

TEST(ForwardFeedforwardTest, MissingPartialSkipped) {
    // A has two outputs y1, y2. Only dy1/dx is set, not dy2/dx.
    // Tests that missing partials are skipped in forward propagation,
    // and outputs with no seed are skipped in adjoint.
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
    // dy2/dx intentionally NOT set
    sys.set_partial("B", "f", "y1", make_scalar(2.0));

    auto result = sys.compute_totals_forward("B", "f", "A", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(ForwardFeedforwardTest, IrrelevantDisciplineSkipped) {
    // A -> B plus standalone discipline C (not on path).
    // Tests that irrelevant super-nodes are skipped in forward sweep.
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

    auto result = sys.compute_totals_forward("B", "f", "A", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(ForwardFeedforwardTest, CallbackWithDownstreamRouting) {
    // U -> D1 (callback) -> D2
    // Tests forward callback routing tangent downstream
    System sys;
    sys.add_discipline("U", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D1", {{"y", 1}}, {{"z", 1}});
    sys.add_discipline("D2", {{"z", 1}}, {{"f", 1}});
    sys.connect("U", "y", "D1", "y");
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
    sys.set_partial("U", "y", "x", make_scalar(2.0));

    // D1 callback: J * tangent = 3 * tangent
    sys.set_forward_solver(
        "D1", [](const DenseVec& tangent) -> DenseVec {
            return 3.0 * tangent;
        });

    sys.set_partial("D2", "f", "z", make_scalar(4.0));

    auto result = sys.compute_totals_forward("D2", "f", "U", "x");
    // df/dx = 4 * 3 * 2 = 24
    EXPECT_DOUBLE_EQ(result(0, 0), 24.0);
}

TEST(ForwardFeedforwardTest, AgreesWithAdjoint) {
    // Diamond topology: verify forward and adjoint give the same
    // result
    System sys;
    sys.add_discipline("A", {{"x", 2}}, {{"y", 3}});
    sys.add_discipline("B", {{"y", 3}}, {{"z1", 1}});
    sys.add_discipline("C", {{"y", 3}}, {{"z2", 1}});
    sys.add_discipline("D", {{"z1", 1}, {"z2", 1}}, {{"f", 1}});
    sys.connect("A", "y", "B", "y");
    sys.connect("A", "y", "C", "y");
    sys.connect("B", "z1", "D", "z1");
    sys.connect("C", "z2", "D", "z2");
    sys.add_design_variable("A", "x");
    sys.add_response("D", "f");
    sys.setup();

    DenseMat dy_dx(3, 2);
    dy_dx << 1, 2, 3, 4, 5, 6;
    sys.set_partial("A", "y", "x", dy_dx.sparseView());

    DenseMat dz1_dy(1, 3);
    dz1_dy << 0.5, 1.0, 1.5;
    sys.set_partial("B", "z1", "y", dz1_dy.sparseView());

    DenseMat dz2_dy(1, 3);
    dz2_dy << 2.0, 0.5, 0.25;
    sys.set_partial("C", "z2", "y", dz2_dy.sparseView());

    auto make_scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };
    sys.set_partial("D", "f", "z1", make_scalar(1.0));
    sys.set_partial("D", "f", "z2", make_scalar(1.0));

    auto adjoint_result = sys.compute_totals("D", "f", "A", "x");
    auto forward_result =
        sys.compute_totals_forward("D", "f", "A", "x");

    EXPECT_EQ(adjoint_result.rows(), forward_result.rows());
    EXPECT_EQ(adjoint_result.cols(), forward_result.cols());
    for (int i = 0; i < adjoint_result.rows(); ++i) {
        for (int j = 0; j < adjoint_result.cols(); ++j) {
            EXPECT_NEAR(adjoint_result(i, j), forward_result(i, j),
                        1e-12);
        }
    }
}
