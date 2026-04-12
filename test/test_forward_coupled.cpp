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

    Unit Tests for Forward Computation on Coupled Systems
*/
#include "vinculum/derivative_system.h"

#include <cmath>

#include <gtest/gtest.h>

using namespace vinculum;

namespace {

SparseMat make_scalar(double v) {
    SparseMat m(1, 1);
    m.insert(0, 0) = v;
    m.makeCompressed();
    return m;
}

}  // namespace

TEST(ForwardCoupledTest, SellarLike) {
    // Two coupled disciplines:
    //   D1: inputs x(1), y2(1) -> output y1(1)
    //   D2: inputs y1(1)       -> output y2(1)
    // Objective disc:
    //   Obj: inputs y1(1), y2(1) -> output f(1)
    //
    // Partials:
    //   dy1/dx  = 1.0
    //   dy1/dy2 = 0.5
    //   dy2/dy1 = 0.3
    //   df/dy1  = 1.0
    //   df/dy2  = 1.0
    //
    // Expected: df/dx = 1.3 / 0.85

    System sys;
    sys.add_discipline("D1", {{"x", 1}, {"y2", 1}}, {{"y1", 1}});
    sys.add_discipline("D2", {{"y1", 1}}, {{"y2", 1}});
    sys.add_discipline("Obj", {{"y1", 1}, {"y2", 1}}, {{"f", 1}});
    sys.connect("D1", "y1", "D2", "y1");
    sys.connect("D2", "y2", "D1", "y2");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");
    sys.add_design_variable("D1", "x");
    sys.add_response("Obj", "f");
    sys.setup();

    sys.set_partial("D1", "y1", "x", make_scalar(1.0));
    sys.set_partial("D1", "y1", "y2", make_scalar(0.5));
    sys.set_partial("D2", "y2", "y1", make_scalar(0.3));
    sys.set_partial("Obj", "f", "y1", make_scalar(1.0));
    sys.set_partial("Obj", "f", "y2", make_scalar(1.0));

    auto result = sys.compute_totals_forward("Obj", "f", "D1", "x");

    double expected = 1.3 / 0.85;
    EXPECT_NEAR(result(0, 0), expected, 1e-12);
}

TEST(ForwardCoupledTest, TwoCoupledWithExternalChain) {
    // Source: x -> D1 <-> D2 -> Obj
    System sys;
    sys.add_discipline("Src", {{"x", 1}}, {{"xo", 1}});
    sys.add_discipline("D1", {{"xo", 1}, {"y2", 1}},
                       {{"y1", 1}});
    sys.add_discipline("D2", {{"y1", 1}}, {{"y2", 1}});
    sys.add_discipline("Obj", {{"y1", 1}, {"y2", 1}},
                       {{"f", 1}});
    sys.connect("Src", "xo", "D1", "xo");
    sys.connect("D1", "y1", "D2", "y1");
    sys.connect("D2", "y2", "D1", "y2");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");
    sys.add_design_variable("Src", "x");
    sys.add_response("Obj", "f");
    sys.setup();

    sys.set_partial("Src", "xo", "x", make_scalar(1.0));
    sys.set_partial("D1", "y1", "xo", make_scalar(1.0));
    sys.set_partial("D1", "y1", "y2", make_scalar(0.5));
    sys.set_partial("D2", "y2", "y1", make_scalar(0.3));
    sys.set_partial("Obj", "f", "y1", make_scalar(1.0));
    sys.set_partial("Obj", "f", "y2", make_scalar(1.0));

    auto result =
        sys.compute_totals_forward("Obj", "f", "Src", "x");

    double expected = 1.3 / 0.85;
    EXPECT_NEAR(result(0, 0), expected, 1e-12);
}

TEST(ForwardCoupledTest, VectorCoupled) {
    // D1: inputs x(2), y2(1) -> output y1(2)
    // D2: inputs y1(2) -> output y2(1)
    // Obj: inputs y1(2), y2(1) -> output f(1)
    System sys;
    sys.add_discipline("D1", {{"x", 2}, {"y2", 1}}, {{"y1", 2}});
    sys.add_discipline("D2", {{"y1", 2}}, {{"y2", 1}});
    sys.add_discipline("Obj", {{"y1", 2}, {"y2", 1}},
                       {{"f", 1}});
    sys.connect("D1", "y1", "D2", "y1");
    sys.connect("D2", "y2", "D1", "y2");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");
    sys.add_design_variable("D1", "x");
    sys.add_response("Obj", "f");
    sys.setup();

    // dy1/dx: 2x2
    DenseMat dy1_dx(2, 2);
    dy1_dx << 1, 0, 0, 2;
    sys.set_partial("D1", "y1", "x", dy1_dx.sparseView());

    // dy1/dy2: 2x1
    DenseMat dy1_dy2(2, 1);
    dy1_dy2 << 0.5, 0.3;
    sys.set_partial("D1", "y1", "y2", dy1_dy2.sparseView());

    // dy2/dy1: 1x2
    DenseMat dy2_dy1(1, 2);
    dy2_dy1 << 0.1, 0.2;
    sys.set_partial("D2", "y2", "y1", dy2_dy1.sparseView());

    // Obj partials
    DenseMat df_dy1(1, 2);
    df_dy1 << 1, 1;
    sys.set_partial("Obj", "f", "y1", df_dy1.sparseView());
    sys.set_partial("Obj", "f", "y2", make_scalar(1.0));

    auto forward_result =
        sys.compute_totals_forward("Obj", "f", "D1", "x");

    // Cross-validate against adjoint
    auto adjoint_result = sys.compute_totals("Obj", "f", "D1", "x");

    EXPECT_EQ(forward_result.rows(), 1);
    EXPECT_EQ(forward_result.cols(), 2);
    EXPECT_NEAR(forward_result(0, 0), adjoint_result(0, 0), 1e-10);
    EXPECT_NEAR(forward_result(0, 1), adjoint_result(0, 1), 1e-10);
}

TEST(ForwardCoupledTest, ForwardCallback) {
    // Same as ScalarChainTwoDisc but D1 uses a forward callback
    System sys;
    sys.add_discipline("D1", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D2", {{"y", 1}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");
    sys.setup();

    // D1: dy/dx = 3.0. The callback implements J * tangent.
    // callback(tangent) = 3.0 * tangent
    sys.set_forward_solver(
        "D1", [](const DenseVec& tangent) -> DenseVec {
            return 3.0 * tangent;
        });

    // D2 still uses partials
    sys.set_partial("D2", "f", "y", make_scalar(2.0));

    auto result = sys.compute_totals_forward("D2", "f", "D1", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}

TEST(ForwardCoupledTest, CoupledWithSparsePartials) {
    // Coupled group with missing partials and an external input
    // without tangent. Tests multiple forward coupled code paths:
    // - Missing partial in dF/du assembly (continue)
    // - External input without tangent (continue)
    // - External input with tangent but missing partial (continue)
    //
    // U: w → z   (dz/dw = 1)
    // D1: inputs [x, z_in, y2_in], outputs [y1, q]
    //     Partials: dy1/dx = 1, dy1/dy2_in = 0.5
    //     (No dy1/dz_in, no dq/* partials)
    // D2: inputs [y1_in], outputs [y2]
    //     Partials: dy2/dy1_in = 0.3
    // Obj: y1, y2 → f (df/dy1 = 1, df/dy2 = 1)
    System sys;
    sys.add_discipline("U", {{"w", 1}}, {{"z", 1}});
    sys.add_discipline("D1", {{"x", 1}, {"z_in", 1}, {"y2_in", 1}},
                       {{"y1", 1}, {"q", 1}});
    sys.add_discipline("D2", {{"y1_in", 1}}, {{"y2", 1}});
    sys.add_discipline("Obj", {{"y1", 1}, {"y2", 1}}, {{"f", 1}});
    sys.connect("U", "z", "D1", "z_in");
    sys.connect("D1", "y1", "D2", "y1_in");
    sys.connect("D2", "y2", "D1", "y2_in");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");
    sys.add_design_variable("D1", "x");
    sys.add_design_variable("U", "w");
    sys.add_response("Obj", "f");
    sys.setup();

    sys.set_partial("U", "z", "w", make_scalar(1.0));
    sys.set_partial("D1", "y1", "x", make_scalar(1.0));
    sys.set_partial("D1", "y1", "y2_in", make_scalar(0.5));
    sys.set_partial("D2", "y2", "y1_in", make_scalar(0.3));
    sys.set_partial("Obj", "f", "y1", make_scalar(1.0));
    sys.set_partial("Obj", "f", "y2", make_scalar(1.0));

    // Forward from D1.x: z_in has no tangent (from U path)
    // Hits: no-tangent-at-external-input continue
    auto fwd_x = sys.compute_totals_forward("Obj", "f", "D1", "x");
    EXPECT_NEAR(fwd_x(0, 0), 1.3 / 0.85, 1e-12);

    // Forward from U.w: tangent reaches z_in via U, but no
    // dy1/dz_in partial set → hits missing-partial continue in RHS
    auto fwd_w = sys.compute_totals_forward("Obj", "f", "U", "w");
    EXPECT_DOUBLE_EQ(fwd_w(0, 0), 0.0);

    // Cross-validate: adjoint should also give same results
    auto adj_x = sys.compute_totals("Obj", "f", "D1", "x");
    auto adj_w = sys.compute_totals("Obj", "f", "U", "w");
    EXPECT_NEAR(adj_x(0, 0), fwd_x(0, 0), 1e-12);
    EXPECT_NEAR(adj_w(0, 0), fwd_w(0, 0), 1e-12);
}

TEST(ForwardCoupledTest, AgreesWithAdjoint) {
    // Sellar-like coupled problem: verify forward and adjoint give
    // the same result
    System sys;
    sys.add_discipline("D1", {{"x", 1}, {"y2", 1}}, {{"y1", 1}});
    sys.add_discipline("D2", {{"y1", 1}}, {{"y2", 1}});
    sys.add_discipline("Obj", {{"y1", 1}, {"y2", 1}}, {{"f", 1}});
    sys.connect("D1", "y1", "D2", "y1");
    sys.connect("D2", "y2", "D1", "y2");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");
    sys.add_design_variable("D1", "x");
    sys.add_response("Obj", "f");
    sys.setup();

    sys.set_partial("D1", "y1", "x", make_scalar(1.0));
    sys.set_partial("D1", "y1", "y2", make_scalar(0.5));
    sys.set_partial("D2", "y2", "y1", make_scalar(0.3));
    sys.set_partial("Obj", "f", "y1", make_scalar(1.0));
    sys.set_partial("Obj", "f", "y2", make_scalar(1.0));

    auto adjoint_result = sys.compute_totals("Obj", "f", "D1", "x");
    auto forward_result =
        sys.compute_totals_forward("Obj", "f", "D1", "x");

    EXPECT_NEAR(adjoint_result(0, 0), forward_result(0, 0), 1e-12);
}
