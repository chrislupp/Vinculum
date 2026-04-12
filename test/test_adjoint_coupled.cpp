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

    Unit Tests for Adjoint Computation on Coupled Systems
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

TEST(AdjointCoupledTest, SellarLike) {
    // Two coupled disciplines:
    //   D1: inputs x(1), y2(1) -> output y1(1)
    //   D2: inputs y1(1)       -> output y2(1)
    // Objective disc:
    //   Obj: inputs y1(1), y2(1) -> output f(1)
    //
    // Partials:
    //   dy1/dx  = 1.0
    //   dy1/dy2 = 0.5
    //   dy2/dy1 = 2.0
    //   df/dy1  = 1.0
    //   df/dy2  = 1.0
    //
    // Coupled system: u = [y1, y2]
    //   y1 = f1(x, y2)  =>  R1 = y1 - f1 = 0
    //   y2 = f2(y1)      =>  R2 = y2 - f2 = 0
    //
    // [dR/du] = I - [[0, dy1/dy2], [dy2/dy1, 0]]
    //         = [[1, -0.5], [-2, 1]]
    //
    // Adjoint: [dR/du]^T * λ = [df/dy1, df/dy2]^T = [1, 1]^T
    //   [[1, -2], [-0.5, 1]] * λ = [1, 1]^T
    //   det = 1*1 - (-2)*(-0.5) = 1 - 1 = 0... that's singular!
    //
    // Let's use dy2/dy1 = 0.3 instead to avoid singularity.
    //   [dR/du]^T = [[1, -0.3], [-0.5, 1]]
    //   det = 1 - 0.15 = 0.85
    //   λ = [dR/du]^{-T} * [1,1]^T
    //     = (1/0.85) * [[1, 0.3], [0.5, 1]] * [1,1]^T
    //     = (1/0.85) * [1.3, 1.5]
    //     = [1.3/0.85, 1.5/0.85]
    //
    // df/dx = λ_1 * dy1/dx = (1.3/0.85) * 1.0 = 1.3/0.85
    //       ≈ 1.529411764705882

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

    auto result = sys.compute_totals("Obj", "f", "D1", "x");

    double expected = 1.3 / 0.85;
    EXPECT_NEAR(result(0, 0), expected, 1e-12);
}

TEST(AdjointCoupledTest, TwoCoupledWithExternalChain) {
    // Source: x -> D1 <-> D2 -> Obj
    // Same as Sellar but x is a separate discipline upstream
    //
    // Src: input x(1), output xo(1). dxo/dx = 1.0 (identity)
    // D1:  input xo(1), y2(1) -> output y1(1)
    // D2:  input y1(1) -> output y2(1)
    // Obj: input y1(1), y2(1) -> output f(1)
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

    auto result = sys.compute_totals("Obj", "f", "Src", "x");

    // Same answer as pure Sellar: the upstream identity doesn't
    // change the derivative
    double expected = 1.3 / 0.85;
    EXPECT_NEAR(result(0, 0), expected, 1e-12);
}

TEST(AdjointCoupledTest, VectorCoupled) {
    // D1: inputs x(2), y2(1) -> output y1(2)
    // D2: inputs y1(2) -> output y2(1)
    //
    // dy1/dx  = [[1, 0], [0, 2]]  (2x2)
    // dy1/dy2 = [[0.5], [0.3]]    (2x1)
    // dy2/dy1 = [[0.1, 0.2]]      (1x2)
    //
    // [dR/du] for u = [y1(2), y2(1)] (total size 3):
    //   I(3x3) - [[0(2x2), dy1/dy2(2x1)],
    //             [dy2/dy1(1x2), 0(1x1)]]
    // = [[1, 0, -0.5],
    //    [0, 1, -0.3],
    //    [-0.1, -0.2, 1]]
    //
    // Seeds from Obj: psi = [1, 1, 1] (direct partials all 1)
    // is not right -- we need an Obj discipline.
    //
    // Let's add: Obj: y1(2), y2(1) -> f(1)
    //   df/dy1 = [1, 1] (1x2)
    //   df/dy2 = [1]    (1x1)
    //
    // RHS at SCC outputs: [df/dy1, df/dy2]^T = [1, 1, 1]^T
    //
    // [dR/du]^T = [[1, 0, -0.1],
    //              [0, 1, -0.2],
    //              [-0.5, -0.3, 1]]
    //
    // Solve [dR/du]^T * λ = [1, 1, 1]^T
    // λ1 = 1 + 0.1*λ3
    // λ2 = 1 + 0.2*λ3
    // -0.5*λ1 - 0.3*λ2 + λ3 = 1
    // -0.5*(1+0.1*λ3) - 0.3*(1+0.2*λ3) + λ3 = 1
    // -0.5 - 0.05*λ3 - 0.3 - 0.06*λ3 + λ3 = 1
    // -0.8 + 0.89*λ3 = 1
    // λ3 = 1.8/0.89
    // λ1 = 1 + 0.1*(1.8/0.89) = 1 + 0.18/0.89
    // λ2 = 1 + 0.2*(1.8/0.89) = 1 + 0.36/0.89
    //
    // df/dx = (dy1/dx)^T * λ_{y1}
    //       = [[1,0],[0,2]]^T * [λ1, λ2]
    //       = [λ1, 2*λ2]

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

    auto result = sys.compute_totals("Obj", "f", "D1", "x");

    // Compute expected values
    double lam3 = 1.8 / 0.89;
    double lam1 = 1.0 + 0.1 * lam3;
    double lam2 = 1.0 + 0.2 * lam3;
    double expected_0 = lam1;      // 1 * lam1
    double expected_1 = 2 * lam2;  // 2 * lam2

    EXPECT_EQ(result.rows(), 1);
    EXPECT_EQ(result.cols(), 2);
    EXPECT_NEAR(result(0, 0), expected_0, 1e-10);
    EXPECT_NEAR(result(0, 1), expected_1, 1e-10);
}

TEST(AdjointCoupledTest, CoupledSharedUpstreamOutput) {
    // Two SCC disciplines both receive from the same upstream output.
    // Tests that adjoint seeds accumulate (+=) at the shared upstream.
    //
    // U: x → y                    (dy/dx = 1)
    // D1: y_in, y2_in → y1       (dy1/dy_in = 1, dy1/dy2_in = 0.5)
    // D2: y_in, y1_in → y2       (dy2/dy_in = 1, dy2/dy1_in = 0.3)
    // Obj: y1, y2 → f            (df/dy1 = 1, df/dy2 = 1)
    // Coupling: D1.y1→D2.y1_in, D2.y2→D1.y2_in
    // Shared: U.y→D1.y_in, U.y→D2.y_in
    System sys;
    sys.add_discipline("U", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D1", {{"y_in", 1}, {"y2_in", 1}}, {{"y1", 1}});
    sys.add_discipline("D2", {{"y_in", 1}, {"y1_in", 1}}, {{"y2", 1}});
    sys.add_discipline("Obj", {{"y1", 1}, {"y2", 1}}, {{"f", 1}});
    sys.connect("U", "y", "D1", "y_in");
    sys.connect("U", "y", "D2", "y_in");
    sys.connect("D1", "y1", "D2", "y1_in");
    sys.connect("D2", "y2", "D1", "y2_in");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");
    sys.add_design_variable("U", "x");
    sys.add_response("Obj", "f");
    sys.setup();

    sys.set_partial("U", "y", "x", make_scalar(1.0));
    sys.set_partial("D1", "y1", "y_in", make_scalar(1.0));
    sys.set_partial("D1", "y1", "y2_in", make_scalar(0.5));
    sys.set_partial("D2", "y2", "y_in", make_scalar(1.0));
    sys.set_partial("D2", "y2", "y1_in", make_scalar(0.3));
    sys.set_partial("Obj", "f", "y1", make_scalar(1.0));
    sys.set_partial("Obj", "f", "y2", make_scalar(1.0));

    auto adj = sys.compute_totals("Obj", "f", "U", "x");
    auto fwd = sys.compute_totals_forward("Obj", "f", "U", "x");

    // Cross-validate adjoint vs forward
    EXPECT_NEAR(adj(0, 0), fwd(0, 0), 1e-12);
    // Expected: 2.8 / 0.85
    EXPECT_NEAR(adj(0, 0), 2.8 / 0.85, 1e-12);
}

TEST(AdjointCoupledTest, CoupledWithSparsePartials) {
    // Coupled group with missing partials: D1 has extra output q
    // with no partials, causing continue in dF/du assembly and
    // external propagation.
    //
    // D1: inputs [x, y2_in], outputs [y1, q]
    //     Partials: dy1/dx = 1, dy1/dy2_in = 0.5  (no dq/* partials)
    // D2: inputs [y1_in], outputs [y2]
    //     Partials: dy2/dy1_in = 0.3
    // Obj: y1, y2 → f (df/dy1 = 1, df/dy2 = 1)
    System sys;
    sys.add_discipline("D1", {{"x", 1}, {"y2_in", 1}},
                       {{"y1", 1}, {"q", 1}});
    sys.add_discipline("D2", {{"y1_in", 1}}, {{"y2", 1}});
    sys.add_discipline("Obj", {{"y1", 1}, {"y2", 1}}, {{"f", 1}});
    sys.connect("D1", "y1", "D2", "y1_in");
    sys.connect("D2", "y2", "D1", "y2_in");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");
    sys.add_design_variable("D1", "x");
    sys.add_response("Obj", "f");
    sys.setup();

    sys.set_partial("D1", "y1", "x", make_scalar(1.0));
    sys.set_partial("D1", "y1", "y2_in", make_scalar(0.5));
    sys.set_partial("D2", "y2", "y1_in", make_scalar(0.3));
    sys.set_partial("Obj", "f", "y1", make_scalar(1.0));
    sys.set_partial("Obj", "f", "y2", make_scalar(1.0));

    auto result = sys.compute_totals("Obj", "f", "D1", "x");

    // q has no partials, so it doesn't contribute. Result is
    // the same as the basic Sellar test: 1.3 / 0.85
    EXPECT_NEAR(result(0, 0), 1.3 / 0.85, 1e-12);
}

TEST(AdjointCoupledTest, AdjointCallback) {
    // Same as ScalarChainTwoDisc but D1 uses a callback
    System sys;
    sys.add_discipline("D1", {{"x", 1}}, {{"y", 1}});
    sys.add_discipline("D2", {{"y", 1}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");
    sys.setup();

    // D1: dy/dx = 3.0. The callback implements J^T * seed.
    // J = [[3.0]] (1x1 for out y, 1x1 for in x)
    // Concatenated output size = 1 (y), input size = 1 (x)
    // callback(seed) = 3.0 * seed
    sys.set_adjoint_solver(
        "D1", [](const DenseVec& seed) -> DenseVec {
            return 3.0 * seed;
        });

    // D2 still uses partials
    sys.set_partial("D2", "f", "y", make_scalar(2.0));

    auto result = sys.compute_totals("D2", "f", "D1", "x");
    EXPECT_DOUBLE_EQ(result(0, 0), 6.0);
}
