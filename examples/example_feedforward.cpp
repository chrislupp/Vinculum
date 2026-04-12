/*
    Project Vinculum
    Version 0.0.0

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

    Example: Total Derivative Computation on Feed-Forward Chains
*/
#include "vinculum/derivative_system.h"

#include <cmath>
#include <iostream>

int main() {
    using namespace vinculum;

    // ---------------------------------------------------------------
    // Feed-Forward Chain: Total Derivatives via the Chain Rule
    // ---------------------------------------------------------------
    //
    // A "feed-forward" system has no feedback loops — data flows in
    // one direction through a sequence of disciplines. In this case
    // the total derivative is simply the chain rule product of the
    // individual partial (Jacobian) matrices:
    //
    //   D1: x (2-dim) --> y (3-dim)
    //   D2: y (3-dim) --> f (scalar)
    //
    //   df/dx = (df/dy) * (dy/dx)       [1x3] * [3x2] = [1x2]
    //
    // Vinculum detects that the graph is acyclic and applies the
    // chain rule automatically — no linear system solve is needed.
    // ---------------------------------------------------------------

    std::cout << "=========================================================\n";
    std::cout << " Feed-Forward Chain: Total Derivatives via the Chain Rule\n";
    std::cout
        << "=========================================================\n\n";

    std::cout << "Problem layout (no feedback loops):\n";
    std::cout << "  D1: x (2-dim) ---> y (3-dim) ---> D2 ---> f (scalar)\n\n";
    std::cout << "Because there is no coupling, the total derivative is\n";
    std::cout << "the chain rule product:  df/dx = (df/dy)(dy/dx)\n\n";

    // --- System setup ---------------------------------------------------

    System sys;

    // Register two disciplines with their input/output variable dimensions.
    sys.add_discipline("D1", {{"x", 2}}, {{"y", 3}});
    sys.add_discipline("D2", {{"y", 3}}, {{"f", 1}});

    // Connect D1's output "y" to D2's input "y" (establishes data flow).
    sys.connect("D1", "y", "D2", "y");

    // Mark "x" on D1 as the independent (design) variable and "f" on D2 as
    // the dependent (response) variable for the total derivative query.
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");

    // Finalize the system — builds the dependency graph, detects SCCs, and
    // determines the topological ordering for the derivative sweep.
    sys.setup();

    // --- Partial derivatives (Jacobians) --------------------------------

    // Each discipline provides its local partial derivatives as sparse
    // matrices. Here we build them as dense matrices first, then convert
    // with sparseView() for the Vinculum API.

    DenseMat dy_dx(3, 2);
    dy_dx << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
    sys.set_partial("D1", "y", "x", dy_dx.sparseView());

    DenseMat df_dy(1, 3);
    df_dy << 1.0, 0.5, 0.25;
    sys.set_partial("D2", "f", "y", df_dy.sparseView());

    std::cout << "--- Partial Derivatives ---\n\n";
    std::cout << "dy/dx (3x2) =\n" << dy_dx << "\n\n";
    std::cout << "df/dy (1x3) = " << df_dy << "\n\n";

    // --- Compute total derivatives --------------------------------------

    // compute_totals() traverses the condensed DAG in reverse topological
    // order, accumulating Jacobian products via the chain rule.
    auto result = sys.compute_totals("D2", "f", "D1", "x");

    // --- Results and verification ---------------------------------------

    DenseMat expected = df_dy * dy_dx;
    DenseMat error = DenseMat(result) - expected;
    double max_err = error.cwiseAbs().maxCoeff();
    bool pass = max_err < 1.0e-12;

    std::cout << "--- Results ---\n\n";
    std::cout << "Computed df/dx = " << result << "\n";
    std::cout << "Expected df/dx = " << expected << "\n\n";
    std::cout << "Max abs error:   " << max_err << "\n";
    std::cout << "Status:          " << (pass ? "PASS" : "FAIL") << "\n";

    return pass ? 0 : 1;
}
