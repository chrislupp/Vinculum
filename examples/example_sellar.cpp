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

    Example: Total Derivative Computation on Coupled Sellar Problem
*/
#include "vinculum/derivative_system.h"

#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    using namespace vinculum;

    // ---------------------------------------------------------------
    // Sellar Problem: Total Derivatives with Discipline Coupling
    // ---------------------------------------------------------------
    //
    // The Sellar problem is a classic MDO benchmark with two coupled
    // analysis disciplines and an objective function:
    //
    //   D1 : (x, y2) --> y1      (depends on D2's output y2)
    //   D2 : (y1)    --> y2      (depends on D1's output y1)
    //   Obj: (y1, y2) --> f      (objective — observes both states)
    //
    // The feedback loop  D1 -> y1 -> D2 -> y2 -> D1  means that D1
    // and D2 form a strongly connected component (SCC). Total
    // derivatives can no longer be obtained by simple chain rule
    // multiplication; instead the library must solve the coupled
    // linear system that arises from the implicit function theorem:
    //
    //   [I - dR/du] * (du/dx) = dR/dx
    //
    // where u = [y1, y2] are the coupling (state) variables and
    // R collects the residuals of the coupled disciplines.
    //
    // Vinculum automatically detects the SCC via Tarjan's algorithm,
    // assembles the [I - dR/du] matrix, and solves with SparseLU.
    //
    // Partials at the chosen operating point:
    //   dy1/dx  = 1.0      dy1/dy2 = 0.5
    //   dy2/dy1 = 0.3
    //   df/dy1  = 1.0      df/dy2  = 1.0
    //
    // Hand derivation:
    //   [I - dR/du] = [[1.0, -0.5],    det = 1.0 - 0.15 = 0.85
    //                  [-0.3, 1.0]]
    //
    //   du/dx = inv([I - dR/du]) * [dy1/dx, 0]^T
    //         = inv(...) * [1, 0]^T
    //
    //   df/dx = (df/dy1)(dy1/dx) + (df/dy2)(dy2/dx)
    //         = (1.0 + 0.3) / 0.85 = 1.3 / 0.85
    //         ~ 1.529411764705882
    // ---------------------------------------------------------------

    std::cout << "=========================================================\n";
    std::cout << " Sellar Problem: Total Derivatives with Coupling\n";
    std::cout
        << "=========================================================\n\n";

    std::cout << "Problem layout (D1 and D2 are coupled):\n\n";
    std::cout << "        +-----> D2 ----+\n";
    std::cout << "        | y1       y2  |\n";
    std::cout << "  x --> D1              >--> Obj --> f\n";
    std::cout << "        ^         |    \n";
    std::cout << "        +---------+    \n";
    std::cout << "         feedback       \n\n";
    std::cout << "The coupling loop means total derivatives require\n";
    std::cout << "solving [I - dR/du] * (du/dx) = dR/dx, not just\n";
    std::cout << "a chain rule product.\n\n";

    // --- System setup ---------------------------------------------------

    System sys;

    // D1 takes the design variable x and the coupled input y2, produces y1.
    sys.add_discipline("D1", {{"x", 1}, {"y2", 1}}, {{"y1", 1}});

    // D2 takes the coupled input y1, produces y2 (closes the feedback loop).
    sys.add_discipline("D2", {{"y1", 1}}, {{"y2", 1}});

    // Obj observes both coupling states to compute the scalar objective f.
    sys.add_discipline("Obj", {{"y1", 1}, {"y2", 1}}, {{"f", 1}});

    // Data-flow connections (the D1<->D2 pair creates a cycle in the graph).
    sys.connect("D1", "y1", "D2", "y1");
    sys.connect("D2", "y2", "D1", "y2");
    sys.connect("D1", "y1", "Obj", "y1");
    sys.connect("D2", "y2", "Obj", "y2");

    sys.add_design_variable("D1", "x");
    sys.add_response("Obj", "f");

    // setup() builds the dependency graph, runs Tarjan's SCC detection
    // (identifies {D1, D2} as a coupled group), and computes the condensed
    // topological order for the derivative sweep.
    sys.setup();

    // --- Partial derivatives --------------------------------------------

    // Helper: create a 1x1 sparse matrix from a scalar value.
    auto scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };

    sys.set_partial("D1", "y1", "x", scalar(1.0));   // dy1/dx  = 1.0
    sys.set_partial("D1", "y1", "y2", scalar(0.5));  // dy1/dy2 = 0.5
    sys.set_partial("D2", "y2", "y1", scalar(0.3));  // dy2/dy1 = 0.3
    sys.set_partial("Obj", "f", "y1", scalar(1.0));  // df/dy1  = 1.0
    sys.set_partial("Obj", "f", "y2", scalar(1.0));  // df/dy2  = 1.0

    std::cout << "--- Partial Derivatives ---\n\n";
    std::cout << "  dy1/dx  = 1.0\n";
    std::cout << "  dy1/dy2 = 0.5   (coupling: D1 depends on D2)\n";
    std::cout << "  dy2/dy1 = 0.3   (coupling: D2 depends on D1)\n";
    std::cout << "  df/dy1  = 1.0\n";
    std::cout << "  df/dy2  = 1.0\n\n";

    // --- Compute total derivatives --------------------------------------

    // compute_totals() detects the coupled SCC {D1, D2}, assembles the
    // [I - dR/du] system matrix, solves via SparseLU, then propagates
    // through the objective discipline with the chain rule.
    auto result = sys.compute_totals("Obj", "f", "D1", "x");

    // --- Results and verification ---------------------------------------

    // Analytical result:  df/dx = 1.3 / 0.85
    double expected = 1.3 / 0.85;
    double computed = result(0, 0);
    double abs_err = std::abs(computed - expected);
    bool pass = abs_err < 1.0e-12;

    std::cout << "--- Coupled System ---\n\n";
    std::cout << "  [I - dR/du] = [[1.0, -0.5],\n";
    std::cout << "                  [-0.3, 1.0]]\n\n";
    std::cout << "  det = 1.0 - 0.15 = 0.85\n\n";

    std::cout << std::setprecision(15);
    std::cout << "--- Results ---\n\n";
    std::cout << "  Computed df/dx = " << computed << "\n";
    std::cout << "  Expected df/dx = " << expected << "\n\n";
    std::cout << "  Abs error:       " << abs_err << "\n";
    std::cout << "  Status:          " << (pass ? "PASS" : "FAIL") << "\n";

    return pass ? 0 : 1;
}
