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

#include <iostream>

int main() {
    using namespace vinculum;

    // Build a simple feed-forward chain:
    //   D1: x(2) -> y(3)
    //   D2: y(3) -> f(1)
    //
    // Total derivative df/dx should be the chain rule product:
    //   df/dx = (df/dy)(dy/dx)

    System sys;
    sys.add_discipline("D1", {{"x", 2}}, {{"y", 3}});
    sys.add_discipline("D2", {{"y", 3}}, {{"f", 1}});
    sys.connect("D1", "y", "D2", "y");
    sys.add_design_variable("D1", "x");
    sys.add_response("D2", "f");
    sys.setup();

    // Set partials
    DenseMat dy_dx(3, 2);
    dy_dx << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
    sys.set_partial("D1", "y", "x", dy_dx.sparseView());

    DenseMat df_dy(1, 3);
    df_dy << 1.0, 0.5, 0.25;
    sys.set_partial("D2", "f", "y", df_dy.sparseView());

    // Compute total derivatives
    auto result = sys.compute_totals("D2", "f", "D1", "x");

    std::cout << "Feed-forward chain example\n";
    std::cout << "dy/dx =\n" << dy_dx << "\n\n";
    std::cout << "df/dy = " << df_dy << "\n\n";
    std::cout << "Total df/dx = " << result << "\n";
    std::cout << "Expected:     " << df_dy * dy_dx << "\n";

    return 0;
}
