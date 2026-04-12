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

#include <iomanip>
#include <iostream>

int main() {
    using namespace vinculum;

    // Classic Sellar MDO problem (simplified for derivative demo):
    //
    //   D1: inputs x, y2 -> output y1
    //   D2: inputs y1    -> output y2
    //   Obj: inputs y1, y2 -> output f
    //
    // D1 and D2 are coupled (y1 -> y2 -> y1 feedback loop).
    //
    // Partials (at some operating point):
    //   dy1/dx  = 1.0
    //   dy1/dy2 = 0.5
    //   dy2/dy1 = 0.3
    //   df/dy1  = 1.0
    //   df/dy2  = 1.0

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

    // Helper to create 1x1 sparse matrix
    auto scalar = [](double v) {
        SparseMat m(1, 1);
        m.insert(0, 0) = v;
        m.makeCompressed();
        return m;
    };

    sys.set_partial("D1", "y1", "x", scalar(1.0));
    sys.set_partial("D1", "y1", "y2", scalar(0.5));
    sys.set_partial("D2", "y2", "y1", scalar(0.3));
    sys.set_partial("Obj", "f", "y1", scalar(1.0));
    sys.set_partial("Obj", "f", "y2", scalar(1.0));

    auto result = sys.compute_totals("Obj", "f", "D1", "x");

    std::cout << std::setprecision(15);
    std::cout << "Sellar coupled problem example\n\n";
    std::cout << "Coupled system [I - dF/du]:\n";
    std::cout << "  [[1.0, -0.5],\n";
    std::cout << "   [-0.3, 1.0]]\n\n";
    std::cout << "Total df/dx = " << result(0, 0) << "\n";
    std::cout << "Expected:     " << 1.3 / 0.85 << "\n";

    return 0;
}
