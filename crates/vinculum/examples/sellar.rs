/*
    Vinculum: Graph-enhanced total derivatives for coupled multidisciplinary
    systems

    SPDX-License-Identifier: Apache-2.0
    Copyright 2026 Christopher Lupp

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    Distribution A: This work has been cleared for public release, distribution
    unlimited, case number: AFRL-2026-2486.

    The views expressed are those of the authors and do not reflect the
    official guidance or position of the United States Government, the
    Department of Defense or of the United States Air Force.

    Statement from DoD: The Appearance of external hyperlinks does not
    constitute endorsement by the United States Department of Defense (DoD) of
    the linked websites, of the information, products, or services contained
    therein. The DoD does not exercise any editorial, security, or other
    control over the information you may find at these locations.
*/

use vinculum::System;
fn main() -> Result<(), vinculum::VinculumError> {
    let mut s = System::new();
    s.add_discipline("D1", &[("x", 1), ("y2", 1)], &[("y1", 1)])?;
    s.add_discipline("D2", &[("y1", 1)], &[("y2", 1)])?;
    s.add_discipline("Obj", &[("y1", 1), ("y2", 1)], &[("f", 1)])?;
    s.connect("D1", "y1", "D2", "y1")?;
    s.connect("D2", "y2", "D1", "y2")?;
    s.connect("D1", "y1", "Obj", "y1")?;
    s.connect("D2", "y2", "Obj", "y2")?;
    s.add_design_variable("D1", "x")?;
    s.add_response("Obj", "f")?;
    s.setup()?;
    for (disc, out, input, value) in [
        ("D1", "y1", "x", 1.),
        ("D1", "y1", "y2", 0.5),
        ("D2", "y2", "y1", 0.3),
        ("Obj", "f", "y1", 1.),
        ("Obj", "f", "y2", 1.),
    ] {
        s.set_partial_dense(disc, out, input, 1, 1, &[value])?;
    }
    println!(
        "adjoint df/dx: {:?}",
        s.compute_totals("Obj", "f", "D1", "x")?.data
    );
    println!(
        "forward df/dx: {:?}",
        s.compute_totals_forward("Obj", "f", "D1", "x")?.data
    );
    Ok(())
}
