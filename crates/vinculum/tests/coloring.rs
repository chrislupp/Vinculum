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

use vinculum::{Coloring, Direction, Options, System};

#[test]
fn color_plans_invalidate_when_partial_structure_changes() {
    let mut system = System::new();
    system
        .add_discipline("D", &[("x", 2)], &[("y", 2)])
        .unwrap();
    system.add_design_variable("D", "x").unwrap();
    system.add_response("D", "y").unwrap();
    system.setup().unwrap();
    system
        .set_partial_dense("D", "y", "x", 2, 2, &[2.0, 0.0, 0.0, 3.0])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse] {
        let options = Options {
            direction,
            coloring: Coloring::Greedy,
        };
        let result = system
            .compute_totals_with_options("D", "y", "D", "x", options)
            .unwrap();
        assert_eq!(result.stats.seed_count, 1);
        assert_eq!(result.stats.coloring_preparations, 1);
        assert_eq!(result.totals.data, [2.0, 0.0, 0.0, 3.0]);
    }
    system
        .set_partial_dense("D", "y", "x", 2, 2, &[2.0, 4.0, 5.0, 3.0])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse] {
        let result = system
            .compute_totals_with_options(
                "D",
                "y",
                "D",
                "x",
                Options {
                    direction,
                    coloring: Coloring::Greedy,
                },
            )
            .unwrap();
        assert_eq!(result.stats.seed_count, 2);
        assert_eq!(result.stats.coloring_preparations, 1);
        assert_eq!(result.totals.data, [2.0, 5.0, 4.0, 3.0]);
    }
    // An explicitly declared zero must still prevent incompatible compression.
    system
        .set_partial_sparse(
            "D",
            "y",
            "x",
            2,
            2,
            &[0, 0, 1],
            &[0, 1, 1],
            &[2.0, 0.0, 3.0],
        )
        .unwrap();
    let result = system
        .compute_totals_with_options(
            "D",
            "y",
            "D",
            "x",
            Options {
                direction: Direction::Forward,
                coloring: Coloring::Greedy,
            },
        )
        .unwrap();
    assert_eq!(result.stats.seed_count, 2);
    assert_eq!(result.totals.data, [2.0, 0.0, 0.0, 3.0]);
}

#[test]
fn opaque_callbacks_conservatively_disable_incompatible_colors() {
    let mut system = System::new();
    system
        .add_discipline("D", &[("x", 2)], &[("y", 2)])
        .unwrap();
    system.add_design_variable("D", "x").unwrap();
    system.add_response("D", "y").unwrap();
    system.setup().unwrap();
    system
        .set_partial_dense("D", "y", "x", 2, 2, &[1.0, 0.0, 0.0, 1.0])
        .unwrap();
    let options = Options {
        direction: Direction::Forward,
        coloring: Coloring::Greedy,
    };
    assert_eq!(
        system
            .compute_totals_with_options("D", "y", "D", "x", options)
            .unwrap()
            .stats
            .seed_count,
        1
    );
    system
        .set_forward_solver("D", |v| {
            vec![2.0 * v[0] + 4.0 * v[1], 5.0 * v[0] + 3.0 * v[1]]
        })
        .unwrap();
    system
        .set_adjoint_solver("D", |v| {
            vec![2.0 * v[0] + 5.0 * v[1], 4.0 * v[0] + 3.0 * v[1]]
        })
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
        let result = system
            .compute_totals_with_options(
                "D",
                "y",
                "D",
                "x",
                Options {
                    direction,
                    ..options
                },
            )
            .unwrap();
        assert_eq!(result.stats.seed_count, 2);
        assert_eq!(result.totals.data, [2.0, 5.0, 4.0, 3.0]);
    }
}
