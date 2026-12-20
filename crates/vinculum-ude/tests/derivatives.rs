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

mod support;

use support::Fixture;
use vinculum_ude::{Backend, Coloring, DMatrix, Direction, Linearization, Options, System};

fn backends() -> Vec<Backend> {
    #[cfg(feature = "sparse")]
    {
        vec![Backend::DenseLu, Backend::SparseLu]
    }
    #[cfg(not(feature = "sparse"))]
    {
        vec![Backend::DenseLu]
    }
}

fn options() -> Vec<Options> {
    let mut options = Vec::new();
    for backend in backends() {
        for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
            for coloring in [Coloring::None, Coloring::Greedy] {
                for reuse_factorization in [false, true] {
                    for batch_rhs in [false, true] {
                        options.push(Options {
                            backend,
                            direction,
                            coloring,
                            reuse_factorization,
                            batch_rhs,
                        });
                    }
                }
            }
        }
    }
    options
}

fn assert_close(actual: &DMatrix<f64>, expected: &DMatrix<f64>) {
    assert_eq!(actual.shape(), expected.shape());
    for (a, e) in actual.iter().zip(expected.iter()) {
        assert!((a - e).abs() < 1e-11 * (1.0 + e.abs()), "{a} != {e}");
    }
}

fn compare_fixture(fixture: Fixture) {
    let expected = fixture
        .linearization()
        .solve(Options::default())
        .unwrap()
        .totals;
    #[cfg(feature = "graph-comparison")]
    let mut fixture = fixture;
    #[cfg(feature = "graph-comparison")]
    {
        let forward = fixture.graph_totals(Direction::Forward);
        let reverse = fixture.graph_totals(Direction::Reverse);
        assert_close(
            &DMatrix::from_column_slice(reverse.rows, reverse.cols, &reverse.data),
            &expected,
        );
        assert_close(
            &DMatrix::from_column_slice(forward.rows, forward.cols, &forward.data),
            &expected,
        );
    }
    for opts in options() {
        let result = fixture.ude_totals(opts);
        assert_close(&result.totals, &expected);
        let lin = fixture.linearization();
        let prepared = lin.prepare(opts).unwrap();
        assert_close(&prepared.solve().unwrap().totals, &expected);
        // Repeated use of the same immutable plan must not accumulate seeds.
        assert_close(&prepared.solve().unwrap().totals, &expected);
    }
}

#[test]
fn feedforward_all_options_agree() {
    compare_fixture(Fixture::chain(5, 4));
}
#[test]
fn separable_coupled_all_options_agree() {
    compare_fixture(Fixture::coupled(5, false));
}
#[test]
fn dense_coupled_all_options_agree() {
    compare_fixture(Fixture::coupled(5, true));
}
#[test]
fn irrelevant_states_are_retained_and_totals_match() {
    let fixture = Fixture::irrelevant(3, 4);
    assert_eq!(fixture.linearization().state_jacobian().nrows(), 15);
    compare_fixture(fixture);
}

#[test]
fn sellar_analytic_derivative() {
    let fixture = Fixture::coupled(1, false);
    for opts in options() {
        assert!((fixture.ude_totals(opts).totals[(0, 0)] - 1.3 / 0.85).abs() < 1e-12);
    }
}

#[test]
fn general_implicit_residual_with_direct_response_terms() {
    // R = A*u - B*x, f = C*u + D*x, with a non-identity diagonal A.
    let lin = Linearization::new(
        DMatrix::from_row_slice(3, 3, &[2., -1., 0., 1., 3., 0., 0., 0., -4.]),
        DMatrix::from_row_slice(3, 2, &[1., 2., -1., 0., 0., 3.]),
        DMatrix::from_row_slice(3, 3, &[1., 2., 0., 0., 0., 1., 0., 0., 0.]),
        DMatrix::from_row_slice(3, 2, &[0.2, -0.3, 0., 0.5, 2., -1.]),
    )
    .unwrap();
    // Central differences of the converged residual solution, independently
    // evaluating the response rather than recovering compressed derivatives.
    let evaluate = |x: DMatrix<f64>| {
        let u = lin
            .state_jacobian()
            .clone()
            .lu()
            .solve(&(lin.design_rhs() * &x))
            .unwrap();
        lin.response_jacobian() * u + lin.direct_jacobian() * x
    };
    let mut expected = DMatrix::zeros(3, 2);
    for j in 0..2 {
        let mut x = DMatrix::zeros(2, 1);
        x[(j, 0)] = 1e-5;
        let derivative = (evaluate(x.clone()) - evaluate(-x)) / 2e-5;
        expected.set_column(j, &derivative.column(0));
    }
    for opts in options() {
        assert_close(&lin.solve(opts).unwrap().totals, &expected);
    }
}

#[test]
fn greedy_coloring_reduces_solves_both_directions() {
    let lin = Fixture::coupled(8, false).linearization();
    for direction in [Direction::Forward, Direction::Reverse] {
        let naive = lin
            .solve(Options {
                direction,
                ..Options::default()
            })
            .unwrap();
        let colored = lin
            .solve(Options {
                direction,
                coloring: Coloring::Greedy,
                ..Options::default()
            })
            .unwrap();
        assert_close(&colored.totals, &naive.totals);
        assert_eq!(naive.stats.seed_count, 8);
        assert_eq!(naive.stats.factorizations, 8);
        assert_eq!(colored.stats.seed_count, 1);
        assert_eq!(colored.stats.linear_solve_calls, 1);
    }
    let dense = Fixture::coupled(8, true).linearization();
    assert_eq!(
        dense
            .solve(Options {
                coloring: Coloring::Greedy,
                ..Options::default()
            })
            .unwrap()
            .stats
            .seed_count,
        8
    );
}

#[test]
fn reuse_and_batching_have_distinct_operation_counts() {
    let lin = Fixture::coupled(5, true).linearization();
    for backend in backends() {
        let opts = Options {
            backend,
            reuse_factorization: true,
            ..Options::default()
        };
        let cold = lin.solve(opts).unwrap();
        assert_eq!(cold.stats.factorizations, 1);
        assert_eq!(cold.stats.linear_solve_calls, 5);
        let prepared = lin.prepare(opts).unwrap();
        assert_eq!(prepared.preparation_factorizations(), 1);
        assert_eq!(prepared.solve().unwrap().stats.factorizations, 0);
        let batch = lin
            .solve(Options {
                backend,
                batch_rhs: true,
                ..Options::default()
            })
            .unwrap();
        assert_eq!(batch.stats.seed_count, 5);
        assert_eq!(batch.stats.linear_solve_calls, 1);
        assert_eq!(batch.stats.factorizations, 1);
        assert_close(&batch.totals, &cold.totals);
    }
}

#[test]
fn auto_chooses_fewer_colored_groups() {
    let lin = Linearization::new(
        DMatrix::identity(4, 4),
        DMatrix::identity(4, 4),
        DMatrix::from_row_slice(2, 4, &[1., 0., 0., 0., 0., 1., 0., 0.]),
        DMatrix::zeros(2, 4),
    )
    .unwrap();
    let uncolored = lin
        .solve(Options {
            direction: Direction::Auto,
            ..Options::default()
        })
        .unwrap();
    assert_eq!(uncolored.stats.direction, Direction::Reverse);
    assert_eq!(uncolored.stats.seed_count, 2);
    let colored = lin
        .solve(Options {
            direction: Direction::Auto,
            coloring: Coloring::Greedy,
            ..Options::default()
        })
        .unwrap();
    assert_eq!(colored.stats.seed_count, 1);
    assert_eq!(colored.stats.direction, Direction::Forward); // deterministic tie
    assert_close(&uncolored.totals, &colored.totals);
}

#[test]
fn multiple_responses_designs_outputs_and_shared_source() {
    let mut f = Fixture::new(("Obj", "f"), ("Source", "x"));
    f.add("Source", &[("x", 2), ("z", 1)], &[("a", 2), ("b", 1)]);
    f.add("Obj", &[("left", 2), ("right", 2), ("b", 1)], &[("f", 2)]);
    f.connect("Source", "a", "Obj", "left");
    f.connect("Source", "a", "Obj", "right");
    f.connect("Source", "b", "Obj", "b");
    f.design("Source", "x");
    f.design("Source", "z");
    f.response("Obj", "f");
    f.response("Source", "b");
    f.setup();
    f.partial("Source", "a", "x", 2, 2, &[1., 2., 0., 3.]);
    f.partial("Source", "a", "z", 2, 1, &[1., -1.]);
    f.partial("Source", "b", "x", 1, 2, &[2., 0.]);
    f.partial("Source", "b", "z", 1, 1, &[4.]);
    f.diag("Obj", "f", "left", 2, 1.);
    f.diag("Obj", "f", "right", 2, 2.);
    f.partial("Obj", "f", "b", 2, 1, &[1., -1.]);
    let expected = DMatrix::from_row_slice(3, 3, &[5., 6., 7., -2., 9., -7., 2., 0., 4.]);
    for opts in options() {
        assert_close(&f.ude.compute_all_totals(opts).unwrap().totals, &expected);
    }
    compare_fixture(f);
}

#[test]
fn self_coupling_missing_partials_and_relinearization() {
    let mut f = Fixture::new(("Self", "y"), ("Self", "x"));
    f.add(
        "Self",
        &[("x", 2), ("loop", 2), ("constant", 1)],
        &[("y", 2)],
    );
    f.connect("Self", "y", "Self", "loop");
    f.design("Self", "x");
    f.response("Self", "y");
    f.setup();
    f.diag("Self", "y", "x", 2, 1.);
    f.diag("Self", "y", "loop", 2, 0.5);
    let old = f.linearization();
    f.diag("Self", "y", "loop", 2, 0.25);
    assert_close(
        &old.solve(Options::default()).unwrap().totals,
        &(DMatrix::identity(2, 2) * 2.),
    );
    assert_close(
        &f.ude_totals(Options::default()).totals,
        &(DMatrix::identity(2, 2) * (4. / 3.)),
    );
    compare_fixture(f);
}

#[test]
fn explicit_structural_zeros_are_conservative_and_duplicates_sum() {
    let mut sys = System::new();
    sys.add_discipline("D", &[("x", 2)], &[("y", 2)]).unwrap();
    sys.add_design_variable("D", "x").unwrap();
    sys.add_response("D", "y").unwrap();
    sys.setup().unwrap();
    sys.set_partial_sparse(
        "D",
        "y",
        "x",
        2,
        2,
        &[0, 0, 1, 1],
        &[0, 0, 1, 0],
        &[0.5, 0.5, 1., 0.],
    )
    .unwrap();
    let result = sys
        .compute_all_totals(Options {
            coloring: Coloring::Greedy,
            ..Options::default()
        })
        .unwrap();
    assert_close(&result.totals, &DMatrix::identity(2, 2));
    assert_eq!(result.stats.seed_count, 2); // declared (1,0) prevents grouping
}

#[test]
fn coloring_does_not_prune_numerical_cancellations() {
    let lin = Linearization::new(
        DMatrix::identity(2, 2),
        DMatrix::from_row_slice(2, 2, &[1., 1., 1., -1.]),
        DMatrix::from_row_slice(2, 2, &[1., -1., 1., 1.]),
        DMatrix::zeros(2, 2),
    )
    .unwrap();
    let expected = DMatrix::from_row_slice(2, 2, &[0., 2., 2., 0.]);
    for opts in options() {
        assert_close(&lin.solve(opts).unwrap().totals, &expected);
    }
}

#[test]
fn invalid_models_dimensions_values_and_singular_systems_fail() {
    assert!(Linearization::new(
        DMatrix::identity(2, 2),
        DMatrix::zeros(3, 1),
        DMatrix::zeros(1, 2),
        DMatrix::zeros(1, 1)
    )
    .is_err());
    assert!(Linearization::new(
        DMatrix::from_element(1, 1, f64::NAN),
        DMatrix::zeros(1, 1),
        DMatrix::zeros(1, 1),
        DMatrix::zeros(1, 1)
    )
    .is_err());
    let singular = Linearization::new(
        DMatrix::zeros(2, 2),
        DMatrix::identity(2, 2),
        DMatrix::identity(2, 2),
        DMatrix::zeros(2, 2),
    )
    .unwrap();
    for opts in options() {
        assert!(singular.solve(opts).is_err());
    }
    let mut sys = System::new();
    assert!(sys.assemble().is_err());
    assert!(sys.add_discipline("Bad", &[("x", 0)], &[("y", 1)]).is_err());
    sys.add_discipline("D", &[("x", 1)], &[("y", 1)]).unwrap();
    assert!(sys.add_discipline("D", &[], &[]).is_err());
    assert!(sys.connect("D", "y", "D", "unknown").is_err());
    assert!(sys
        .set_partial_sparse("D", "y", "x", 1, 1, &[0], &[], &[1.])
        .is_err());
    assert!(sys
        .set_partial_sparse("D", "y", "x", 1, 1, &[-1], &[0], &[1.])
        .is_err());
    assert!(sys
        .set_partial_dense("D", "y", "x", 1, 1, &[f64::INFINITY])
        .is_err());
    assert!(sys
        .set_partial_dense("D", "y", "x", 1, 2, &[1., 2.])
        .is_err());
    sys.connect("D", "y", "D", "x").unwrap();
    sys.add_design_variable("D", "x").unwrap();
    sys.add_response("D", "y").unwrap();
    assert!(sys.setup().is_err());
}
