use vinculum::{Coloring, Direction, Options, System};
fn assert_values(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-11, "{actual:?} != {expected:?}");
    }
}
#[test]
fn standalone_residual_permutation_and_cache_updates() {
    let mut s = System::new();
    s.add_implicit_discipline("I", &[("x", 2)], &[("y", 2)])
        .unwrap();
    s.add_design_variable("I", "x").unwrap();
    s.add_response("I", "y").unwrap();
    s.setup().unwrap();
    // R=[y1-x0, 2*y0-3*x1]. Row order differs from unknown order.
    s.set_residual_partial_sparse("I", "y", "y", 2, 2, &[0, 1], &[1, 0], &[1., 2.])
        .unwrap();
    s.set_residual_partial_dense("I", "y", "x", 2, 2, &[-1., 0., 0., -3.])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
        for coloring in [Coloring::None, Coloring::Greedy] {
            let result = s
                .compute_totals_with_options(
                    "I",
                    "y",
                    "I",
                    "x",
                    Options {
                        direction,
                        coloring,
                    },
                )
                .unwrap();
            assert_values(&result.totals.data, &[0., 1., 1.5, 0.]);
        }
    }
    assert_eq!(s.factorization_count(), 1);
    s.set_residual_partial_dense("I", "y", "y", 2, 2, &[0., 2., 4., 0.])
        .unwrap();
    let result = s
        .compute_totals_with_options(
            "I",
            "y",
            "I",
            "x",
            Options {
                direction: Direction::Forward,
                coloring: Coloring::Greedy,
            },
        )
        .unwrap();
    assert_values(&result.totals.data, &[0., 0.5, 0.75, 0.]);
    assert_eq!(s.factorization_count(), 2);
    assert_eq!(result.stats.coloring_preparations, 1);
}
#[test]
fn locally_singular_residual_scc_is_globally_regular_and_nonsymmetric() {
    let mut s = System::new();
    s.add_implicit_discipline("I", &[("x", 2), ("z", 2)], &[("y", 2)])
        .unwrap();
    s.add_discipline("E", &[("y", 2)], &[("z", 2)]).unwrap();
    s.connect("I", "y", "E", "y").unwrap();
    s.connect("E", "z", "I", "z").unwrap();
    s.add_design_variable("I", "x").unwrap();
    s.add_response("I", "y").unwrap();
    s.add_response("E", "z").unwrap();
    s.setup().unwrap();
    // R_I = z-x, R_E = z-M*y, M=[[1,2],[3,4]]. R_I,y=0.
    s.set_residual_partial_dense("I", "y", "x", 2, 2, &[-1., 0., 0., -1.])
        .unwrap();
    s.set_residual_partial_dense("I", "y", "z", 2, 2, &[1., 0., 0., 1.])
        .unwrap();
    s.set_partial_dense("E", "z", "y", 2, 2, &[1., 2., 3., 4.])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse] {
        for coloring in [Coloring::None, Coloring::Greedy] {
            let result = s
                .compute_totals_with_options(
                    "I",
                    "y",
                    "I",
                    "x",
                    Options {
                        direction,
                        coloring,
                    },
                )
                .unwrap();
            assert_values(&result.totals.data, &[-2., 1.5, 1., -0.5]);
            let result = s
                .compute_totals_with_options(
                    "E",
                    "z",
                    "I",
                    "x",
                    Options {
                        direction,
                        coloring,
                    },
                )
                .unwrap();
            assert_values(&result.totals.data, &[1., 0., 0., 1.]);
        }
    }
}
#[test]
fn residual_validation_and_explicit_api_separation() {
    let mut s = System::new();
    s.add_implicit_discipline("I", &[("x", 1)], &[("y", 1)])
        .unwrap();
    s.add_discipline("E", &[("x", 1)], &[("y", 1)]).unwrap();
    assert!(s.set_partial_dense("I", "y", "x", 1, 1, &[1.]).is_err());
    assert!(s
        .set_residual_partial_dense("E", "y", "x", 1, 1, &[1.])
        .is_err());
    assert!(s
        .set_residual_partial_dense("I", "y", "bad", 1, 1, &[1.])
        .is_err());
    assert!(s
        .set_residual_partial_dense("I", "y", "y", 1, 1, &[f64::NAN])
        .is_err());
    assert!(s
        .set_residual_partial_sparse("I", "y", "y", 1, 1, &[1], &[0], &[1.])
        .is_err());
    assert!(s
        .set_residual_partial_dense("I", "y", "y", 1, 2, &[1., 2.])
        .is_err());
}

#[test]
fn implicit_cross_output_blocks_propagate_through_explicit_neighbors() {
    let mut s = System::new();
    s.add_discipline("Pre", &[("x", 1)], &[("a", 1)]).unwrap();
    s.add_implicit_discipline("I", &[("a", 1)], &[("y", 1), ("z", 1)])
        .unwrap();
    s.add_discipline("Post", &[("y", 1), ("z", 1)], &[("f", 1)])
        .unwrap();
    s.connect("Pre", "a", "I", "a").unwrap();
    s.connect("I", "y", "Post", "y").unwrap();
    s.connect("I", "z", "Post", "z").unwrap();
    s.add_design_variable("Pre", "x").unwrap();
    s.add_response("Post", "f").unwrap();
    s.setup().unwrap();
    // a=3x, R_y=z-a, R_z=2y+a, f=5y+7z => df/dx=13.5.
    s.set_partial_dense("Pre", "a", "x", 1, 1, &[3.]).unwrap();
    s.set_residual_partial_dense("I", "y", "z", 1, 1, &[1.])
        .unwrap();
    s.set_residual_partial_dense("I", "y", "a", 1, 1, &[-1.])
        .unwrap();
    s.set_residual_partial_dense("I", "z", "y", 1, 1, &[2.])
        .unwrap();
    s.set_residual_partial_dense("I", "z", "a", 1, 1, &[1.])
        .unwrap();
    s.set_partial_dense("Post", "f", "y", 1, 1, &[5.]).unwrap();
    s.set_partial_dense("Post", "f", "z", 1, 1, &[7.]).unwrap();
    for direction in [Direction::Forward, Direction::Reverse] {
        let result = s
            .compute_totals_with_options(
                "Post",
                "f",
                "Pre",
                "x",
                Options {
                    direction,
                    coloring: Coloring::Greedy,
                },
            )
            .unwrap();
        assert_values(&result.totals.data, &[13.5]);
    }
}

#[test]
fn scalar_nonlinear_residual_linearization_needs_no_explicit_jacobian() {
    let mut s = System::new();
    s.add_implicit_discipline("I", &[("x", 1)], &[("y", 1)])
        .unwrap();
    s.add_design_variable("I", "x").unwrap();
    s.add_response("I", "y").unwrap();
    s.setup().unwrap();
    // Residual y^2-x at converged (x,y)=(9,3).
    s.set_residual_partial_dense("I", "y", "x", 1, 1, &[-1.])
        .unwrap();
    s.set_residual_partial_dense("I", "y", "y", 1, 1, &[6.])
        .unwrap();
    assert_values(
        &s.compute_totals_forward("I", "y", "I", "x").unwrap().data,
        &[1. / 6.],
    );
    assert_values(
        &s.compute_totals("I", "y", "I", "x").unwrap().data,
        &[1. / 6.],
    );
    // Re-linearize at (x,y)=(4,2), invalidating the cached numeric factor.
    s.set_residual_partial_dense("I", "y", "y", 1, 1, &[4.])
        .unwrap();
    assert_values(&s.compute_totals("I", "y", "I", "x").unwrap().data, &[0.25]);
}
