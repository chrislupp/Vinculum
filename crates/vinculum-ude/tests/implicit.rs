use vinculum_ude::{Backend, Coloring, Direction, Options, System};
#[test]
fn residual_registration_supports_permutation_under_all_solve_modes() {
    let mut s = System::new();
    s.add_implicit_discipline("I", &[("x", 2)], &[("y", 2)])
        .unwrap();
    s.add_design_variable("I", "x").unwrap();
    s.add_response("I", "y").unwrap();
    s.setup().unwrap();
    s.set_residual_partial_dense("I", "y", "x", 2, 2, &[-1., 0., 0., -3.])
        .unwrap();
    s.set_residual_partial_sparse("I", "y", "y", 2, 2, &[0, 1], &[1, 0], &[1., 2.])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
        for coloring in [Coloring::None, Coloring::Greedy] {
            for backend in [Backend::DenseLu, Backend::SparseLu] {
                let r = s
                    .compute_all_totals(Options {
                        direction,
                        coloring,
                        backend,
                        reuse_factorization: true,
                        batch_rhs: true,
                    })
                    .unwrap();
                for (a, b) in r.totals.iter().zip([0., 1., 1.5, 0.]) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn mixed_residual_scc_allows_singular_local_unknown_derivative() {
    let mut s = System::new();
    s.add_implicit_discipline("I", &[("x", 2), ("z", 2)], &[("y", 2)])
        .unwrap();
    s.add_discipline("E", &[("y", 2)], &[("z", 2)]).unwrap();
    s.connect("I", "y", "E", "y").unwrap();
    s.connect("E", "z", "I", "z").unwrap();
    s.add_design_variable("I", "x").unwrap();
    s.add_response("I", "y").unwrap();
    s.setup().unwrap();
    // R_I=z-x, z=[[1,2],[3,4]]*y. Local R_I,y is singular (zero).
    s.set_residual_partial_dense("I", "y", "x", 2, 2, &[-1., 0., 0., -1.])
        .unwrap();
    s.set_residual_partial_dense("I", "y", "z", 2, 2, &[1., 0., 0., 1.])
        .unwrap();
    s.set_partial_dense("E", "z", "y", 2, 2, &[1., 2., 3., 4.])
        .unwrap();
    for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
        for coloring in [Coloring::None, Coloring::Greedy] {
            for backend in [Backend::DenseLu, Backend::SparseLu] {
                let result = s
                    .compute_all_totals(Options {
                        direction,
                        coloring,
                        backend,
                        reuse_factorization: true,
                        batch_rhs: true,
                    })
                    .unwrap();
                for (a, b) in result.totals.iter().zip([-2., 1.5, 1., -0.5]) {
                    assert!((a - b).abs() < 1e-11);
                }
            }
        }
    }
}
