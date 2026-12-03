use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use vinculum::{
    Coloring, DenseMatrix, Direction, LuMethod, MatMut, MatRef, Options, System, VinculumErrorKind,
};

/// Two coupled pairs in series, each with block-diagonal coupling so that
/// every pair is reducible into independent scalar sub-blocks.
fn chained_pairs(n: usize) -> System {
    let mut s = System::new();
    s.add_discipline("X", &[("x", n)], &[("d", n)]).unwrap();
    for name in ["A1", "B1", "A2", "B2"] {
        s.add_discipline(name, &[("in", n), ("loop", n)], &[("y", n)])
            .unwrap();
    }
    s.add_discipline("F", &[("y", n)], &[("f", n)]).unwrap();
    s.connect("X", "d", "A1", "in").unwrap();
    s.connect("A1", "y", "B1", "in").unwrap();
    s.connect("B1", "y", "A1", "loop").unwrap();
    s.connect("B1", "y", "A2", "in").unwrap();
    s.connect("A2", "y", "B2", "in").unwrap();
    s.connect("B2", "y", "A2", "loop").unwrap();
    s.connect("B2", "y", "F", "y").unwrap();
    s.add_design_variable("X", "x").unwrap();
    s.add_design_variable("B1", "loop").unwrap();
    s.add_response("F", "f").unwrap();
    s.add_response("A2", "y").unwrap();
    s.setup().unwrap();
    let eye: Vec<usize> = (0..n).collect();
    let ones = vec![1.0; n];
    s.set_partial_sparse("X", "d", "x", n, n, &eye, &eye, &ones)
        .unwrap();
    for (k, name) in ["A1", "B1", "A2", "B2"].into_iter().enumerate() {
        let gain: Vec<f64> = (0..n).map(|i| 0.5 + 0.01 * (i + k) as f64).collect();
        s.set_partial_sparse(name, "y", "in", n, n, &eye, &eye, &gain)
            .unwrap();
        let coupling: Vec<f64> = (0..n).map(|i| 0.2 - 0.03 * ((i + k) % 3) as f64).collect();
        if name.starts_with('A') {
            s.set_partial_sparse(name, "y", "loop", n, n, &eye, &eye, &coupling)
                .unwrap();
        }
    }
    let rows: Vec<usize> = (0..n).collect();
    let cols: Vec<usize> = (0..n).map(|i| (i + 1) % n).collect();
    s.set_partial_sparse("F", "f", "y", n, n, &rows, &cols, &ones)
        .unwrap();
    s
}

fn close(a: &DenseMatrix, b: &DenseMatrix) {
    assert_eq!((a.rows, a.cols), (b.rows, b.cols));
    for (x, y) in a.data.iter().zip(&b.data) {
        assert!((x - y).abs() < 1e-12 * (1.0 + y.abs()), "{x} != {y}");
    }
}

#[test]
fn every_direction_thread_count_and_local_lu_agree() {
    let s = chained_pairs(40);
    let reference = s.compute_totals("F", "f", "X", "x").unwrap();
    for direction in [Direction::Forward, Direction::Reverse, Direction::Auto] {
        for coloring in [Coloring::None, Coloring::Greedy] {
            for local_lu in [LuMethod::Auto, LuMethod::Dense, LuMethod::Sparse] {
                for threads in [1, 3, 0] {
                    s.clear_symbolic_analyses();
                    let options = Options {
                        direction,
                        coloring,
                        local_lu,
                        threads,
                    };
                    let result = s
                        .compute_totals_with_options("F", "f", "X", "x", options)
                        .unwrap();
                    close(&result.totals, &reference);
                    assert!(result.stats.reciprocal_condition.unwrap() > 1e-3);
                }
            }
        }
    }
}

#[test]
fn value_updates_reuse_structure_but_refactor_affected_groups() {
    let mut s = chained_pairs(8);
    let options = Options::new(Direction::Reverse, Coloring::Greedy);
    let first = s
        .compute_totals_with_options("F", "f", "X", "x", options)
        .unwrap();
    assert_eq!(first.stats.coloring_preparations, 1);
    assert_eq!(first.stats.symbolic_analyses, 2);
    assert_eq!(first.stats.factorizations, 2);
    let id = s.partial_id("A2", "y", "loop").unwrap();
    assert_eq!(s.partial_structure(id).unwrap().len(), 8);
    s.set_partial_values(id, &[0.1; 8]).unwrap();
    let second = s
        .compute_totals_with_options("F", "f", "X", "x", options)
        .unwrap();
    assert_eq!(second.stats.coloring_preparations, 0);
    assert_eq!(second.stats.symbolic_analyses, 0);
    assert_eq!(second.stats.factorizations, 1);
    // A fresh system with the same values agrees with the incremental one.
    let mut fresh = chained_pairs(8);
    let eye: Vec<usize> = (0..8).collect();
    fresh
        .set_partial_sparse("A2", "y", "loop", 8, 8, &eye, &eye, &[0.1; 8])
        .unwrap();
    close(
        &second.totals,
        &fresh.compute_totals("F", "f", "X", "x").unwrap(),
    );
    // Structural changes rebuild plans and symbolic analyses.
    s.set_partial_row_major("A2", "y", "loop", 8, 8, &[0.01; 64])
        .unwrap();
    let third = s
        .compute_totals_with_options("F", "f", "X", "x", options)
        .unwrap();
    assert_eq!(third.stats.coloring_preparations, 1);
    assert_eq!(third.stats.symbolic_analyses, 1);
    assert!(s.set_partial_values(id, &[1.0]).is_err());
}

#[test]
fn column_major_input_matches_row_major_and_output_layout() {
    let build = |column: bool| {
        let mut s = System::new();
        s.add_discipline("D", &[("x", 2)], &[("y", 3)]).unwrap();
        s.add_design_variable("D", "x").unwrap();
        s.add_response("D", "y").unwrap();
        s.setup().unwrap();
        if column {
            s.set_partial_column_major("D", "y", "x", 3, 2, &[1., 3., 5., 2., 4., 6.])
                .unwrap();
        } else {
            s.set_partial_row_major("D", "y", "x", 3, 2, &[1., 2., 3., 4., 5., 6.])
                .unwrap();
        }
        s.compute_totals("D", "y", "D", "x").unwrap()
    };
    let (row, column) = (build(false), build(true));
    assert_eq!(row, column);
    assert_eq!(column.data, vec![1., 3., 5., 2., 4., 6.]);
    assert_eq!(column.get(2, 1), 6.);
    assert_eq!(column.to_row_major(), vec![1., 2., 3., 4., 5., 6.]);
}

#[test]
fn block_callbacks_process_all_seeds_in_one_call() {
    let build = || {
        let mut s = System::new();
        s.add_discipline("A", &[("x", 3)], &[("y", 3)]).unwrap();
        s.add_discipline("B", &[("y", 3)], &[("f", 2)]).unwrap();
        s.connect("A", "y", "B", "y").unwrap();
        s.add_design_variable("A", "x").unwrap();
        s.add_response("B", "f").unwrap();
        s.setup().unwrap();
        s.set_partial_row_major("A", "y", "x", 3, 3, &[1., 2., 0., 0., 1., 3., 4., 0., 1.])
            .unwrap();
        s
    };
    let jacobian = [[1.0, -2.0, 0.5], [0.0, 3.0, 1.0]];
    let mut explicit = build();
    explicit
        .set_partial_row_major("B", "f", "y", 2, 3, &jacobian.concat())
        .unwrap();
    let expected = explicit.compute_totals("B", "f", "A", "x").unwrap();
    let mut s = build();
    let calls = Arc::new(AtomicUsize::new(0));
    let (fc, rc) = (calls.clone(), calls.clone());
    s.set_forward_block_solver(
        "B",
        move |input: MatRef<'_, f64>, mut out: MatMut<'_, f64>| {
            fc.fetch_add(1, Ordering::Relaxed);
            for j in 0..input.ncols() {
                for (r, row) in jacobian.iter().enumerate() {
                    out[(r, j)] = (0..3).map(|c| row[c] * input[(c, j)]).sum();
                }
            }
            Ok(())
        },
    )
    .unwrap();
    s.set_adjoint_block_solver(
        "B",
        move |seed: MatRef<'_, f64>, mut out: MatMut<'_, f64>| {
            rc.fetch_add(1, Ordering::Relaxed);
            for j in 0..seed.ncols() {
                for c in 0..3 {
                    out[(c, j)] = (0..2).map(|r| jacobian[r][c] * seed[(r, j)]).sum();
                }
            }
            Ok(())
        },
    )
    .unwrap();
    for direction in [Direction::Forward, Direction::Reverse] {
        let before = calls.load(Ordering::Relaxed);
        let result = s
            .compute_totals_with_options(
                "B",
                "f",
                "A",
                "x",
                Options::new(direction, Coloring::None),
            )
            .unwrap();
        close(&result.totals, &expected);
        assert_eq!(calls.load(Ordering::Relaxed), before + 1);
    }
    s.set_forward_block_solver("B", |_: MatRef<'_, f64>, _: MatMut<'_, f64>| {
        Err("boom".into())
    })
    .unwrap();
    let err = s.compute_totals_forward("B", "f", "A", "x").unwrap_err();
    assert_eq!(err.kind(), VinculumErrorKind::Callback);
    assert!(err.message().contains("boom"));
}

#[test]
fn concurrent_queries_share_one_system() {
    fn assert_sync<T: Send + Sync>() {}
    assert_sync::<System>();
    let s = chained_pairs(16);
    let expected = s.compute_totals_for_response("F", "f").unwrap();
    s.clear_factorizations();
    std::thread::scope(|scope| {
        for t in 0..6 {
            let s = &s;
            let expected = &expected;
            scope.spawn(move || {
                for _ in 0..5 {
                    let result = if t % 2 == 0 {
                        s.compute_totals_for_response("F", "f").unwrap()
                    } else {
                        let options = Options {
                            threads: 2,
                            ..Options::new(Direction::Forward, Coloring::Greedy)
                        };
                        let x = s
                            .compute_totals_with_options("F", "f", "X", "x", options)
                            .unwrap();
                        let mut all = expected.clone();
                        all.insert(("X".into(), "x".into()), x.totals);
                        all
                    };
                    for (key, value) in expected {
                        close(&result[key], value);
                    }
                }
            });
        }
    });
    // Two coupled groups, each factored once despite concurrent queries
    // racing on cold caches (factors may be rebuilt at most once per race).
    assert!(s.factorization_count() >= 4);
}

#[test]
fn caller_owned_totals_are_reused_and_errors_are_classified() {
    let s = chained_pairs(4);
    let mut out = DenseMatrix::default();
    let options = Options::default();
    s.compute_totals_into("F", "f", "X", "x", options, &mut out)
        .unwrap();
    let pointer = out.data.as_ptr();
    s.compute_totals_into("F", "f", "X", "x", options, &mut out)
        .unwrap();
    assert_eq!(pointer, out.data.as_ptr());
    let err = s.compute_totals("F", "missing", "X", "x").unwrap_err();
    assert_eq!(err.kind(), VinculumErrorKind::UnknownName);

    let mut singular = System::new();
    singular
        .add_discipline("D", &[("x", 1), ("loop", 1)], &[("y", 1)])
        .unwrap();
    singular.connect("D", "y", "D", "loop").unwrap();
    singular.add_design_variable("D", "x").unwrap();
    singular.add_response("D", "y").unwrap();
    singular.setup().unwrap();
    singular
        .set_partial_row_major("D", "y", "loop", 1, 1, &[1.0])
        .unwrap();
    let err = singular.compute_totals("D", "y", "D", "x").unwrap_err();
    assert_eq!(err.kind(), VinculumErrorKind::Singular);
    let mut late = System::new();
    assert_eq!(
        late.compute_totals("D", "y", "D", "x").unwrap_err().kind(),
        VinculumErrorKind::NotReady
    );
    late.setup().unwrap_err();
}
