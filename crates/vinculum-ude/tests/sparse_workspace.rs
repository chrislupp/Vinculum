use vinculum_ude::{DMatrix, Linearization, Matrix, Options, System};

#[test]
fn large_sparse_assembly_and_solve_never_materialize_square_dense_storage() {
    let n = 10_000;
    let mut s = System::new();
    s.add_discipline("D", &[("x", 1), ("loop", n)], &[("y", n)])
        .unwrap();
    s.connect("D", "y", "D", "loop").unwrap();
    s.add_design_variable("D", "x").unwrap();
    s.add_response("D", "y").unwrap();
    s.setup().unwrap();
    let indices: Vec<_> = (0..n).collect();
    let values = vec![0.5; n];
    s.set_partial_sparse("D", "y", "loop", n, n, &indices, &indices, &values)
        .unwrap();
    s.set_partial_sparse("D", "y", "x", n, 1, &indices, &vec![0; n], &vec![1.; n])
        .unwrap();
    let lin = s.assemble().unwrap();
    assert!(lin.state_storage().is_sparse());
    assert_eq!(lin.state_storage().stored_entries(), n);
    let plan = lin.prepare(Options::optimized()).unwrap();
    let mut work = plan.workspace();
    let stats = plan.solve_into(&mut work).unwrap();
    assert_eq!(stats.factorizations, 0);
    assert!(work.totals.iter().all(|v| (*v - 2.).abs() < 1e-12));
    assert!(!lin.state_storage().dense_view_is_cached());
    let pointer = work.totals.as_ptr();
    plan.solve_into(&mut work).unwrap();
    assert_eq!(pointer, work.totals.as_ptr());
}

#[test]
fn sparse_general_residuals_and_cross_plan_workspaces() {
    let lin = Linearization::from_matrices(
        Matrix::sparse(2, 2, vec![(0, 0, 2.), (1, 1, 4.)]).unwrap(),
        Matrix::sparse(2, 2, vec![(0, 0, 1.), (1, 1, 1.)]).unwrap(),
        Matrix::sparse(2, 2, vec![(0, 0, 1.), (1, 1, 1.)]).unwrap(),
        Matrix::sparse(2, 2, vec![(0, 0, 1.)]).unwrap(),
    )
    .unwrap();
    let plan = lin.prepare(Options::optimized()).unwrap();
    let mut work = plan.workspace();
    plan.solve_into(&mut work).unwrap();
    assert_eq!(
        work.totals,
        DMatrix::from_row_slice(2, 2, &[1.5, 0., 0., 0.25])
    );
    let other = Linearization::new(
        DMatrix::identity(1, 1),
        DMatrix::identity(1, 1),
        DMatrix::identity(1, 1),
        DMatrix::zeros(1, 1),
    )
    .unwrap();
    assert!(other
        .prepare(Options::optimized())
        .unwrap()
        .solve_into(&mut work)
        .is_err());
}

fn coupled(scale: f64, extra: bool) -> System {
    let n = 30;
    let mut s = System::new();
    s.add_discipline("A", &[("x", n), ("b", n)], &[("a", n)])
        .unwrap();
    s.add_discipline("B", &[("a", n)], &[("b", n)]).unwrap();
    s.connect("A", "a", "B", "a").unwrap();
    s.connect("B", "b", "A", "b").unwrap();
    s.add_design_variable("A", "x").unwrap();
    s.add_response("B", "b").unwrap();
    s.setup().unwrap();
    let eye: Vec<usize> = (0..n).collect();
    s.set_partial_sparse("A", "a", "x", n, n, &eye, &eye, &vec![1.0; n])
        .unwrap();
    let mut rows = eye.clone();
    let mut cols = eye.clone();
    let mut values: Vec<f64> = (0..n).map(|i| scale * (0.3 + 0.01 * i as f64)).collect();
    if extra {
        rows.push(0);
        cols.push(n - 1);
        values.push(0.05);
    }
    s.set_partial_sparse("A", "a", "b", n, n, &rows, &cols, &values)
        .unwrap();
    s.set_partial_sparse("B", "b", "a", n, n, &eye, &eye, &vec![0.5; n])
        .unwrap();
    s
}

#[test]
fn analysis_is_reused_across_operating_points_with_the_same_structure() {
    let options = Options::optimized();
    let first = coupled(1.0, false).assemble().unwrap();
    let analysis = first.analyze(options).unwrap();
    for scale in [0.5, 1.5] {
        let lin = coupled(scale, false).assemble().unwrap();
        let reused = lin.prepare_with(&analysis).unwrap().solve().unwrap();
        let fresh = lin.solve(options).unwrap();
        for (a, b) in reused.totals.iter().zip(fresh.totals.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        assert!(reused.stats.reciprocal_condition.unwrap() > 1e-3);
    }
    let different = coupled(1.0, true).assemble().unwrap();
    let err = different.prepare_with(&analysis).err().unwrap();
    assert_eq!(err.kind(), vinculum_ude::ErrorKind::InvalidInput);
}

#[test]
fn threaded_solves_match_sequential_solves() {
    let lin = coupled(1.0, true).assemble().unwrap();
    let reference = lin.solve(Options::default()).unwrap().totals;
    for threads in [2, 0] {
        for base in [Options::default(), Options::optimized()] {
            let options = Options { threads, ..base };
            let result = lin.solve(options).unwrap().totals;
            for (a, b) in result.iter().zip(reference.iter()) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn partial_handles_update_values_without_restructuring() {
    let mut s = coupled(1.0, false);
    let id = s.partial_id("B", "b", "a").unwrap();
    let before = s.assemble().unwrap();
    let analysis = before.analyze(Options::optimized()).unwrap();
    s.set_partial_values(id, &[0.25; 30]).unwrap();
    let after = s.assemble().unwrap();
    assert!(analysis.matches(&after));
    let reused = after
        .prepare_with(&analysis)
        .unwrap()
        .solve()
        .unwrap()
        .totals;
    let mut fresh = coupled(1.0, false);
    let eye: Vec<usize> = (0..30).collect();
    fresh
        .set_partial_sparse("B", "b", "a", 30, 30, &eye, &eye, &[0.25; 30])
        .unwrap();
    let expected = fresh.compute_all_totals(Options::default()).unwrap().totals;
    for (a, b) in reused.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
}
