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
    let values = vec![0.5; n as usize];
    s.set_partial_sparse("D", "y", "loop", n, n, &indices, &indices, &values)
        .unwrap();
    s.set_partial_sparse(
        "D",
        "y",
        "x",
        n,
        1,
        &indices,
        &vec![0; n as usize],
        &vec![1.; n as usize],
    )
    .unwrap();
    let lin = s.assemble().unwrap();
    assert!(lin.state_storage().is_sparse());
    assert_eq!(lin.state_storage().stored_entries(), n as usize);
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
