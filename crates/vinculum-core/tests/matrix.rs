use vinculum_core::{DMatrix, Factorization, Mat, Matrix};

#[test]
fn sparse_dense_projection_and_transpose_solutions_agree() {
    let dense = Matrix::dense(DMatrix::from_row_slice(
        3,
        3,
        &[2., 1., 0., -1., 3., 0., 0., 1., 4.],
    ))
    .unwrap();
    let mut entries = Vec::new();
    dense.for_each(|r, c, v| entries.push((r, c, v)));
    let sparse = Matrix::sparse(3, 3, entries).unwrap();
    for transpose in [false, true] {
        let input = Mat::from_fn(3, 2, |r, c| (1 + r + c) as f64);
        let mut a = Mat::zeros(3, 2);
        let mut b = Mat::zeros(3, 2);
        dense.multiply_into(transpose, &input, &mut a);
        sparse.multiply_into(transpose, &input, &mut b);
        for c in 0..2 {
            for r in 0..3 {
                assert!((a[(r, c)] - b[(r, c)]).abs() < 1e-12);
            }
        }
        for use_sparse in [false, true] {
            let factor = Factorization::new(&sparse, use_sparse).unwrap();
            let mut solved = input.clone();
            factor.solve_in_place(transpose, solved.as_mut());
            sparse.multiply_into(transpose, &solved, &mut b);
            for c in 0..2 {
                for r in 0..3 {
                    assert!((input[(r, c)] - b[(r, c)]).abs() < 1e-12);
                }
            }
        }
    }
    assert!(!sparse.dense_view_is_cached());
}

#[test]
fn sparse_storage_scales_with_nonzeros_and_sums_duplicates() {
    let n = 100_000;
    let m = Matrix::sparse(n, n, (0..n).map(|i| (i, i, 1.)).collect()).unwrap();
    assert_eq!(m.stored_entries(), n);
    assert!(!m.dense_view_is_cached());
    let duplicate = Matrix::sparse(1, 1, vec![(0, 0, 1.), (0, 0, -1.)]).unwrap();
    assert_eq!(duplicate.stored_entries(), 1);
    assert_eq!(duplicate.as_dense()[(0, 0)], 0.);
    assert!(Matrix::sparse(1, 1, vec![(1, 0, 1.)]).is_err());
}
