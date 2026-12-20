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
