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

use crate::{require, DMatrix, Error, Mat, MatMut};
use faer::{
    prelude::Solve,
    sparse::{SparseColMat, Triplet},
};
use std::sync::OnceLock;

#[derive(Debug, Clone)]
enum Storage {
    Dense(DMatrix<f64>),
    Csc {
        col_ptr: Vec<usize>,
        rows: Vec<usize>,
        values: Vec<f64>,
    },
}

/// Sparse CSC storage or an explicitly supplied dense matrix. Dense views of
/// sparse matrices are materialized only when explicitly requested.
#[derive(Debug, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    storage: Storage,
    dense_view: OnceLock<DMatrix<f64>>,
}

impl Matrix {
    pub fn dense(data: DMatrix<f64>) -> Result<Self, Error> {
        require(
            data.iter().all(|v| v.is_finite()),
            "derivatives must be finite",
        )?;
        Ok(Self {
            rows: data.nrows(),
            cols: data.ncols(),
            storage: Storage::Dense(data),
            dense_view: OnceLock::new(),
        })
    }

    /// Sort and coalesce triplets, retaining declared structural zeros.
    pub fn sparse(
        rows: usize,
        cols: usize,
        mut entries: Vec<(usize, usize, f64)>,
    ) -> Result<Self, Error> {
        require(
            entries
                .iter()
                .all(|&(r, c, v)| r < rows && c < cols && v.is_finite()),
            "invalid sparse entry",
        )?;
        entries.sort_unstable_by_key(|&(r, c, _)| (c, r));
        let mut col_ptr = vec![0; cols + 1];
        let mut row_indices = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        let mut previous = None;
        for (r, c, v) in entries {
            if previous == Some((r, c)) {
                *values.last_mut().unwrap() += v;
            } else {
                col_ptr[c + 1] += 1;
                row_indices.push(r);
                values.push(v);
                previous = Some((r, c));
            }
        }
        require(
            values.iter().all(|v: &f64| v.is_finite()),
            "partial sum overflow",
        )?;
        for j in 0..cols {
            col_ptr[j + 1] += col_ptr[j];
        }
        Ok(Self {
            rows,
            cols,
            storage: Storage::Csc {
                col_ptr,
                rows: row_indices,
                values,
            },
            dense_view: OnceLock::new(),
        })
    }

    pub fn nrows(&self) -> usize {
        self.rows
    }
    pub fn ncols(&self) -> usize {
        self.cols
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    pub fn is_sparse(&self) -> bool {
        matches!(self.storage, Storage::Csc { .. })
    }
    pub fn dense_view_is_cached(&self) -> bool {
        self.dense_view.get().is_some()
    }
    pub fn stored_entries(&self) -> usize {
        match &self.storage {
            Storage::Dense(m) => m.len(),
            Storage::Csc { values, .. } => values.len(),
        }
    }

    pub fn as_dense(&self) -> &DMatrix<f64> {
        if let Storage::Dense(matrix) = &self.storage {
            return matrix;
        }
        self.dense_view.get_or_init(|| {
            let mut matrix = DMatrix::zeros(self.rows, self.cols);
            self.for_each(|r, c, v| matrix[(r, c)] = v);
            matrix
        })
    }

    /// Visit structural entries, including explicit zeros in sparse storage.
    pub fn for_each(&self, mut f: impl FnMut(usize, usize, f64)) {
        match &self.storage {
            Storage::Dense(m) => {
                for col in 0..self.cols {
                    for row in 0..self.rows {
                        let v = m[(row, col)];
                        if v != 0.0 {
                            f(row, col, v);
                        }
                    }
                }
            }
            Storage::Csc {
                col_ptr,
                rows,
                values,
            } => {
                for col in 0..self.cols {
                    for k in col_ptr[col]..col_ptr[col + 1] {
                        f(rows[k], col, values[k]);
                    }
                }
            }
        }
    }

    pub fn faer_dense(&self) -> Mat<f64> {
        let mut matrix = Mat::zeros(self.rows, self.cols);
        self.for_each(|r, c, v| matrix[(r, c)] = v);
        matrix
    }

    pub fn faer_sparse(&self) -> Result<SparseColMat<usize, f64>, Error> {
        // CSC is already sorted and deduplicated; avoid an O(n²) scan and
        // another triplet sort when feeding sparse factorization.
        if let Storage::Csc {
            col_ptr,
            rows,
            values,
        } = &self.storage
        {
            let symbolic = faer::sparse::SymbolicSparseColMat::new_checked(
                self.rows,
                self.cols,
                col_ptr.clone(),
                None,
                rows.clone(),
            );
            return Ok(SparseColMat::new(symbolic, values.clone()));
        }
        let mut triplets = Vec::new();
        self.for_each(|r, c, v| triplets.push(Triplet::new(r, c, v)));
        SparseColMat::try_new_from_triplets(self.rows, self.cols, &triplets)
            .map_err(|e| Error(format!("sparse matrix construction failed: {e:?}")))
    }

    /// Multiply into a reusable output. Sparse multiplication touches only
    /// stored entries; dense multiplication uses faer's optimized kernels.
    pub fn multiply_into(&self, transpose: bool, input: &Mat<f64>, output: &mut Mat<f64>) {
        let out_rows = if transpose { self.cols } else { self.rows };
        debug_assert_eq!(output.nrows(), out_rows);
        debug_assert_eq!(output.ncols(), input.ncols());
        match &self.storage {
            Storage::Dense(m) => {
                let view =
                    faer::MatRef::from_column_major_slice(m.as_slice(), self.rows, self.cols);
                let view = if transpose { view.transpose() } else { view };
                faer::linalg::matmul::matmul(
                    output.as_mut(),
                    faer::Accum::Replace,
                    view,
                    input.as_ref(),
                    1.0,
                    faer::Par::Seq,
                );
            }
            Storage::Csc { .. } => {
                output.fill(0.0);
                self.for_each(|r, c, v| {
                    let (r, c) = if transpose { (c, r) } else { (r, c) };
                    for j in 0..input.ncols() {
                        output[(r, j)] += v * input[(c, j)];
                    }
                });
            }
        }
    }
}

/// Rust LU factors reused for either A or Aᵀ solves without reassembly.
pub enum Factorization {
    Dense(faer::linalg::solvers::PartialPivLu<f64>),
    Sparse(Box<faer::sparse::linalg::solvers::Lu<usize, f64>>),
}

impl Factorization {
    pub fn new(matrix: &Matrix, sparse: bool) -> Result<Self, Error> {
        require(
            matrix.rows > 0 && matrix.rows == matrix.cols,
            "LU matrix must be nonempty and square",
        )?;
        if sparse {
            let lu = matrix
                .faer_sparse()?
                .sp_lu()
                .map_err(|e| Error(format!("sparse LU failed: {e:?}")))?;
            Ok(Self::Sparse(Box::new(lu)))
        } else {
            let lu = matrix.faer_dense().partial_piv_lu();
            let u = lu.U();
            require(
                (0..matrix.rows).all(|i| u[(i, i)] != 0.0 && u[(i, i)].is_finite()),
                "singular residual Jacobian",
            )?;
            Ok(Self::Dense(lu))
        }
    }

    pub fn solve_in_place(&self, transpose: bool, rhs: MatMut<'_, f64>) {
        match self {
            Self::Dense(lu) => {
                if transpose {
                    lu.solve_transpose_in_place(rhs);
                } else {
                    lu.solve_in_place(rhs);
                }
            }
            Self::Sparse(lu) => {
                if transpose {
                    lu.solve_transpose_in_place(rhs);
                } else {
                    lu.solve_in_place(rhs);
                }
            }
        }
    }
}
