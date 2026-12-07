//! Sparse CSC and dense matrix storage with cache-friendly block products.
use crate::{require, DMatrix, Error, ErrorKind, Mat, MatMut, MatRef};
use faer::reborrow::ReborrowMut;
use faer::sparse::{SparseColMat, SparseColMatRef, SymbolicSparseColMatRef, Triplet};
use faer::Par;
use std::sync::OnceLock;

/// Memory order of a caller-supplied dense slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Consecutive values traverse a row: `data[r * cols + c]`.
    RowMajor,
    /// Consecutive values traverse a column: `data[c * rows + r]`.
    ColumnMajor,
}

#[derive(Debug, Clone)]
enum Storage {
    Dense(DMatrix<f64>),
    Csc {
        col_ptr: Vec<usize>,
        rows: Vec<usize>,
        values: Vec<f64>,
    },
}

/// Sparse CSC storage or an explicitly supplied dense matrix.
///
/// Sparse storage keeps declared structural zeros. Dense views of sparse
/// matrices are materialized only when explicitly requested, or when a block
/// product is dense enough that a cached dense GEMM is cheaper.
#[derive(Debug, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    storage: Storage,
    dense_view: OnceLock<DMatrix<f64>>,
}

/// Sparse operands at or above this structural density use a cached dense
/// view and GEMM for block products, once large enough to amortize it.
const DENSE_KERNEL_DENSITY: f64 = 0.25;
const DENSE_KERNEL_MIN_ENTRIES: usize = 1024;
/// Products up to this many multiply-adds use a direct indexed loop.
const SMALL_PRODUCT_WORK: usize = 256;
/// Minimum multiply-adds before a block product is split across threads.
const PARALLEL_PRODUCT_WORK: usize = 1 << 18;

impl Matrix {
    /// Wraps a dense matrix; all entries must be finite.
    pub fn dense(data: DMatrix<f64>) -> Result<Self, Error> {
        require(
            data.iter().all(|v| v.is_finite()),
            ErrorKind::InvalidInput,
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
            ErrorKind::InvalidInput,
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
            ErrorKind::InvalidInput,
            "partial sum overflow",
        )?;
        for j in 0..cols {
            col_ptr[j + 1] += col_ptr[j];
        }
        Ok(Self::from_csc_unchecked(
            rows,
            cols,
            col_ptr,
            row_indices,
            values,
        ))
    }

    /// Validated construction from compressed sparse column arrays. Row
    /// indices must be strictly increasing within each column.
    pub fn from_csc(
        rows: usize,
        cols: usize,
        col_ptr: Vec<usize>,
        row_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, Error> {
        require(
            col_ptr.len() == cols + 1
                && col_ptr.first() == Some(&0)
                && col_ptr.last() == Some(&row_indices.len())
                && row_indices.len() == values.len()
                && col_ptr.windows(2).all(|w| w[0] <= w[1]),
            ErrorKind::InvalidInput,
            "invalid CSC column pointers",
        )?;
        for c in 0..cols {
            let column = &row_indices[col_ptr[c]..col_ptr[c + 1]];
            require(
                column.windows(2).all(|w| w[0] < w[1]) && column.iter().all(|&r| r < rows),
                ErrorKind::InvalidInput,
                "CSC row indices must be sorted, unique, and in bounds",
            )?;
        }
        require(
            values.iter().all(|v| v.is_finite()),
            ErrorKind::InvalidInput,
            "derivatives must be finite",
        )?;
        Ok(Self::from_csc_unchecked(
            rows,
            cols,
            col_ptr,
            row_indices,
            values,
        ))
    }

    fn from_csc_unchecked(
        rows: usize,
        cols: usize,
        col_ptr: Vec<usize>,
        row_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> Self {
        Self {
            rows,
            cols,
            storage: Storage::Csc {
                col_ptr,
                rows: row_indices,
                values,
            },
            dense_view: OnceLock::new(),
        }
    }

    /// Sparse storage from a dense slice in the given layout. With
    /// `drop_zeros`, exact zeros are not stored as structural entries.
    pub fn from_slice(
        rows: usize,
        cols: usize,
        layout: Layout,
        data: &[f64],
        drop_zeros: bool,
    ) -> Result<Self, Error> {
        require(
            rows.checked_mul(cols) == Some(data.len()),
            ErrorKind::InvalidInput,
            "partial data length mismatch",
        )?;
        require(
            data.iter().all(|v| v.is_finite()),
            ErrorKind::InvalidInput,
            "derivatives must be finite",
        )?;
        let mut col_ptr = Vec::with_capacity(cols + 1);
        let mut row_indices = Vec::with_capacity(data.len());
        let mut values = Vec::with_capacity(data.len());
        col_ptr.push(0);
        for c in 0..cols {
            for r in 0..rows {
                let v = match layout {
                    Layout::RowMajor => data[r * cols + c],
                    Layout::ColumnMajor => data[c * rows + r],
                };
                if !drop_zeros || v != 0.0 {
                    row_indices.push(r);
                    values.push(v);
                }
            }
            col_ptr.push(row_indices.len());
        }
        Ok(Self::from_csc_unchecked(
            rows,
            cols,
            col_ptr,
            row_indices,
            values,
        ))
    }

    /// Number of rows.
    pub fn nrows(&self) -> usize {
        self.rows
    }
    /// Number of columns.
    pub fn ncols(&self) -> usize {
        self.cols
    }
    /// `(rows, cols)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    /// Whether storage is compressed sparse column.
    pub fn is_sparse(&self) -> bool {
        matches!(self.storage, Storage::Csc { .. })
    }
    /// Whether a dense view has been materialized and cached.
    pub fn dense_view_is_cached(&self) -> bool {
        self.dense_view.get().is_some()
    }
    /// Stored entries: structural nonzeros for CSC, all entries when dense.
    pub fn stored_entries(&self) -> usize {
        match &self.storage {
            Storage::Dense(m) => m.len(),
            Storage::Csc { values, .. } => values.len(),
        }
    }
    /// Fraction of entries stored.
    pub fn density(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            0.0
        } else {
            self.stored_entries() as f64 / total as f64
        }
    }

    /// Borrow the CSC arrays `(col_ptr, row_indices, values)`.
    pub fn csc(&self) -> Option<(&[usize], &[usize], &[f64])> {
        match &self.storage {
            Storage::Csc {
                col_ptr,
                rows,
                values,
            } => Some((col_ptr, rows, values)),
            Storage::Dense(_) => None,
        }
    }

    /// Stored values: CSC order for sparse storage, column-major when dense.
    pub fn values(&self) -> &[f64] {
        match &self.storage {
            Storage::Dense(m) => m.as_slice(),
            Storage::Csc { values, .. } => values,
        }
    }

    /// Replace the stored values while retaining the structure.
    pub fn set_values(&mut self, new_values: &[f64]) -> Result<(), Error> {
        require(
            new_values.len() == self.stored_entries(),
            ErrorKind::InvalidInput,
            "value count must match the stored structure",
        )?;
        require(
            new_values.iter().all(|v| v.is_finite()),
            ErrorKind::InvalidInput,
            "derivatives must be finite",
        )?;
        match &mut self.storage {
            Storage::Dense(m) => m.as_mut_slice().copy_from_slice(new_values),
            Storage::Csc { values, .. } => values.copy_from_slice(new_values),
        }
        self.dense_view = OnceLock::new();
        Ok(())
    }

    /// Whether both matrices have identical shape and stored structure.
    pub fn same_structure(&self, other: &Matrix) -> bool {
        if self.shape() != other.shape() {
            return false;
        }
        match (&self.storage, &other.storage) {
            (Storage::Dense(_), Storage::Dense(_)) => true,
            (
                Storage::Csc {
                    col_ptr: a,
                    rows: b,
                    ..
                },
                Storage::Csc {
                    col_ptr: c,
                    rows: d,
                    ..
                },
            ) => a == c && b == d,
            _ => false,
        }
    }

    /// Dense view; cached for sparse storage.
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

    /// Visit structural entries in column order, including explicit zeros in
    /// sparse storage. Dense storage skips zeros.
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

    /// Owned faer dense copy.
    pub fn faer_dense(&self) -> Mat<f64> {
        let mut matrix = Mat::zeros(self.rows, self.cols);
        self.for_each(|r, c, v| matrix[(r, c)] = v);
        matrix
    }

    /// Borrowed faer view of CSC storage without copying.
    pub fn faer_sparse_ref(&self) -> Option<SparseColMatRef<'_, usize, f64>> {
        let (col_ptr, rows, values) = self.csc()?;
        let symbolic =
            SymbolicSparseColMatRef::new_checked(self.rows, self.cols, col_ptr, None, rows);
        Some(SparseColMatRef::new(symbolic, values))
    }

    /// Owned faer sparse matrix (copies CSC storage).
    pub fn faer_sparse(&self) -> Result<SparseColMat<usize, f64>, Error> {
        if let Some((col_ptr, rows, values)) = self.csc() {
            let symbolic = faer::sparse::SymbolicSparseColMat::new_checked(
                self.rows,
                self.cols,
                col_ptr.to_vec(),
                None,
                rows.to_vec(),
            );
            return Ok(SparseColMat::new(symbolic, values.to_vec()));
        }
        let mut triplets = Vec::new();
        self.for_each(|r, c, v| triplets.push(Triplet::new(r, c, v)));
        SparseColMat::try_new_from_triplets(self.rows, self.cols, &triplets).map_err(|e| {
            Error::new(
                ErrorKind::Backend,
                format!("sparse matrix construction failed: {e:?}"),
            )
        })
    }

    /// Converts dense storage to CSC (dropping zeros); CSC is cloned.
    pub fn to_sparse(&self) -> Matrix {
        match &self.storage {
            Storage::Csc { .. } => self.clone(),
            Storage::Dense(m) => Self::from_slice(
                self.rows,
                self.cols,
                Layout::ColumnMajor,
                m.as_slice(),
                true,
            )
            .expect("dense storage is finite and correctly sized"),
        }
    }

    /// Induced matrix one-norm (maximum absolute column sum).
    pub fn norm_one(&self) -> f64 {
        let mut sums = vec![0.0f64; self.cols];
        self.for_each(|_, c, v| sums[c] += v.abs());
        sums.into_iter().fold(0.0, f64::max)
    }

    /// `output = op(self) · input`, reusing the output allocation.
    pub fn multiply_into(&self, transpose: bool, input: &Mat<f64>, output: &mut Mat<f64>) {
        output.fill(0.0);
        self.mul_acc(transpose, 1.0, input.as_ref(), output.as_mut(), Par::Seq);
    }

    /// `output += alpha · op(self) · input`.
    ///
    /// Sparse products stream each right-hand-side column contiguously.
    /// Dense, or sufficiently dense sparse, operands use faer GEMM. With a
    /// parallel `par`, large products split independent columns across
    /// threads of the current rayon pool.
    pub fn mul_acc(
        &self,
        transpose: bool,
        alpha: f64,
        input: MatRef<'_, f64>,
        output: MatMut<'_, f64>,
        par: Par,
    ) {
        let (out_rows, in_rows) = if transpose {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        };
        assert_eq!(output.nrows(), out_rows, "product output rows");
        assert_eq!(input.nrows(), in_rows, "product input rows");
        assert_eq!(output.ncols(), input.ncols(), "product widths");
        if input.ncols() == 0 || self.stored_entries() == 0 {
            return;
        }
        let dense = match &self.storage {
            Storage::Dense(m) => Some(m),
            Storage::Csc { values, .. } => (values.len() >= DENSE_KERNEL_MIN_ENTRIES
                && self.density() >= DENSE_KERNEL_DENSITY)
                .then(|| self.as_dense()),
        };
        if let Some(m) = dense {
            let view = MatRef::from_column_major_slice(m.as_slice(), self.rows, self.cols);
            let view = if transpose { view.transpose() } else { view };
            faer::linalg::matmul::matmul(output, faer::Accum::Add, view, input, alpha, par);
            return;
        }
        let Storage::Csc {
            col_ptr,
            rows,
            values,
        } = &self.storage
        else {
            unreachable!()
        };
        let kernel = |input: MatRef<'_, f64>, mut output: MatMut<'_, f64>| {
            for j in 0..input.ncols() {
                let x = input.col(j);
                let mut y = output.rb_mut().col_mut(j);
                match (x.try_as_col_major(), y.rb_mut().try_as_col_major_mut()) {
                    (Some(x), Some(y)) => csc_column_kernel(
                        transpose,
                        alpha,
                        col_ptr,
                        rows,
                        values,
                        x.as_slice(),
                        y.as_slice_mut(),
                    ),
                    _ => {
                        let xs: Vec<f64> = (0..x.nrows()).map(|i| x[i]).collect();
                        let mut ys: Vec<f64> = (0..y.nrows()).map(|i| y[i]).collect();
                        csc_column_kernel(transpose, alpha, col_ptr, rows, values, &xs, &mut ys);
                        for (i, v) in ys.into_iter().enumerate() {
                            y[i] = v;
                        }
                    }
                }
            }
        };
        let work = values.len().saturating_mul(input.ncols());
        if work <= SMALL_PRODUCT_WORK {
            // Tiny products: skip slicing and splitting overhead.
            let mut output = output;
            for j in 0..input.ncols() {
                for c in 0..self.cols {
                    for k in col_ptr[c]..col_ptr[c + 1] {
                        let (r, v) = (rows[k], alpha * values[k]);
                        if transpose {
                            output[(c, j)] += v * input[(r, j)];
                        } else {
                            output[(r, j)] += v * input[(c, j)];
                        }
                    }
                }
            }
            return;
        }
        split_columns(par, work, input, output, &kernel);
    }

    /// `output[:, target(c)] += alpha · self[:, c]` for each column `c`, with
    /// row `r` of `self` landing in row `r` of `output`. Used to inject unit
    /// (or color-compressed) seeds without forming a seed matrix.
    pub fn add_columns_into(
        &self,
        alpha: f64,
        mut output: MatMut<'_, f64>,
        target: impl Fn(usize) -> usize,
    ) {
        assert_eq!(output.nrows(), self.rows, "column scatter rows");
        match &self.storage {
            Storage::Dense(m) => {
                for c in 0..self.cols {
                    let t = target(c);
                    for r in 0..self.rows {
                        output[(r, t)] += alpha * m[(r, c)];
                    }
                }
            }
            Storage::Csc {
                col_ptr,
                rows,
                values,
            } => {
                for c in 0..self.cols {
                    let mut y = output.rb_mut().col_mut(target(c));
                    for k in col_ptr[c]..col_ptr[c + 1] {
                        y[rows[k]] += alpha * values[k];
                    }
                }
            }
        }
    }
}

fn csc_column_kernel(
    transpose: bool,
    alpha: f64,
    col_ptr: &[usize],
    rows: &[usize],
    values: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    let cols = col_ptr.len() - 1;
    if transpose {
        for (c, out) in y.iter_mut().enumerate().take(cols) {
            let (start, end) = (col_ptr[c], col_ptr[c + 1]);
            let mut sum = 0.0;
            for (&r, &v) in rows[start..end].iter().zip(&values[start..end]) {
                sum += v * x[r];
            }
            *out += alpha * sum;
        }
    } else {
        for (c, &xc) in x.iter().enumerate().take(cols) {
            if xc == 0.0 {
                continue;
            }
            let scale = alpha * xc;
            let (start, end) = (col_ptr[c], col_ptr[c + 1]);
            for (&r, &v) in rows[start..end].iter().zip(&values[start..end]) {
                y[r] += v * scale;
            }
        }
    }
}

/// Apply `kernel` to column blocks, recursively splitting across rayon when
/// parallelism is requested and the product is large enough.
pub(crate) fn split_columns<F>(
    par: Par,
    work: usize,
    input: MatRef<'_, f64>,
    output: MatMut<'_, f64>,
    kernel: &F,
) where
    F: Fn(MatRef<'_, f64>, MatMut<'_, f64>) + Sync,
{
    let threads = match par {
        Par::Seq => 1,
        Par::Rayon(n) => n.get(),
    };
    let width = input.ncols();
    if threads <= 1 || width < 2 || work < PARALLEL_PRODUCT_WORK {
        kernel(input, output);
        return;
    }
    let half = width / 2;
    let (left_in, right_in) = input.split_at_col(half);
    let (left_out, right_out) = output.split_at_col_mut(half);
    let left_par = Par::rayon(threads.div_ceil(2));
    let right_par = Par::rayon(threads / 2);
    rayon::join(
        || split_columns(left_par, work / 2, left_in, left_out, kernel),
        || split_columns(right_par, work / 2, right_in, right_out, kernel),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_and_structure_tracking() {
        let row =
            Matrix::from_slice(2, 3, Layout::RowMajor, &[1., 2., 0., 4., 5., 6.], true).unwrap();
        let col =
            Matrix::from_slice(2, 3, Layout::ColumnMajor, &[1., 4., 2., 5., 0., 6.], true).unwrap();
        assert!(row.same_structure(&col));
        assert_eq!(row.values(), col.values());
        assert_eq!(row.stored_entries(), 5);
        let kept =
            Matrix::from_slice(2, 3, Layout::RowMajor, &[1., 2., 0., 4., 5., 6.], false).unwrap();
        assert!(!kept.same_structure(&row));
        assert!(Matrix::from_csc(2, 2, vec![0, 2, 2], vec![1, 0], vec![1., 1.]).is_err());
    }

    #[test]
    fn products_match_dense_reference_in_both_orientations() {
        let entries: Vec<_> = (0..40)
            .flat_map(|c| (0..30).map(move |r| (r, c, ((r * 7 + c * 3) % 5) as f64 - 2.0)))
            .filter(|e| (e.0 + e.1) % 3 != 0)
            .collect();
        let sparse = Matrix::sparse(30, 40, entries).unwrap();
        let dense = sparse.as_dense().clone();
        for transpose in [false, true] {
            let (n_in, n_out) = if transpose { (30, 40) } else { (40, 30) };
            let input = Mat::from_fn(n_in, 5, |r, c| (r as f64 - c as f64) * 0.1);
            let mut out = Mat::from_fn(n_out, 5, |_, _| 1.0);
            let fresh = Matrix::sparse(30, 40, {
                let mut e = Vec::new();
                sparse.for_each(|r, c, v| e.push((r, c, v)));
                e
            })
            .unwrap();
            fresh.mul_acc(transpose, 2.0, input.as_ref(), out.as_mut(), Par::Seq);
            for j in 0..5 {
                for i in 0..n_out {
                    let mut expected = 1.0;
                    for k in 0..n_in {
                        let a = if transpose {
                            dense[(k, i)]
                        } else {
                            dense[(i, k)]
                        };
                        expected += 2.0 * a * input[(k, j)];
                    }
                    assert!((out[(i, j)] - expected).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn dense_kernel_and_parallel_split_agree_with_sequential_sparse() {
        let entries: Vec<_> = (0..50)
            .flat_map(|c| (0..60).map(move |r| (r, c, ((r * 5 + c * 11) % 7) as f64 - 3.0)))
            .collect();
        let sparse = Matrix::sparse(60, 50, entries).unwrap();
        let dense = Matrix::dense(sparse.as_dense().clone()).unwrap();
        let fresh = Matrix::sparse(60, 50, {
            let mut e = Vec::new();
            sparse.for_each(|r, c, v| e.push((r, c, v)));
            e
        })
        .unwrap();
        for transpose in [false, true] {
            let n_in = if transpose { 60 } else { 50 };
            let n_out = 110 - n_in;
            let input = Mat::from_fn(n_in, 128, |r, c| ((r + 3 * c) % 13) as f64 - 6.0);
            let mut expected = Mat::<f64>::zeros(n_out, 128);
            let mut reference = Vec::new();
            fresh.for_each(|r, c, v| reference.push((r, c, v)));
            for j in 0..128 {
                for &(r, c, v) in &reference {
                    let (o, i) = if transpose { (c, r) } else { (r, c) };
                    expected[(o, j)] += v * input[(i, j)];
                }
            }
            for matrix in [&fresh, &dense] {
                for par in [Par::Seq, Par::rayon(4)] {
                    let mut out = Mat::<f64>::zeros(n_out, 128);
                    matrix.mul_acc(transpose, 1.0, input.as_ref(), out.as_mut(), par);
                    for j in 0..128 {
                        for i in 0..n_out {
                            assert!((out[(i, j)] - expected[(i, j)]).abs() < 1e-9);
                        }
                    }
                }
            }
            assert!(fresh.dense_view_is_cached());
        }
    }
}
