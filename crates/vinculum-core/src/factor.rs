//! LU factorizations with explicit parallelism, reusable symbolic analysis,
//! block-triangular decomposition, and reciprocal condition estimates.
use crate::{require, scc, Error, ErrorKind, Mat, MatMut, Matrix};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::lu::partial_pivoting::{factor as dense_factor, solve as dense_solve};
use faer::perm::PermRef;
use faer::reborrow::ReborrowMut;
use faer::sparse::linalg::lu::{factorize_symbolic_lu, LuRef, NumericLu, SymbolicLu};
use faer::sparse::linalg::LuError;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, Par};
use rayon::prelude::*;
use std::sync::Arc;

/// Local LU method selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LuMethod {
    /// Dense LU for small or relatively dense irreducible blocks, sparse LU
    /// otherwise.
    #[default]
    Auto,
    /// Always dense partial-pivoting LU.
    Dense,
    /// Always sparse LU with a fill-reducing column ordering.
    Sparse,
}

/// Irreducible blocks up to this dimension always use dense LU under
/// [`LuMethod::Auto`].
pub const AUTO_DENSE_MAX_DIM: usize = 64;
/// Larger blocks at or above this structural density use dense LU under
/// [`LuMethod::Auto`] without further analysis.
pub const AUTO_DENSE_DENSITY: f64 = 0.5;
/// Otherwise, [`LuMethod::Auto`] predicts fill from a symbolic Cholesky
/// factorization of the symmetrized pattern `A + Aᵀ` under an approximate
/// minimum degree ordering, and uses dense LU when the predicted factor
/// storage (supernodal blocks included) reaches this multiple of the lower
/// triangle. Structural density alone is a poor predictor: block-cyclic or
/// banded patterns stay sparse under elimination even when 6–12% dense,
/// while random patterns fill in below 2%. Calibrated on random, banded, and
/// block-ring patterns of 512–4096 unknowns.
pub const AUTO_DENSE_FILL: f64 = 1.0;
/// Under [`LuMethod::Auto`], block-triangular decomposition is used only when
/// the average diagonal block has at least this dimension.
pub const AUTO_MIN_AVERAGE_BLOCK: usize = 16;
/// Factorizations with a reciprocal one-norm condition estimate below this
/// threshold are rejected as numerically singular.
pub const SINGULAR_RCOND: f64 = f64::EPSILON;
const SMALL_DENSE: usize = 16;

impl LuMethod {
    /// Whether an irreducible `n × n` block with the given CSC pattern uses
    /// dense LU.
    pub fn uses_dense(self, n: usize, col_ptr: &[usize], rows: &[usize]) -> bool {
        match self {
            Self::Dense => true,
            Self::Sparse => false,
            Self::Auto => {
                n <= AUTO_DENSE_MAX_DIM
                    || rows.len() as f64 >= AUTO_DENSE_DENSITY * (n as f64) * (n as f64)
                    || predicted_fill(n, col_ptr, rows).is_some_and(|f| f >= AUTO_DENSE_FILL)
            }
        }
    }
}

/// Symbolic Cholesky factor storage of the symmetrized pattern under AMD
/// ordering, relative to the lower triangle (supernodal storage can exceed
/// 1); `None` if the analysis fails.
pub fn predicted_fill(n: usize, col_ptr: &[usize], rows: &[usize]) -> Option<f64> {
    use faer::sparse::linalg::cholesky::{factorize_symbolic_cholesky, SymmetricOrdering};
    // Upper triangle of A + Aᵀ, including the diagonal.
    let mut entries: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
    for c in 0..n {
        for &r in &rows[col_ptr[c]..col_ptr[c + 1]] {
            entries.push((r.max(c), r.min(c)));
        }
    }
    entries.sort_unstable();
    entries.dedup();
    let mut sym_ptr = vec![0usize; n + 1];
    for &(c, _) in &entries {
        sym_ptr[c + 1] += 1;
    }
    for c in 0..n {
        sym_ptr[c + 1] += sym_ptr[c];
    }
    let sym_rows: Vec<usize> = entries.iter().map(|&(_, r)| r).collect();
    let pattern = SymbolicSparseColMatRef::new_checked(n, n, &sym_ptr, None, &sym_rows);
    let symbolic = factorize_symbolic_cholesky(
        pattern,
        faer::Side::Upper,
        SymmetricOrdering::Amd,
        Default::default(),
    )
    .ok()?;
    let triangle = n as f64 * (n as f64 + 1.0) / 2.0;
    Some(symbolic.len_val() as f64 / triangle)
}

/// Reusable sparse symbolic LU analysis (column ordering and elimination
/// structure) for every matrix with an identical CSC pattern.
#[derive(Clone)]
pub struct SparseSymbolic {
    inner: Arc<SymbolicLu<usize>>,
    col_ptr: Arc<[usize]>,
    rows: Arc<[usize]>,
}

impl std::fmt::Debug for SparseSymbolic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseSymbolic")
            .field("dim", &(self.col_ptr.len() - 1))
            .field("nnz", &self.rows.len())
            .finish()
    }
}

impl SparseSymbolic {
    /// Analyze a square matrix; dense storage is analyzed by its nonzeros.
    pub fn analyze(matrix: &Matrix) -> Result<Self, Error> {
        require(
            matrix.nrows() > 0 && matrix.nrows() == matrix.ncols(),
            ErrorKind::InvalidInput,
            "LU matrix must be nonempty and square",
        )?;
        let sparse;
        let matrix = if matrix.is_sparse() {
            matrix
        } else {
            sparse = matrix.to_sparse();
            &sparse
        };
        let (col_ptr, rows, _) = matrix.csc().expect("sparse storage");
        Self::from_pattern(matrix.nrows(), col_ptr, rows)
    }

    fn from_pattern(n: usize, col_ptr: &[usize], rows: &[usize]) -> Result<Self, Error> {
        let symbolic = SymbolicSparseColMatRef::new_checked(n, n, col_ptr, None, rows);
        let inner = factorize_symbolic_lu(symbolic, Default::default()).map_err(|e| {
            Error::new(
                ErrorKind::Backend,
                format!("sparse symbolic LU failed: {e:?}"),
            )
        })?;
        Ok(Self {
            inner: Arc::new(inner),
            col_ptr: col_ptr.into(),
            rows: rows.into(),
        })
    }

    /// Whether `matrix` has exactly the analyzed CSC structure.
    pub fn matches(&self, matrix: &Matrix) -> bool {
        matrix
            .csc()
            .is_some_and(|(c, r, _)| *c == *self.col_ptr && *r == *self.rows)
    }
}

struct DenseLu {
    lu: Mat<f64>,
    fwd: Vec<usize>,
    inv: Vec<usize>,
}

impl DenseLu {
    fn factor(mut lu: Mat<f64>, par: Par) -> Self {
        let n = lu.nrows();
        let mut fwd = vec![0usize; n];
        let mut inv = vec![0usize; n];
        let mut buffer = MemBuffer::new(dense_factor::lu_in_place_scratch::<usize, f64>(
            n,
            n,
            par,
            Default::default(),
        ));
        dense_factor::lu_in_place(
            lu.as_mut(),
            &mut fwd,
            &mut inv,
            par,
            MemStack::new(&mut buffer),
            Default::default(),
        );
        Self { lu, fwd, inv }
    }
    fn has_zero_pivot(&self) -> bool {
        (0..self.lu.nrows()).any(|i| self.lu[(i, i)] == 0.0 || !self.lu[(i, i)].is_finite())
    }
    fn solve(&self, transpose: bool, rhs: MatMut<'_, f64>, par: Par) {
        let n = self.lu.nrows();
        let perm = PermRef::new_checked(&self.fwd, &self.inv, n);
        let req = if transpose {
            dense_solve::solve_transpose_in_place_scratch::<usize, f64>(n, rhs.ncols(), par)
        } else {
            dense_solve::solve_in_place_scratch::<usize, f64>(n, rhs.ncols(), par)
        };
        let mut buffer = MemBuffer::new(req);
        let stack = MemStack::new(&mut buffer);
        let lu = self.lu.as_ref();
        if transpose {
            dense_solve::solve_transpose_in_place(lu, lu, perm, rhs, par, stack);
        } else {
            dense_solve::solve_in_place(lu, lu, perm, rhs, par, stack);
        }
    }
}

/// Tiny partial-pivoting LU avoiding per-solve allocation for small blocks.
struct SmallLu {
    n: usize,
    lu: Vec<f64>,
    pivots: Vec<usize>,
}

impl SmallLu {
    fn factor(n: usize, mut lu: Vec<f64>) -> Self {
        let mut pivots = vec![0; n];
        for k in 0..n {
            let p = (k..n)
                .max_by(|&a, &b| lu[k * n + a].abs().total_cmp(&lu[k * n + b].abs()))
                .unwrap();
            pivots[k] = p;
            if p != k {
                for c in 0..n {
                    lu.swap(c * n + k, c * n + p);
                }
            }
            let pivot = lu[k * n + k];
            if pivot == 0.0 {
                continue;
            }
            for r in k + 1..n {
                lu[k * n + r] /= pivot;
            }
            for c in k + 1..n {
                let (left, right) = lu.split_at_mut(c * n);
                let u = right[k];
                if u != 0.0 {
                    let pivot_column = &left[k * n + k + 1..(k + 1) * n];
                    for (target, &l) in right[k + 1..n].iter_mut().zip(pivot_column) {
                        *target -= l * u;
                    }
                }
            }
        }
        Self { n, lu, pivots }
    }
    fn has_zero_pivot(&self) -> bool {
        (0..self.n).any(|i| {
            let d = self.lu[i * self.n + i];
            d == 0.0 || !d.is_finite()
        })
    }
    fn solve_slice(&self, transpose: bool, x: &mut [f64]) {
        let (n, lu) = (self.n, &self.lu);
        // Column-oriented loops over contiguous slices vectorize well.
        if transpose {
            // Uᵀ z = b, Lᵀ w = z, x = Pᵀ w.
            for i in 0..n {
                let column = &lu[i * n..i * n + i];
                let dot: f64 = column.iter().zip(&x[..i]).map(|(a, b)| a * b).sum();
                x[i] = (x[i] - dot) / lu[i * n + i];
            }
            for i in (0..n).rev() {
                let column = &lu[i * n + i + 1..(i + 1) * n];
                let dot: f64 = column.iter().zip(&x[i + 1..]).map(|(a, b)| a * b).sum();
                x[i] -= dot;
            }
            for (k, &p) in self.pivots.iter().enumerate().rev() {
                x.swap(k, p);
            }
        } else {
            for (k, &p) in self.pivots.iter().enumerate() {
                x.swap(k, p);
            }
            for c in 0..n {
                let v = x[c];
                if v != 0.0 {
                    let column = &lu[c * n + c + 1..(c + 1) * n];
                    for (xr, &l) in x[c + 1..].iter_mut().zip(column) {
                        *xr -= l * v;
                    }
                }
            }
            for c in (0..n).rev() {
                x[c] /= lu[c * n + c];
                let v = x[c];
                if v != 0.0 {
                    let column = &lu[c * n..c * n + c];
                    for (xr, &u) in x[..c].iter_mut().zip(column) {
                        *xr -= u * v;
                    }
                }
            }
        }
    }
    fn solve(&self, transpose: bool, mut rhs: MatMut<'_, f64>) {
        let mut scratch = [0.0; SMALL_DENSE];
        for j in 0..rhs.ncols() {
            let mut column = rhs.rb_mut().col_mut(j);
            if let Some(x) = column.rb_mut().try_as_col_major_mut() {
                self.solve_slice(transpose, x.as_slice_mut());
                continue;
            }
            let x = &mut scratch[..self.n];
            for (i, v) in x.iter_mut().enumerate() {
                *v = column[i];
            }
            self.solve_slice(transpose, x);
            for (i, v) in x.iter().enumerate() {
                column[i] = *v;
            }
        }
    }
}

struct SparseLu {
    symbolic: SparseSymbolic,
    numeric: NumericLu<usize, f64>,
}

impl SparseLu {
    fn factor(
        symbolic: SparseSymbolic,
        matrix: SparseColMatRef<'_, usize, f64>,
        par: Par,
    ) -> Result<Self, Error> {
        let mut numeric = NumericLu::new();
        let mut buffer = MemBuffer::new(
            symbolic
                .inner
                .factorize_numeric_lu_scratch::<f64>(par, Default::default()),
        );
        symbolic
            .inner
            .factorize_numeric_lu(
                &mut numeric,
                matrix,
                par,
                MemStack::new(&mut buffer),
                Default::default(),
            )
            .map_err(|e| match e {
                LuError::SymbolicSingular { .. } => Error::new(
                    ErrorKind::Singular,
                    "structurally singular residual Jacobian",
                ),
                other => Error::new(ErrorKind::Backend, format!("sparse LU failed: {other:?}")),
            })?;
        Ok(Self { symbolic, numeric })
    }
    fn solve(&self, transpose: bool, rhs: MatMut<'_, f64>, par: Par) {
        let lu = LuRef::new_unchecked(&self.symbolic.inner, &self.numeric);
        let mut buffer = MemBuffer::new(if transpose {
            self.symbolic
                .inner
                .solve_transpose_in_place_scratch::<f64>(rhs.ncols(), par)
        } else {
            self.symbolic
                .inner
                .solve_in_place_scratch::<f64>(rhs.ncols(), par)
        });
        let stack = MemStack::new(&mut buffer);
        if transpose {
            lu.solve_transpose_in_place_with_conj(Conj::No, rhs, par, stack);
        } else {
            lu.solve_in_place_with_conj(Conj::No, rhs, par, stack);
        }
    }
}

enum Block {
    Small(SmallLu),
    Dense(DenseLu),
    Sparse(Box<SparseLu>),
}

impl Block {
    fn dense(m: Mat<f64>, par: Par) -> Self {
        let n = m.nrows();
        if n <= SMALL_DENSE {
            let mut data = Vec::with_capacity(n * n);
            for c in 0..n {
                for r in 0..n {
                    data.push(m[(r, c)]);
                }
            }
            Self::Small(SmallLu::factor(n, data))
        } else {
            Self::Dense(DenseLu::factor(m, par))
        }
    }
    fn has_zero_pivot(&self) -> bool {
        match self {
            Self::Small(lu) => lu.has_zero_pivot(),
            Self::Dense(lu) => lu.has_zero_pivot(),
            Self::Sparse(_) => false,
        }
    }
    fn solve(&self, transpose: bool, rhs: MatMut<'_, f64>, par: Par) {
        match self {
            Self::Small(lu) => lu.solve(transpose, rhs),
            Self::Dense(lu) => lu.solve(transpose, rhs, par),
            Self::Sparse(lu) => lu.solve(transpose, rhs, par),
        }
    }
    fn solve_slice(&self, transpose: bool, x: &mut [f64], par: Par) {
        match self {
            Self::Small(lu) => lu.solve_slice(transpose, x),
            _ => {
                let n = x.len();
                self.solve(transpose, MatMut::from_column_major_slice_mut(x, n, 1), par);
            }
        }
    }
    /// Reciprocal one-norm condition estimate given ‖A‖₁ of this block.
    fn reciprocal_condition(&self, n: usize, norm: f64, par: Par) -> f64 {
        if norm == 0.0 || !norm.is_finite() || self.has_zero_pivot() {
            return 0.0;
        }
        let solve = |transpose: bool, x: &mut [f64]| self.solve_slice(transpose, x, par);
        let inverse = if n <= SMALL_DENSE {
            let mut buffers = [[0.0; SMALL_DENSE]; 3];
            let [x, y, z] = &mut buffers;
            inverse_norm_estimate(&mut x[..n], &mut y[..n], &mut z[..n], solve)
        } else {
            let (mut x, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            inverse_norm_estimate(&mut x, &mut y, &mut z, solve)
        };
        if !inverse.is_finite() || inverse == 0.0 {
            0.0
        } else {
            1.0 / (norm * inverse)
        }
    }
}

/// Hager/Higham estimate of ‖A⁻¹‖₁ from a handful of solves, using
/// caller-provided scratch vectors of length n.
fn inverse_norm_estimate(
    x: &mut [f64],
    y: &mut [f64],
    z: &mut [f64],
    solve: impl Fn(bool, &mut [f64]),
) -> f64 {
    let n = x.len();
    let one_norm = |v: &[f64]| v.iter().map(|a| a.abs()).sum::<f64>();
    x.fill(1.0 / n as f64);
    let mut estimate = 0.0f64;
    for iteration in 0..5 {
        y.copy_from_slice(x);
        solve(false, y);
        let current = one_norm(y);
        if !current.is_finite() {
            return f64::INFINITY;
        }
        if iteration > 0 && current <= estimate {
            break;
        }
        estimate = current;
        for (zi, &yi) in z.iter_mut().zip(y.iter()) {
            *zi = if yi >= 0.0 { 1.0 } else { -1.0 };
        }
        solve(true, z);
        let (j, zmax) = z
            .iter()
            .map(|v| v.abs())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        if !zmax.is_finite() {
            return f64::INFINITY;
        }
        let ztx: f64 = z.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        if iteration > 0 && zmax <= ztx {
            break;
        }
        x.fill(0.0);
        x[j] = 1.0;
    }
    // Higham's alternating test vector guards against underestimates.
    for (i, yi) in y.iter_mut().enumerate() {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        *yi = sign * (1.0 + i as f64 / (n.max(2) - 1) as f64);
    }
    solve(false, y);
    let alternative = 2.0 * one_norm(y) / (3.0 * n as f64);
    if alternative.is_finite() {
        estimate.max(alternative)
    } else {
        f64::INFINITY
    }
}

fn column_norm(n: usize, entries: impl Iterator<Item = (usize, f64)>) -> f64 {
    let mut sums = vec![0.0f64; n];
    for (c, v) in entries {
        sums[c] += v.abs();
    }
    sums.into_iter().fold(0.0, f64::max)
}

#[derive(Debug, Clone)]
struct BlockPlan {
    start: usize,
    end: usize,
    dense: bool,
    sparse: Option<SparseSymbolic>,
    /// Local CSC pattern of a sparse diagonal block, and the permuted value
    /// positions feeding it.
    local_col_ptr: Vec<usize>,
    local_rows: Vec<usize>,
    positions: Vec<usize>,
}

/// Symbolic block lower-triangular decomposition of a square sparse matrix
/// (strongly connected components of its structure), with a per-block LU
/// method and reusable sparse symbolic analyses. Reuse it for every matrix
/// with the same CSC pattern; only numeric factorization is then repeated.
#[derive(Debug, Clone)]
pub struct BlockStructure {
    n: usize,
    col_ptr: Arc<[usize]>,
    rows: Arc<[usize]>,
    perm: Vec<usize>,
    p_col_ptr: Vec<usize>,
    p_rows: Vec<usize>,
    diag_end: Vec<usize>,
    value_map: Vec<usize>,
    blocks: Vec<BlockPlan>,
}

impl BlockStructure {
    /// Analyze the CSC structure of a square matrix.
    pub fn analyze(matrix: &Matrix, method: LuMethod) -> Result<Self, Error> {
        let n = matrix.nrows();
        require(
            n > 0 && n == matrix.ncols(),
            ErrorKind::InvalidInput,
            "LU matrix must be nonempty and square",
        )?;
        let sparse;
        let matrix = if matrix.is_sparse() {
            matrix
        } else {
            sparse = matrix.to_sparse();
            &sparse
        };
        let (col_ptr, rows, _) = matrix.csc().expect("sparse storage");
        // Edge column → row: unknown c feeds equation r. Dependencies get
        // larger component numbers, so blocks run in descending order.
        // Small matrices are factored densely as a whole under `Auto`; the
        // decomposition would cost more than it saves.
        // Many tiny blocks also stay whole: per-block solves would cost more
        // than sparse LU, whose fill-reducing ordering already exploits the
        // reducible structure.
        let (component, count) = if method == LuMethod::Auto && n <= AUTO_DENSE_MAX_DIM {
            (vec![0; n], 1)
        } else {
            let (component, count) = scc::strongly_connected(col_ptr, rows);
            if method == LuMethod::Auto && count > 1 && n / count < AUTO_MIN_AVERAGE_BLOCK {
                (vec![0; n], 1)
            } else {
                (component, count)
            }
        };
        let mut perm: Vec<usize> = (0..n).collect();
        if count > 1 {
            perm.sort_by_key(|&i| (count - 1 - component[i], i));
        }
        let mut inv = vec![0; n];
        for (new, &old) in perm.iter().enumerate() {
            inv[old] = new;
        }
        let block_of = |old: usize| {
            if count > 1 {
                count - 1 - component[old]
            } else {
                0
            }
        };
        let mut starts = vec![0usize; count + 1];
        for old in 0..n {
            starts[block_of(old) + 1] += 1;
        }
        for b in 0..count {
            starts[b + 1] += starts[b];
        }
        // Permuted CSC with sorted rows and a map back to original values.
        let mut p_col_ptr = Vec::with_capacity(n + 1);
        let mut p_rows = Vec::with_capacity(rows.len());
        let mut value_map = Vec::with_capacity(rows.len());
        let mut diag_end = Vec::with_capacity(n);
        p_col_ptr.push(0);
        let mut column: Vec<(usize, usize)> = Vec::new();
        for &old_c in &perm {
            column.clear();
            column.extend((col_ptr[old_c]..col_ptr[old_c + 1]).map(|k| (inv[rows[k]], k)));
            column.sort_unstable();
            let block_end = starts[block_of(old_c) + 1];
            for &(r, k) in &column {
                p_rows.push(r);
                value_map.push(k);
            }
            let diag = column.iter().take_while(|&&(r, _)| r < block_end).count();
            diag_end.push(p_col_ptr.last().unwrap() + diag);
            p_col_ptr.push(p_rows.len());
        }
        let mut blocks = Vec::with_capacity(count);
        for b in 0..count {
            let (start, end) = (starts[b], starts[b + 1]);
            let m = end - start;
            let mut local_col_ptr = vec![0];
            let mut local_rows = Vec::new();
            let mut positions = Vec::new();
            for c in start..end {
                let segment = p_col_ptr[c]..diag_end[c];
                local_rows.extend(p_rows[segment.clone()].iter().map(|&r| r - start));
                positions.extend(segment);
                local_col_ptr.push(local_rows.len());
            }
            let dense = method.uses_dense(m, &local_col_ptr, &local_rows);
            let sparse = if dense {
                None
            } else {
                Some(SparseSymbolic::from_pattern(
                    m,
                    &local_col_ptr,
                    &local_rows,
                )?)
            };
            blocks.push(BlockPlan {
                start,
                end,
                dense,
                sparse,
                local_col_ptr,
                local_rows,
                positions,
            });
        }
        Ok(Self {
            n,
            col_ptr: col_ptr.into(),
            rows: rows.into(),
            perm,
            p_col_ptr,
            p_rows,
            diag_end,
            value_map,
            blocks,
        })
    }

    /// Number of diagonal blocks (1 when the matrix is irreducible).
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    /// Dimension of the largest diagonal block.
    pub fn largest_block(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.end - b.start)
            .max()
            .unwrap_or(0)
    }
    /// Number of diagonal blocks factored with dense LU.
    pub fn dense_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.dense).count()
    }
    /// Whether `matrix` has exactly the analyzed CSC structure.
    pub fn matches(&self, matrix: &Matrix) -> bool {
        matrix
            .csc()
            .is_some_and(|(c, r, _)| *c == *self.col_ptr && *r == *self.rows)
    }
}

struct BlockFactor {
    structure: Arc<BlockStructure>,
    values: Vec<f64>,
    blocks: Vec<Block>,
}

impl BlockFactor {
    fn solve(&self, transpose: bool, mut rhs: MatMut<'_, f64>, par: Par) {
        let s = &*self.structure;
        if s.blocks.len() == 1 {
            self.blocks[0].solve(transpose, rhs, par);
            return;
        }
        let w = rhs.ncols();
        let mut work = Mat::<f64>::zeros(s.n, w);
        for j in 0..w {
            for (new, &old) in s.perm.iter().enumerate() {
                work[(new, j)] = rhs[(old, j)];
            }
        }
        let order: Box<dyn Iterator<Item = usize>> = if transpose {
            Box::new((0..s.blocks.len()).rev())
        } else {
            Box::new(0..s.blocks.len())
        };
        for b in order {
            let plan = &s.blocks[b];
            if transpose {
                for j in 0..w {
                    let col = work
                        .col_mut(j)
                        .try_as_col_major_mut()
                        .unwrap()
                        .as_slice_mut();
                    for c in plan.start..plan.end {
                        let mut sum = 0.0;
                        for k in s.diag_end[c]..s.p_col_ptr[c + 1] {
                            sum += self.values[k] * col[s.p_rows[k]];
                        }
                        col[c] -= sum;
                    }
                }
            }
            self.blocks[b].solve(
                transpose,
                work.as_mut().subrows_mut(plan.start, plan.end - plan.start),
                par,
            );
            if !transpose {
                for j in 0..w {
                    let col = work
                        .col_mut(j)
                        .try_as_col_major_mut()
                        .unwrap()
                        .as_slice_mut();
                    for c in plan.start..plan.end {
                        let x = col[c];
                        if x == 0.0 {
                            continue;
                        }
                        for k in s.diag_end[c]..s.p_col_ptr[c + 1] {
                            col[s.p_rows[k]] -= self.values[k] * x;
                        }
                    }
                }
            }
        }
        for j in 0..w {
            for (new, &old) in s.perm.iter().enumerate() {
                rhs[(old, j)] = work[(new, j)];
            }
        }
    }
}

enum Kind {
    Block(BlockFactor),
}

/// LU factors reused for either A or Aᵀ solves without reassembly.
pub struct Factorization {
    n: usize,
    kind: Kind,
    rcond: f64,
}

impl std::fmt::Debug for Factorization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Factorization")
            .field("dim", &self.n)
            .field("blocks", &self.block_count())
            .field("reciprocal_condition", &self.rcond)
            .finish()
    }
}

impl Factorization {
    /// Sequential global factorization: dense LU, or sparse LU when
    /// `sparse` is set. No block-triangular decomposition is applied.
    pub fn new(matrix: &Matrix, sparse: bool) -> Result<Self, Error> {
        if sparse {
            Self::sparse(matrix, None, Par::Seq)
        } else {
            Self::dense(matrix, Par::Seq)
        }
    }

    /// Dense partial-pivoting LU of the whole matrix.
    pub fn dense(matrix: &Matrix, par: Par) -> Result<Self, Error> {
        let n = matrix.nrows();
        require(
            n > 0 && n == matrix.ncols(),
            ErrorKind::InvalidInput,
            "LU matrix must be nonempty and square",
        )?;
        let block = Block::dense(matrix.faer_dense(), par);
        let rcond = block.reciprocal_condition(n, matrix.norm_one(), par);
        let structure = Arc::new(BlockStructure::single(n, true, None));
        Self::finish(n, structure, Vec::new(), vec![(block, rcond)])
    }

    /// Sparse LU of the whole matrix, reusing `symbolic` when it matches.
    pub fn sparse(
        matrix: &Matrix,
        symbolic: Option<&SparseSymbolic>,
        par: Par,
    ) -> Result<Self, Error> {
        let n = matrix.nrows();
        require(
            n > 0 && n == matrix.ncols(),
            ErrorKind::InvalidInput,
            "LU matrix must be nonempty and square",
        )?;
        let converted;
        let matrix = if matrix.is_sparse() {
            matrix
        } else {
            converted = matrix.to_sparse();
            &converted
        };
        let symbolic = match symbolic {
            Some(s) if s.matches(matrix) => s.clone(),
            Some(_) => {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "symbolic analysis does not match the matrix structure",
                ))
            }
            None => SparseSymbolic::analyze(matrix)?,
        };
        let view = matrix.faer_sparse_ref().expect("sparse storage");
        let block = Block::Sparse(Box::new(SparseLu::factor(symbolic.clone(), view, par)?));
        let rcond = block.reciprocal_condition(n, matrix.norm_one(), par);
        let structure = Arc::new(BlockStructure::single(n, false, Some(symbolic)));
        Self::finish(n, structure, Vec::new(), vec![(block, rcond)])
    }

    /// Block-triangular numeric factorization reusing a symbolic
    /// [`BlockStructure`]. Diagonal blocks are factored independently, in
    /// parallel when `par` is parallel.
    pub fn with_structure(
        matrix: &Matrix,
        structure: &Arc<BlockStructure>,
        par: Par,
    ) -> Result<Self, Error> {
        require(
            structure.matches(matrix),
            ErrorKind::InvalidInput,
            "block structure does not match the matrix",
        )?;
        Self::with_structure_values(structure, matrix.values(), par)
    }

    /// Like [`Factorization::with_structure`], taking values in the analyzed
    /// matrix's CSC order without constructing a [`Matrix`].
    pub fn with_structure_values(
        structure: &Arc<BlockStructure>,
        original: &[f64],
        par: Par,
    ) -> Result<Self, Error> {
        require(
            original.len() == structure.rows.len() && original.iter().all(|v| v.is_finite()),
            ErrorKind::InvalidInput,
            "values must be finite and match the block structure",
        )?;
        let values: Vec<f64> = structure.value_map.iter().map(|&k| original[k]).collect();
        let factor_block = |plan: &BlockPlan| -> Result<(Block, f64), Error> {
            let m = plan.end - plan.start;
            let norm = column_norm(
                m,
                plan.local_col_ptr
                    .windows(2)
                    .enumerate()
                    .flat_map(|(c, w)| (w[0]..w[1]).map(move |k| (c, k)))
                    .map(|(c, k)| (c, values[plan.positions[k]])),
            );
            let block = if plan.dense {
                let mut dense = Mat::<f64>::zeros(m, m);
                for (c, w) in plan.local_col_ptr.windows(2).enumerate() {
                    for k in w[0]..w[1] {
                        dense[(plan.local_rows[k], c)] = values[plan.positions[k]];
                    }
                }
                Block::dense(dense, par)
            } else {
                let local: Vec<f64> = plan.positions.iter().map(|&k| values[k]).collect();
                let symbolic = SymbolicSparseColMatRef::new_checked(
                    m,
                    m,
                    &plan.local_col_ptr,
                    None,
                    &plan.local_rows,
                );
                let view = SparseColMatRef::new(symbolic, &local);
                Block::Sparse(Box::new(SparseLu::factor(
                    plan.sparse.clone().expect("sparse block analysis"),
                    view,
                    par,
                )?))
            };
            let rcond = block.reciprocal_condition(m, norm, par);
            Ok((block, rcond))
        };
        let blocks: Vec<(Block, f64)> =
            if matches!(par, Par::Rayon(_)) && structure.blocks.len() > 1 {
                structure
                    .blocks
                    .par_iter()
                    .map(factor_block)
                    .collect::<Result<_, _>>()?
            } else {
                structure
                    .blocks
                    .iter()
                    .map(factor_block)
                    .collect::<Result<_, _>>()?
            };
        Self::finish(structure.n, structure.clone(), values, blocks)
    }

    fn finish(
        n: usize,
        structure: Arc<BlockStructure>,
        values: Vec<f64>,
        blocks: Vec<(Block, f64)>,
    ) -> Result<Self, Error> {
        // A block-triangular matrix is singular exactly when one of its
        // diagonal blocks is, so the per-block minimum detects singularity.
        let rcond = blocks.iter().map(|b| b.1).fold(f64::INFINITY, f64::min);
        require(
            rcond.is_finite() && rcond >= SINGULAR_RCOND,
            ErrorKind::Singular,
            "singular residual Jacobian",
        )?;
        Ok(Self {
            n,
            kind: Kind::Block(BlockFactor {
                structure,
                values,
                blocks: blocks.into_iter().map(|b| b.0).collect(),
            }),
            rcond,
        })
    }

    /// Matrix dimension.
    pub fn dim(&self) -> usize {
        self.n
    }
    /// Number of independently factored diagonal blocks.
    pub fn block_count(&self) -> usize {
        match &self.kind {
            Kind::Block(b) => b.blocks.len(),
        }
    }
    /// Estimated reciprocal one-norm condition number 1/(‖A‖₁‖A⁻¹‖₁).
    pub fn reciprocal_condition(&self) -> f64 {
        self.rcond
    }

    /// Sequential in-place solve of `A x = b`, or `Aᵀ x = b` when transposed.
    pub fn solve_in_place(&self, transpose: bool, rhs: MatMut<'_, f64>) {
        self.solve_in_place_with(transpose, rhs, Par::Seq);
    }

    /// In-place solve with explicit parallelism.
    pub fn solve_in_place_with(&self, transpose: bool, rhs: MatMut<'_, f64>, par: Par) {
        assert_eq!(rhs.nrows(), self.n, "solve right-hand-side rows");
        if rhs.ncols() == 0 {
            return;
        }
        match &self.kind {
            Kind::Block(b) => b.solve(transpose, rhs, par),
        }
    }
}

impl BlockStructure {
    fn single(n: usize, dense: bool, sparse: Option<SparseSymbolic>) -> Self {
        Self {
            n,
            col_ptr: Arc::from([]),
            rows: Arc::from([]),
            perm: (0..n).collect(),
            p_col_ptr: Vec::new(),
            p_rows: Vec::new(),
            diag_end: Vec::new(),
            value_map: Vec::new(),
            blocks: vec![BlockPlan {
                start: 0,
                end: n,
                dense,
                sparse,
                local_col_ptr: Vec::new(),
                local_rows: Vec::new(),
                positions: Vec::new(),
            }],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(matrix: &Matrix, factor: &Factorization) {
        let n = matrix.nrows();
        for transpose in [false, true] {
            let b = Mat::from_fn(n, 3, |r, c| (r as f64 + 1.0) * (c as f64 - 1.5));
            let mut x = b.clone();
            factor.solve_in_place(transpose, x.as_mut());
            let mut back = Mat::zeros(n, 3);
            matrix.mul_acc(transpose, 1.0, x.as_ref(), back.as_mut(), Par::Seq);
            for c in 0..3 {
                for r in 0..n {
                    assert!(
                        (back[(r, c)] - b[(r, c)]).abs() < 1e-9,
                        "{transpose} {r} {c}"
                    );
                }
            }
        }
    }

    fn reducible(n_blocks: usize, m: usize) -> Matrix {
        // Lower block-triangular after an index shuffle; dense diagonal blocks.
        let n = n_blocks * m;
        let shuffle = |i: usize| (i * 7919) % n;
        let mut e = Vec::new();
        for b in 0..n_blocks {
            for i in 0..m {
                for j in 0..m {
                    let (r, c) = (b * m + i, b * m + j);
                    let v = if i == j {
                        4.0
                    } else {
                        ((i + 2 * j) % 3) as f64 * 0.3 - 0.3
                    };
                    e.push((shuffle(r), shuffle(c), v));
                }
                if b > 0 {
                    e.push((shuffle(b * m + i), shuffle((b - 1) * m + (i * 3) % m), 0.7));
                }
            }
        }
        Matrix::sparse(n, n, e).unwrap()
    }

    #[test]
    fn block_triangular_solves_match_in_both_orientations() {
        for (blocks, m) in [(1, 30), (5, 3), (4, 20), (3, 70)] {
            let matrix = reducible(blocks, m);
            for method in [LuMethod::Auto, LuMethod::Dense, LuMethod::Sparse] {
                let structure = Arc::new(BlockStructure::analyze(&matrix, method).unwrap());
                if method != LuMethod::Auto || matrix.nrows() > AUTO_DENSE_MAX_DIM {
                    assert_eq!(structure.block_count(), blocks);
                }
                for par in [Par::Seq, Par::rayon(2)] {
                    let factor = Factorization::with_structure(&matrix, &structure, par).unwrap();
                    check(&matrix, &factor);
                    assert!(factor.reciprocal_condition() > 1e-6);
                }
            }
            for sparse in [false, true] {
                check(&matrix, &Factorization::new(&matrix, sparse).unwrap());
            }
        }
    }

    #[test]
    fn symbolic_reuse_and_singularity_detection() {
        let matrix = reducible(2, 40);
        let symbolic = SparseSymbolic::analyze(&matrix).unwrap();
        let mut updated = matrix.clone();
        let values: Vec<f64> = matrix.values().iter().map(|v| v * 1.5).collect();
        updated.set_values(&values).unwrap();
        check(
            &updated,
            &Factorization::sparse(&updated, Some(&symbolic), Par::Seq).unwrap(),
        );
        let other = reducible(3, 3);
        assert!(Factorization::sparse(&other, Some(&symbolic), Par::Seq).is_err());
        let singular =
            Matrix::sparse(2, 2, vec![(0, 0, 1.), (0, 1, 2.), (1, 0, 2.), (1, 1, 4.)]).unwrap();
        for sparse in [false, true] {
            let err = Factorization::new(&singular, sparse).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::Singular);
        }
        let nearly = Matrix::sparse(
            2,
            2,
            vec![(0, 0, 1.), (0, 1, 1.), (1, 0, 1.), (1, 1, 1. + 1e-18)],
        )
        .unwrap();
        assert!(Factorization::new(&nearly, false).is_err());
        let fine = Matrix::sparse(2, 2, vec![(0, 0, 2.), (1, 1, 4.)]).unwrap();
        let rcond = Factorization::new(&fine, false)
            .unwrap()
            .reciprocal_condition();
        assert!((rcond - 0.5).abs() < 1e-12);
    }
}
