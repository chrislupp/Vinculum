//! Global unified derivative equations, independent of Vinculum's SCC solver.
//!
//! For residuals R(u,x)=0 and responses f(u,x), define A=R_u,
//! B=-R_x, C=f_u, D=f_x. Forward mode solves A S=B and returns C S+D;
//! reverse mode solves A^T L=C^T and returns L^T B+D.
//! See [`Linearization`], [`System`], and [`Options`].

#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod model;
mod solver;

pub use model::{System, Variable};
pub use nalgebra::DMatrix;
pub use solver::{Analysis, Prepared, SolveResult, Stats, Workspace};

use vinculum_core::require;
pub use vinculum_core::{Coloring, Direction, ErrorKind, Layout, PartialId};
pub use vinculum_core::{Error, Matrix};

/// Linear solver implementation; no SCC decomposition is used by either.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// Dense partial-pivoting LU of the global state Jacobian.
    DenseLu,
    /// Sparse LU with a fill-reducing column ordering.
    SparseLu,
}

/// Independent benchmark controls. Default is dense forward mode, one scalar
/// seed per solve, refactorizing for every seed, without coloring.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Seed direction; `Auto` picks the direction with fewer seed groups.
    pub direction: Direction,
    /// Optional structural seed compression.
    pub coloring: Coloring,
    /// Global LU implementation.
    pub backend: Backend,
    /// Factor A once per prepared plan instead of once per solve call.
    pub reuse_factorization: bool,
    /// Solve all compressed seeds in one multi-RHS call. Even when reuse is
    /// disabled, this naturally shares a factorization within that call.
    pub batch_rhs: bool,
    /// Reuse one sparse symbolic analysis (ordering and elimination
    /// structure) for every numeric factorization of the same pattern,
    /// including across operating points through [`Analysis`].
    pub reuse_symbolic: bool,
    /// Threads for factorization, solves, and projections: `1` sequential
    /// (default), `0` all available cores, otherwise an explicit count.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            direction: Direction::Forward,
            coloring: Coloring::None,
            backend: Backend::DenseLu,
            reuse_factorization: false,
            batch_rhs: false,
            reuse_symbolic: false,
            threads: 1,
        }
    }
}

impl Options {
    /// Performance preset; every control can still be changed independently.
    /// It remains sequential so timings compare like-for-like with other
    /// methods; set `threads` to use more cores.
    pub fn optimized() -> Self {
        Self {
            direction: Direction::Auto,
            coloring: Coloring::Greedy,
            backend: Backend::SparseLu,
            reuse_factorization: true,
            batch_rhs: true,
            reuse_symbolic: true,
            threads: 1,
        }
    }
}

/// A complete global residual linearization, including direct response terms.
/// Matrices are owned and immutable after construction. Supply derivatives at
/// an already converged operating point; this crate does not solve R(u,x)=0.
#[derive(Debug, Clone)]
pub struct Linearization {
    pub(crate) a: Matrix,
    pub(crate) b: Matrix,
    pub(crate) c: Matrix,
    pub(crate) d: Matrix,
}

impl Linearization {
    /// Construct general implicit residual equations (not limited to u-F).
    /// Structural sparsity is inferred from exact nonzeros at this operating
    /// point. Each new operating point needs a new linearization/preparation.
    pub fn new(
        a: DMatrix<f64>,
        b: DMatrix<f64>,
        c: DMatrix<f64>,
        d: DMatrix<f64>,
    ) -> Result<Self, Error> {
        Self::from_matrices(
            Matrix::dense(a)?,
            Matrix::dense(b)?,
            Matrix::dense(c)?,
            Matrix::dense(d)?,
        )
    }

    /// Construct directly from sparse/dense storage without densifying.
    pub fn from_matrices(a: Matrix, b: Matrix, c: Matrix, d: Matrix) -> Result<Self, Error> {
        let n = a.nrows();
        require(
            n > 0 && a.ncols() == n,
            ErrorKind::InvalidInput,
            "A must be nonempty and square",
        )?;
        require(
            b.ncols() > 0 && c.nrows() > 0,
            ErrorKind::InvalidInput,
            "at least one design scalar and response scalar are required",
        )?;
        require(
            b.nrows() == n && c.ncols() == n && d.shape() == (c.nrows(), b.ncols()),
            ErrorKind::InvalidInput,
            "incompatible A, B, C, D dimensions",
        )?;
        Ok(Self { a, b, c, d })
    }

    /// Dense view of R_u; sparse storage is materialized only on this request.
    pub fn state_jacobian(&self) -> &DMatrix<f64> {
        self.a.as_dense()
    }
    /// Negative residual design-variable Jacobian -R_x.
    pub fn design_rhs(&self) -> &DMatrix<f64> {
        self.b.as_dense()
    }
    /// Response state Jacobian f_u.
    pub fn response_jacobian(&self) -> &DMatrix<f64> {
        self.c.as_dense()
    }
    /// Direct response Jacobian f_x.
    pub fn direct_jacobian(&self) -> &DMatrix<f64> {
        self.d.as_dense()
    }

    /// Underlying A storage; inspecting this does not materialize a dense view.
    pub fn state_storage(&self) -> &Matrix {
        &self.a
    }

    /// Structural analysis (coloring, seed plan, and optional sparse
    /// symbolic LU), reusable for any linearization with the same pattern.
    pub fn analyze(&self, options: Options) -> Result<Analysis, Error> {
        Analysis::new(self, options)
    }

    /// Prepare a plan reusing a structural [`Analysis`]; only numeric
    /// factorization is repeated. Fails if the structure differs.
    pub fn prepare_with(&self, analysis: &Analysis) -> Result<Prepared<'_>, Error> {
        Prepared::with_analysis(self, analysis.clone())
    }

    /// Analyze and (optionally) factorize once for repeated solves.
    pub fn prepare(&self, options: Options) -> Result<Prepared<'_>, Error> {
        Prepared::with_analysis(self, self.analyze(options)?)
    }

    /// Cold solve, including preparation. Stats include preparation's LU.
    pub fn solve(&self, options: Options) -> Result<SolveResult, Error> {
        let prepared = self.prepare(options)?;
        let mut result = prepared.solve()?;
        result.stats.factorizations += prepared.preparation_factorizations();
        Ok(result)
    }
}
