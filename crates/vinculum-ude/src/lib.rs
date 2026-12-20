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

//! Global unified derivative equations, independent of Vinculum's SCC solver.
//!
//! For residuals R(u,x)=0 and responses f(u,x), define A=R_u,
//! B=-R_x, C=f_u, D=f_x. Forward mode solves A S=B and returns C S+D;
//! reverse mode solves A^T L=C^T and returns L^T B+D.
//! See [`Linearization`], [`System`], and [`Options`].

#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod model;
mod solver;

pub use model::{System, Variable};
pub use nalgebra::DMatrix;
pub use solver::{Prepared, SolveResult, Stats, Workspace};

use vinculum_core::require;
pub use vinculum_core::{Coloring, Direction};
pub use vinculum_core::{Error, Matrix};

/// Linear solver implementation; no SCC decomposition is used by either.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    DenseLu,
    SparseLu,
}

/// Independent benchmark controls. Default is dense forward mode, one scalar
/// seed per solve, refactorizing for every seed, without coloring.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub direction: Direction,
    pub coloring: Coloring,
    pub backend: Backend,
    pub reuse_factorization: bool,
    /// Solve all compressed seeds in one multi-RHS call. Even when reuse is
    /// disabled, this naturally shares a factorization within that call.
    pub batch_rhs: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            direction: Direction::Forward,
            coloring: Coloring::None,
            backend: Backend::DenseLu,
            reuse_factorization: false,
            batch_rhs: false,
        }
    }
}

impl Options {
    /// Performance preset; every control can still be changed independently.
    pub fn optimized() -> Self {
        Self {
            direction: Direction::Auto,
            coloring: Coloring::Greedy,
            backend: Backend::SparseLu,
            reuse_factorization: true,
            batch_rhs: true,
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
        require(n > 0 && a.ncols() == n, "A must be nonempty and square")?;
        require(
            b.ncols() > 0 && c.nrows() > 0,
            "at least one design scalar and response scalar are required",
        )?;
        require(
            b.nrows() == n && c.ncols() == n && d.shape() == (c.nrows(), b.ncols()),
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

    /// Assemble coloring and (optionally) factorize once for repeated solves.
    pub fn prepare(&self, options: Options) -> Result<Prepared<'_>, Error> {
        Prepared::new(self, options)
    }

    /// Cold solve, including preparation. Stats include preparation's LU.
    pub fn solve(&self, options: Options) -> Result<SolveResult, Error> {
        let prepared = self.prepare(options)?;
        let mut result = prepared.solve()?;
        result.stats.factorizations += prepared.preparation_factorizations();
        Ok(result)
    }
}
