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

use crate::{Backend, Coloring, DMatrix, Direction, Error, Linearization, Options};
use vinculum_core::coloring::{residual_pattern, SeedPlan};
use vinculum_core::{require, Factorization, Mat};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stats {
    pub direction: Direction,
    pub seed_count: usize,
    pub linear_solve_calls: usize,
    pub factorizations: usize,
}
#[derive(Debug)]
pub struct SolveResult {
    pub totals: DMatrix<f64>,
    pub stats: Stats,
}

/// Reusable solve, projection, and result buffers. All scratch space scales
/// with states × seed groups; no square state matrix is allocated here.
pub struct Workspace {
    solved: Mat<f64>,
    compressed: Mat<f64>,
    pub totals: DMatrix<f64>,
}

/// Immutable plan for one operating point. Seed compression and optional LU
/// are prepared once; solve_into reuses caller-owned buffers between solves.
pub struct Prepared<'a> {
    lin: &'a Linearization,
    options: Options,
    direction: Direction,
    groups: Vec<Vec<usize>>,
    pattern: Option<Vec<Vec<bool>>>,
    factorization: Option<Factorization>,
    rhs: Mat<f64>,
}
impl<'a> Prepared<'a> {
    pub(crate) fn new(lin: &'a Linearization, options: Options) -> Result<Self, Error> {
        let pattern = (options.coloring == Coloring::Greedy)
            .then(|| residual_pattern(&lin.a, &lin.b, &lin.c, &lin.d));
        let SeedPlan {
            direction,
            groups,
            colors,
        } = SeedPlan::new(
            pattern.as_deref(),
            lin.c.nrows(),
            lin.b.ncols(),
            options.direction,
        );
        let mut rhs = Mat::zeros(lin.a.nrows(), groups.len());
        if direction == Direction::Forward {
            lin.b.for_each(|r, c, v| rhs[(r, colors[c])] += v);
        } else {
            lin.c.for_each(|r, c, v| rhs[(c, colors[r])] += v);
        }
        let factorization = options
            .reuse_factorization
            .then(|| Factorization::new(&lin.a, options.backend == Backend::SparseLu))
            .transpose()?;
        Ok(Self {
            lin,
            options,
            direction,
            groups,
            pattern,
            factorization,
            rhs,
        })
    }
    pub fn direction(&self) -> Direction {
        self.direction
    }
    pub fn seed_groups(&self) -> &[Vec<usize>] {
        &self.groups
    }
    pub fn preparation_factorizations(&self) -> usize {
        usize::from(self.factorization.is_some())
    }
    pub fn workspace(&self) -> Workspace {
        let outputs = if self.direction == Direction::Forward {
            self.lin.c.nrows()
        } else {
            self.lin.b.ncols()
        };
        Workspace {
            solved: Mat::zeros(self.rhs.nrows(), self.rhs.ncols()),
            compressed: Mat::zeros(outputs, self.groups.len()),
            totals: DMatrix::zeros(self.lin.c.nrows(), self.lin.b.ncols()),
        }
    }
    pub fn solve(&self) -> Result<SolveResult, Error> {
        let mut workspace = self.workspace();
        let stats = self.solve_into(&mut workspace)?;
        Ok(SolveResult {
            totals: workspace.totals,
            stats,
        })
    }
    /// Reuse preallocated RHS, projection and total buffers. Counts exclude
    /// preparation; a cached factorization contributes no new LU builds.
    pub fn solve_into(&self, workspace: &mut Workspace) -> Result<Stats, Error> {
        let output_rows = if self.direction == Direction::Forward {
            self.lin.c.nrows()
        } else {
            self.lin.b.ncols()
        };
        require(
            workspace.solved.nrows() == self.rhs.nrows()
                && workspace.solved.ncols() == self.rhs.ncols()
                && workspace.compressed.nrows() == output_rows
                && workspace.compressed.ncols() == self.groups.len()
                && workspace.totals.shape() == (self.lin.c.nrows(), self.lin.b.ncols()),
            "workspace dimensions do not match this plan",
        )?;
        workspace.solved.as_mut().copy_from(self.rhs.as_ref());
        let mut stats = Stats {
            direction: self.direction,
            seed_count: self.groups.len(),
            linear_solve_calls: 0,
            factorizations: 0,
        };
        let width = if self.options.batch_rhs {
            self.groups.len()
        } else {
            1
        };
        for start in (0..self.groups.len()).step_by(width.max(1)) {
            let rhs = workspace.solved.as_mut().subcols_mut(start, width);
            stats.linear_solve_calls += 1;
            if let Some(factor) = &self.factorization {
                factor.solve_in_place(self.direction == Direction::Reverse, rhs);
            } else {
                stats.factorizations += 1;
                Factorization::new(&self.lin.a, self.options.backend == Backend::SparseLu)?
                    .solve_in_place(self.direction == Direction::Reverse, rhs);
            }
        }
        require(
            (0..workspace.solved.ncols()).all(|c| {
                (0..workspace.solved.nrows()).all(|r| workspace.solved[(r, c)].is_finite())
            }),
            "nonfinite linear solve result",
        )?;
        if self.direction == Direction::Forward {
            self.lin
                .c
                .multiply_into(false, &workspace.solved, &mut workspace.compressed);
        } else {
            self.lin
                .b
                .multiply_into(true, &workspace.solved, &mut workspace.compressed);
        }
        workspace.totals.fill(0.0);
        for (color, group) in self.groups.iter().enumerate() {
            for &seed in group {
                for other in 0..output_rows {
                    let (r, c) = if self.direction == Direction::Forward {
                        (other, seed)
                    } else {
                        (seed, other)
                    };
                    if self.pattern.as_ref().is_none_or(|p| p[r][c]) {
                        workspace.totals[(r, c)] = workspace.compressed[(other, color)];
                    }
                }
            }
        }
        self.lin.d.for_each(|r, c, v| workspace.totals[(r, c)] += v);
        require(
            workspace.totals.iter().all(|v| v.is_finite()),
            "nonfinite total derivative result",
        )?;
        Ok(stats)
    }
}
