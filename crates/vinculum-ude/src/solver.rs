use crate::{
    Backend, Coloring, DMatrix, Direction, Error, ErrorKind, Linearization, Matrix, Options,
};
use std::sync::Arc;
use vinculum_core::coloring::{residual_pattern, Pattern, SeedPlan};
use vinculum_core::{require, Factorization, Mat, SparseSymbolic, ThreadPool};

/// Operation counts for one solve.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    /// Resolved seed direction.
    pub direction: Direction,
    /// Compressed seed groups (right-hand sides).
    pub seed_count: usize,
    /// Linear solve calls; batching solves every seed group in one call.
    pub linear_solve_calls: usize,
    /// Numeric LU factorizations performed.
    pub factorizations: usize,
    /// Smallest reciprocal condition estimate among the factorizations used,
    /// or `None` when no factorization was involved.
    pub reciprocal_condition: Option<f64>,
}

/// Totals and operation counts.
#[derive(Debug)]
pub struct SolveResult {
    /// Total derivatives, responses × designs.
    pub totals: DMatrix<f64>,
    /// Operation counts.
    pub stats: Stats,
}

/// Reusable solve, projection, and result buffers. All scratch space scales
/// with states × seed groups; no square state matrix is allocated here.
pub struct Workspace {
    solved: Mat<f64>,
    compressed: Mat<f64>,
    /// Total derivatives written by the last `solve_into`.
    pub totals: DMatrix<f64>,
}

struct AnalysisData {
    options: Options,
    direction: Direction,
    groups: Vec<Vec<usize>>,
    colors: Vec<usize>,
    pattern: Option<Pattern>,
    symbolic: Option<SparseSymbolic>,
    structure: [Matrix; 4],
    pool: Arc<ThreadPool>,
}

/// Structural analysis of a linearization: seed coloring, seed plan, and an
/// optional sparse symbolic LU. It depends only on the sparsity patterns of
/// A, B, C, and D, so it can be reused at every operating point with the
/// same structure via [`Linearization::prepare_with`].
#[derive(Clone)]
pub struct Analysis(Arc<AnalysisData>);

impl Analysis {
    pub(crate) fn new(lin: &Linearization, options: Options) -> Result<Self, Error> {
        let pattern = (options.coloring == Coloring::Greedy)
            .then(|| residual_pattern(&lin.a, &lin.b, &lin.c, &lin.d));
        let SeedPlan {
            direction,
            groups,
            colors,
        } = SeedPlan::new(
            pattern.as_ref(),
            lin.c.nrows(),
            lin.b.ncols(),
            options.direction,
        );
        let symbolic = (options.backend == Backend::SparseLu && options.reuse_symbolic)
            .then(|| SparseSymbolic::analyze(&lin.a))
            .transpose()?;
        let structure = [&lin.a, &lin.b, &lin.c, &lin.d].map(Matrix::to_sparse);
        Ok(Self(Arc::new(AnalysisData {
            options,
            direction,
            groups,
            colors,
            pattern,
            symbolic,
            structure,
            pool: ThreadPool::shared(options.threads)?,
        })))
    }
    /// Options this analysis was built for.
    pub fn options(&self) -> Options {
        self.0.options
    }
    /// Resolved seed direction.
    pub fn direction(&self) -> Direction {
        self.0.direction
    }
    /// Seeds sharing each solve.
    pub fn seed_groups(&self) -> &[Vec<usize>] {
        &self.0.groups
    }
    /// Whether `lin` has exactly the analyzed structure.
    pub fn matches(&self, lin: &Linearization) -> bool {
        [&lin.a, &lin.b, &lin.c, &lin.d]
            .iter()
            .zip(&self.0.structure)
            .all(|(m, s)| {
                if m.is_sparse() {
                    m.same_structure(s)
                } else {
                    m.to_sparse().same_structure(s)
                }
            })
    }
    fn factor(&self, a: &Matrix) -> Result<Factorization, Error> {
        let par = self.0.pool.par();
        if self.0.options.backend == Backend::SparseLu {
            Factorization::sparse(a, self.0.symbolic.as_ref(), par)
        } else {
            Factorization::dense(a, par)
        }
    }
}

/// Plan for one operating point. Seed compression and optional LU are
/// prepared once; `solve_into` reuses caller-owned buffers between solves.
pub struct Prepared<'a> {
    lin: &'a Linearization,
    analysis: Analysis,
    factorization: Option<Factorization>,
    rhs: Mat<f64>,
}

impl<'a> Prepared<'a> {
    pub(crate) fn with_analysis(lin: &'a Linearization, analysis: Analysis) -> Result<Self, Error> {
        require(
            analysis.matches(lin),
            ErrorKind::InvalidInput,
            "analysis does not match this linearization's structure",
        )?;
        let data = &analysis.0;
        let mut rhs = Mat::zeros(lin.a.nrows(), data.groups.len());
        if data.direction == Direction::Forward {
            lin.b.for_each(|r, c, v| rhs[(r, data.colors[c])] += v);
        } else {
            lin.c.for_each(|r, c, v| rhs[(c, data.colors[r])] += v);
        }
        let factorization = data
            .options
            .reuse_factorization
            .then(|| data.pool.install(|| analysis.factor(&lin.a)))
            .transpose()?;
        Ok(Self {
            lin,
            analysis,
            factorization,
            rhs,
        })
    }
    /// Structural analysis used by this plan.
    pub fn analysis(&self) -> &Analysis {
        &self.analysis
    }
    /// Resolved seed direction.
    pub fn direction(&self) -> Direction {
        self.analysis.0.direction
    }
    /// Seeds sharing each solve.
    pub fn seed_groups(&self) -> &[Vec<usize>] {
        &self.analysis.0.groups
    }
    /// LU factorizations performed during preparation (0 or 1).
    pub fn preparation_factorizations(&self) -> usize {
        usize::from(self.factorization.is_some())
    }
    fn output_rows(&self) -> usize {
        if self.direction() == Direction::Forward {
            self.lin.c.nrows()
        } else {
            self.lin.b.ncols()
        }
    }
    /// Allocate buffers sized for this plan.
    pub fn workspace(&self) -> Workspace {
        Workspace {
            solved: Mat::zeros(self.rhs.nrows(), self.rhs.ncols()),
            compressed: Mat::zeros(self.output_rows(), self.analysis.0.groups.len()),
            totals: DMatrix::zeros(self.lin.c.nrows(), self.lin.b.ncols()),
        }
    }
    /// Solve with freshly allocated buffers.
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
        let data = &self.analysis.0;
        data.pool.install(|| self.solve_inner(workspace, data))
    }

    fn solve_inner(&self, workspace: &mut Workspace, data: &AnalysisData) -> Result<Stats, Error> {
        let par = data.pool.par();
        let forward = data.direction == Direction::Forward;
        let output_rows = self.output_rows();
        require(
            workspace.solved.nrows() == self.rhs.nrows()
                && workspace.solved.ncols() == self.rhs.ncols()
                && workspace.compressed.nrows() == output_rows
                && workspace.compressed.ncols() == data.groups.len()
                && workspace.totals.shape() == (self.lin.c.nrows(), self.lin.b.ncols()),
            ErrorKind::InvalidInput,
            "workspace dimensions do not match this plan",
        )?;
        workspace.solved.as_mut().copy_from(self.rhs.as_ref());
        let mut stats = Stats {
            direction: data.direction,
            seed_count: data.groups.len(),
            linear_solve_calls: 0,
            factorizations: 0,
            reciprocal_condition: self
                .factorization
                .as_ref()
                .map(Factorization::reciprocal_condition),
        };
        let width = if data.options.batch_rhs {
            data.groups.len()
        } else {
            1
        };
        for start in (0..data.groups.len()).step_by(width.max(1)) {
            let rhs = workspace.solved.as_mut().subcols_mut(start, width);
            stats.linear_solve_calls += 1;
            if let Some(factor) = &self.factorization {
                factor.solve_in_place_with(!forward, rhs, par);
            } else {
                stats.factorizations += 1;
                let factor = self.analysis.factor(&self.lin.a)?;
                let rcond = factor.reciprocal_condition();
                stats.reciprocal_condition =
                    Some(stats.reciprocal_condition.map_or(rcond, |r| r.min(rcond)));
                factor.solve_in_place_with(!forward, rhs, par);
            }
        }
        require(
            (0..workspace.solved.ncols()).all(|c| {
                (0..workspace.solved.nrows()).all(|r| workspace.solved[(r, c)].is_finite())
            }),
            ErrorKind::NonFinite,
            "nonfinite linear solve result",
        )?;
        workspace.compressed.fill(0.0);
        let projection = if forward { &self.lin.c } else { &self.lin.b };
        projection.mul_acc(
            !forward,
            1.0,
            workspace.solved.as_ref(),
            workspace.compressed.as_mut(),
            par,
        );
        workspace.totals.fill(0.0);
        for (color, group) in data.groups.iter().enumerate() {
            for &seed in group {
                for other in 0..output_rows {
                    let (r, c) = if forward {
                        (other, seed)
                    } else {
                        (seed, other)
                    };
                    if data.pattern.as_ref().is_none_or(|p| p.get(r, c)) {
                        workspace.totals[(r, c)] = workspace.compressed[(other, color)];
                    }
                }
            }
        }
        self.lin.d.for_each(|r, c, v| workspace.totals[(r, c)] += v);
        require(
            workspace.totals.iter().all(|v| v.is_finite()),
            ErrorKind::NonFinite,
            "nonfinite total derivative result",
        )?;
        Ok(stats)
    }
}
