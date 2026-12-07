//! Graph-enhanced derivatives, implemented entirely in Rust.
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![doc = include_str!("../../../README.md")]
mod factors;
mod graph;
mod inputs;
mod plan;
mod sweep;

use factors::GroupCache;
use graph::Graph;
use plan::{Plan, PlanInputs, PlanKey, QueryKey};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use vinculum_core::{require, ErrorKind, Model};
pub use vinculum_core::{
    Coloring, Direction, Error as VinculumError, ErrorKind as VinculumErrorKind, Layout, LuMethod,
    Mat, MatMut, MatRef, PartialId,
};

/// Dense total-derivative block, column-major.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DenseMatrix {
    /// Number of response scalars.
    pub rows: usize,
    /// Number of design scalars.
    pub cols: usize,
    /// Column-major response-by-design-variable values: `data[c * rows + r]`.
    pub data: Vec<f64>,
}
impl DenseMatrix {
    /// Entry `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        assert!(
            row < self.rows && col < self.cols,
            "DenseMatrix index out of bounds"
        );
        self.data[col * self.rows + row]
    }
    /// Owned ndarray copy.
    pub fn to_ndarray(&self) -> ndarray::Array2<f64> {
        ndarray::Array2::from_shape_fn((self.rows, self.cols), |(r, c)| {
            self.data[c * self.rows + r]
        })
    }
    /// Row-major copy of the values (`out[r * cols + c]`).
    pub fn to_row_major(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.data.len());
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.push(self.data[c * self.rows + r]);
            }
        }
        out
    }
}

/// Block Jacobian-vector callback: reads `input` (inputs × seeds, forward;
/// outputs × seeds, reverse) and writes `output` (outputs × seeds, forward;
/// inputs × seeds, reverse). `output` is zero on entry. Rows concatenate
/// variables in discipline registration order.
pub type BlockSolver = dyn Fn(MatRef<'_, f64>, MatMut<'_, f64>) -> Result<(), String> + Send + Sync;

/// Query controls. Coloring is optional; `Auto` direction chooses the
/// direction with fewer seed groups.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Seed direction.
    pub direction: Direction,
    /// Optional structural seed compression.
    pub coloring: Coloring,
    /// LU method for each irreducible block of a coupled group.
    pub local_lu: LuMethod,
    /// Threads for factorization and block products: `1` sequential
    /// (default), `0` all available cores, otherwise an explicit count.
    pub threads: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            direction: Direction::Auto,
            coloring: Coloring::None,
            local_lu: LuMethod::Auto,
            threads: 1,
        }
    }
}
impl Options {
    /// Options with a direction and coloring, other fields at defaults.
    pub fn new(direction: Direction, coloring: Coloring) -> Self {
        Self {
            direction,
            coloring,
            ..Self::default()
        }
    }
}

/// Operation counts for one query.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Stats {
    /// Resolved seed direction.
    pub direction: Direction,
    /// Seed groups swept.
    pub seed_count: usize,
    /// Local coupled-group solve calls, excluding callback products.
    pub linear_solve_calls: usize,
    /// Numeric LU factorizations performed by this query.
    pub factorizations: usize,
    /// Symbolic group analyses (assembly maps, block-triangular structure,
    /// sparse orderings) performed by this query.
    pub symbolic_analyses: usize,
    /// Color plans built by this query.
    pub coloring_preparations: usize,
    /// Smallest reciprocal condition estimate among the coupled-group
    /// factors used, or `None` when no coupled group was involved.
    pub reciprocal_condition: Option<f64>,
}

/// Totals and operation counts.
pub struct SolveResult {
    /// Total derivatives.
    pub totals: DenseMatrix,
    /// Operation counts.
    pub stats: Stats,
}

/// Per-group sweep matrices and a gather buffer.
type SweepBuffers = (Vec<Mat<f64>>, Mat<f64>);

#[derive(Default)]
struct Cache {
    plans: Mutex<HashMap<PlanKey, Arc<Plan>>>,
    groups: Vec<Mutex<GroupCache>>,
    /// Reusable per-group sweep buffers plus a gather buffer.
    scratch: Mutex<Vec<SweepBuffers>>,
    factorizations: AtomicUsize,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// SCC condensation, relevance filtering, and forward/reverse sweeps.
///
/// Query plans, symbolic group structure, and numeric LU factors are cached.
/// Value updates refactor only affected groups; structural updates also
/// rebuild plans and symbolic analyses. Queries take `&self`, so a `System`
/// can be shared across threads and queried concurrently.
#[derive(Default)]
pub struct System {
    model: Model,
    graph: Option<Graph>,
    cache: Cache,
    forward_callbacks: HashMap<usize, Arc<BlockSolver>>,
    reverse_callbacks: HashMap<usize, Arc<BlockSolver>>,
    callback_revision: u64,
}

impl System {
    /// Empty system.
    pub fn new() -> Self {
        Self::default()
    }
    /// Read-only access to the indexed model.
    pub fn model(&self) -> &Model {
        &self.model
    }
    /// Register a discipline with `(name, size)` inputs and outputs.
    pub fn add_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, usize)],
        outputs: &[(&str, usize)],
    ) -> Result<(), VinculumError> {
        self.model.add_discipline(name, inputs, outputs)
    }
    /// Connect output `sd.sv` to input `td.tv`.
    pub fn connect(&mut self, sd: &str, sv: &str, td: &str, tv: &str) -> Result<(), VinculumError> {
        self.model.connect(sd, sv, td, tv)
    }
    /// Register a free input as a design variable.
    pub fn add_design_variable(&mut self, d: &str, v: &str) -> Result<(), VinculumError> {
        self.model.add_design_variable(d, v)
    }
    /// Register an output as a response.
    pub fn add_response(&mut self, d: &str, v: &str) -> Result<(), VinculumError> {
        self.model.add_response(d, v)
    }
    /// Freeze structure, condense the discipline graph, and size caches.
    pub fn setup(&mut self) -> Result<(), VinculumError> {
        self.model.setup()?;
        let graph = Graph::new(&self.model);
        self.cache = Cache {
            groups: (0..graph.groups.len()).map(|_| Mutex::default()).collect(),
            ..Cache::default()
        };
        self.graph = Some(graph);
        Ok(())
    }

    /// Set a partial from `(row, col, value)` triplets. Duplicates sum and
    /// explicit zeros remain structural (they constrain coloring).
    #[allow(clippy::too_many_arguments)]
    pub fn set_partial_sparse(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        rows: usize,
        cols: usize,
        row_indices: &[usize],
        col_indices: &[usize],
        values: &[f64],
    ) -> Result<(), VinculumError> {
        self.model
            .set_partial_sparse(d, o, i, rows, cols, row_indices, col_indices, values)
    }
    /// Set a partial from a row-major dense slice (`data[r * cols + c]`).
    /// Exact zeros are not structural.
    pub fn set_partial_row_major(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), VinculumError> {
        self.model
            .set_partial_dense(d, o, i, rows, cols, Layout::RowMajor, data)
    }
    /// Set a partial from a column-major dense slice (`data[c * rows + r]`),
    /// the layout of returned [`DenseMatrix`] totals. Exact zeros are not
    /// structural.
    pub fn set_partial_column_major(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), VinculumError> {
        self.model
            .set_partial_dense(d, o, i, rows, cols, Layout::ColumnMajor, data)
    }
    /// Resolve names once into a reusable partial handle.
    pub fn partial_id(&mut self, d: &str, o: &str, i: &str) -> Result<PartialId, VinculumError> {
        self.model.partial_id(d, o, i)
    }
    /// Stored `(row, col)` structure of a partial, in value order.
    pub fn partial_structure(&self, id: PartialId) -> Result<Vec<(usize, usize)>, VinculumError> {
        self.model.partial_structure(id)
    }
    /// Replace values in an unchanged structure. No name lookup or sorting
    /// occurs, and plans, colorings, and symbolic analyses stay valid; only
    /// affected numeric factors are rebuilt.
    pub fn set_partial_values(
        &mut self,
        id: PartialId,
        values: &[f64],
    ) -> Result<(), VinculumError> {
        self.model.set_partial_values(id, values)
    }

    /// Register a Jacobian-vector product for an acyclic discipline. Input and
    /// output vectors concatenate variables in discipline registration order.
    pub fn set_forward_solver(
        &mut self,
        disc: &str,
        solver: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
    ) -> Result<(), VinculumError> {
        self.set_forward_block_solver(disc, column_wise(solver))
    }
    /// Register a transpose-Jacobian-vector product for an acyclic discipline.
    pub fn set_adjoint_solver(
        &mut self,
        disc: &str,
        solver: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
    ) -> Result<(), VinculumError> {
        self.set_adjoint_block_solver(disc, column_wise(solver))
    }
    /// Register a forward block callback that processes every seed column of
    /// a query in one call. See [`BlockSolver`].
    pub fn set_forward_block_solver(
        &mut self,
        disc: &str,
        solver: impl Fn(MatRef<'_, f64>, MatMut<'_, f64>) -> Result<(), String> + Send + Sync + 'static,
    ) -> Result<(), VinculumError> {
        let id = self.callback_id(disc)?;
        self.forward_callbacks.insert(id, Arc::new(solver));
        self.callback_revision += 1;
        Ok(())
    }
    /// Register a reverse block callback that processes every seed column of
    /// a query in one call. See [`BlockSolver`].
    pub fn set_adjoint_block_solver(
        &mut self,
        disc: &str,
        solver: impl Fn(MatRef<'_, f64>, MatMut<'_, f64>) -> Result<(), String> + Send + Sync + 'static,
    ) -> Result<(), VinculumError> {
        let id = self.callback_id(disc)?;
        self.reverse_callbacks.insert(id, Arc::new(solver));
        self.callback_revision += 1;
        Ok(())
    }
    fn callback_id(&self, disc: &str) -> Result<usize, VinculumError> {
        require(
            self.model.is_ready(),
            ErrorKind::NotReady,
            "call setup before registering a solver",
        )?;
        let id = self.model.discipline_id(disc)?;
        let graph = self.graph.as_ref().unwrap();
        require(
            !graph.groups[graph.component[id]].coupled,
            ErrorKind::InvalidModel,
            "coupled groups require explicit partials",
        )?;
        Ok(id)
    }
    /// Cumulative numerical LU builds, useful when checking cache reuse.
    pub fn factorization_count(&self) -> usize {
        self.cache.factorizations.load(Ordering::Relaxed)
    }
    /// Clear numeric factors to measure cold queries. Topology, plans, and
    /// symbolic group analyses are retained.
    pub fn clear_factorizations(&self) {
        for group in &self.cache.groups {
            lock(group).factor = None;
        }
    }
    /// Clear symbolic group analyses (cross-group product structure,
    /// assembly maps, block-triangular structure, sparse orderings) along
    /// with numeric factors. Topology and query plans are retained.
    pub fn clear_symbolic_analyses(&self) {
        for group in &self.cache.groups {
            *lock(group) = GroupCache::default();
        }
    }
    /// Discard color preparation while retaining uncolored query plans and
    /// topology. Use together with `clear_factorizations` and
    /// `clear_symbolic_analyses` for cold benchmarks.
    pub fn clear_coloring_plans(&self) {
        lock(&self.cache.plans).retain(|(_, _, coloring), _| *coloring == Coloring::None);
    }

    /// Compute a registered response/design block with explicit options.
    /// Color plans persist across value updates and are rebuilt on structural
    /// or callback changes. Opaque callbacks conservatively use dense
    /// input/output structural dependencies.
    pub fn compute_totals_with_options(
        &self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
        options: Options,
    ) -> Result<SolveResult, VinculumError> {
        let mut totals = DenseMatrix::default();
        let stats = self.compute_totals_into(rd, rv, dd, dv, options, &mut totals)?;
        Ok(SolveResult { totals, stats })
    }

    /// Like [`System::compute_totals_with_options`], writing into a
    /// caller-owned matrix whose allocation is reused.
    pub fn compute_totals_into(
        &self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
        options: Options,
        totals: &mut DenseMatrix,
    ) -> Result<Stats, VinculumError> {
        require(
            self.model.is_ready(),
            ErrorKind::NotReady,
            "call setup before computing totals",
        )?;
        let response = self.model.id(rd, rv, true)?;
        let design = self.model.id(dd, dv, false)?;
        require(
            self.model.responses().contains(&response) && self.model.designs().contains(&design),
            ErrorKind::InvalidInput,
            "query variables must be registered",
        )?;
        self.compute_selected_into(&[response], &[design], options, totals)
    }

    /// Reverse-mode (adjoint) total derivatives of one block.
    pub fn compute_totals(
        &self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
    ) -> Result<DenseMatrix, VinculumError> {
        self.compute_block(rd, rv, dd, dv, false)
    }
    /// Forward-mode total derivatives of one block.
    pub fn compute_totals_forward(
        &self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
    ) -> Result<DenseMatrix, VinculumError> {
        self.compute_block(rd, rv, dd, dv, true)
    }
    fn compute_block(
        &self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
        forward: bool,
    ) -> Result<DenseMatrix, VinculumError> {
        require(
            self.model.is_ready(),
            ErrorKind::NotReady,
            "call setup before computing totals",
        )?;
        let response = self.model.id(rd, rv, true)?;
        let design = self.model.id(dd, dv, false)?;
        if !self.model.designs().contains(&design)
            || (forward && !self.model.responses().contains(&response))
        {
            let rows = self.model.variables()[response].size;
            let cols = self.model.variables()[design].size;
            return Ok(DenseMatrix {
                rows,
                cols,
                data: vec![0.0; rows * cols],
            });
        }
        self.compute_selected(&[response], &[design], forward)
    }
    /// Adjoint totals of one response with respect to every design variable.
    pub fn compute_totals_for_response(
        &self,
        disc: &str,
        var: &str,
    ) -> Result<BTreeMap<(String, String), DenseMatrix>, VinculumError> {
        let response = self.model.id(disc, var, true)?;
        let designs = self.model.designs().to_vec();
        let total = self.compute_selected(&[response], &designs, false)?;
        let mut result = BTreeMap::new();
        let mut offset = 0;
        for id in designs {
            let v = &self.model.variables()[id];
            result.insert(
                (v.discipline.clone(), v.name.clone()),
                DenseMatrix {
                    rows: total.rows,
                    cols: v.size,
                    data: total.data[offset * total.rows..(offset + v.size) * total.rows].to_vec(),
                },
            );
            offset += v.size;
        }
        Ok(result)
    }
    /// Forward totals of every response with respect to one design variable.
    pub fn compute_totals_for_design_var(
        &self,
        disc: &str,
        var: &str,
    ) -> Result<BTreeMap<(String, String), DenseMatrix>, VinculumError> {
        let design = self.model.id(disc, var, false)?;
        let responses = self.model.responses().to_vec();
        let total = self.compute_selected(&responses, &[design], true)?;
        let mut result = BTreeMap::new();
        let mut offset = 0;
        for id in responses {
            let v = &self.model.variables()[id];
            let mut data = Vec::with_capacity(v.size * total.cols);
            for c in 0..total.cols {
                data.extend_from_slice(
                    &total.data[c * total.rows + offset..c * total.rows + offset + v.size],
                );
            }
            result.insert(
                (v.discipline.clone(), v.name.clone()),
                DenseMatrix {
                    rows: v.size,
                    cols: total.cols,
                    data,
                },
            );
            offset += v.size;
        }
        Ok(result)
    }

    fn compute_selected(
        &self,
        responses: &[usize],
        designs: &[usize],
        forward: bool,
    ) -> Result<DenseMatrix, VinculumError> {
        let direction = if forward {
            Direction::Forward
        } else {
            Direction::Reverse
        };
        let mut totals = DenseMatrix::default();
        self.compute_selected_into(
            responses,
            designs,
            Options::new(direction, Coloring::None),
            &mut totals,
        )?;
        Ok(totals)
    }

    fn compute_selected_into(
        &self,
        responses: &[usize],
        designs: &[usize],
        options: Options,
        totals: &mut DenseMatrix,
    ) -> Result<Stats, VinculumError> {
        require(
            self.model.is_ready(),
            ErrorKind::NotReady,
            "call setup before computing totals",
        )?;
        let selection = if responses.len() == 1 && designs.len() == 1 {
            QueryKey::Block(responses[0], designs[0])
        } else if responses.len() == 1 {
            QueryKey::AllDesigns(responses[0])
        } else {
            QueryKey::AllResponses(designs[0])
        };
        let (plan, coloring_preparations) = self.plan(
            (selection, options.direction, options.coloring),
            responses,
            designs,
        )?;
        let mut stats = self.execute(&plan, options, totals)?;
        stats.coloring_preparations = coloring_preparations;
        Ok(stats)
    }

    fn plan(
        &self,
        key: PlanKey,
        responses: &[usize],
        designs: &[usize],
    ) -> Result<(Arc<Plan>, usize), VinculumError> {
        // Uncolored plans depend only on topology and callbacks; color plans
        // also depend on partial structure.
        let valid = |p: &Plan| {
            p.callback_revision == self.callback_revision
                && (key.2 == Coloring::None
                    || p.structure_revision == self.model.structure_revision())
        };
        if let Some(plan) = lock(&self.cache.plans).get(&key).filter(|p| valid(p)) {
            return Ok((plan.clone(), 0));
        }
        let mut opaque: Vec<usize> = self
            .forward_callbacks
            .keys()
            .chain(self.reverse_callbacks.keys())
            .copied()
            .collect();
        opaque.sort_unstable();
        opaque.dedup();
        let plan = Arc::new(Plan::build(PlanInputs {
            model: &self.model,
            graph: self.graph.as_ref().unwrap(),
            responses,
            designs,
            direction: key.1,
            coloring: key.2,
            opaque: &opaque,
            has_forward_callback: &|d| self.forward_callbacks.contains_key(&d),
            has_reverse_callback: &|d| self.reverse_callbacks.contains_key(&d),
            callback_revision: self.callback_revision,
        })?);
        let preparations = usize::from(plan.pattern.is_some());
        lock(&self.cache.plans).insert(key, plan.clone());
        Ok((plan, preparations))
    }
}

/// Adapt a single-vector callback to the block interface, one column at a
/// time.
fn column_wise(
    solver: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
) -> impl Fn(MatRef<'_, f64>, MatMut<'_, f64>) -> Result<(), String> + Send + Sync + 'static {
    move |input: MatRef<'_, f64>, mut output: MatMut<'_, f64>| {
        let mut seed = vec![0.0; input.nrows()];
        for j in 0..input.ncols() {
            for (i, v) in seed.iter_mut().enumerate() {
                *v = input[(i, j)];
            }
            let product = solver(&seed);
            if product.len() != output.nrows() {
                return Err(format!(
                    "callback returned {} values, expected {}",
                    product.len(),
                    output.nrows()
                ));
            }
            for (i, v) in product.into_iter().enumerate() {
                output[(i, j)] = v;
            }
        }
        Ok(())
    }
}
