//! Graph-enhanced derivatives, implemented entirely in Rust.
#![forbid(unsafe_code)]
#![doc = include_str!("../../../README.md")]
mod graph;

use graph::Graph;
use std::collections::{BTreeMap, HashMap};
use vinculum_core::coloring::{model_pattern, SeedPlan};
pub use vinculum_core::Error as VinculumError;
use vinculum_core::{require, Factorization, Mat, Matrix, Model};
pub use vinculum_core::{Coloring, Direction};

#[derive(Debug, Clone)]
pub struct DenseMatrix {
    pub rows: usize,
    pub cols: usize,
    /// Column-major response-by-design-variable values.
    pub data: Vec<f64>,
}
impl DenseMatrix {
    pub fn to_ndarray(&self) -> ndarray::Array2<f64> {
        ndarray::Array2::from_shape_fn((self.rows, self.cols), |(r, c)| {
            self.data[c * self.rows + r]
        })
    }
}

type Callback = Box<dyn Fn(&[f64]) -> Vec<f64> + Send + Sync>;

/// Coloring is optional; Auto chooses the direction with fewer seed groups.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub direction: Direction,
    pub coloring: Coloring,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            direction: Direction::Auto,
            coloring: Coloring::None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Stats {
    pub direction: Direction,
    pub seed_count: usize,
    /// Local coupled SCC solve calls, excluding callback products.
    pub linear_solve_calls: usize,
    pub factorizations: usize,
    pub coloring_preparations: usize,
}
pub struct SolveResult {
    pub totals: DenseMatrix,
    pub stats: Stats,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum QueryKey {
    Block(usize, usize),
    AllDesigns(usize),
    AllResponses(usize),
}
struct Query {
    relevant: Vec<bool>,
    responses: Vec<usize>,
    designs: Vec<usize>,
    nf: usize,
    nx: usize,
    revision: u64,
    pattern: Option<Vec<Vec<bool>>>,
    seeds: SeedPlan,
}

/// SCC condensation, relevance filtering, and forward/reverse sweeps. Coupled
/// LU factors and query plans are cached; partial updates invalidate factors.
#[derive(Default)]
pub struct System {
    model: Model,
    graph: Option<Graph>,
    factors: Vec<Option<(u64, Factorization)>>,
    scratch: Vec<Mat<f64>>,
    queries: HashMap<(QueryKey, Direction, Coloring), Query>,
    forward_callbacks: HashMap<usize, Callback>,
    reverse_callbacks: HashMap<usize, Callback>,
    factorization_count: usize,
}

impl System {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, i32)],
        outputs: &[(&str, i32)],
    ) -> Result<(), VinculumError> {
        self.model.add_discipline(name, inputs, outputs)
    }
    /// Register native implicit residual equations R(inputs, outputs)=0.
    pub fn add_implicit_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, i32)],
        outputs: &[(&str, i32)],
    ) -> Result<(), VinculumError> {
        self.model.add_implicit_discipline(name, inputs, outputs)
    }
    /// Register a dense residual derivative with respect to an input or output.
    pub fn set_residual_partial_dense(
        &mut self,
        d: &str,
        o: &str,
        wrt: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), VinculumError> {
        self.model
            .set_residual_partial_dense(d, o, wrt, rows, cols, data)
    }
    /// Register sparse residual derivative triplets (duplicates are summed).
    #[allow(clippy::too_many_arguments)]
    pub fn set_residual_partial_sparse(
        &mut self,
        d: &str,
        o: &str,
        wrt: &str,
        rows: i32,
        cols: i32,
        ri: &[i32],
        ci: &[i32],
        data: &[f64],
    ) -> Result<(), VinculumError> {
        self.model
            .set_residual_partial_sparse(d, o, wrt, rows, cols, ri, ci, data)
    }
    pub fn connect(&mut self, sd: &str, sv: &str, td: &str, tv: &str) -> Result<(), VinculumError> {
        self.model.connect(sd, sv, td, tv)
    }
    pub fn add_design_variable(&mut self, d: &str, v: &str) -> Result<(), VinculumError> {
        self.model.add_design_variable(d, v)
    }
    pub fn add_response(&mut self, d: &str, v: &str) -> Result<(), VinculumError> {
        self.model.add_response(d, v)
    }
    pub fn setup(&mut self) -> Result<(), VinculumError> {
        self.model.setup()?;
        let graph = Graph::new(&self.model);
        self.factors = (0..graph.groups.len()).map(|_| None).collect();
        self.scratch = (0..graph.groups.len()).map(|_| Mat::new()).collect();
        self.graph = Some(graph);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn set_partial_sparse(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        r: i32,
        c: i32,
        ri: &[i32],
        ci: &[i32],
        v: &[f64],
    ) -> Result<(), VinculumError> {
        self.model.set_partial_sparse(d, o, i, r, c, ri, ci, v)
    }
    pub fn set_partial_dense(
        &mut self,
        d: &str,
        o: &str,
        i: &str,
        r: usize,
        c: usize,
        v: &[f64],
    ) -> Result<(), VinculumError> {
        self.model.set_partial_dense(d, o, i, r, c, v)
    }

    /// Register a Jacobian-vector product for an acyclic discipline. Input and
    /// output vectors concatenate variables in discipline registration order.
    pub fn set_forward_solver(
        &mut self,
        disc: &str,
        solver: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
    ) -> Result<(), VinculumError> {
        let id = self.callback_id(disc)?;
        self.forward_callbacks.insert(id, Box::new(solver));
        self.clear_coloring_plans();
        Ok(())
    }
    /// Register a transpose-Jacobian-vector product for an acyclic discipline.
    pub fn set_adjoint_solver(
        &mut self,
        disc: &str,
        solver: impl Fn(&[f64]) -> Vec<f64> + Send + Sync + 'static,
    ) -> Result<(), VinculumError> {
        let id = self.callback_id(disc)?;
        self.reverse_callbacks.insert(id, Box::new(solver));
        self.clear_coloring_plans();
        Ok(())
    }
    fn callback_id(&self, disc: &str) -> Result<usize, VinculumError> {
        require(self.model.ready, "call setup before registering a solver")?;
        let id = self.model.discipline_id(disc)?;
        require(
            !self.graph.as_ref().unwrap().groups[self.graph.as_ref().unwrap().component[id]]
                .coupled,
            "coupled groups require explicit partials",
        )?;
        Ok(id)
    }
    /// Cumulative numerical LU builds, useful when checking cache reuse.
    pub fn factorization_count(&self) -> usize {
        self.factorization_count
    }
    /// Clear numeric factors to measure cold queries without rebuilding topology.
    pub fn clear_factorizations(&mut self) {
        for f in &mut self.factors {
            *f = None;
        }
    }

    /// Discard color preparation while retaining uncolored query plans and
    /// topology. Use together with clear_factorizations for cold benchmarks.
    pub fn clear_coloring_plans(&mut self) {
        self.queries
            .retain(|(_, _, coloring), _| *coloring == Coloring::None);
    }

    /// Compute a registered response/design block with optional seed coloring.
    /// Cached color plans are rebuilt on partial or callback updates. Opaque
    /// callbacks conservatively use dense input/output structural dependencies.
    pub fn compute_totals_with_options(
        &mut self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
        options: Options,
    ) -> Result<SolveResult, VinculumError> {
        require(self.model.ready, "call setup before computing totals")?;
        let response = self.model.id(rd, rv, true)?;
        let design = self.model.id(dd, dv, false)?;
        require(
            self.model.responses.contains(&response) && self.model.designs.contains(&design),
            "query variables must be registered",
        )?;
        self.compute_selected_options(&[response], &[design], options)
    }

    pub fn compute_totals(
        &mut self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
    ) -> Result<DenseMatrix, VinculumError> {
        self.compute_block(rd, rv, dd, dv, false)
    }
    pub fn compute_totals_forward(
        &mut self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
    ) -> Result<DenseMatrix, VinculumError> {
        self.compute_block(rd, rv, dd, dv, true)
    }
    fn compute_block(
        &mut self,
        rd: &str,
        rv: &str,
        dd: &str,
        dv: &str,
        forward: bool,
    ) -> Result<DenseMatrix, VinculumError> {
        require(self.model.ready, "call setup before computing totals")?;
        let response = self.model.id(rd, rv, true)?;
        let design = self.model.id(dd, dv, false)?;
        if !self.model.designs.contains(&design)
            || (forward && !self.model.responses.contains(&response))
        {
            let rows = self.model.variables[response].size;
            let cols = self.model.variables[design].size;
            return Ok(DenseMatrix {
                rows,
                cols,
                data: vec![0.0; rows * cols],
            });
        }
        self.compute_selected(&[response], &[design], forward)
    }
    pub fn compute_totals_for_response(
        &mut self,
        disc: &str,
        var: &str,
    ) -> Result<BTreeMap<(String, String), DenseMatrix>, VinculumError> {
        let response = self.model.id(disc, var, true)?;
        let designs = self.model.designs.clone();
        let total = self.compute_selected(&[response], &designs, false)?;
        let mut result = BTreeMap::new();
        let mut offset = 0;
        for id in designs {
            let v = &self.model.variables[id];
            let size = v.size;
            result.insert(
                (v.discipline.clone(), v.name.clone()),
                DenseMatrix {
                    rows: total.rows,
                    cols: size,
                    data: total.data[offset * total.rows..(offset + size) * total.rows].to_vec(),
                },
            );
            offset += size;
        }
        Ok(result)
    }
    pub fn compute_totals_for_design_var(
        &mut self,
        disc: &str,
        var: &str,
    ) -> Result<BTreeMap<(String, String), DenseMatrix>, VinculumError> {
        let design = self.model.id(disc, var, false)?;
        let responses = self.model.responses.clone();
        let total = self.compute_selected(&responses, &[design], true)?;
        let mut result = BTreeMap::new();
        let mut offset = 0;
        for id in responses {
            let v = &self.model.variables[id];
            let size = v.size;
            let mut data = Vec::with_capacity(size * total.cols);
            for c in 0..total.cols {
                data.extend_from_slice(
                    &total.data[c * total.rows + offset..c * total.rows + offset + size],
                );
            }
            result.insert(
                (v.discipline.clone(), v.name.clone()),
                DenseMatrix {
                    rows: size,
                    cols: total.cols,
                    data,
                },
            );
            offset += size;
        }
        Ok(result)
    }

    fn compute_selected(
        &mut self,
        responses: &[usize],
        designs: &[usize],
        forward: bool,
    ) -> Result<DenseMatrix, VinculumError> {
        self.compute_selected_options(
            responses,
            designs,
            Options {
                direction: if forward {
                    Direction::Forward
                } else {
                    Direction::Reverse
                },
                coloring: Coloring::None,
            },
        )
        .map(|result| result.totals)
    }

    fn compute_selected_options(
        &mut self,
        responses: &[usize],
        designs: &[usize],
        options: Options,
    ) -> Result<SolveResult, VinculumError> {
        require(self.model.ready, "call setup before computing totals")?;
        let model = &self.model;
        let graph = self.graph.as_ref().unwrap();
        let selection = if responses.len() == 1 && designs.len() == 1 {
            QueryKey::Block(responses[0], designs[0])
        } else if responses.len() == 1 {
            QueryKey::AllDesigns(responses[0])
        } else {
            QueryKey::AllResponses(designs[0])
        };
        let key = (selection, options.direction, options.coloring);
        if options.coloring != Coloring::None
            && self
                .queries
                .get(&key)
                .is_some_and(|q| q.revision != model.revision)
        {
            self.queries.remove(&key);
        }
        let mut coloring_preparations = 0;
        if let std::collections::hash_map::Entry::Vacant(entry) = self.queries.entry(key) {
            let (r, d, nf, nx) = model.selection(responses, designs)?;
            let pattern = (options.coloring == Coloring::Greedy).then(|| {
                let mut opaque: Vec<_> = self
                    .forward_callbacks
                    .keys()
                    .chain(self.reverse_callbacks.keys())
                    .copied()
                    .collect();
                opaque.sort_unstable();
                opaque.dedup();
                model_pattern(model, responses, &r, &d, nf, nx, &opaque)
            });
            coloring_preparations = usize::from(pattern.is_some());
            let seeds = SeedPlan::new(pattern.as_deref(), nf, nx, options.direction);
            entry.insert(Query {
                relevant: graph.relevant(model, responses, designs),
                responses: r,
                designs: d,
                nf,
                nx,
                revision: model.revision,
                pattern,
                seeds,
            });
        }
        let query = &self.queries[&key];
        let forward = query.seeds.direction == Direction::Forward;
        let width = query.seeds.groups.len();
        let factorizations_before = self.factorization_count;
        let mut linear_solve_calls = 0;
        for (g, scratch) in self.scratch.iter_mut().enumerate() {
            if query.relevant[g] {
                scratch.resize_with(graph.groups[g].size, width, |_, _| 0.0);
                scratch.fill(0.0);
            }
        }
        let mut compressed = vec![0.0; width * if forward { query.nf } else { query.nx }];
        if !forward {
            for &id in responses {
                let g = graph.component[model.variables[id].owner];
                if !query.relevant[g] {
                    continue;
                }
                for k in 0..model.variables[id].size {
                    self.scratch[g][(
                        graph.local_offset[id] + k,
                        query.seeds.colors[query.responses[id] + k],
                    )] = 1.0;
                }
            }
        }
        for step in 0..graph.groups.len() {
            let g = if forward {
                step
            } else {
                graph.groups.len() - 1 - step
            };
            if !query.relevant[g] {
                continue;
            }
            let group = &graph.groups[g];
            let revision = group
                .discs
                .iter()
                .map(|&d| model.discipline_revision[d])
                .max()
                .unwrap_or(0);
            if group.coupled
                && self.factors[g]
                    .as_ref()
                    .is_none_or(|(cached_revision, _)| *cached_revision != revision)
            {
                let mut entries = Vec::new();
                for &disc in &group.discs {
                    if !model.disciplines[disc].implicit {
                        for &output in &model.disciplines[disc].outputs {
                            for i in 0..model.variables[output].size {
                                let row = graph.local_offset[output] + i;
                                entries.push((row, row, 1.0));
                            }
                        }
                    }
                }
                for &disc in &group.discs {
                    for p in &model.partials[disc] {
                        if let Some(source) = model.state_source(p.input) {
                            if graph.component[model.variables[source].owner] == g {
                                for &(r, c, v) in &p.entries {
                                    entries.push((
                                        graph.local_offset[p.output] + r,
                                        graph.local_offset[source] + c,
                                        if model.disciplines[disc].implicit {
                                            v
                                        } else {
                                            -v
                                        },
                                    ));
                                }
                            }
                        }
                    }
                }
                let sparse = group.size > 32 && entries.len() * 5 < group.size * group.size;
                let matrix = Matrix::sparse(group.size, group.size, entries)?;
                self.factors[g] = Some((revision, Factorization::new(&matrix, sparse)?));
                self.factorization_count += 1;
            }
            let callbacks = if forward {
                &self.forward_callbacks
            } else {
                &self.reverse_callbacks
            };
            let callback = (!group.coupled)
                .then(|| callbacks.get(&group.discs[0]))
                .flatten();
            if let Some(callback) = callback {
                let disc = &model.disciplines[group.discs[0]];
                for k in 0..width {
                    let mut seed = Vec::new();
                    let vars = if forward { &disc.inputs } else { &disc.outputs };
                    for &id in vars {
                        for i in 0..model.variables[id].size {
                            let value = if forward {
                                if let Some(source) = model.source[id] {
                                    let sg = graph.component[model.variables[source].owner];
                                    if query.relevant[sg] {
                                        self.scratch[sg][(graph.local_offset[source] + i, k)]
                                    } else {
                                        0.0
                                    }
                                } else {
                                    f64::from(
                                        query.designs[id] != usize::MAX
                                            && query.seeds.colors[query.designs[id] + i] == k,
                                    )
                                }
                            } else {
                                self.scratch[g][(graph.local_offset[id] + i, k)]
                            };
                            seed.push(value);
                        }
                    }
                    let product = callback(&seed);
                    let targets = if forward { &disc.outputs } else { &disc.inputs };
                    require(
                        product.len()
                            == targets
                                .iter()
                                .map(|&id| model.variables[id].size)
                                .sum::<usize>()
                            && product.iter().all(|v| v.is_finite()),
                        "invalid solver callback output",
                    )?;
                    let mut offset = 0;
                    for &id in targets {
                        for i in 0..model.variables[id].size {
                            let value = product[offset + i];
                            if forward {
                                self.scratch[g][(graph.local_offset[id] + i, k)] = value;
                            } else if let Some(source) = model.source[id] {
                                let sg = graph.component[model.variables[source].owner];
                                if query.relevant[sg] {
                                    self.scratch[sg][(graph.local_offset[source] + i, k)] += value;
                                }
                            } else if query.designs[id] != usize::MAX {
                                compressed[(query.designs[id] + i) * width + k] += value;
                            }
                        }
                        offset += model.variables[id].size;
                    }
                }
                continue;
            }
            if !forward && group.coupled {
                linear_solve_calls += 1;
                self.factors[g]
                    .as_ref()
                    .unwrap()
                    .1
                    .solve_in_place(true, self.scratch[g].as_mut());
            }
            for &disc in &group.discs {
                for p in &model.partials[disc] {
                    let source = model.state_source(p.input);
                    let sg = source.map(|id| graph.component[model.variables[id].owner]);
                    if sg == Some(g) {
                        continue;
                    }
                    for &(r, c, derivative) in &p.entries {
                        let v = if model.disciplines[disc].implicit {
                            -derivative
                        } else {
                            derivative
                        };
                        let row = graph.local_offset[p.output] + r;
                        for k in 0..width {
                            if forward {
                                let tangent = if let Some(source) = source {
                                    let sg = sg.unwrap();
                                    if query.relevant[sg] {
                                        self.scratch[sg][(graph.local_offset[source] + c, k)]
                                    } else {
                                        0.0
                                    }
                                } else {
                                    f64::from(
                                        query.designs[p.input] != usize::MAX
                                            && query.seeds.colors[query.designs[p.input] + c] == k,
                                    )
                                };
                                self.scratch[g][(row, k)] += v * tangent;
                            } else {
                                let value = v * self.scratch[g][(row, k)];
                                if let Some(source) = source {
                                    let sg = sg.unwrap();
                                    if query.relevant[sg] {
                                        self.scratch[sg][(graph.local_offset[source] + c, k)] +=
                                            value;
                                    }
                                } else if query.designs[p.input] != usize::MAX {
                                    compressed[(query.designs[p.input] + c) * width + k] += value;
                                }
                            }
                        }
                    }
                }
            }
            if forward && group.coupled {
                linear_solve_calls += 1;
                self.factors[g]
                    .as_ref()
                    .unwrap()
                    .1
                    .solve_in_place(false, self.scratch[g].as_mut());
            }
            require(
                (0..width).all(|c| (0..group.size).all(|r| self.scratch[g][(r, c)].is_finite())),
                "nonfinite derivative solve",
            )?;
        }
        if forward {
            for &id in responses {
                let g = graph.component[model.variables[id].owner];
                if !query.relevant[g] {
                    continue;
                }
                for c in 0..width {
                    for r in 0..model.variables[id].size {
                        compressed[c * query.nf + query.responses[id] + r] =
                            self.scratch[g][(graph.local_offset[id] + r, c)];
                    }
                }
            }
        }
        let totals = if let Some(pattern) = &query.pattern {
            let mut totals = vec![0.0; query.nf * query.nx];
            for (color, group) in query.seeds.groups.iter().enumerate() {
                for &seed in group {
                    if forward {
                        for r in 0..query.nf {
                            if pattern[r][seed] {
                                totals[seed * query.nf + r] = compressed[color * query.nf + r];
                            }
                        }
                    } else {
                        for c in 0..query.nx {
                            if pattern[seed][c] {
                                totals[c * query.nf + seed] = compressed[c * width + color];
                            }
                        }
                    }
                }
            }
            totals
        } else {
            compressed
        };
        require(
            totals.iter().all(|v| v.is_finite()),
            "nonfinite total derivatives",
        )?;
        Ok(SolveResult {
            totals: DenseMatrix {
                rows: query.nf,
                cols: query.nx,
                data: totals,
            },
            stats: Stats {
                direction: query.seeds.direction,
                seed_count: width,
                linear_solve_calls,
                factorizations: self.factorization_count - factorizations_before,
                coloring_preparations,
            },
        })
    }
}
