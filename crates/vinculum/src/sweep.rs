//! Forward and reverse sweeps over the condensed graph using block products.
use crate::factors::{revisions, GroupStructure};
use crate::inputs::{GroupInputs, Source};
use crate::plan::Plan;
use crate::{lock, DenseMatrix, Options, Stats, System, VinculumError};
use faer::reborrow::{Reborrow, ReborrowMut};
use rayon::prelude::*;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use vinculum_core::{
    require, Direction, ErrorKind, Factorization, Mat, MatMut, MatRef, Par, ThreadPool,
};

fn pair_mut<T>(v: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    assert_ne!(a, b);
    if a < b {
        let (left, right) = v.split_at_mut(b);
        (&mut left[a], &mut right[0])
    } else {
        let (left, right) = v.split_at_mut(a);
        (&mut right[0], &mut left[b])
    }
}

fn all_finite(m: MatRef<'_, f64>) -> bool {
    (0..m.ncols()).all(|j| (0..m.nrows()).all(|i| m[(i, j)].is_finite()))
}

struct Refresh {
    factor: Arc<Factorization>,
    factorized: bool,
    analyzed: bool,
}

impl System {
    /// Cached cross-group input structure of a group.
    fn group_inputs(
        &self,
        g: usize,
        structure_revision: u64,
    ) -> Result<Arc<GroupInputs>, VinculumError> {
        let graph = self.graph.as_ref().unwrap();
        let mut cache = lock(&self.cache.groups[g]);
        if let Some(inputs) = cache
            .inputs
            .as_ref()
            .filter(|i| i.structure_revision == structure_revision)
        {
            return Ok(inputs.clone());
        }
        let inputs = Arc::new(GroupInputs::build(
            &self.model,
            graph,
            g,
            structure_revision,
        )?);
        cache.inputs = Some(inputs.clone());
        Ok(inputs)
    }

    /// Bring the numeric factor of a coupled group up to date.
    fn refresh_group(
        &self,
        g: usize,
        options: &Options,
        par: Par,
    ) -> Result<Refresh, VinculumError> {
        let graph = self.graph.as_ref().unwrap();
        let (value_revision, structure_revision) = revisions(&self.model, &graph.groups[g]);
        let mut cache = lock(&self.cache.groups[g]);
        let mut analyzed = false;
        let stale_structure = cache.structure.as_ref().is_none_or(|s| {
            s.structure_revision != structure_revision || s.method != options.local_lu
        });
        if stale_structure {
            cache.structure = Some(Arc::new(GroupStructure::build(
                &self.model,
                graph,
                g,
                options.local_lu,
                structure_revision,
            )?));
            cache.factor = None;
            analyzed = true;
        }
        if let Some((revision, factor)) = &cache.factor {
            if *revision == value_revision {
                return Ok(Refresh {
                    factor: factor.clone(),
                    factorized: false,
                    analyzed,
                });
            }
        }
        let factor = Arc::new(cache.structure.as_ref().unwrap().factor(&self.model, par)?);
        cache.factor = Some((value_revision, factor.clone()));
        self.cache.factorizations.fetch_add(1, Ordering::Relaxed);
        Ok(Refresh {
            factor,
            factorized: true,
            analyzed,
        })
    }

    pub(crate) fn execute(
        &self,
        plan: &Plan,
        options: Options,
        totals: &mut DenseMatrix,
    ) -> Result<Stats, VinculumError> {
        let pool = ThreadPool::shared(options.threads)?;
        pool.install(|| self.execute_in_pool(plan, &options, pool.par(), totals))
    }

    fn execute_in_pool(
        &self,
        plan: &Plan,
        options: &Options,
        par: Par,
        totals: &mut DenseMatrix,
    ) -> Result<Stats, VinculumError> {
        let graph = self.graph.as_ref().unwrap();
        let forward = plan.seeds.direction == Direction::Forward;
        let width = plan.seeds.groups.len();
        let colors = &plan.seeds.colors;

        // Independent coupled groups factor concurrently when parallel.
        let coupled: Vec<usize> = plan
            .order
            .iter()
            .copied()
            .filter(|&g| graph.groups[g].coupled)
            .collect();
        let refresh = |&g: &usize| self.refresh_group(g, options, par).map(|r| (g, r));
        let refreshed: Vec<(usize, Refresh)> = if matches!(par, Par::Rayon(_)) && coupled.len() > 1
        {
            coupled.par_iter().map(refresh).collect::<Result<_, _>>()?
        } else {
            coupled.iter().map(refresh).collect::<Result<_, _>>()?
        };
        let mut stats = Stats {
            direction: plan.seeds.direction,
            seed_count: width,
            linear_solve_calls: 0,
            factorizations: refreshed.iter().filter(|(_, r)| r.factorized).count(),
            symbolic_analyses: refreshed.iter().filter(|(_, r)| r.analyzed).count(),
            coloring_preparations: 0,
            reciprocal_condition: refreshed
                .iter()
                .map(|(_, r)| r.factor.reciprocal_condition())
                .reduce(f64::min),
        };
        let mut factors: Vec<Option<Arc<Factorization>>> = vec![None; graph.groups.len()];
        for (g, r) in refreshed {
            factors[g] = Some(r.factor);
        }

        let (mut scratch, mut gathered) = lock(&self.cache.scratch)
            .pop()
            .unwrap_or_else(|| (Vec::new(), Mat::new()));
        scratch.resize_with(graph.groups.len(), Mat::new);
        for &g in &plan.order {
            scratch[g].resize_with(graph.groups[g].size, width, |_, _| 0.0);
            scratch[g].fill(0.0);
        }
        let result = self.sweep(
            plan,
            par,
            &factors,
            &mut scratch,
            &mut gathered,
            &mut stats,
            forward,
            width,
            colors,
            totals,
        );
        lock(&self.cache.scratch).push((scratch, gathered));
        result?;
        Ok(stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn sweep(
        &self,
        plan: &Plan,
        par: Par,
        factors: &[Option<Arc<Factorization>>],
        scratch: &mut [Mat<f64>],
        gathered: &mut Mat<f64>,
        stats: &mut Stats,
        forward: bool,
        width: usize,
        colors: &[usize],
        totals: &mut DenseMatrix,
    ) -> Result<(), VinculumError> {
        let graph = self.graph.as_ref().unwrap();
        let model = &self.model;
        let variables = model.variables();
        let mut compressed = Mat::<f64>::zeros(if forward { plan.nf } else { plan.nx }, width);
        if !forward {
            for &id in &plan.response_ids {
                let g = graph.component[variables[id].owner];
                if !plan.relevant[g] {
                    continue;
                }
                for k in 0..variables[id].size {
                    scratch[g][(graph.local_offset[id] + k, colors[plan.responses[id] + k])] = 1.0;
                }
            }
        }
        let steps: Box<dyn Iterator<Item = &usize>> = if forward {
            Box::new(plan.order.iter())
        } else {
            Box::new(plan.order.iter().rev())
        };
        for &g in steps {
            let group = &graph.groups[g];
            if !forward {
                if let Some(factor) = &factors[g] {
                    stats.linear_solve_calls += 1;
                    factor.solve_in_place_with(true, scratch[g].as_mut(), par);
                }
            }
            if plan.callback[g] {
                self.apply_callback(plan, g, forward, width, colors, scratch, &mut compressed)?;
            } else {
                let (value_revision, structure_revision) = revisions(model, group);
                let inputs = self.group_inputs(g, structure_revision)?;
                let active = |source: Source| match source {
                    Source::State { group: sg, .. } => plan.relevant[sg],
                    Source::Input { var } => plan.designs[var] != usize::MAX,
                };
                for product in inputs.large.iter().filter(|p| active(p.source)) {
                    let matrix = model.partials(product.disc)[product.partial].matrix();
                    let (rows, cols) = matrix.shape();
                    match product.source {
                        Source::State { group: sg, offset } => {
                            let (src, dst) = pair_mut(scratch, sg, g);
                            if forward {
                                matrix.mul_acc(
                                    false,
                                    1.0,
                                    src.as_ref().subrows(offset, cols),
                                    dst.as_mut().subrows_mut(product.out_offset, rows),
                                    par,
                                );
                            } else {
                                matrix.mul_acc(
                                    true,
                                    1.0,
                                    dst.as_ref().subrows(product.out_offset, rows),
                                    src.as_mut().subrows_mut(offset, cols),
                                    par,
                                );
                            }
                        }
                        Source::Input { var } => {
                            let offset = plan.designs[var];
                            if forward {
                                matrix.add_columns_into(
                                    1.0,
                                    scratch[g].as_mut().subrows_mut(product.out_offset, rows),
                                    |c| colors[offset + c],
                                );
                            } else {
                                matrix.mul_acc(
                                    true,
                                    1.0,
                                    scratch[g].as_ref().subrows(product.out_offset, rows),
                                    compressed.as_mut().subrows_mut(offset, cols),
                                    par,
                                );
                            }
                        }
                    }
                }
                if let Some(combined) = &inputs.combined {
                    let segments = || combined.segments.iter().filter(|s| active(s.source));
                    if segments().next().is_some() {
                        let matrix = combined.matrix(model, value_revision)?;
                        gathered.resize_with(combined.gathered, width, |_, _| 0.0);
                        gathered.fill(0.0);
                        if forward {
                            for segment in segments() {
                                match segment.source {
                                    Source::State { group: sg, offset } => copy_rows(
                                        gathered.as_mut().subrows_mut(segment.offset, segment.len),
                                        scratch[sg].as_ref().subrows(offset, segment.len),
                                    ),
                                    Source::Input { var } => {
                                        let offset = plan.designs[var];
                                        for i in 0..segment.len {
                                            gathered[(segment.offset + i, colors[offset + i])] =
                                                1.0;
                                        }
                                    }
                                }
                            }
                            matrix.mul_acc(false, 1.0, gathered.as_ref(), scratch[g].as_mut(), par);
                        } else {
                            matrix.mul_acc(true, 1.0, scratch[g].as_ref(), gathered.as_mut(), par);
                            for segment in segments() {
                                let block = gathered.as_ref().subrows(segment.offset, segment.len);
                                match segment.source {
                                    Source::State { group: sg, offset } => add_into(
                                        scratch[sg].as_mut().subrows_mut(offset, segment.len),
                                        block,
                                    ),
                                    Source::Input { var } => add_into(
                                        compressed
                                            .as_mut()
                                            .subrows_mut(plan.designs[var], segment.len),
                                        block,
                                    ),
                                }
                            }
                        }
                    }
                }
            }
            if forward {
                if let Some(factor) = &factors[g] {
                    stats.linear_solve_calls += 1;
                    factor.solve_in_place_with(false, scratch[g].as_mut(), par);
                }
            }
            require(
                group.size == 0 || all_finite(scratch[g].as_ref()),
                ErrorKind::NonFinite,
                "nonfinite derivative solve",
            )?;
        }
        if forward {
            for &id in &plan.response_ids {
                let g = graph.component[variables[id].owner];
                if !plan.relevant[g] {
                    continue;
                }
                let size = variables[id].size;
                compressed
                    .as_mut()
                    .subrows_mut(plan.responses[id], size)
                    .copy_from(scratch[g].as_ref().subrows(graph.local_offset[id], size));
            }
        }
        let (nf, nx) = (plan.nf, plan.nx);
        totals.rows = nf;
        totals.cols = nx;
        totals.data.clear();
        totals.data.resize(nf * nx, 0.0);
        match &plan.pattern {
            Some(pattern) => {
                for (color, group) in plan.seeds.groups.iter().enumerate() {
                    for &seed in group {
                        if forward {
                            for r in 0..nf {
                                if pattern.get(r, seed) {
                                    totals.data[seed * nf + r] = compressed[(r, color)];
                                }
                            }
                        } else {
                            for c in 0..nx {
                                if pattern.get(seed, c) {
                                    totals.data[c * nf + seed] = compressed[(c, color)];
                                }
                            }
                        }
                    }
                }
            }
            None => {
                for c in 0..nx {
                    for r in 0..nf {
                        totals.data[c * nf + r] = if forward {
                            compressed[(r, c)]
                        } else {
                            compressed[(c, r)]
                        };
                    }
                }
            }
        }
        require(
            totals.data.iter().all(|v| v.is_finite()),
            ErrorKind::NonFinite,
            "nonfinite total derivatives",
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_callback(
        &self,
        plan: &Plan,
        g: usize,
        forward: bool,
        width: usize,
        colors: &[usize],
        scratch: &mut [Mat<f64>],
        compressed: &mut Mat<f64>,
    ) -> Result<(), VinculumError> {
        let graph = self.graph.as_ref().unwrap();
        let model = &self.model;
        let variables = model.variables();
        let disc_id = graph.groups[g].discs[0];
        let disc = &model.disciplines()[disc_id];
        let total = |ids: &[usize]| ids.iter().map(|&id| variables[id].size).sum::<usize>();
        let (n_in, n_out) = (total(disc.inputs()), total(disc.outputs()));
        if forward {
            let callback = &self.forward_callbacks[&disc_id];
            let mut input = Mat::<f64>::zeros(n_in, width);
            let mut row = 0;
            for &id in disc.inputs() {
                let size = variables[id].size;
                if let Some(source) = model.source(id) {
                    let sg = graph.component[variables[source].owner];
                    if plan.relevant[sg] {
                        input.as_mut().subrows_mut(row, size).copy_from(
                            scratch[sg]
                                .as_ref()
                                .subrows(graph.local_offset[source], size),
                        );
                    }
                } else if plan.designs[id] != usize::MAX {
                    for i in 0..size {
                        input[(row + i, colors[plan.designs[id] + i])] = 1.0;
                    }
                }
                row += size;
            }
            let mut output = Mat::<f64>::zeros(n_out, width);
            invoke(callback.as_ref(), input.as_ref(), output.as_mut())?;
            let mut row = 0;
            for &id in disc.outputs() {
                let size = variables[id].size;
                scratch[g]
                    .as_mut()
                    .subrows_mut(graph.local_offset[id], size)
                    .copy_from(output.as_ref().subrows(row, size));
                row += size;
            }
        } else {
            let callback = &self.reverse_callbacks[&disc_id];
            let mut seed = Mat::<f64>::zeros(n_out, width);
            let mut row = 0;
            for &id in disc.outputs() {
                let size = variables[id].size;
                seed.as_mut()
                    .subrows_mut(row, size)
                    .copy_from(scratch[g].as_ref().subrows(graph.local_offset[id], size));
                row += size;
            }
            let mut product = Mat::<f64>::zeros(n_in, width);
            invoke(callback.as_ref(), seed.as_ref(), product.as_mut())?;
            let mut row = 0;
            for &id in disc.inputs() {
                let size = variables[id].size;
                let block = product.as_ref().subrows(row, size);
                if let Some(source) = model.source(id) {
                    let sg = graph.component[variables[source].owner];
                    if plan.relevant[sg] {
                        let mut target = scratch[sg]
                            .as_mut()
                            .subrows_mut(graph.local_offset[source], size);
                        add_into(target.rb_mut(), block);
                    }
                } else if plan.designs[id] != usize::MAX {
                    add_into(
                        compressed.as_mut().subrows_mut(plan.designs[id], size),
                        block,
                    );
                }
                row += size;
            }
        }
        Ok(())
    }
}

fn copy_rows(mut target: MatMut<'_, f64>, source: MatRef<'_, f64>) {
    for j in 0..source.ncols() {
        for i in 0..source.nrows() {
            target[(i, j)] = source[(i, j)];
        }
    }
}

fn add_into(mut target: MatMut<'_, f64>, source: MatRef<'_, f64>) {
    for j in 0..source.ncols() {
        for i in 0..source.nrows() {
            target[(i, j)] += source[(i, j)];
        }
    }
}

fn invoke(
    callback: &crate::BlockSolver,
    input: MatRef<'_, f64>,
    mut output: MatMut<'_, f64>,
) -> Result<(), VinculumError> {
    callback(input, output.rb_mut()).map_err(|message| {
        VinculumError::new(
            ErrorKind::Callback,
            format!("invalid solver callback output: {message}"),
        )
    })?;
    require(
        all_finite(output.rb()),
        ErrorKind::Callback,
        "invalid solver callback output: nonfinite values",
    )
}
