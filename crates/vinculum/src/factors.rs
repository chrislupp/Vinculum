//! Cached coupled-group matrices: symbolic structure (assembly scatter map
//! and block-triangular analysis) keyed by structural revision, and numeric
//! LU factors keyed by value revision.
use crate::graph::{Graph, Group};
use std::sync::Arc;
use vinculum_core::{BlockStructure, Error, Factorization, LuMethod, Matrix, Model, Par};

/// Structure of `I - ∂F/∂u` restricted to one coupled group.
pub(crate) struct GroupStructure {
    pub structure_revision: u64,
    pub method: LuMethod,
    nnz: usize,
    identity: Vec<usize>,
    /// `(discipline, partial index, value positions)` for intra-group
    /// partials, positions aligned with the partial's CSC value order.
    maps: Vec<(usize, usize, Vec<usize>)>,
    pub blocks: Arc<BlockStructure>,
}

impl GroupStructure {
    pub fn build(
        model: &Model,
        graph: &Graph,
        g: usize,
        method: LuMethod,
        revision: u64,
    ) -> Result<Self, Error> {
        let group = &graph.groups[g];
        let variables = model.variables();
        // (col, row, slot): identity slots first, then partial entries.
        let mut entries: Vec<(usize, usize, usize)> = (0..group.size).map(|i| (i, i, i)).collect();
        let mut sources = Vec::new();
        for &disc in &group.discs {
            for (index, partial) in model.partials(disc).iter().enumerate() {
                let Some(source) = model.source(partial.input()) else {
                    continue;
                };
                if graph.component[variables[source].owner] != g {
                    continue;
                }
                let row0 = graph.local_offset[partial.output()];
                let col0 = graph.local_offset[source];
                let first = entries.len();
                partial.matrix().for_each(|r, c, _| {
                    let slot = entries.len();
                    entries.push((col0 + c, row0 + r, slot));
                });
                sources.push((disc, index, first, entries.len()));
            }
        }
        let (template, position) = assemble_pattern(group.size, group.size, entries)?;
        let nnz = template.stored_entries();
        let identity = position[..group.size].to_vec();
        let maps = sources
            .into_iter()
            .map(|(disc, index, first, last)| (disc, index, position[first..last].to_vec()))
            .collect();
        let blocks = Arc::new(BlockStructure::analyze(&template, method)?);
        Ok(Self {
            structure_revision: revision,
            method,
            nnz,
            identity,
            maps,
            blocks,
        })
    }

    /// Numeric factorization of the group's current values.
    pub fn factor(&self, model: &Model, par: Par) -> Result<Factorization, Error> {
        let mut values = vec![0.0; self.nnz];
        for &p in &self.identity {
            values[p] += 1.0;
        }
        for (disc, index, positions) in &self.maps {
            let partial = &model.partials(*disc)[*index];
            for (&p, &v) in positions.iter().zip(partial.matrix().values()) {
                values[p] -= v;
            }
        }
        Factorization::with_structure_values(&self.blocks, &values, par)
    }
}

/// Assemble a CSC pattern from `(col, row, slot)` entries, coalescing
/// duplicates. Returns a zero-valued template and, for every slot, its value
/// position, so numeric values can be scattered without sorting again.
pub(crate) fn assemble_pattern(
    rows: usize,
    cols: usize,
    mut entries: Vec<(usize, usize, usize)>,
) -> Result<(Matrix, Vec<usize>), Error> {
    let slots = entries.len();
    entries.sort_unstable();
    let mut position = vec![0usize; slots];
    let mut col_ptr = vec![0usize; cols + 1];
    let mut row_indices = Vec::with_capacity(slots);
    let mut previous = None;
    for &(c, r, slot) in &entries {
        if previous != Some((c, r)) {
            row_indices.push(r);
            col_ptr[c + 1] += 1;
            previous = Some((c, r));
        }
        position[slot] = row_indices.len() - 1;
    }
    for c in 0..cols {
        col_ptr[c + 1] += col_ptr[c];
    }
    let nnz = row_indices.len();
    let template = Matrix::from_csc(rows, cols, col_ptr, row_indices, vec![0.0; nnz])?;
    Ok((template, position))
}

/// Per-group cache entry.
#[derive(Default)]
pub(crate) struct GroupCache {
    pub inputs: Option<Arc<crate::inputs::GroupInputs>>,
    pub structure: Option<Arc<GroupStructure>>,
    pub factor: Option<(u64, Arc<Factorization>)>,
}

/// Latest value and structure revisions among a group's disciplines.
pub(crate) fn revisions(model: &Model, group: &Group) -> (u64, u64) {
    group.discs.iter().fold((0, 0), |(v, s), &d| {
        (
            v.max(model.discipline_revision(d)),
            s.max(model.discipline_structure_revision(d)),
        )
    })
}
