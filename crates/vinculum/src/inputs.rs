//! Per-group cross-group derivative inputs, independent of any query.
//!
//! Every partial whose input comes from outside its group contributes a block
//! product. Large partials get their own product (amortizing call overhead
//! and enabling dense GEMM); small ones are merged into one sparse matrix
//! over a gathered input buffer. The structure depends only on the model's
//! partial structure, so it is cached per group and shared by every query
//! plan; queries skip sources that are irrelevant or unselected.
use crate::factors::assemble_pattern;
use crate::graph::Graph;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use vinculum_core::{Error, Matrix, Model};

/// Partials with at least this many stored entries get their own product.
const LARGE_PRODUCT: usize = 1024;

/// Where a cross-group partial reads (forward) or writes (reverse).
#[derive(Debug, Clone, Copy)]
pub(crate) enum Source {
    /// Rows starting at `offset` of an upstream group's scratch.
    State { group: usize, offset: usize },
    /// A free discipline input; active only when selected as a design.
    Input { var: usize },
}

/// `∂(rows at out_offset)/∂(source)` from one explicit partial.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Product {
    pub disc: usize,
    pub partial: usize,
    pub out_offset: usize,
    pub source: Source,
}

/// A contiguous run of gathered rows taken from one source variable.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Segment {
    pub source: Source,
    pub len: usize,
    /// Row offset in the gathered buffer.
    pub offset: usize,
}

/// Small cross-group partials merged into `y_g += M · gathered`.
pub(crate) struct Combined {
    pub segments: Vec<Segment>,
    pub gathered: usize,
    template: Matrix,
    maps: Vec<(usize, usize, Vec<usize>)>,
    cache: RwLock<Option<(u64, Arc<Matrix>)>>,
}

impl Combined {
    /// Matrix with current partial values; rebuilt only when `revision`
    /// (the group's latest value revision) changes.
    pub fn matrix(&self, model: &Model, revision: u64) -> Result<Arc<Matrix>, Error> {
        if let Some((cached, matrix)) = &*self.cache.read().unwrap_or_else(|e| e.into_inner()) {
            if *cached == revision {
                return Ok(matrix.clone());
            }
        }
        let mut values = vec![0.0; self.template.stored_entries()];
        for (disc, index, positions) in &self.maps {
            let partial = &model.partials(*disc)[*index];
            for (&p, &v) in positions.iter().zip(partial.matrix().values()) {
                values[p] += v;
            }
        }
        let mut matrix = self.template.clone();
        matrix.set_values(&values)?;
        let matrix = Arc::new(matrix);
        *self.cache.write().unwrap_or_else(|e| e.into_inner()) = Some((revision, matrix.clone()));
        Ok(matrix)
    }
}

/// Cross-group inputs of one group.
pub(crate) struct GroupInputs {
    pub structure_revision: u64,
    pub large: Vec<Product>,
    pub combined: Option<Combined>,
}

impl GroupInputs {
    pub fn build(
        model: &Model,
        graph: &Graph,
        g: usize,
        structure_revision: u64,
    ) -> Result<Self, Error> {
        let group = &graph.groups[g];
        let variables = model.variables();
        let mut large = Vec::new();
        let mut segments: Vec<Segment> = Vec::new();
        let mut segment_of: HashMap<usize, usize> = HashMap::new();
        let mut entries: Vec<(usize, usize, usize)> = Vec::new();
        let mut maps = Vec::new();
        for &disc in &group.discs {
            for (index, partial) in model.partials(disc).iter().enumerate() {
                let nnz = partial.matrix().stored_entries();
                if nnz == 0 {
                    continue;
                }
                let (key, source) = match model.source(partial.input()) {
                    Some(state) => {
                        let sg = graph.component[variables[state].owner];
                        if sg == g {
                            continue;
                        }
                        (
                            state,
                            Source::State {
                                group: sg,
                                offset: graph.local_offset[state],
                            },
                        )
                    }
                    None => (
                        partial.input(),
                        Source::Input {
                            var: partial.input(),
                        },
                    ),
                };
                let out_offset = graph.local_offset[partial.output()];
                if nnz >= LARGE_PRODUCT {
                    large.push(Product {
                        disc,
                        partial: index,
                        out_offset,
                        source,
                    });
                    continue;
                }
                let segment = *segment_of.entry(key).or_insert_with(|| {
                    let offset = segments.last().map_or(0, |s| s.offset + s.len);
                    segments.push(Segment {
                        source,
                        len: variables[key].size,
                        offset,
                    });
                    segments.len() - 1
                });
                let col0 = segments[segment].offset;
                let first = entries.len();
                partial.matrix().for_each(|r, c, _| {
                    let slot = entries.len();
                    entries.push((col0 + c, out_offset + r, slot));
                });
                maps.push((disc, index, first, entries.len()));
            }
        }
        let combined = if entries.is_empty() {
            None
        } else {
            let gathered = segments.last().map_or(0, |s| s.offset + s.len);
            let (template, position) = assemble_pattern(group.size, gathered, entries)?;
            Some(Combined {
                segments,
                gathered,
                template,
                maps: maps
                    .into_iter()
                    .map(|(disc, index, first, last)| (disc, index, position[first..last].to_vec()))
                    .collect(),
                cache: RwLock::new(None),
            })
        };
        Ok(Self {
            structure_revision,
            large,
            combined,
        })
    }
}
