//! Query plans: relevance, seed compression, and callback routing. Plans are
//! cheap; the per-group product structure lives in [`crate::inputs`].
use crate::graph::Graph;
use crate::{Coloring, Direction};
use vinculum_core::coloring::{model_pattern, Pattern, SeedPlan};
use vinculum_core::{Error, Model};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum QueryKey {
    Block(usize, usize),
    AllDesigns(usize),
    AllResponses(usize),
}

pub(crate) type PlanKey = (QueryKey, Direction, Coloring);

pub(crate) struct Plan {
    pub structure_revision: u64,
    pub callback_revision: u64,
    /// Relevant groups in topological order.
    pub order: Vec<usize>,
    pub relevant: Vec<bool>,
    pub response_ids: Vec<usize>,
    pub responses: Vec<usize>,
    pub designs: Vec<usize>,
    pub nf: usize,
    pub nx: usize,
    pub pattern: Option<Pattern>,
    pub seeds: SeedPlan,
    /// Whether a group is evaluated through a block callback.
    pub callback: Vec<bool>,
}

pub(crate) struct PlanInputs<'a> {
    pub model: &'a Model,
    pub graph: &'a Graph,
    pub responses: &'a [usize],
    pub designs: &'a [usize],
    pub direction: Direction,
    pub coloring: Coloring,
    /// Sorted disciplines with any callback (opaque for coloring).
    pub opaque: &'a [usize],
    pub has_forward_callback: &'a dyn Fn(usize) -> bool,
    pub has_reverse_callback: &'a dyn Fn(usize) -> bool,
    pub callback_revision: u64,
}

impl Plan {
    pub fn build(inputs: PlanInputs<'_>) -> Result<Self, Error> {
        let PlanInputs {
            model,
            graph,
            responses,
            designs,
            direction,
            coloring,
            opaque,
            has_forward_callback,
            has_reverse_callback,
            callback_revision,
        } = inputs;
        let (r, d, nf, nx) = model.selection(responses, designs)?;
        let pattern = (coloring == Coloring::Greedy)
            .then(|| model_pattern(model, responses, &r, &d, nf, nx, opaque));
        let seeds = SeedPlan::new(pattern.as_ref(), nf, nx, direction);
        let relevant = graph.relevant(model, responses, designs);
        let order: Vec<usize> = (0..graph.groups.len()).filter(|&g| relevant[g]).collect();
        let forward = seeds.direction == Direction::Forward;
        let callback = (0..graph.groups.len())
            .map(|g| {
                let group = &graph.groups[g];
                relevant[g]
                    && !group.coupled
                    && if forward {
                        has_forward_callback(group.discs[0])
                    } else {
                        has_reverse_callback(group.discs[0])
                    }
            })
            .collect();
        Ok(Self {
            structure_revision: model.structure_revision(),
            callback_revision,
            order,
            relevant,
            response_ids: responses.to_vec(),
            responses: r,
            designs: d,
            nf,
            nx,
            pattern,
            seeds,
            callback,
        })
    }
}
