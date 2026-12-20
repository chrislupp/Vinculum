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

//! Shared conservative sparsity inference and derivative seed coloring.
use crate::{Matrix, Model};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    Forward,
    Reverse,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Coloring {
    #[default]
    None,
    Greedy,
}

pub struct SeedPlan {
    pub direction: Direction,
    pub groups: Vec<Vec<usize>>,
    pub colors: Vec<usize>,
}

impl SeedPlan {
    pub fn new(pattern: Option<&[Vec<bool>]>, nf: usize, nx: usize, direction: Direction) -> Self {
        let make = |direction| match pattern {
            Some(pattern) => groups(pattern, direction),
            None => (0..if direction == Direction::Forward {
                nx
            } else {
                nf
            })
                .map(|i| vec![i])
                .collect(),
        };
        let (direction, groups) = if direction == Direction::Auto {
            let forward = make(Direction::Forward);
            if forward.len() <= 1 {
                (Direction::Forward, forward)
            } else {
                let reverse = make(Direction::Reverse);
                if forward.len() <= reverse.len() {
                    (Direction::Forward, forward)
                } else {
                    (Direction::Reverse, reverse)
                }
            }
        } else {
            (direction, make(direction))
        };
        let mut colors = vec![
            0;
            if direction == Direction::Forward {
                nx
            } else {
                nf
            }
        ];
        for (color, group) in groups.iter().enumerate() {
            for &seed in group {
                colors[seed] = color;
            }
        }
        Self {
            direction,
            groups,
            colors,
        }
    }
}

fn reachability(
    dependencies: &[Vec<usize>],
    starts: &[Vec<usize>],
    responses: &[Vec<usize>],
    mut pattern: Vec<Vec<bool>>,
) -> Vec<Vec<bool>> {
    let mut reached = vec![0usize; dependencies.len()];
    let mut stack = Vec::new();
    for (j, roots) in starts.iter().enumerate() {
        let generation = j + 1;
        stack.clear();
        for &root in roots {
            if reached[root] != generation {
                reached[root] = generation;
                stack.push(root);
            }
        }
        while let Some(node) = stack.pop() {
            for &target in &dependencies[node] {
                // Mark on insertion, limiting scratch space to O(states) even
                // inside dense cyclic blocks, rather than O(structural edges).
                if reached[target] != generation {
                    reached[target] = generation;
                    stack.push(target);
                }
            }
        }
        for (i, states) in responses.iter().enumerate() {
            pattern[i][j] |= states.iter().any(|&k| reached[k] == generation);
        }
    }
    pattern
}

/// General residual dependency inference; explicit structural zeros count.
pub fn residual_pattern(a: &Matrix, b: &Matrix, c: &Matrix, d: &Matrix) -> Vec<Vec<bool>> {
    let mut dependencies = vec![Vec::new(); a.nrows()];
    a.for_each(|r, c, _| dependencies[c].push(r));
    let mut starts = vec![Vec::new(); b.ncols()];
    b.for_each(|r, c, _| starts[c].push(r));
    let mut responses = vec![Vec::new(); c.nrows()];
    c.for_each(|r, c, _| responses[r].push(c));
    let mut pattern = vec![vec![false; b.ncols()]; c.nrows()];
    d.for_each(|r, c, _| pattern[r][c] = true);
    reachability(&dependencies, &starts, &responses, pattern)
}

/// Infer graph total sparsity from indexed partials without assembling a
/// global residual matrix. Opaque callback disciplines conservatively connect
/// every input component to every output component.
pub fn model_pattern(
    model: &Model,
    response_ids: &[usize],
    response_offsets: &[usize],
    design_offsets: &[usize],
    nf: usize,
    nx: usize,
    opaque_discs: &[usize],
) -> Vec<Vec<bool>> {
    let mut dependencies = vec![Vec::new(); model.states];
    let mut starts = vec![Vec::new(); nx];
    let mut add = |output: usize, input: usize, r: usize, c: usize| {
        let row = model.variables[output].state_offset.unwrap() + r;
        if let Some(source) = model.source[input] {
            dependencies[model.variables[source].state_offset.unwrap() + c].push(row);
        } else if design_offsets[input] != usize::MAX {
            starts[design_offsets[input] + c].push(row);
        }
    };
    for partial in model.partials.iter().flatten() {
        for &(r, c, _) in &partial.entries {
            add(partial.output, partial.input, r, c);
        }
    }
    for &disc in opaque_discs {
        for &out in &model.disciplines[disc].outputs {
            for &input in &model.disciplines[disc].inputs {
                for r in 0..model.variables[out].size {
                    for c in 0..model.variables[input].size {
                        add(out, input, r, c);
                    }
                }
            }
        }
    }
    let mut responses = vec![Vec::new(); nf];
    for &id in response_ids {
        for r in 0..model.variables[id].size {
            responses[response_offsets[id] + r].push(model.variables[id].state_offset.unwrap() + r);
        }
    }
    reachability(
        &dependencies,
        &starts,
        &responses,
        vec![vec![false; nx]; nf],
    )
}

/// Largest-support-first greedy coloring, shared by graph and UDE methods.
pub fn groups(pattern: &[Vec<bool>], direction: Direction) -> Vec<Vec<usize>> {
    let rows = pattern.len();
    let cols = pattern.first().map_or(0, Vec::len);
    let (count, width) = if direction == Direction::Forward {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let words = width.div_ceil(64);
    let mut masks = vec![vec![0u64; words]; count];
    for (r, row) in pattern.iter().enumerate() {
        for (c, &nonzero) in row.iter().enumerate() {
            if nonzero {
                let (seed, index) = if direction == Direction::Forward {
                    (c, r)
                } else {
                    (r, c)
                };
                masks[seed][index / 64] |= 1u64 << (index % 64);
            }
        }
    }
    let mut order: Vec<_> = (0..count).collect();
    order.sort_by_key(|&i| {
        (
            std::cmp::Reverse(masks[i].iter().map(|w| w.count_ones()).sum::<u32>()),
            i,
        )
    });
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut occupied: Vec<Vec<u64>> = Vec::new();
    for seed in order {
        let color = occupied
            .iter()
            .position(|used| used.iter().zip(&masks[seed]).all(|(a, b)| a & b == 0))
            .unwrap_or(groups.len());
        if color == groups.len() {
            groups.push(Vec::new());
            occupied.push(vec![0; words]);
        }
        groups[color].push(seed);
        for (used, mask) in occupied[color].iter_mut().zip(&masks[seed]) {
            *used |= mask;
        }
    }
    groups
}
