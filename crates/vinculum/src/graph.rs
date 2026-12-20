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

use vinculum_core::Model;

pub(crate) struct Group {
    pub discs: Vec<usize>,
    pub size: usize,
    pub coupled: bool,
}

pub(crate) struct Graph {
    pub groups: Vec<Group>,
    pub component: Vec<usize>,
    pub local_offset: Vec<usize>,
    pub forward: Vec<Vec<usize>>,
    pub reverse: Vec<Vec<usize>>,
}

impl Graph {
    /// Iterative Kosaraju decomposition: no recursion depth limit. Component
    /// discovery order is already topological; no separate sorting pass.
    pub fn new(model: &Model) -> Self {
        let n = model.disciplines.len();
        let mut adjacency = vec![Vec::new(); n];
        let mut reverse = vec![Vec::new(); n];
        for (target, source) in model.source.iter().enumerate() {
            if let Some(source) = source {
                let sd = model.variables[*source].owner;
                let td = model.variables[target].owner;
                adjacency[sd].push(td);
                reverse[td].push(sd);
            }
        }
        for edges in adjacency.iter_mut().chain(reverse.iter_mut()) {
            edges.sort_unstable();
            edges.dedup();
        }
        let mut visited = vec![false; n];
        let mut finish = Vec::with_capacity(n);
        for root in 0..n {
            if visited[root] {
                continue;
            }
            visited[root] = true;
            let mut stack = vec![(root, 0)];
            while let Some((node, next)) = stack.last_mut() {
                if *next == adjacency[*node].len() {
                    finish.push(*node);
                    stack.pop();
                } else {
                    let child = adjacency[*node][*next];
                    *next += 1;
                    if !visited[child] {
                        visited[child] = true;
                        stack.push((child, 0));
                    }
                }
            }
        }
        let mut component = vec![usize::MAX; n];
        let mut groups = Vec::new();
        let mut local_offset = vec![usize::MAX; model.variables.len()];
        for &root in finish.iter().rev() {
            if component[root] != usize::MAX {
                continue;
            }
            let id = groups.len();
            component[root] = id;
            let mut discs = Vec::new();
            let mut stack = vec![root];
            while let Some(node) = stack.pop() {
                discs.push(node);
                for &child in &reverse[node] {
                    if component[child] == usize::MAX {
                        component[child] = id;
                        stack.push(child);
                    }
                }
            }
            discs.sort_unstable();
            let mut size = 0;
            for &disc in &discs {
                for &ov in &model.disciplines[disc].outputs {
                    local_offset[ov] = size;
                    size += model.variables[ov].size;
                }
            }
            let coupled = discs.len() > 1 || adjacency[discs[0]].contains(&discs[0]);
            groups.push(Group {
                discs,
                size,
                coupled,
            });
        }
        let mut forward = vec![Vec::new(); groups.len()];
        let mut backward = vec![Vec::new(); groups.len()];
        for (sd, edges) in adjacency.iter().enumerate() {
            for &td in edges {
                let (s, t) = (component[sd], component[td]);
                if s != t {
                    forward[s].push(t);
                    backward[t].push(s);
                }
            }
        }
        for edges in forward.iter_mut().chain(backward.iter_mut()) {
            edges.sort_unstable();
            edges.dedup();
        }
        Self {
            groups,
            component,
            local_offset,
            forward,
            reverse: backward,
        }
    }

    pub fn relevant(&self, model: &Model, responses: &[usize], designs: &[usize]) -> Vec<bool> {
        let walk = |edges: &[Vec<usize>], starts: &[usize]| {
            let mut seen = vec![false; self.groups.len()];
            let mut stack = starts.to_vec();
            while let Some(node) = stack.pop() {
                if seen[node] {
                    continue;
                }
                seen[node] = true;
                stack.extend(&edges[node]);
            }
            seen
        };
        let sources: Vec<_> = designs
            .iter()
            .map(|&v| self.component[model.variables[v].owner])
            .collect();
        let sinks: Vec<_> = responses
            .iter()
            .map(|&v| self.component[model.variables[v].owner])
            .collect();
        let a = walk(&self.forward, &sources);
        let b = walk(&self.reverse, &sinks);
        a.into_iter().zip(b).map(|(a, b)| a && b).collect()
    }
}
