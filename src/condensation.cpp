/*
    Project Vinculum
    Version 0.0.0

    Copyright 2026, Christopher A. Lupp

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

    Distribution A: This work has been cleared for public release,
    distribution unlimited, case number: AFRL-2026-XXXX.

    The views expressed are those of the authors and do not reflect the
    official guidance or position of the United States Government, the
    Department of Defense or of the United States Air Force.

    This work was created completely outside the author's government
    employment.

    Condensed Graph Construction and Reverse Topological Ordering
*/
#include "vinculum/condensation.h"

#include <algorithm>
#include <queue>
#include <set>
#include <stdexcept>

namespace vinculum {

void CondensedGraph::build(const Graph& graph, const SccComputer& scc) {
    size_t num_sn = scc.num_components();
    super_nodes_.resize(num_sn);
    coupled_.resize(num_sn, false);
    adj_.assign(num_sn, {});
    radj_.assign(num_sn, {});

    // Populate super-nodes and coupled flags
    for (size_t c = 0; c < num_sn; ++c) {
        super_nodes_[c] = scc.components()[c];
        if (super_nodes_[c].size() > 1) {
            coupled_[c] = true;
        } else {
            // Single-node SCC: coupled only if self-loop
            coupled_[c] = graph.has_self_loop(super_nodes_[c][0]);
        }
    }

    // Build condensed adjacency (deduplicated)
    std::vector<std::set<size_t>> adj_sets(num_sn);
    const auto& orig_adj = graph.adjacency();
    for (size_t u = 0; u < graph.num_nodes(); ++u) {
        size_t cu = scc.component_of(u);
        for (size_t v : orig_adj[u]) {
            size_t cv = scc.component_of(v);
            if (cu != cv) {
                adj_sets[cu].insert(cv);
            }
        }
    }

    for (size_t c = 0; c < num_sn; ++c) {
        adj_[c].assign(adj_sets[c].begin(), adj_sets[c].end());
        for (size_t d : adj_[c]) {
            radj_[d].push_back(c);
        }
    }

    // Kahn's algorithm for topological sort
    std::vector<size_t> in_degree(num_sn, 0);
    for (size_t c = 0; c < num_sn; ++c) {
        in_degree[c] = radj_[c].size();
    }

    std::queue<size_t> q;
    for (size_t c = 0; c < num_sn; ++c) {
        if (in_degree[c] == 0) {
            q.push(c);
        }
    }

    std::vector<size_t> topo;
    topo.reserve(num_sn);
    while (!q.empty()) {
        size_t c = q.front();
        q.pop();
        topo.push_back(c);
        for (size_t d : adj_[c]) {
            --in_degree[d];
            if (in_degree[d] == 0) {
                q.push(d);
            }
        }
    }

    if (topo.size() != num_sn) {  // LCOV_EXCL_START
        throw std::runtime_error(
            "Condensed graph has a cycle (internal error)");
    }  // LCOV_EXCL_STOP

    // Forward topological order (sources first)
    fwd_topo_ = topo;

    // Reverse topological order for adjoint sweep
    rev_topo_.assign(topo.rbegin(), topo.rend());
}

const std::vector<std::vector<size_t>>& CondensedGraph::adjacency() const {
    return adj_;
}

const std::vector<std::vector<size_t>>& CondensedGraph::reverse_adjacency()
    const {
    return radj_;
}

const std::vector<size_t>& CondensedGraph::reverse_topo_order() const {
    return rev_topo_;
}

const std::vector<size_t>& CondensedGraph::forward_topo_order() const {
    return fwd_topo_;
}

const std::vector<size_t>& CondensedGraph::super_node(size_t i) const {
    return super_nodes_[i];
}

bool CondensedGraph::is_coupled(size_t i) const {
    return coupled_[i];
}

size_t CondensedGraph::num_super_nodes() const {
    return super_nodes_.size();
}

}  // namespace vinculum
