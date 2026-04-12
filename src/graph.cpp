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

    Graph Adjacency and Reverse Adjacency List Construction
*/
#include "vinculum/graph.h"

#include <algorithm>
#include <set>

namespace vinculum {

void Graph::build(size_t num_nodes,
                  const std::vector<ConnectionInfo>& connections) {
    num_nodes_ = num_nodes;
    adj_.assign(num_nodes, {});
    radj_.assign(num_nodes, {});
    self_loops_.assign(num_nodes, false);

    // Use sets to avoid duplicate edges
    std::vector<std::set<size_t>> adj_sets(num_nodes);

    for (const auto& conn : connections) {
        if (conn.src_disc == conn.tgt_disc) {
            self_loops_[conn.src_disc] = true;
        }
        adj_sets[conn.src_disc].insert(conn.tgt_disc);
    }

    for (size_t i = 0; i < num_nodes; ++i) {
        adj_[i].assign(adj_sets[i].begin(), adj_sets[i].end());
        for (size_t j : adj_[i]) {
            radj_[j].push_back(i);
        }
    }
}

const std::vector<std::vector<size_t>>& Graph::adjacency() const {
    return adj_;
}

const std::vector<std::vector<size_t>>& Graph::reverse_adjacency() const {
    return radj_;
}

bool Graph::has_self_loop(size_t node) const {
    return self_loops_[node];
}

size_t Graph::num_nodes() const {
    return num_nodes_;
}

}  // namespace vinculum
