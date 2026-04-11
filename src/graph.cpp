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
