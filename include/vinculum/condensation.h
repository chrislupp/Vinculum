#pragma once

#include "vinculum/graph.h"
#include "vinculum/scc.h"

#include <cstddef>
#include <vector>

namespace vinculum {

/// @brief DAG of super-nodes formed by condensing SCCs.
///
/// Each SCC becomes a single super-node. The condensed graph is
/// always acyclic. Provides reverse topological ordering for the
/// adjoint backward sweep.
class CondensedGraph {
public:
    /// @brief Build the condensed graph from the original graph and
    ///        SCC decomposition.
    void build(const Graph& graph, const SccComputer& scc);

    /// @brief Forward adjacency of super-nodes.
    const std::vector<std::vector<size_t>>& adjacency() const;

    /// @brief Reverse adjacency of super-nodes.
    const std::vector<std::vector<size_t>>& reverse_adjacency() const;

    /// @brief Super-nodes in reverse topological order (sinks first).
    const std::vector<size_t>& reverse_topo_order() const;

    /// @brief Super-nodes in forward topological order (sources first).
    const std::vector<size_t>& forward_topo_order() const;

    /// @brief Discipline indices belonging to a super-node.
    const std::vector<size_t>& super_node(size_t i) const;

    /// @brief Whether a super-node is coupled (SCC size > 1 or
    ///        self-loop).
    bool is_coupled(size_t i) const;

    /// @brief Number of super-nodes.
    size_t num_super_nodes() const;

private:
    std::vector<std::vector<size_t>> adj_;
    std::vector<std::vector<size_t>> radj_;
    std::vector<std::vector<size_t>> super_nodes_;
    std::vector<bool> coupled_;
    std::vector<size_t> rev_topo_;
    std::vector<size_t> fwd_topo_;
};

}  // namespace vinculum
