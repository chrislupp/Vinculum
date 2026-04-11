#pragma once

#include "vinculum/types.h"

#include <cstddef>
#include <vector>

namespace vinculum {

/// @brief Directed graph representing discipline dependencies.
///
/// Nodes are disciplines (identified by index). An edge from A to B
/// means some output of A is connected to an input of B.
class Graph {
public:
    /// @brief Build the graph from discipline count and connections.
    /// @param num_nodes Number of disciplines.
    /// @param connections List of connections between disciplines.
    void build(size_t num_nodes,
               const std::vector<ConnectionInfo>& connections);

    /// @brief Forward adjacency list: node -> successors.
    const std::vector<std::vector<size_t>>& adjacency() const;

    /// @brief Reverse adjacency list: node -> predecessors.
    const std::vector<std::vector<size_t>>& reverse_adjacency() const;

    /// @brief Whether a node has a self-loop (output connected to own
    ///        input).
    bool has_self_loop(size_t node) const;

    /// @brief Number of nodes in the graph.
    size_t num_nodes() const;

private:
    std::vector<std::vector<size_t>> adj_;
    std::vector<std::vector<size_t>> radj_;
    std::vector<bool> self_loops_;
    size_t num_nodes_ = 0;
};

}  // namespace vinculum
