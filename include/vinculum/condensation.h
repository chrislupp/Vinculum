/*
    Project Vinculum
    Version 0.1.0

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

    Condensed DAG of Super-Nodes from SCC Decomposition
*/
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
    [[nodiscard]] const std::vector<std::vector<size_t>>& adjacency() const;

    /// @brief Reverse adjacency of super-nodes.
    [[nodiscard]] const std::vector<std::vector<size_t>>& reverse_adjacency()
        const;

    /// @brief Super-nodes in reverse topological order (sinks first).
    [[nodiscard]] const std::vector<size_t>& reverse_topo_order() const;

    /// @brief Super-nodes in forward topological order (sources first).
    [[nodiscard]] const std::vector<size_t>& forward_topo_order() const;

    /// @brief Discipline indices belonging to a super-node.
    [[nodiscard]] const std::vector<size_t>& super_node(size_t i) const;

    /// @brief Whether a super-node is coupled (SCC size > 1 or
    ///        self-loop).
    [[nodiscard]] bool is_coupled(size_t i) const;

    /// @brief Number of super-nodes.
    [[nodiscard]] size_t num_super_nodes() const;

private:
    std::vector<std::vector<size_t>> adj_;
    std::vector<std::vector<size_t>> radj_;
    std::vector<std::vector<size_t>> super_nodes_;
    std::vector<bool> coupled_;
    std::vector<size_t> rev_topo_;
    std::vector<size_t> fwd_topo_;
};

}  // namespace vinculum
