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

    Directed Graph Representation of Discipline Dependencies
*/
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
    [[nodiscard]] const std::vector<std::vector<size_t>>& adjacency() const;

    /// @brief Reverse adjacency list: node -> predecessors.
    [[nodiscard]] const std::vector<std::vector<size_t>>& reverse_adjacency()
        const;

    /// @brief Whether a node has a self-loop (output connected to own
    ///        input).
    [[nodiscard]] bool has_self_loop(size_t node) const;

    /// @brief Number of nodes in the graph.
    [[nodiscard]] size_t num_nodes() const;

private:
    std::vector<std::vector<size_t>> adj_;
    std::vector<std::vector<size_t>> radj_;
    std::vector<bool> self_loops_;
    size_t num_nodes_ = 0;
};

}  // namespace vinculum
