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

    Strongly Connected Components Calculator Using Tarjan's Algorithm
*/
#pragma once

#include <cstddef>
#include <vector>

namespace vinculum {

/// @brief Computes strongly connected components using Tarjan's
///        algorithm.
///
/// SCCs identify coupled discipline groups. An SCC of size 1 with no
/// self-loop is a feed-forward discipline. An SCC of size > 1 or with
/// a self-loop is a coupled group requiring an adjoint linear solve.
class SccComputer {
public:
    /// @brief Run Tarjan's algorithm.
    /// @param adj Forward adjacency list.
    /// @param self_loops Per-node flag indicating self-loops.
    void compute(const std::vector<std::vector<size_t>>& adj,
                 const std::vector<bool>& self_loops);

    /// @brief The computed SCC components.
    /// Each component is a vector of node indices.
    [[nodiscard]] const std::vector<std::vector<size_t>>& components() const;

    /// @brief Which component does a node belong to?
    [[nodiscard]] size_t component_of(size_t node) const;

    /// @brief Number of components.
    [[nodiscard]] size_t num_components() const;

private:
    void strongconnect(size_t v);

    std::vector<std::vector<size_t>> components_;
    std::vector<size_t> node_to_component_;

    // Tarjan working state
    const std::vector<std::vector<size_t>>* adj_ = nullptr;
    const std::vector<bool>* self_loops_ = nullptr;
    std::vector<int> index_of_;
    std::vector<int> lowlink_;
    std::vector<bool> on_stack_;
    std::vector<size_t> stack_;
    int current_index_ = 0;
};

}  // namespace vinculum
