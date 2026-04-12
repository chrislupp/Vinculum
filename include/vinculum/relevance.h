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

    Bidirectional Graph Search for Relevant Super-Nodes
*/
#pragma once

#include "vinculum/condensation.h"

#include <cstddef>
#include <unordered_set>
#include <vector>

namespace vinculum {

/// @brief Compute the set of relevant super-nodes for a derivative
///        query.
///
/// Uses bidirectional BFS: forward from source super-nodes, backward
/// from target super-nodes, then intersects the reachable sets. Only
/// super-nodes in the intersection participate in the adjoint sweep.
///
/// @param cgraph The condensed graph.
/// @param sources Super-nodes containing design variables.
/// @param targets Super-nodes containing responses.
/// @return Set of relevant super-node indices.
std::unordered_set<size_t> compute_relevant(const CondensedGraph& cgraph,
                                            const std::vector<size_t>& sources,
                                            const std::vector<size_t>& targets);

}  // namespace vinculum
