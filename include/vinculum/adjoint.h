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

    Adjoint Engine Context and Backward Sweep Computation
*/
#pragma once

#include "vinculum/condensation.h"
#include "vinculum/scc.h"
#include "vinculum/types.h"

#include <cstddef>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vinculum {

/// @brief All data the adjoint engine needs to perform a backward
///        sweep. Constructed by System and passed by const reference.
struct AdjointContext {
    size_t num_disciplines;

    /// @brief disc_idx -> list of global output var IDs.
    const std::vector<std::vector<size_t>>* disc_output_ids;

    /// @brief disc_idx -> list of global input var IDs.
    const std::vector<std::vector<size_t>>* disc_input_ids;

    /// @brief Global var ID -> variable size.
    const std::vector<int>* var_sizes;

    /// @brief Global var ID -> discipline index.
    const std::vector<size_t>* var_disc;

    /// @brief input_var_id -> output_var_id (connection source).
    const std::unordered_map<size_t, size_t>* input_source;

    /// @brief Partial derivative blocks: (out_var, in_var) -> matrix.
    const std::map<PartialKey, SparseMat>* partials;

    /// @brief disc_idx -> adjoint callback (optional per discipline).
    const std::unordered_map<size_t, AdjointCallback>* adjoint_callbacks;

    /// @brief Condensed DAG for sweep ordering.
    const CondensedGraph* condensed;

    /// @brief SCC decomposition for component lookups.
    const SccComputer* scc;

    /// @brief Super-nodes relevant to this query.
    const std::unordered_set<size_t>* relevant;

    /// @brief Input var IDs that are design variables.
    const std::unordered_set<size_t>* design_var_ids;
};

/// @brief Perform one adjoint backward sweep.
///
/// Propagates the seed vector backward from a response variable
/// through the condensed DAG, using chain rule for feed-forward
/// super-nodes and a coupled adjoint solve (SparseLU) for coupled
/// super-nodes.
///
/// @param ctx All system data needed for the sweep.
/// @param response_var_id Global ID of the response output variable.
/// @param seed Adjoint seed vector (size = response variable size).
/// @return Map from design variable input var ID to total derivative
///         contribution (DenseVec).
std::map<size_t, DenseVec> solve_adjoint(const AdjointContext& ctx,
                                         size_t response_var_id,
                                         const DenseVec& seed);

}  // namespace vinculum
