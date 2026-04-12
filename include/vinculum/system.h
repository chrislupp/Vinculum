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

    Central API for Computing Total Derivatives of MDO Systems
*/
#pragma once

#include "vinculum/adjoint.h"
#include "vinculum/condensation.h"
#include "vinculum/forward.h"
#include "vinculum/graph.h"
#include "vinculum/scc.h"
#include "vinculum/types.h"

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vinculum {

/// @brief Central API for computing total derivatives of MDO systems.
///
/// Usage:
///   1. Register disciplines with add_discipline()
///   2. Connect discipline outputs to inputs with connect()
///   3. Mark design variables and responses
///   4. Call setup() to build internal graph structures
///   5. Provide partial derivatives with set_partial()
///   6. Call compute_totals() to get total derivatives
///
/// The system builds a DAG from discipline I/O declarations, detects
/// coupled groups via Tarjan's SCC, and uses a coupled adjoint
/// approach: chain rule for feed-forward portions, SparseLU for
/// coupled groups.
class System {
public:
    // -------------------------------------------------------
    // Model Building
    // -------------------------------------------------------

    /// @brief Register a discipline with named I/O variables.
    /// @param name Unique discipline name.
    /// @param inputs List of (variable_name, size) pairs.
    /// @param outputs List of (variable_name, size) pairs.
    void add_discipline(
        const std::string& name,
        const std::vector<std::pair<std::string, int>>& inputs,
        const std::vector<std::pair<std::string, int>>& outputs);

    /// @brief Connect an output variable to an input variable.
    /// @param src_disc Source discipline name.
    /// @param src_var Source output variable name.
    /// @param tgt_disc Target discipline name.
    /// @param tgt_var Target input variable name.
    void connect(const std::string& src_disc, const std::string& src_var,
                 const std::string& tgt_disc, const std::string& tgt_var);

    /// @brief Mark an input variable as a design variable.
    /// @param disc Discipline name.
    /// @param var Input variable name.
    void add_design_variable(const std::string& disc, const std::string& var);

    /// @brief Mark an output variable as a response
    ///        (objective/constraint).
    /// @param disc Discipline name.
    /// @param var Output variable name.
    void add_response(const std::string& disc, const std::string& var);

    // -------------------------------------------------------
    // Setup
    // -------------------------------------------------------

    /// @brief Finalize the model: build DAG, detect SCCs, condense.
    /// Must be called after all disciplines, connections, design
    /// variables, and responses are registered. Validates the model
    /// and throws std::runtime_error on inconsistencies.
    void setup();

    // -------------------------------------------------------
    // Provide Partial Derivatives
    // -------------------------------------------------------

    /// @brief Set a partial derivative block (Eigen overload).
    /// @param disc Discipline name.
    /// @param out_var Output variable name.
    /// @param in_var Input variable name.
    /// @param jacobian Sparse matrix of size (out_size x in_size).
    void set_partial(const std::string& disc, const std::string& out_var,
                     const std::string& in_var, const SparseMat& jacobian);

    /// @brief Set a partial derivative block (raw triplet overload).
    /// @param disc Discipline name.
    /// @param out_var Output variable name.
    /// @param in_var Input variable name.
    /// @param rows Number of rows (output variable size).
    /// @param cols Number of columns (input variable size).
    /// @param row_indices Row indices of nonzero entries.
    /// @param col_indices Column indices of nonzero entries.
    /// @param values Values of nonzero entries.
    void set_partial(const std::string& disc, const std::string& out_var,
                     const std::string& in_var, int rows, int cols,
                     const std::vector<int>& row_indices,
                     const std::vector<int>& col_indices,
                     const std::vector<double>& values);

    /// @brief Provide a custom adjoint solver for a discipline.
    ///
    /// When set, the adjoint engine calls this callback instead of
    /// using the discipline's partial derivative blocks. The callback
    /// receives concatenated adjoint seeds at all outputs and returns
    /// concatenated contributions at all inputs.
    ///
    /// @param disc Discipline name.
    /// @param solver Callback implementing the transpose solve.
    void set_adjoint_solver(const std::string& disc, AdjointCallback solver);

    // -------------------------------------------------------
    // Compute Total Derivatives
    // -------------------------------------------------------

    /// @brief Compute total derivatives of one response w.r.t. one
    ///        design variable.
    /// @return Matrix of size (response_size x desvar_size).
    DenseMat compute_totals(const std::string& resp_disc,
                            const std::string& resp_var,
                            const std::string& dv_disc,
                            const std::string& dv_var);

    /// @brief Compute total derivatives of one response w.r.t. all
    ///        design variables. Performs one adjoint sweep per
    ///        response component.
    /// @return Map from (disc_name, var_name) pair to total
    ///         derivative matrix (response_size x desvar_size).
    std::map<std::pair<std::string, std::string>, DenseMat>
    compute_totals_for_response(const std::string& resp_disc,
                                const std::string& resp_var);

    // -------------------------------------------------------
    // Forward Mode
    // -------------------------------------------------------

    /// @brief Provide a custom forward solver for a discipline.
    ///
    /// When set, the forward engine calls this callback instead of
    /// using the discipline's partial derivative blocks. The callback
    /// receives concatenated tangent vectors at all inputs and returns
    /// concatenated tangent contributions at all outputs.
    ///
    /// @param disc Discipline name.
    /// @param solver Callback implementing the Jacobian-vector product.
    void set_forward_solver(const std::string& disc, ForwardCallback solver);

    /// @brief Compute total derivatives using forward mode for one
    ///        response w.r.t. one design variable.
    /// @return Matrix of size (response_size x desvar_size).
    DenseMat compute_totals_forward(const std::string& resp_disc,
                                    const std::string& resp_var,
                                    const std::string& dv_disc,
                                    const std::string& dv_var);

    /// @brief Compute total derivatives of all responses w.r.t. one
    ///        design variable using forward mode. Performs one forward
    ///        sweep per design variable component.
    /// @return Map from (disc_name, var_name) pair to total
    ///         derivative matrix (response_size x desvar_size).
    std::map<std::pair<std::string, std::string>, DenseMat>
    compute_totals_for_design_var(const std::string& dv_disc,
                                  const std::string& dv_var);

private:
    // -------------------------------------------------------
    // Internal Data
    // -------------------------------------------------------

    // Discipline storage
    struct DiscData {
        std::string name;
        std::vector<std::pair<std::string, int>> inputs;
        std::vector<std::pair<std::string, int>> outputs;
        std::unordered_map<std::string, size_t> in_name_to_local;
        std::unordered_map<std::string, size_t> out_name_to_local;
    };
    std::vector<DiscData> disciplines_;
    std::unordered_map<std::string, size_t> disc_name_to_idx_;

    // Variable tracking
    std::vector<VarInfo> vars_;
    std::vector<int> var_sizes_;
    std::vector<size_t> var_disc_;
    std::vector<std::vector<size_t>> disc_output_ids_;
    std::vector<std::vector<size_t>> disc_input_ids_;

    // Connections
    struct PendingConnection {
        std::string src_disc;
        std::string src_var;
        std::string tgt_disc;
        std::string tgt_var;
    };
    std::vector<PendingConnection> pending_connections_;
    std::vector<ConnectionInfo> connections_;
    std::unordered_map<size_t, size_t> input_source_;

    // Design variables and responses (stored as names until setup)
    struct PendingVarRef {
        std::string disc;
        std::string var;
    };
    std::vector<PendingVarRef> pending_design_vars_;
    std::vector<PendingVarRef> pending_responses_;
    std::unordered_set<size_t> design_var_ids_;
    std::unordered_set<size_t> response_ids_;

    // Partial derivatives
    std::map<PartialKey, SparseMat> partials_;
    std::unordered_map<size_t, AdjointCallback> adjoint_callbacks_;
    std::unordered_map<size_t, ForwardCallback> forward_callbacks_;

    // Graph structures (populated by setup())
    Graph graph_;
    SccComputer scc_;
    CondensedGraph condensed_;
    bool is_setup_ = false;

    // -------------------------------------------------------
    // Internal Helpers
    // -------------------------------------------------------

    /// @brief Resolve a discipline name to its index. Throws if not
    ///        found.
    [[nodiscard]] size_t resolve_disc(const std::string& name) const;

    /// @brief Resolve a variable within a discipline. Throws if not
    ///        found.
    [[nodiscard]] size_t resolve_input_var(size_t disc_idx,
                                           const std::string& var) const;
    [[nodiscard]] size_t resolve_output_var(size_t disc_idx,
                                            const std::string& var) const;

    /// @brief Build the AdjointContext for a specific query.
    [[nodiscard]] AdjointContext build_adjoint_context(
        const std::unordered_set<size_t>& relevant) const;

    /// @brief Perform adjoint sweeps and assemble total derivative
    ///        matrix for one response w.r.t. all design variables.
    std::map<size_t, DenseMat> compute_response_totals(size_t resp_var_id);

    /// @brief Build the ForwardContext for a specific query.
    [[nodiscard]] ForwardContext build_forward_context(
        const std::unordered_set<size_t>& relevant) const;

    /// @brief Perform forward sweeps and assemble total derivative
    ///        matrices for one design variable w.r.t. all responses.
    std::map<size_t, DenseMat> compute_desvar_totals(size_t dv_var_id);
};

}  // namespace vinculum
