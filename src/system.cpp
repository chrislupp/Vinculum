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

    System Model Building and Partial Derivative Management
*/
#include "vinculum/system.h"

#include "vinculum/relevance.h"

#include <stdexcept>

namespace vinculum {

// -----------------------------------------------------------
// Model Building
// -----------------------------------------------------------

void System::add_discipline(
    const std::string& name,
    const std::vector<std::pair<std::string, int>>& inputs,
    const std::vector<std::pair<std::string, int>>& outputs) {
    if (is_setup_) {
        throw std::runtime_error("Cannot add discipline after setup()");
    }
    if (disc_name_to_idx_.count(name) != 0) {
        throw std::runtime_error("Duplicate discipline name: " + name);
    }

    size_t disc_idx = disciplines_.size();
    disc_name_to_idx_[name] = disc_idx;

    DiscData dd;
    dd.name = name;
    dd.inputs = inputs;
    dd.outputs = outputs;

    // Build name-to-local-index maps
    for (size_t i = 0; i < inputs.size(); ++i) {
        dd.in_name_to_local[inputs[i].first] = i;
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        dd.out_name_to_local[outputs[i].first] = i;
    }

    disciplines_.push_back(std::move(dd));
}

void System::connect(const std::string& src_disc, const std::string& src_var,
                     const std::string& tgt_disc, const std::string& tgt_var) {
    if (is_setup_) {
        throw std::runtime_error("Cannot connect after setup()");
    }
    pending_connections_.push_back({src_disc, src_var, tgt_disc, tgt_var});
}

void System::add_design_variable(const std::string& disc,
                                 const std::string& var) {
    if (is_setup_) {
        throw std::runtime_error("Cannot add design variable after setup()");
    }
    pending_design_vars_.push_back({disc, var});
}

void System::add_response(const std::string& disc, const std::string& var) {
    if (is_setup_) {
        throw std::runtime_error("Cannot add response after setup()");
    }
    pending_responses_.push_back({disc, var});
}

// -----------------------------------------------------------
// Setup
// -----------------------------------------------------------

void System::setup() {
    if (is_setup_) {
        throw std::runtime_error("setup() already called");
    }

    size_t num_discs = disciplines_.size();

    // Assign global variable IDs
    disc_output_ids_.resize(num_discs);
    disc_input_ids_.resize(num_discs);

    for (size_t d = 0; d < num_discs; ++d) {
        const auto& dd = disciplines_[d];

        // Output variables
        for (const auto& [vname, vsize] : dd.outputs) {
            size_t vid = vars_.size();
            vars_.push_back({vname, vsize, d, true});
            var_sizes_.push_back(vsize);
            var_disc_.push_back(d);
            disc_output_ids_[d].push_back(vid);
        }

        // Input variables
        for (const auto& [vname, vsize] : dd.inputs) {
            size_t vid = vars_.size();
            vars_.push_back({vname, vsize, d, false});
            var_sizes_.push_back(vsize);
            var_disc_.push_back(d);
            disc_input_ids_[d].push_back(vid);
        }
    }

    // Resolve connections
    for (const auto& pc : pending_connections_) {
        size_t sd = resolve_disc(pc.src_disc);
        size_t td = resolve_disc(pc.tgt_disc);

        auto src_local_it = disciplines_[sd].out_name_to_local.find(pc.src_var);
        if (src_local_it == disciplines_[sd].out_name_to_local.end()) {
            throw std::runtime_error("Output variable '" + pc.src_var +
                                     "' not found in discipline '" +
                                     pc.src_disc + "'");
        }
        auto tgt_local_it = disciplines_[td].in_name_to_local.find(pc.tgt_var);
        if (tgt_local_it == disciplines_[td].in_name_to_local.end()) {
            throw std::runtime_error("Input variable '" + pc.tgt_var +
                                     "' not found in discipline '" +
                                     pc.tgt_disc + "'");
        }

        size_t src_local = src_local_it->second;
        size_t tgt_local = tgt_local_it->second;
        size_t src_vid = disc_output_ids_[sd][src_local];
        size_t tgt_vid = disc_input_ids_[td][tgt_local];

        // Validate sizes match
        if (var_sizes_[src_vid] != var_sizes_[tgt_vid]) {
            throw std::runtime_error(
                "Size mismatch in connection: " + pc.src_disc + "." +
                pc.src_var + " (size " + std::to_string(var_sizes_[src_vid]) +
                ") -> " + pc.tgt_disc + "." + pc.tgt_var + " (size " +
                std::to_string(var_sizes_[tgt_vid]) + ")");
        }

        connections_.push_back(
            {sd, src_local, td, tgt_local, src_vid, tgt_vid});
        input_source_[tgt_vid] = src_vid;
    }

    // Resolve design variables
    for (const auto& pv : pending_design_vars_) {
        size_t d = resolve_disc(pv.disc);
        size_t vid = resolve_input_var(d, pv.var);

        // A design variable must be a free input, not driven by a connection
        if (input_source_.count(vid)) {
            throw std::runtime_error(
                "Design variable " + pv.disc + "." + pv.var +
                " is a connected input and cannot be a design variable");
        }

        design_var_ids_.insert(vid);
    }

    // Resolve responses
    for (const auto& pv : pending_responses_) {
        size_t d = resolve_disc(pv.disc);
        size_t vid = resolve_output_var(d, pv.var);
        response_ids_.insert(vid);
    }

    // Build graph
    graph_.build(num_discs, connections_);

    // Detect self-loops and compute SCCs
    std::vector<bool> self_loops(num_discs, false);
    for (size_t i = 0; i < num_discs; ++i) {
        self_loops[i] = graph_.has_self_loop(i);
    }
    scc_.compute(graph_.adjacency(), self_loops);

    // Build condensed graph
    condensed_.build(graph_, scc_);

    is_setup_ = true;
}

// -----------------------------------------------------------
// Partial Derivatives
// -----------------------------------------------------------

void System::set_partial(const std::string& disc, const std::string& out_var,
                         const std::string& in_var, const SparseMat& jacobian) {
    if (!is_setup_) {
        throw std::runtime_error("Must call setup() before set_partial()");
    }

    size_t d = resolve_disc(disc);
    size_t ov = resolve_output_var(d, out_var);
    size_t iv = resolve_input_var(d, in_var);

    // Validate dimensions
    if (jacobian.rows() != var_sizes_[ov] ||
        jacobian.cols() != var_sizes_[iv]) {
        throw std::runtime_error(
            "Partial dimension mismatch for " + disc + ": d" + out_var + "/d" +
            in_var + ". Expected " + std::to_string(var_sizes_[ov]) + "x" +
            std::to_string(var_sizes_[iv]) + ", got " +
            std::to_string(jacobian.rows()) + "x" +
            std::to_string(jacobian.cols()));
    }

    partials_[{ov, iv}] = jacobian;
}

void System::set_partial(const std::string& disc, const std::string& out_var,
                         const std::string& in_var, int rows, int cols,
                         const std::vector<int>& row_indices,
                         const std::vector<int>& col_indices,
                         const std::vector<double>& values) {
    if (row_indices.size() != col_indices.size() ||
        row_indices.size() != values.size()) {
        throw std::runtime_error("Triplet vectors must have equal length");
    }

    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> triplets;
    triplets.reserve(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        triplets.emplace_back(row_indices[i], col_indices[i], values[i]);
    }

    SparseMat mat(rows, cols);
    mat.setFromTriplets(triplets.begin(), triplets.end());
    set_partial(disc, out_var, in_var, mat);
}

void System::set_adjoint_solver(const std::string& disc,
                                AdjointCallback solver) {
    size_t d = resolve_disc(disc);
    adjoint_callbacks_[d] = std::move(solver);
}

void System::set_forward_solver(const std::string& disc,
                                ForwardCallback solver) {
    size_t d = resolve_disc(disc);
    forward_callbacks_[d] = std::move(solver);
}

// -----------------------------------------------------------
// Compute Total Derivatives
// -----------------------------------------------------------

DenseMat System::compute_totals(const std::string& resp_disc,
                                const std::string& resp_var,
                                const std::string& dv_disc,
                                const std::string& dv_var) {
    if (!is_setup_) {
        throw std::runtime_error("Must call setup() before compute_totals()");
    }

    size_t rd = resolve_disc(resp_disc);
    size_t rv = resolve_output_var(rd, resp_var);
    size_t dd = resolve_disc(dv_disc);
    size_t dv = resolve_input_var(dd, dv_var);

    auto all = compute_response_totals(rv);
    auto it = all.find(dv);
    if (it != all.end()) {
        return it->second;
    }

    // No path from design var to response -- return zeros
    return DenseMat::Zero(var_sizes_[rv], var_sizes_[dv]);
}

std::map<std::pair<std::string, std::string>, DenseMat>
System::compute_totals_for_response(const std::string& resp_disc,
                                    const std::string& resp_var) {
    if (!is_setup_) {
        throw std::runtime_error(
            "Must call setup() before "
            "compute_totals_for_response()");
    }

    size_t rd = resolve_disc(resp_disc);
    size_t rv = resolve_output_var(rd, resp_var);

    auto totals_by_id = compute_response_totals(rv);

    // Convert from var ID keys to (disc_name, var_name) keys
    std::map<std::pair<std::string, std::string>, DenseMat> result;
    for (const auto& [vid, mat] : totals_by_id) {
        const auto& vi = vars_[vid];
        result[{disciplines_[vi.disc_idx].name, vi.name}] = mat;
    }
    return result;
}

DenseMat System::compute_totals_forward(const std::string& resp_disc,
                                        const std::string& resp_var,
                                        const std::string& dv_disc,
                                        const std::string& dv_var) {
    if (!is_setup_) {
        throw std::runtime_error(
            "Must call setup() before compute_totals_forward()");
    }

    size_t rd = resolve_disc(resp_disc);
    size_t rv = resolve_output_var(rd, resp_var);
    size_t dd = resolve_disc(dv_disc);
    size_t dv = resolve_input_var(dd, dv_var);

    auto all = compute_desvar_totals(dv);
    auto it = all.find(rv);
    if (it != all.end()) {
        return it->second;
    }

    // No path from design var to response -- return zeros
    return DenseMat::Zero(var_sizes_[rv], var_sizes_[dv]);
}

std::map<std::pair<std::string, std::string>, DenseMat>
System::compute_totals_for_design_var(const std::string& dv_disc,
                                      const std::string& dv_var) {
    if (!is_setup_) {
        throw std::runtime_error(
            "Must call setup() before "
            "compute_totals_for_design_var()");
    }

    size_t dd = resolve_disc(dv_disc);
    size_t dv = resolve_input_var(dd, dv_var);

    auto totals_by_id = compute_desvar_totals(dv);

    // Convert from var ID keys to (disc_name, var_name) keys
    std::map<std::pair<std::string, std::string>, DenseMat> result;
    for (const auto& [vid, mat] : totals_by_id) {
        const auto& vi = vars_[vid];
        result[{disciplines_[vi.disc_idx].name, vi.name}] = mat;
    }
    return result;
}

// -----------------------------------------------------------
// Internal Helpers
// -----------------------------------------------------------

size_t System::resolve_disc(const std::string& name) const {
    auto it = disc_name_to_idx_.find(name);
    if (it == disc_name_to_idx_.end()) {
        throw std::runtime_error("Unknown discipline: " + name);
    }
    return it->second;
}

size_t System::resolve_input_var(size_t disc_idx,
                                 const std::string& var) const {
    auto it = disciplines_[disc_idx].in_name_to_local.find(var);
    if (it == disciplines_[disc_idx].in_name_to_local.end()) {
        throw std::runtime_error("Input variable '" + var +
                                 "' not found in discipline '" +
                                 disciplines_[disc_idx].name + "'");
    }
    return disc_input_ids_[disc_idx][it->second];
}

size_t System::resolve_output_var(size_t disc_idx,
                                  const std::string& var) const {
    auto it = disciplines_[disc_idx].out_name_to_local.find(var);
    if (it == disciplines_[disc_idx].out_name_to_local.end()) {
        throw std::runtime_error("Output variable '" + var +
                                 "' not found in discipline '" +
                                 disciplines_[disc_idx].name + "'");
    }
    return disc_output_ids_[disc_idx][it->second];
}

AdjointContext System::build_adjoint_context(
    const std::unordered_set<size_t>& relevant) const {
    AdjointContext ctx;
    ctx.num_disciplines = disciplines_.size();
    ctx.disc_output_ids = &disc_output_ids_;
    ctx.disc_input_ids = &disc_input_ids_;
    ctx.var_sizes = &var_sizes_;
    ctx.var_disc = &var_disc_;
    ctx.input_source = &input_source_;
    ctx.partials = &partials_;
    ctx.adjoint_callbacks = &adjoint_callbacks_;
    ctx.condensed = &condensed_;
    ctx.scc = &scc_;
    ctx.relevant = &relevant;
    ctx.design_var_ids = &design_var_ids_;
    return ctx;
}

std::map<size_t, DenseMat> System::compute_response_totals(size_t resp_var_id) {
    int resp_size = var_sizes_[resp_var_id];
    size_t resp_disc = var_disc_[resp_var_id];

    // Find super-nodes containing design vars and responses
    std::vector<size_t> source_sns;
    for (size_t dv : design_var_ids_) {
        size_t dv_disc = var_disc_[dv];
        size_t sn = scc_.component_of(dv_disc);
        source_sns.push_back(sn);
    }
    size_t resp_sn = scc_.component_of(resp_disc);
    std::vector<size_t> target_sns = {resp_sn};

    // Relevance pruning
    auto relevant = compute_relevant(condensed_, source_sns, target_sns);

    // Build adjoint context
    AdjointContext ctx = build_adjoint_context(relevant);

    // Perform one adjoint sweep per response component
    std::map<size_t, DenseMat> result;

    // Initialize result matrices
    for (size_t dv : design_var_ids_) {
        result[dv] = DenseMat::Zero(resp_size, var_sizes_[dv]);
    }

    for (int i = 0; i < resp_size; ++i) {
        DenseVec seed = DenseVec::Zero(resp_size);
        seed(i) = 1.0;

        auto totals = solve_adjoint(ctx, resp_var_id, seed);

        for (const auto& [dv_id, contrib] : totals) {
            result[dv_id].row(i) = contrib.transpose();
        }
    }

    return result;
}

ForwardContext System::build_forward_context(
    const std::unordered_set<size_t>& relevant) const {
    ForwardContext ctx;
    ctx.num_disciplines = disciplines_.size();
    ctx.disc_output_ids = &disc_output_ids_;
    ctx.disc_input_ids = &disc_input_ids_;
    ctx.var_sizes = &var_sizes_;
    ctx.var_disc = &var_disc_;
    ctx.input_source = &input_source_;
    ctx.partials = &partials_;
    ctx.forward_callbacks = &forward_callbacks_;
    ctx.condensed = &condensed_;
    ctx.scc = &scc_;
    ctx.relevant = &relevant;
    ctx.response_ids = &response_ids_;
    return ctx;
}

std::map<size_t, DenseMat> System::compute_desvar_totals(size_t dv_var_id) {
    int dv_size = var_sizes_[dv_var_id];
    size_t dv_disc = var_disc_[dv_var_id];

    // Find super-nodes containing responses and design vars
    std::vector<size_t> target_sns;
    for (size_t rv : response_ids_) {
        size_t rv_disc = var_disc_[rv];
        size_t sn = scc_.component_of(rv_disc);
        target_sns.push_back(sn);
    }
    size_t dv_sn = scc_.component_of(dv_disc);
    std::vector<size_t> source_sns = {dv_sn};

    // Relevance pruning
    auto relevant = compute_relevant(condensed_, source_sns, target_sns);

    // Build forward context
    ForwardContext ctx = build_forward_context(relevant);

    // Initialize result matrices
    std::map<size_t, DenseMat> result;
    for (size_t rv : response_ids_) {
        result[rv] = DenseMat::Zero(var_sizes_[rv], dv_size);
    }

    // Perform one forward sweep per design variable component
    for (int j = 0; j < dv_size; ++j) {
        DenseVec tangent = DenseVec::Zero(dv_size);
        tangent(j) = 1.0;

        auto totals = solve_forward(ctx, dv_var_id, tangent);

        for (const auto& [rv_id, contrib] : totals) {
            result[rv_id].col(j) = contrib;
        }
    }

    return result;
}

}  // namespace vinculum
