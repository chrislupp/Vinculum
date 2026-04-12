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

    Forward Mode Sweep with Feed-Forward and Coupled Processing
*/
#include "vinculum/forward.h"

#include <stdexcept>
#include <unordered_set>

#include <Eigen/SparseLU>

namespace vinculum {

namespace {

/// @brief Route an output tangent downstream to connected inputs
///        and accumulate at response variables.
void route_output_tangent(
    size_t ov, const DenseVec& tangent_ov,
    const std::unordered_map<size_t, std::vector<size_t>>& output_targets,
    std::unordered_map<size_t, DenseVec>& tangents,
    std::map<size_t, DenseVec>& totals, const ForwardContext& ctx) {
    // Route to downstream connected inputs
    auto tgt_it = output_targets.find(ov);
    if (tgt_it != output_targets.end()) {
        for (size_t downstream_iv : tgt_it->second) {
            // Each input has exactly one source, so this is always the
            // first (and only) assignment for this downstream input.
            tangents[downstream_iv] = tangent_ov;
        }
    }

    // Accumulate at response variables
    if (ctx.response_ids->count(ov) != 0) {
        totals[ov] += tangent_ov;
    }
}

/// @brief Process a feed-forward super-node (single uncoupled
///        discipline) during the forward sweep.
///
/// For each output of the discipline, computes:
///   tangent_out += partial * tangent_in
/// Then routes tangent to downstream inputs or accumulates
/// into response totals.
void process_feedforward(
    size_t disc_idx, const ForwardContext& ctx,
    std::unordered_map<size_t, DenseVec>& tangents,
    std::map<size_t, DenseVec>& totals,
    const std::unordered_map<size_t, std::vector<size_t>>& output_targets) {
    const auto& out_ids = (*ctx.disc_output_ids)[disc_idx];
    const auto& in_ids = (*ctx.disc_input_ids)[disc_idx];

    // Check for forward callback
    auto cb_it = ctx.forward_callbacks->find(disc_idx);
    if (cb_it != ctx.forward_callbacks->end()) {
        // Concatenate tangents at all inputs
        int total_in_size = 0;
        for (size_t iv : in_ids) {
            total_in_size += (*ctx.var_sizes)[iv];
        }
        DenseVec concat_tangent = DenseVec::Zero(total_in_size);
        int offset = 0;
        for (size_t iv : in_ids) {
            int sz = (*ctx.var_sizes)[iv];
            auto it = tangents.find(iv);
            if (it != tangents.end()) {
                concat_tangent.segment(offset, sz) = it->second;
            }
            offset += sz;
        }

        // Call the callback: J * tangent
        DenseVec result = cb_it->second(concat_tangent);

        // Distribute result to output variables
        offset = 0;
        for (size_t ov : out_ids) {
            int sz = (*ctx.var_sizes)[ov];
            DenseVec contrib = result.segment(offset, sz);
            offset += sz;
            route_output_tangent(ov, contrib, output_targets, tangents, totals,
                                 ctx);
        }
        return;
    }

    // Standard partial-based propagation
    for (size_t ov : out_ids) {
        int ov_sz = (*ctx.var_sizes)[ov];
        DenseVec tangent_ov = DenseVec::Zero(ov_sz);
        bool has_contrib = false;

        for (size_t iv : in_ids) {
            auto tang_it = tangents.find(iv);
            if (tang_it == tangents.end()) {
                continue;
            }

            PartialKey key{.out_var_id = ov, .in_var_id = iv};
            auto p_it = ctx.partials->find(key);
            if (p_it == ctx.partials->end()) {
                continue;
            }

            // Forward: tangent_out += partial * tangent_in
            tangent_ov += p_it->second * tang_it->second;
            has_contrib = true;
        }

        if (has_contrib) {
            route_output_tangent(ov, tangent_ov, output_targets, tangents,
                                 totals, ctx);
        }
    }
}

/// @brief Process a coupled super-node during the forward sweep.
///
/// Assembles [I - dF/du] from the partials of disciplines within the
/// SCC, propagates external tangents through external partials to
/// build the RHS, solves [I - dF/du] * du = rhs, then routes
/// resolved tangents downstream.
void process_coupled(
    const std::vector<size_t>& scc_discs, const ForwardContext& ctx,
    std::unordered_map<size_t, DenseVec>& tangents,
    std::map<size_t, DenseVec>& totals,
    const std::unordered_map<size_t, std::vector<size_t>>& output_targets) {
    // Collect all output var IDs in this SCC and assign local offsets
    std::vector<size_t> scc_out_vars;
    std::unordered_map<size_t, int> out_var_offset;
    int total_u_size = 0;
    for (size_t d : scc_discs) {
        for (size_t ov : (*ctx.disc_output_ids)[d]) {
            out_var_offset[ov] = total_u_size;
            scc_out_vars.push_back(ov);
            total_u_size += (*ctx.var_sizes)[ov];
        }
    }

    // Build set of disciplines in this SCC for fast lookup
    std::unordered_set<size_t> scc_disc_set(scc_discs.begin(), scc_discs.end());

    // Assemble dF/du: for each discipline in the SCC, for each
    // input that comes from within the SCC, place the partial
    // into the appropriate block.
    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> dF_triplets;

    for (size_t d : scc_discs) {
        const auto& out_ids = (*ctx.disc_output_ids)[d];
        const auto& in_ids = (*ctx.disc_input_ids)[d];

        for (size_t iv : in_ids) {
            // Check if this input comes from within the SCC
            auto src_it = ctx.input_source->find(iv);
            if (src_it == ctx.input_source->end()) {
                continue;
            }
            size_t src_ov = src_it->second;
            size_t src_disc = (*ctx.var_disc)[src_ov];
            if (scc_disc_set.count(src_disc) == 0) {
                continue;  // external input
            }

            // This input is a coupling variable
            int col_offset = out_var_offset[src_ov];

            for (size_t ov : out_ids) {
                PartialKey key{.out_var_id = ov, .in_var_id = iv};
                auto p_it = ctx.partials->find(key);
                if (p_it == ctx.partials->end()) {
                    continue;
                }
                int row_offset = out_var_offset[ov];
                const SparseMat& J = p_it->second;

                // Add entries to dF/du
                for (int k = 0; k < J.outerSize(); ++k) {
                    for (SparseMat::InnerIterator it(J, k); it; ++it) {
                        dF_triplets.emplace_back(
                            row_offset + static_cast<int>(it.row()),
                            col_offset + static_cast<int>(it.col()),
                            it.value());
                    }
                }
            }
        }
    }

    // Build [I - dF/du]
    SparseMat dRdu(total_u_size, total_u_size);
    SparseMat dFdu(total_u_size, total_u_size);
    dFdu.setFromTriplets(dF_triplets.begin(), dF_triplets.end());

    // Identity matrix
    SparseMat eye(total_u_size, total_u_size);
    eye.setIdentity();
    dRdu = eye - dFdu;

    // Assemble RHS: propagate external tangents through external
    // partials to SCC outputs.
    DenseVec rhs = DenseVec::Zero(total_u_size);
    for (size_t d : scc_discs) {
        const auto& out_ids = (*ctx.disc_output_ids)[d];
        const auto& in_ids = (*ctx.disc_input_ids)[d];

        for (size_t iv : in_ids) {
            // Skip coupling inputs (within SCC)
            auto src_it = ctx.input_source->find(iv);
            bool is_coupling = false;
            if (src_it != ctx.input_source->end()) {
                size_t src_disc = (*ctx.var_disc)[src_it->second];
                is_coupling = scc_disc_set.count(src_disc) != 0;
            }
            if (is_coupling) {
                continue;
            }

            // External input -- check for tangent
            auto tang_it = tangents.find(iv);
            if (tang_it == tangents.end()) {
                continue;
            }

            for (size_t ov : out_ids) {
                PartialKey key{.out_var_id = ov, .in_var_id = iv};
                auto p_it = ctx.partials->find(key);
                if (p_it == ctx.partials->end()) {
                    continue;
                }
                int off = out_var_offset[ov];
                rhs.segment(off, (*ctx.var_sizes)[ov]) +=
                    p_it->second * tang_it->second;
            }
        }
    }

    // Solve [I - dF/du] * du = rhs  (NOT transposed)
    Eigen::SparseLU<SparseMat> solver;
    solver.compute(dRdu);
    if (solver.info() != Eigen::Success) {  // LCOV_EXCL_START
        throw std::runtime_error(
            "SparseLU decomposition failed for coupled group");
    }  // LCOV_EXCL_STOP
    DenseVec du = solver.solve(rhs);
    if (solver.info() != Eigen::Success) {  // LCOV_EXCL_START
        throw std::runtime_error("SparseLU solve failed for coupled group");
    }  // LCOV_EXCL_STOP

    // Route resolved tangents downstream
    for (size_t ov : scc_out_vars) {
        int off = out_var_offset[ov];
        int sz = (*ctx.var_sizes)[ov];
        DenseVec tangent_ov = du.segment(off, sz);
        route_output_tangent(ov, tangent_ov, output_targets, tangents, totals,
                             ctx);
    }
}

}  // namespace

std::map<size_t, DenseVec> solve_forward(const ForwardContext& ctx,
                                         size_t design_var_id,
                                         const DenseVec& tangent) {
    // Build reverse routing map: output_var_id -> [input_var_ids]
    std::unordered_map<size_t, std::vector<size_t>> output_targets;
    for (const auto& [in_var, out_var] : *ctx.input_source) {
        output_targets[out_var].push_back(in_var);
    }

    // Tangent vectors at inputs: in_var_id -> tangent
    std::unordered_map<size_t, DenseVec> tangents;
    tangents[design_var_id] = tangent;

    // Total derivative accumulation: response_var_id -> contribution
    std::map<size_t, DenseVec> totals;

    // Initialize totals to zero for all response variables
    for (size_t rv : *ctx.response_ids) {
        totals[rv] = DenseVec::Zero((*ctx.var_sizes)[rv]);
    }

    // Sweep in forward topological order (sources first)
    for (size_t sn : ctx.condensed->forward_topo_order()) {
        if (ctx.relevant->count(sn) == 0) {
            continue;
        }

        const auto& discs = ctx.condensed->super_node(sn);

        if (ctx.condensed->is_coupled(sn)) {
            process_coupled(discs, ctx, tangents, totals, output_targets);
        } else {
            // Feed-forward: single discipline
            process_feedforward(discs[0], ctx, tangents, totals,
                                output_targets);
        }
    }

    return totals;
}

}  // namespace vinculum
