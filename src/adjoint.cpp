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

    Adjoint Backward Sweep with Feed-Forward and Coupled Processing
*/
#include "vinculum/adjoint.h"

#include <stdexcept>
#include <unordered_set>

#include <Eigen/SparseLU>

namespace vinculum {

namespace {

/// @brief Process a feed-forward super-node (single uncoupled
///        discipline) during the adjoint backward sweep.
///
/// For each partial (out, in) of the discipline, computes:
///   contribution_in += partial^T * seed_out
/// Then routes contributions to upstream outputs or accumulates
/// into design variable totals.
void process_feedforward(size_t disc_idx, const AdjointContext& ctx,
                         std::unordered_map<size_t, DenseVec>& seeds,
                         std::map<size_t, DenseVec>& totals) {
    const auto& out_ids = (*ctx.disc_output_ids)[disc_idx];
    const auto& in_ids = (*ctx.disc_input_ids)[disc_idx];

    // Check for adjoint callback
    auto cb_it = ctx.adjoint_callbacks->find(disc_idx);
    if (cb_it != ctx.adjoint_callbacks->end()) {
        // Concatenate seeds at all outputs
        int total_out_size = 0;
        for (size_t ov : out_ids) {
            total_out_size += (*ctx.var_sizes)[ov];
        }
        DenseVec concat_seed = DenseVec::Zero(total_out_size);
        int offset = 0;
        for (size_t ov : out_ids) {
            int sz = (*ctx.var_sizes)[ov];
            auto it = seeds.find(ov);
            if (it != seeds.end()) {
                concat_seed.segment(offset, sz) = it->second;
            }
            offset += sz;
        }

        // Call the callback
        DenseVec result = cb_it->second(concat_seed);

        // Distribute result to input variables
        offset = 0;
        for (size_t iv : in_ids) {
            int sz = (*ctx.var_sizes)[iv];
            DenseVec contrib = result.segment(offset, sz);
            offset += sz;

            // Route contribution
            auto src_it = ctx.input_source->find(iv);
            if (src_it != ctx.input_source->end()) {
                size_t src_ov = src_it->second;
                seeds[src_ov] += contrib;
            }
            if (ctx.design_var_ids->count(iv) != 0) {
                totals[iv] += contrib;
            }
        }
        return;
    }

    // Standard partial-based propagation
    for (size_t ov : out_ids) {
        auto seed_it = seeds.find(ov);
        if (seed_it == seeds.end()) {
            continue;
        }
        const DenseVec& seed_ov = seed_it->second;

        for (size_t iv : in_ids) {
            PartialKey key{.out_var_id = ov, .in_var_id = iv};
            auto p_it = ctx.partials->find(key);
            if (p_it == ctx.partials->end()) {
                continue;
            }

            // contribution = partial^T * seed
            DenseVec contrib = p_it->second.transpose() * seed_ov;

            // Route: connected input -> upstream output
            auto src_it = ctx.input_source->find(iv);
            if (src_it != ctx.input_source->end()) {
                size_t src_ov = src_it->second;
                auto& s = seeds[src_ov];
                if (s.size() == 0) {
                    s = contrib;
                } else {
                    s += contrib;
                }
            }

            // Accumulate at design variables
            if (ctx.design_var_ids->count(iv) != 0) {
                auto& t = totals[iv];
                if (t.size() == 0) {
                    t = contrib;
                } else {
                    t += contrib;
                }
            }
        }
    }
}

/// @brief Process a coupled super-node during the adjoint backward
///        sweep.
///
/// Assembles [I - dF/du] from the partials of disciplines within the
/// SCC, solves the adjoint system [I - dF/du]^T * lambda = psi_u,
/// then propagates lambda to external inputs.
void process_coupled(const std::vector<size_t>& scc_discs,
                     const AdjointContext& ctx,
                     std::unordered_map<size_t, DenseVec>& seeds,
                     std::map<size_t, DenseVec>& totals) {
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

    // Assemble RHS: adjoint seeds at SCC outputs
    DenseVec rhs = DenseVec::Zero(total_u_size);
    for (size_t ov : scc_out_vars) {
        auto seed_it = seeds.find(ov);
        if (seed_it != seeds.end()) {
            int off = out_var_offset[ov];
            int sz = (*ctx.var_sizes)[ov];
            rhs.segment(off, sz) = seed_it->second;
        }
    }

    // Solve [dR/du]^T * lambda = rhs
    SparseMat dRdu_T = dRdu.transpose();
    Eigen::SparseLU<SparseMat> solver;
    solver.compute(dRdu_T);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error(
            "SparseLU decomposition failed for coupled group");
    }
    DenseVec lambda = solver.solve(rhs);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU solve failed for coupled group");
    }

    // Propagate lambda to external inputs
    // For each discipline in the SCC, for each external input,
    // contribution = sum over outputs: partial^T * lambda_output
    for (size_t d : scc_discs) {
        const auto& out_ids = (*ctx.disc_output_ids)[d];
        const auto& in_ids = (*ctx.disc_input_ids)[d];

        for (size_t iv : in_ids) {
            // Skip coupling inputs (within SCC) -- handled by the
            // linear solve
            auto src_it = ctx.input_source->find(iv);
            bool is_coupling = false;
            if (src_it != ctx.input_source->end()) {
                size_t src_disc = (*ctx.var_disc)[src_it->second];
                is_coupling = scc_disc_set.count(src_disc) != 0;
            }
            if (is_coupling) {
                continue;
            }

            int in_sz = (*ctx.var_sizes)[iv];
            DenseVec contrib = DenseVec::Zero(in_sz);

            for (size_t ov : out_ids) {
                PartialKey key{.out_var_id = ov, .in_var_id = iv};
                auto p_it = ctx.partials->find(key);
                if (p_it == ctx.partials->end()) {
                    continue;
                }
                int off = out_var_offset[ov];
                int sz = (*ctx.var_sizes)[ov];
                DenseVec lam_ov = lambda.segment(off, sz);
                contrib += p_it->second.transpose() * lam_ov;
            }

            // Route to upstream or accumulate at design var
            if (src_it != ctx.input_source->end()) {
                size_t src_ov = src_it->second;
                auto& s = seeds[src_ov];
                if (s.size() == 0) {
                    s = contrib;
                } else {
                    s += contrib;
                }
            }
            if (ctx.design_var_ids->count(iv) != 0) {
                auto& t = totals[iv];
                if (t.size() == 0) {
                    t = contrib;
                } else {
                    t += contrib;
                }
            }
        }
    }
}

}  // namespace

std::map<size_t, DenseVec> solve_adjoint(const AdjointContext& ctx,
                                         size_t response_var_id,
                                         const DenseVec& seed) {
    // Adjoint seeds: output_var_id -> accumulated seed vector
    std::unordered_map<size_t, DenseVec> seeds;
    seeds[response_var_id] = seed;

    // Total derivative accumulation: design_var_id -> contribution
    std::map<size_t, DenseVec> totals;

    // Initialize totals to zero for all design variables
    for (size_t dv : *ctx.design_var_ids) {
        totals[dv] = DenseVec::Zero((*ctx.var_sizes)[dv]);
    }

    // Sweep in reverse topological order (sinks first)
    for (size_t sn : ctx.condensed->reverse_topo_order()) {
        if (ctx.relevant->count(sn) == 0) {
            continue;
        }

        const auto& discs = ctx.condensed->super_node(sn);

        if (ctx.condensed->is_coupled(sn)) {
            process_coupled(discs, ctx, seeds, totals);
        } else {
            // Feed-forward: single discipline
            process_feedforward(discs[0], ctx, seeds, totals);
        }
    }

    return totals;
}

}  // namespace vinculum
