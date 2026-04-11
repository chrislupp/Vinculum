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
