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
    const std::vector<std::vector<size_t>>& components() const;

    /// @brief Which component does a node belong to?
    size_t component_of(size_t node) const;

    /// @brief Number of components.
    size_t num_components() const;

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
