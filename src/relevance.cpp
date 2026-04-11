#include "vinculum/relevance.h"

#include <queue>

namespace vinculum {

namespace {

std::unordered_set<size_t> bfs_forward(const CondensedGraph& cgraph,
                                       const std::vector<size_t>& starts) {
    std::unordered_set<size_t> visited;
    std::queue<size_t> q;
    for (size_t s : starts) {
        if (visited.insert(s).second) {
            q.push(s);
        }
    }
    while (!q.empty()) {
        size_t c = q.front();
        q.pop();
        for (size_t d : cgraph.adjacency()[c]) {
            if (visited.insert(d).second) {
                q.push(d);
            }
        }
    }
    return visited;
}

std::unordered_set<size_t> bfs_backward(const CondensedGraph& cgraph,
                                        const std::vector<size_t>& starts) {
    std::unordered_set<size_t> visited;
    std::queue<size_t> q;
    for (size_t s : starts) {
        if (visited.insert(s).second) {
            q.push(s);
        }
    }
    while (!q.empty()) {
        size_t c = q.front();
        q.pop();
        for (size_t d : cgraph.reverse_adjacency()[c]) {
            if (visited.insert(d).second) {
                q.push(d);
            }
        }
    }
    return visited;
}

}  // namespace

std::unordered_set<size_t> compute_relevant(
    const CondensedGraph& cgraph, const std::vector<size_t>& sources,
    const std::vector<size_t>& targets) {
    auto fwd = bfs_forward(cgraph, sources);
    auto bwd = bfs_backward(cgraph, targets);

    std::unordered_set<size_t> result;
    for (size_t node : fwd) {
        if (bwd.count(node) != 0) {
            result.insert(node);
        }
    }
    return result;
}

}  // namespace vinculum
