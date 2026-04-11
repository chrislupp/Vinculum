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

    Bidirectional BFS for Relevant Super-Node Computation
*/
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
