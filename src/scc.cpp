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

    Strongly Connected Components Implementation Using Tarjan's Algorithm
*/
#include "vinculum/scc.h"

#include <algorithm>

namespace vinculum {

void SccComputer::compute(const std::vector<std::vector<size_t>>& adj,
                          const std::vector<bool>& self_loops) {
    adj_ = &adj;
    self_loops_ = &self_loops;
    size_t n = adj.size();

    index_of_.assign(n, -1);
    lowlink_.assign(n, -1);
    on_stack_.assign(n, false);
    stack_.clear();
    current_index_ = 0;
    components_.clear();

    for (size_t v = 0; v < n; ++v) {
        if (index_of_[v] < 0) {
            strongconnect(v);
        }
    }

    // Tarjan's produces components in reverse topological order.
    // Reverse so that components_[0] has no dependencies.
    std::reverse(components_.begin(), components_.end());

    // Build node-to-component map
    node_to_component_.resize(n);
    for (size_t c = 0; c < components_.size(); ++c) {
        for (size_t node : components_[c]) {
            node_to_component_[node] = c;
        }
    }

    // Clean up working state
    adj_ = nullptr;
    self_loops_ = nullptr;
}

void SccComputer::strongconnect(size_t v) {
    index_of_[v] = current_index_;
    lowlink_[v] = current_index_;
    ++current_index_;
    stack_.push_back(v);
    on_stack_[v] = true;

    for (size_t w : (*adj_)[v]) {
        if (index_of_[w] < 0) {
            strongconnect(w);
            lowlink_[v] = std::min(lowlink_[v], lowlink_[w]);
        } else if (on_stack_[w]) {
            lowlink_[v] = std::min(lowlink_[v], index_of_[w]);
        }
    }

    if (lowlink_[v] == index_of_[v]) {
        std::vector<size_t> component;
        size_t w = 0;
        do {
            w = stack_.back();
            stack_.pop_back();
            on_stack_[w] = false;
            component.push_back(w);
        } while (w != v);

        // Sort for deterministic ordering
        std::sort(component.begin(), component.end());
        components_.push_back(std::move(component));
    }
}

const std::vector<std::vector<size_t>>& SccComputer::components() const {
    return components_;
}

size_t SccComputer::component_of(size_t node) const {
    return node_to_component_[node];
}

size_t SccComputer::num_components() const {
    return components_.size();
}

}  // namespace vinculum
