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

    Unit Tests for Strongly Connected Component Detection
*/
#include "vinculum/scc.h"

#include <algorithm>
#include <set>

#include <gtest/gtest.h>

using namespace vinculum;

TEST(SccTest, LinearChain) {
    // A(0) -> B(1) -> C(2): no cycles, 3 SCCs
    std::vector<std::vector<size_t>> adj = {{1}, {2}, {}};
    std::vector<bool> self_loops = {false, false, false};

    SccComputer scc;
    scc.compute(adj, self_loops);

    EXPECT_EQ(scc.num_components(), 3u);
    // Each component has exactly one node
    for (size_t c = 0; c < scc.num_components(); ++c) {
        EXPECT_EQ(scc.components()[c].size(), 1u);
    }
    // Different components for each node
    EXPECT_NE(scc.component_of(0), scc.component_of(1));
    EXPECT_NE(scc.component_of(1), scc.component_of(2));
}

TEST(SccTest, SimpleCycle) {
    // A(0) -> B(1) -> A(0)
    std::vector<std::vector<size_t>> adj = {{1}, {0}};
    std::vector<bool> self_loops = {false, false};

    SccComputer scc;
    scc.compute(adj, self_loops);

    EXPECT_EQ(scc.num_components(), 1u);
    auto comp = scc.components()[0];
    std::sort(comp.begin(), comp.end());
    EXPECT_EQ(comp, std::vector<size_t>({0, 1}));
}

TEST(SccTest, MixedGraph) {
    // A(0) -> B(1) <-> C(2) -> D(3)
    std::vector<std::vector<size_t>> adj = {
        {1}, {2}, {1, 3}, {}};
    std::vector<bool> self_loops = {false, false, false, false};

    SccComputer scc;
    scc.compute(adj, self_loops);

    EXPECT_EQ(scc.num_components(), 3u);

    // B and C should be in the same component
    EXPECT_EQ(scc.component_of(1), scc.component_of(2));
    // A and D in different components
    EXPECT_NE(scc.component_of(0), scc.component_of(1));
    EXPECT_NE(scc.component_of(3), scc.component_of(1));
}

TEST(SccTest, SelfLoop) {
    // Single node with self-loop: treated as coupled
    std::vector<std::vector<size_t>> adj = {{0}};
    std::vector<bool> self_loops = {true};

    SccComputer scc;
    scc.compute(adj, self_loops);

    EXPECT_EQ(scc.num_components(), 1u);
    EXPECT_EQ(scc.components()[0].size(), 1u);
    EXPECT_EQ(scc.components()[0][0], 0u);
}

TEST(SccTest, DisconnectedComponents) {
    // A(0) -> B(1), C(2) -> D(3) -- two separate chains
    std::vector<std::vector<size_t>> adj = {{1}, {}, {3}, {}};
    std::vector<bool> self_loops = {false, false, false, false};

    SccComputer scc;
    scc.compute(adj, self_loops);

    EXPECT_EQ(scc.num_components(), 4u);
}

TEST(SccTest, ThreeNodeCycle) {
    // A(0) -> B(1) -> C(2) -> A(0)
    std::vector<std::vector<size_t>> adj = {{1}, {2}, {0}};
    std::vector<bool> self_loops = {false, false, false};

    SccComputer scc;
    scc.compute(adj, self_loops);

    EXPECT_EQ(scc.num_components(), 1u);
    auto comp = scc.components()[0];
    std::sort(comp.begin(), comp.end());
    EXPECT_EQ(comp, std::vector<size_t>({0, 1, 2}));
}
