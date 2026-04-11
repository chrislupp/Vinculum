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

    Unit Tests for Relevant Super-Node Computation
*/
#include "vinculum/relevance.h"

#include <gtest/gtest.h>

using namespace vinculum;

namespace {

// Helper: build a simple chain condensed graph
// Nodes 0 -> 1 -> 2 -> 3, all feed-forward
struct ChainFixture {
    Graph graph;
    SccComputer scc;
    CondensedGraph condensed;

    ChainFixture() {
        std::vector<ConnectionInfo> conns = {
            {0, 0, 1, 0, 0, 4},
            {1, 0, 2, 0, 5, 8},
            {2, 0, 3, 0, 9, 12},
        };
        graph.build(4, conns);
        std::vector<bool> sl = {false, false, false, false};
        scc.compute(graph.adjacency(), sl);
        condensed.build(graph, scc);
    }
};

}  // namespace

TEST(RelevanceTest, FullChainRelevant) {
    ChainFixture f;
    // Source at node 0, target at node 3: all should be relevant
    size_t sn0 = f.scc.component_of(0);
    size_t sn3 = f.scc.component_of(3);

    auto rel = compute_relevant(f.condensed, {sn0}, {sn3});
    EXPECT_EQ(rel.size(), 4u);
}

TEST(RelevanceTest, PartialRelevance) {
    ChainFixture f;
    // Source at node 0, target at node 1: only 0 and 1 relevant
    size_t sn0 = f.scc.component_of(0);
    size_t sn1 = f.scc.component_of(1);

    auto rel = compute_relevant(f.condensed, {sn0}, {sn1});
    EXPECT_EQ(rel.size(), 2u);
    EXPECT_TRUE(rel.count(sn0) != 0);
    EXPECT_TRUE(rel.count(sn1) != 0);
}

TEST(RelevanceTest, DisconnectedIrrelevant) {
    // A(0) -> B(1), C(2) -> D(3) -- two separate chains
    Graph g;
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 2},
        {2, 0, 3, 0, 4, 6},
    };
    g.build(4, conns);
    SccComputer scc;
    std::vector<bool> sl = {false, false, false, false};
    scc.compute(g.adjacency(), sl);
    CondensedGraph cg;
    cg.build(g, scc);

    // Source at A, target at B: C and D should be pruned
    size_t sn_a = scc.component_of(0);
    size_t sn_b = scc.component_of(1);
    size_t sn_c = scc.component_of(2);
    size_t sn_d = scc.component_of(3);

    auto rel = compute_relevant(cg, {sn_a}, {sn_b});
    EXPECT_EQ(rel.size(), 2u);
    EXPECT_TRUE(rel.count(sn_c) == 0);
    EXPECT_TRUE(rel.count(sn_d) == 0);
}

TEST(RelevanceTest, DiamondAllRelevant) {
    // A(0) -> B(1), A(0) -> C(2), B(1) -> D(3), C(2) -> D(3)
    Graph g;
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 2},
        {0, 1, 2, 0, 1, 4},
        {1, 0, 3, 0, 3, 6},
        {2, 0, 3, 1, 5, 7},
    };
    g.build(4, conns);
    SccComputer scc;
    std::vector<bool> sl = {false, false, false, false};
    scc.compute(g.adjacency(), sl);
    CondensedGraph cg;
    cg.build(g, scc);

    size_t sn_a = scc.component_of(0);
    size_t sn_d = scc.component_of(3);

    auto rel = compute_relevant(cg, {sn_a}, {sn_d});
    EXPECT_EQ(rel.size(), 4u);
}
