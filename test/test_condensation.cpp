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

    Unit Tests for Graph Condensation and Super-Node Coupling
*/
#include "vinculum/condensation.h"

#include <algorithm>
#include <set>

#include <gtest/gtest.h>

using namespace vinculum;

TEST(CondensationTest, MixedGraph) {
    // A(0) -> B(1) <-> C(2) -> D(3)
    // SCC: {A}, {B,C}, {D}
    // Condensed: {A} -> {B,C} -> {D}
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 2},
        {1, 0, 2, 0, 3, 5},
        {2, 0, 1, 1, 6, 4},
        {2, 1, 3, 0, 7, 8},
    };
    Graph g;
    g.build(4, conns);

    SccComputer scc;
    std::vector<bool> self_loops = {false, false, false, false};
    scc.compute(g.adjacency(), self_loops);

    CondensedGraph cg;
    cg.build(g, scc);

    EXPECT_EQ(cg.num_super_nodes(), 3u);

    // Find the coupled super-node
    size_t coupled_sn = 0;
    for (size_t i = 0; i < cg.num_super_nodes(); ++i) {
        if (cg.is_coupled(i)) {
            coupled_sn = i;
            break;
        }
    }
    auto coupled_discs = cg.super_node(coupled_sn);
    std::set<size_t> coupled_set(coupled_discs.begin(),
                                 coupled_discs.end());
    EXPECT_TRUE(coupled_set.count(1) != 0);
    EXPECT_TRUE(coupled_set.count(2) != 0);
}

TEST(CondensationTest, TopoOrderValid) {
    // A(0) -> B(1) -> C(2)
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 2},
        {1, 0, 2, 0, 3, 5},
    };
    Graph g;
    g.build(3, conns);

    SccComputer scc;
    std::vector<bool> self_loops = {false, false, false};
    scc.compute(g.adjacency(), self_loops);

    CondensedGraph cg;
    cg.build(g, scc);

    // Reverse topo: sinks first
    const auto& rev = cg.reverse_topo_order();
    EXPECT_EQ(rev.size(), 3u);

    // Build position map
    std::unordered_map<size_t, size_t> pos;
    for (size_t i = 0; i < rev.size(); ++i) {
        pos[rev[i]] = i;
    }

    // For each edge u->v in condensed graph, v should appear
    // before u in reverse topo (i.e., pos[v] < pos[u])
    for (size_t u = 0; u < cg.num_super_nodes(); ++u) {
        for (size_t v : cg.adjacency()[u]) {
            EXPECT_LT(pos[v], pos[u])
                << "Edge " << u << " -> " << v
                << " violates reverse topo order";
        }
    }
}

TEST(CondensationTest, NoCoupling) {
    // All feed-forward: A -> B -> C
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 2},
        {1, 0, 2, 0, 3, 5},
    };
    Graph g;
    g.build(3, conns);

    SccComputer scc;
    std::vector<bool> self_loops = {false, false, false};
    scc.compute(g.adjacency(), self_loops);

    CondensedGraph cg;
    cg.build(g, scc);

    for (size_t i = 0; i < cg.num_super_nodes(); ++i) {
        EXPECT_FALSE(cg.is_coupled(i));
        EXPECT_EQ(cg.super_node(i).size(), 1u);
    }
}

TEST(CondensationTest, SelfLoopCoupled) {
    // Single node with self-loop
    std::vector<ConnectionInfo> conns = {
        {0, 0, 0, 1, 0, 1},
    };
    Graph g;
    g.build(1, conns);

    SccComputer scc;
    std::vector<bool> self_loops = {true};
    scc.compute(g.adjacency(), self_loops);

    CondensedGraph cg;
    cg.build(g, scc);

    EXPECT_EQ(cg.num_super_nodes(), 1u);
    EXPECT_TRUE(cg.is_coupled(0));
}
