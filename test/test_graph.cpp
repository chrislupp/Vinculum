/*
    Project Vinculum
    Version 0.1.0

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

    Unit Tests for Graph Construction and Adjacency Lists
*/
#include "vinculum/graph.h"

#include <algorithm>

#include <gtest/gtest.h>

using namespace vinculum;

TEST(GraphTest, LinearChain) {
    // A(0) -> B(1) -> C(2)
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 3},  // A.out -> B.in
        {1, 0, 2, 0, 4, 6},  // B.out -> C.in
    };
    Graph g;
    g.build(3, conns);

    EXPECT_EQ(g.num_nodes(), 3u);
    EXPECT_EQ(g.adjacency()[0], std::vector<size_t>({1}));
    EXPECT_EQ(g.adjacency()[1], std::vector<size_t>({2}));
    EXPECT_TRUE(g.adjacency()[2].empty());
    EXPECT_TRUE(g.reverse_adjacency()[0].empty());
    EXPECT_EQ(g.reverse_adjacency()[1], std::vector<size_t>({0}));
    EXPECT_EQ(g.reverse_adjacency()[2], std::vector<size_t>({1}));
}

TEST(GraphTest, Diamond) {
    // A(0) -> B(1), A(0) -> C(2), B(1) -> D(3), C(2) -> D(3)
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 2},
        {0, 1, 2, 0, 1, 4},
        {1, 0, 3, 0, 3, 6},
        {2, 0, 3, 1, 5, 7},
    };
    Graph g;
    g.build(4, conns);

    EXPECT_EQ(g.num_nodes(), 4u);
    auto a_succ = g.adjacency()[0];
    std::sort(a_succ.begin(), a_succ.end());
    EXPECT_EQ(a_succ, std::vector<size_t>({1, 2}));

    auto d_pred = g.reverse_adjacency()[3];
    std::sort(d_pred.begin(), d_pred.end());
    EXPECT_EQ(d_pred, std::vector<size_t>({1, 2}));
}

TEST(GraphTest, SelfLoop) {
    // A(0) -> A(0)
    std::vector<ConnectionInfo> conns = {
        {0, 0, 0, 1, 0, 1},
    };
    Graph g;
    g.build(1, conns);

    EXPECT_TRUE(g.has_self_loop(0));
}

TEST(GraphTest, NoSelfLoop) {
    std::vector<ConnectionInfo> conns = {
        {0, 0, 1, 0, 0, 2},
    };
    Graph g;
    g.build(2, conns);

    EXPECT_FALSE(g.has_self_loop(0));
    EXPECT_FALSE(g.has_self_loop(1));
}

TEST(GraphTest, EmptyGraph) {
    Graph g;
    g.build(3, {});

    EXPECT_EQ(g.num_nodes(), 3u);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(g.adjacency()[i].empty());
        EXPECT_TRUE(g.reverse_adjacency()[i].empty());
    }
}
