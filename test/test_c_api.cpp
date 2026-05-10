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

    Unit Tests for the C API Wrapper
*/
#include "vinculum/vinculum_c.h"

#include <cmath>
#include <gtest/gtest.h>

TEST(CApi, CreateDestroy) {
    VinculumSystem* sys = vinculum_system_create();
    ASSERT_NE(sys, nullptr);
    vinculum_system_destroy(sys);
}

TEST(CApi, FeedForwardScalar) {
    VinculumSystem* sys = vinculum_system_create();

    // D1: x(1) -> y(1), D2: y(1) -> f(1)
    const char* d1_in[] = {"x"};
    int d1_in_sz[] = {1};
    const char* d1_out[] = {"y"};
    int d1_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "D1",
        d1_in, d1_in_sz, 1, d1_out, d1_out_sz, 1), 0);

    const char* d2_in[] = {"y"};
    int d2_in_sz[] = {1};
    const char* d2_out[] = {"f"};
    int d2_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "D2",
        d2_in, d2_in_sz, 1, d2_out, d2_out_sz, 1), 0);

    ASSERT_EQ(vinculum_connect(sys, "D1", "y", "D2", "y"), 0);
    ASSERT_EQ(vinculum_add_design_variable(sys, "D1", "x"), 0);
    ASSERT_EQ(vinculum_add_response(sys, "D2", "f"), 0);
    ASSERT_EQ(vinculum_setup(sys), 0);

    // dy/dx = 3.0
    int ri0[] = {0};
    int ci0[] = {0};
    double v0[] = {3.0};
    ASSERT_EQ(vinculum_set_partial(sys, "D1", "y", "x",
        1, 1, ri0, ci0, v0, 1), 0);

    // df/dy = 2.0
    int ri1[] = {0};
    int ci1[] = {0};
    double v1[] = {2.0};
    ASSERT_EQ(vinculum_set_partial(sys, "D2", "f", "y",
        1, 1, ri1, ci1, v1, 1), 0);

    // df/dx = df/dy * dy/dx = 6.0
    double data = 0.0;
    int rows = 0, cols = 0;
    ASSERT_EQ(vinculum_compute_totals(sys, "D2", "f", "D1", "x",
        &data, &rows, &cols), 0);

    EXPECT_EQ(rows, 1);
    EXPECT_EQ(cols, 1);
    EXPECT_NEAR(data, 6.0, 1e-12);

    vinculum_system_destroy(sys);
}

TEST(CApi, FeedForwardScalarForward) {
    VinculumSystem* sys = vinculum_system_create();

    const char* d1_in[] = {"x"};
    int d1_in_sz[] = {1};
    const char* d1_out[] = {"y"};
    int d1_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "D1",
        d1_in, d1_in_sz, 1, d1_out, d1_out_sz, 1), 0);

    const char* d2_in[] = {"y"};
    int d2_in_sz[] = {1};
    const char* d2_out[] = {"f"};
    int d2_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "D2",
        d2_in, d2_in_sz, 1, d2_out, d2_out_sz, 1), 0);

    ASSERT_EQ(vinculum_connect(sys, "D1", "y", "D2", "y"), 0);
    ASSERT_EQ(vinculum_add_design_variable(sys, "D1", "x"), 0);
    ASSERT_EQ(vinculum_add_response(sys, "D2", "f"), 0);
    ASSERT_EQ(vinculum_setup(sys), 0);

    int ri[] = {0};
    int ci[] = {0};
    double v_dy[] = {3.0};
    ASSERT_EQ(vinculum_set_partial(sys, "D1", "y", "x",
        1, 1, ri, ci, v_dy, 1), 0);

    double v_df[] = {2.0};
    ASSERT_EQ(vinculum_set_partial(sys, "D2", "f", "y",
        1, 1, ri, ci, v_df, 1), 0);

    double data = 0.0;
    int rows = 0, cols = 0;
    ASSERT_EQ(vinculum_compute_totals_forward(sys, "D2", "f", "D1", "x",
        &data, &rows, &cols), 0);

    EXPECT_EQ(rows, 1);
    EXPECT_EQ(cols, 1);
    EXPECT_NEAR(data, 6.0, 1e-12);

    vinculum_system_destroy(sys);
}

TEST(CApi, CoupledSellar) {
    VinculumSystem* sys = vinculum_system_create();

    // D1: (x, y2) -> y1
    const char* d1_in[] = {"x", "y2"};
    int d1_in_sz[] = {1, 1};
    const char* d1_out[] = {"y1"};
    int d1_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "D1",
        d1_in, d1_in_sz, 2, d1_out, d1_out_sz, 1), 0);

    // D2: (y1) -> y2
    const char* d2_in[] = {"y1"};
    int d2_in_sz[] = {1};
    const char* d2_out[] = {"y2"};
    int d2_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "D2",
        d2_in, d2_in_sz, 1, d2_out, d2_out_sz, 1), 0);

    // Obj: (y1, y2) -> f
    const char* obj_in[] = {"y1", "y2"};
    int obj_in_sz[] = {1, 1};
    const char* obj_out[] = {"f"};
    int obj_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "Obj",
        obj_in, obj_in_sz, 2, obj_out, obj_out_sz, 1), 0);

    ASSERT_EQ(vinculum_connect(sys, "D1", "y1", "D2", "y1"), 0);
    ASSERT_EQ(vinculum_connect(sys, "D2", "y2", "D1", "y2"), 0);
    ASSERT_EQ(vinculum_connect(sys, "D1", "y1", "Obj", "y1"), 0);
    ASSERT_EQ(vinculum_connect(sys, "D2", "y2", "Obj", "y2"), 0);

    ASSERT_EQ(vinculum_add_design_variable(sys, "D1", "x"), 0);
    ASSERT_EQ(vinculum_add_response(sys, "Obj", "f"), 0);
    ASSERT_EQ(vinculum_setup(sys), 0);

    int ri[] = {0};
    int ci[] = {0};

    double v_y1_x[] = {1.0};
    ASSERT_EQ(vinculum_set_partial(sys, "D1", "y1", "x",
        1, 1, ri, ci, v_y1_x, 1), 0);

    double v_y1_y2[] = {0.5};
    ASSERT_EQ(vinculum_set_partial(sys, "D1", "y1", "y2",
        1, 1, ri, ci, v_y1_y2, 1), 0);

    double v_y2_y1[] = {0.3};
    ASSERT_EQ(vinculum_set_partial(sys, "D2", "y2", "y1",
        1, 1, ri, ci, v_y2_y1, 1), 0);

    double v_f_y1[] = {1.0};
    ASSERT_EQ(vinculum_set_partial(sys, "Obj", "f", "y1",
        1, 1, ri, ci, v_f_y1, 1), 0);

    double v_f_y2[] = {1.0};
    ASSERT_EQ(vinculum_set_partial(sys, "Obj", "f", "y2",
        1, 1, ri, ci, v_f_y2, 1), 0);

    double data = 0.0;
    int rows = 0, cols = 0;
    ASSERT_EQ(vinculum_compute_totals(sys, "Obj", "f", "D1", "x",
        &data, &rows, &cols), 0);

    double expected = 1.3 / 0.85;
    EXPECT_NEAR(data, expected, 1e-12);

    vinculum_system_destroy(sys);
}

TEST(CApi, SizeQueryWithNullBuffer) {
    VinculumSystem* sys = vinculum_system_create();

    const char* d1_in[] = {"x"};
    int d1_in_sz[] = {2};
    const char* d1_out[] = {"y"};
    int d1_out_sz[] = {3};
    ASSERT_EQ(vinculum_add_discipline(sys, "D1",
        d1_in, d1_in_sz, 1, d1_out, d1_out_sz, 1), 0);

    const char* d2_in[] = {"y"};
    int d2_in_sz[] = {3};
    const char* d2_out[] = {"f"};
    int d2_out_sz[] = {1};
    ASSERT_EQ(vinculum_add_discipline(sys, "D2",
        d2_in, d2_in_sz, 1, d2_out, d2_out_sz, 1), 0);

    ASSERT_EQ(vinculum_connect(sys, "D1", "y", "D2", "y"), 0);
    ASSERT_EQ(vinculum_add_design_variable(sys, "D1", "x"), 0);
    ASSERT_EQ(vinculum_add_response(sys, "D2", "f"), 0);
    ASSERT_EQ(vinculum_setup(sys), 0);

    // dy/dx: 3x2
    int dy_ri[] = {0, 0, 1, 1, 2, 2};
    int dy_ci[] = {0, 1, 0, 1, 0, 1};
    double dy_v[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    ASSERT_EQ(vinculum_set_partial(sys, "D1", "y", "x",
        3, 2, dy_ri, dy_ci, dy_v, 6), 0);

    // df/dy: 1x3
    int df_ri[] = {0, 0, 0};
    int df_ci[] = {0, 1, 2};
    double df_v[] = {1.0, 0.5, 0.25};
    ASSERT_EQ(vinculum_set_partial(sys, "D2", "f", "y",
        1, 3, df_ri, df_ci, df_v, 3), 0);

    // Query sizes with null buffer
    int rows = 0, cols = 0;
    ASSERT_EQ(vinculum_compute_totals(sys, "D2", "f", "D1", "x",
        nullptr, &rows, &cols), 0);
    EXPECT_EQ(rows, 1);
    EXPECT_EQ(cols, 2);

    // Now compute with allocated buffer
    double data[2] = {0.0, 0.0};
    ASSERT_EQ(vinculum_compute_totals(sys, "D2", "f", "D1", "x",
        data, &rows, &cols), 0);

    // df/dx = df/dy * dy/dx = [1, 0.5, 0.25] * [[1,2],[3,4],[5,6]]
    //       = [1+1.5+1.25, 2+2+1.5] = [3.75, 5.5]
    EXPECT_NEAR(data[0], 3.75, 1e-12);  // col-major: (0,0)
    EXPECT_NEAR(data[1], 5.5, 1e-12);   // col-major: (0,1)

    vinculum_system_destroy(sys);
}
