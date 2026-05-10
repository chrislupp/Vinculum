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

    C API Implementation for Vinculum Total Derivative System
*/
#include "vinculum/vinculum_c.h"
#include "vinculum/derivative_system.h"

#include <string>
#include <utility>
#include <vector>

struct VinculumSystem {
    vinculum::System sys;
};

static thread_local std::string g_last_error;

static void set_error(const std::string& msg) {
    g_last_error = msg;
}

extern "C" {

VinculumSystem* vinculum_system_create(void) {
    return new (std::nothrow) VinculumSystem();
}

void vinculum_system_destroy(VinculumSystem* sys) {
    delete sys;
}

int vinculum_add_discipline(
    VinculumSystem* sys,
    const char* name,
    const char** input_names, const int* input_sizes, int num_inputs,
    const char** output_names, const int* output_sizes, int num_outputs) {
    try {
        std::vector<std::pair<std::string, int>> inputs;
        inputs.reserve(static_cast<size_t>(num_inputs));
        for (int i = 0; i < num_inputs; ++i) {
            inputs.emplace_back(input_names[i], input_sizes[i]);
        }

        std::vector<std::pair<std::string, int>> outputs;
        outputs.reserve(static_cast<size_t>(num_outputs));
        for (int i = 0; i < num_outputs; ++i) {
            outputs.emplace_back(output_names[i], output_sizes[i]);
        }

        sys->sys.add_discipline(name, inputs, outputs);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

int vinculum_connect(
    VinculumSystem* sys,
    const char* src_disc, const char* src_var,
    const char* tgt_disc, const char* tgt_var) {
    try {
        sys->sys.connect(src_disc, src_var, tgt_disc, tgt_var);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

int vinculum_add_design_variable(
    VinculumSystem* sys,
    const char* disc, const char* var) {
    try {
        sys->sys.add_design_variable(disc, var);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

int vinculum_add_response(
    VinculumSystem* sys,
    const char* disc, const char* var) {
    try {
        sys->sys.add_response(disc, var);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

int vinculum_setup(VinculumSystem* sys) {
    try {
        sys->sys.setup();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

int vinculum_set_partial(
    VinculumSystem* sys,
    const char* disc, const char* out_var, const char* in_var,
    int rows, int cols,
    const int* row_indices, const int* col_indices,
    const double* values, int nnz) {
    try {
        std::vector<int> ri(row_indices, row_indices + nnz);
        std::vector<int> ci(col_indices, col_indices + nnz);
        std::vector<double> vals(values, values + nnz);
        sys->sys.set_partial(disc, out_var, in_var, rows, cols, ri, ci, vals);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

int vinculum_compute_totals(
    VinculumSystem* sys,
    const char* resp_disc, const char* resp_var,
    const char* dv_disc, const char* dv_var,
    double* out_data, int* out_rows, int* out_cols) {
    try {
        auto result = sys->sys.compute_totals(
            resp_disc, resp_var, dv_disc, dv_var);

        *out_rows = static_cast<int>(result.rows());
        *out_cols = static_cast<int>(result.cols());

        if (out_data != nullptr) {
            // Eigen stores column-major; copy as column-major
            for (int c = 0; c < result.cols(); ++c) {
                for (int r = 0; r < result.rows(); ++r) {
                    out_data[c * result.rows() + r] = result(r, c);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

int vinculum_compute_totals_forward(
    VinculumSystem* sys,
    const char* resp_disc, const char* resp_var,
    const char* dv_disc, const char* dv_var,
    double* out_data, int* out_rows, int* out_cols) {
    try {
        auto result = sys->sys.compute_totals_forward(
            resp_disc, resp_var, dv_disc, dv_var);

        *out_rows = static_cast<int>(result.rows());
        *out_cols = static_cast<int>(result.cols());

        if (out_data != nullptr) {
            for (int c = 0; c < result.cols(); ++c) {
                for (int r = 0; r < result.rows(); ++r) {
                    out_data[c * result.rows() + r] = result(r, c);
                }
            }
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 1;
    }
}

const char* vinculum_last_error(void) {
    return g_last_error.c_str();
}

}  // extern "C"
