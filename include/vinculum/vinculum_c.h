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

    C API for Vinculum Total Derivative System
*/
#ifndef VINCULUM_C_H
#define VINCULUM_C_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VinculumSystem VinculumSystem;

VinculumSystem* vinculum_system_create(void);

void vinculum_system_destroy(VinculumSystem* sys);

int vinculum_add_discipline(
    VinculumSystem* sys,
    const char* name,
    const char** input_names, const int* input_sizes, int num_inputs,
    const char** output_names, const int* output_sizes, int num_outputs);

int vinculum_connect(
    VinculumSystem* sys,
    const char* src_disc, const char* src_var,
    const char* tgt_disc, const char* tgt_var);

int vinculum_add_design_variable(
    VinculumSystem* sys,
    const char* disc, const char* var);

int vinculum_add_response(
    VinculumSystem* sys,
    const char* disc, const char* var);

int vinculum_setup(VinculumSystem* sys);

int vinculum_set_partial(
    VinculumSystem* sys,
    const char* disc, const char* out_var, const char* in_var,
    int rows, int cols,
    const int* row_indices, const int* col_indices,
    const double* values, int nnz);

int vinculum_compute_totals(
    VinculumSystem* sys,
    const char* resp_disc, const char* resp_var,
    const char* dv_disc, const char* dv_var,
    double* out_data, int* out_rows, int* out_cols);

int vinculum_compute_totals_forward(
    VinculumSystem* sys,
    const char* resp_disc, const char* resp_var,
    const char* dv_disc, const char* dv_var,
    double* out_data, int* out_rows, int* out_cols);

const char* vinculum_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* VINCULUM_C_H */
