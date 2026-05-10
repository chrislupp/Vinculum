use std::os::raw::{c_char, c_double, c_int};

#[repr(C)]
pub struct VinculumSystem {
    _private: [u8; 0],
}

extern "C" {
    pub fn vinculum_system_create() -> *mut VinculumSystem;
    pub fn vinculum_system_destroy(sys: *mut VinculumSystem);

    pub fn vinculum_add_discipline(
        sys: *mut VinculumSystem,
        name: *const c_char,
        input_names: *const *const c_char,
        input_sizes: *const c_int,
        num_inputs: c_int,
        output_names: *const *const c_char,
        output_sizes: *const c_int,
        num_outputs: c_int,
    ) -> c_int;

    pub fn vinculum_connect(
        sys: *mut VinculumSystem,
        src_disc: *const c_char,
        src_var: *const c_char,
        tgt_disc: *const c_char,
        tgt_var: *const c_char,
    ) -> c_int;

    pub fn vinculum_add_design_variable(
        sys: *mut VinculumSystem,
        disc: *const c_char,
        var: *const c_char,
    ) -> c_int;

    pub fn vinculum_add_response(
        sys: *mut VinculumSystem,
        disc: *const c_char,
        var: *const c_char,
    ) -> c_int;

    pub fn vinculum_setup(sys: *mut VinculumSystem) -> c_int;

    pub fn vinculum_set_partial(
        sys: *mut VinculumSystem,
        disc: *const c_char,
        out_var: *const c_char,
        in_var: *const c_char,
        rows: c_int,
        cols: c_int,
        row_indices: *const c_int,
        col_indices: *const c_int,
        values: *const c_double,
        nnz: c_int,
    ) -> c_int;

    pub fn vinculum_compute_totals(
        sys: *mut VinculumSystem,
        resp_disc: *const c_char,
        resp_var: *const c_char,
        dv_disc: *const c_char,
        dv_var: *const c_char,
        out_data: *mut c_double,
        out_rows: *mut c_int,
        out_cols: *mut c_int,
    ) -> c_int;

    pub fn vinculum_compute_totals_forward(
        sys: *mut VinculumSystem,
        resp_disc: *const c_char,
        resp_var: *const c_char,
        dv_disc: *const c_char,
        dv_var: *const c_char,
        out_data: *mut c_double,
        out_rows: *mut c_int,
        out_cols: *mut c_int,
    ) -> c_int;

    pub fn vinculum_last_error() -> *const c_char;
}
