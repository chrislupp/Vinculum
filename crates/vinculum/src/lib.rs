mod ffi;

use std::ffi::CString;
use std::fmt;
use std::os::raw::c_int;

use ndarray::Array2;

#[derive(Debug)]
pub struct VinculumError(String);

impl fmt::Display for VinculumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for VinculumError {}

fn last_error() -> String {
    unsafe {
        let ptr = ffi::vinculum_last_error();
        if ptr.is_null() {
            "unknown error".to_string()
        } else {
            std::ffi::CStr::from_ptr(ptr)
                .to_string_lossy()
                .into_owned()
        }
    }
}

fn check(rc: c_int) -> Result<(), VinculumError> {
    if rc == 0 {
        Ok(())
    } else {
        Err(VinculumError(last_error()))
    }
}

pub struct DenseMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl DenseMatrix {
    pub fn to_ndarray(&self) -> Array2<f64> {
        Array2::from_shape_fn((self.rows, self.cols), |(r, c)| {
            self.data[c * self.rows + r]
        })
    }
}

pub struct System {
    ptr: *mut ffi::VinculumSystem,
}

impl System {
    pub fn new() -> Self {
        let ptr = unsafe { ffi::vinculum_system_create() };
        assert!(!ptr.is_null(), "failed to allocate VinculumSystem");
        Self { ptr }
    }

    pub fn add_discipline(
        &mut self,
        name: &str,
        inputs: &[(&str, i32)],
        outputs: &[(&str, i32)],
    ) -> Result<(), VinculumError> {
        let c_name = CString::new(name).unwrap();

        let c_in_names: Vec<CString> = inputs.iter().map(|(n, _)| CString::new(*n).unwrap()).collect();
        let c_in_ptrs: Vec<*const i8> = c_in_names.iter().map(|s| s.as_ptr()).collect();
        let in_sizes: Vec<c_int> = inputs.iter().map(|(_, s)| *s as c_int).collect();

        let c_out_names: Vec<CString> = outputs.iter().map(|(n, _)| CString::new(*n).unwrap()).collect();
        let c_out_ptrs: Vec<*const i8> = c_out_names.iter().map(|s| s.as_ptr()).collect();
        let out_sizes: Vec<c_int> = outputs.iter().map(|(_, s)| *s as c_int).collect();

        check(unsafe {
            ffi::vinculum_add_discipline(
                self.ptr,
                c_name.as_ptr(),
                c_in_ptrs.as_ptr(),
                in_sizes.as_ptr(),
                inputs.len() as c_int,
                c_out_ptrs.as_ptr(),
                out_sizes.as_ptr(),
                outputs.len() as c_int,
            )
        })
    }

    pub fn connect(
        &mut self,
        src_disc: &str,
        src_var: &str,
        tgt_disc: &str,
        tgt_var: &str,
    ) -> Result<(), VinculumError> {
        let c_sd = CString::new(src_disc).unwrap();
        let c_sv = CString::new(src_var).unwrap();
        let c_td = CString::new(tgt_disc).unwrap();
        let c_tv = CString::new(tgt_var).unwrap();
        check(unsafe {
            ffi::vinculum_connect(
                self.ptr,
                c_sd.as_ptr(),
                c_sv.as_ptr(),
                c_td.as_ptr(),
                c_tv.as_ptr(),
            )
        })
    }

    pub fn add_design_variable(&mut self, disc: &str, var: &str) -> Result<(), VinculumError> {
        let c_d = CString::new(disc).unwrap();
        let c_v = CString::new(var).unwrap();
        check(unsafe {
            ffi::vinculum_add_design_variable(self.ptr, c_d.as_ptr(), c_v.as_ptr())
        })
    }

    pub fn add_response(&mut self, disc: &str, var: &str) -> Result<(), VinculumError> {
        let c_d = CString::new(disc).unwrap();
        let c_v = CString::new(var).unwrap();
        check(unsafe {
            ffi::vinculum_add_response(self.ptr, c_d.as_ptr(), c_v.as_ptr())
        })
    }

    pub fn setup(&mut self) -> Result<(), VinculumError> {
        check(unsafe { ffi::vinculum_setup(self.ptr) })
    }

    pub fn set_partial_sparse(
        &mut self,
        disc: &str,
        out_var: &str,
        in_var: &str,
        rows: i32,
        cols: i32,
        row_indices: &[i32],
        col_indices: &[i32],
        values: &[f64],
    ) -> Result<(), VinculumError> {
        let c_d = CString::new(disc).unwrap();
        let c_o = CString::new(out_var).unwrap();
        let c_i = CString::new(in_var).unwrap();
        check(unsafe {
            ffi::vinculum_set_partial(
                self.ptr,
                c_d.as_ptr(),
                c_o.as_ptr(),
                c_i.as_ptr(),
                rows as c_int,
                cols as c_int,
                row_indices.as_ptr(),
                col_indices.as_ptr(),
                values.as_ptr(),
                values.len() as c_int,
            )
        })
    }

    pub fn set_partial_dense(
        &mut self,
        disc: &str,
        out_var: &str,
        in_var: &str,
        rows: usize,
        cols: usize,
        data: &[f64],
    ) -> Result<(), VinculumError> {
        let mut ri = Vec::new();
        let mut ci = Vec::new();
        let mut vals = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let v = data[r * cols + c];
                if v != 0.0 {
                    ri.push(r as i32);
                    ci.push(c as i32);
                    vals.push(v);
                }
            }
        }
        self.set_partial_sparse(disc, out_var, in_var, rows as i32, cols as i32, &ri, &ci, &vals)
    }

    pub fn compute_totals(
        &mut self,
        resp_disc: &str,
        resp_var: &str,
        dv_disc: &str,
        dv_var: &str,
    ) -> Result<DenseMatrix, VinculumError> {
        let c_rd = CString::new(resp_disc).unwrap();
        let c_rv = CString::new(resp_var).unwrap();
        let c_dd = CString::new(dv_disc).unwrap();
        let c_dv = CString::new(dv_var).unwrap();

        let mut rows: c_int = 0;
        let mut cols: c_int = 0;

        check(unsafe {
            ffi::vinculum_compute_totals(
                self.ptr,
                c_rd.as_ptr(),
                c_rv.as_ptr(),
                c_dd.as_ptr(),
                c_dv.as_ptr(),
                std::ptr::null_mut(),
                &mut rows,
                &mut cols,
            )
        })?;

        let mut data = vec![0.0f64; (rows as usize) * (cols as usize)];
        check(unsafe {
            ffi::vinculum_compute_totals(
                self.ptr,
                c_rd.as_ptr(),
                c_rv.as_ptr(),
                c_dd.as_ptr(),
                c_dv.as_ptr(),
                data.as_mut_ptr(),
                &mut rows,
                &mut cols,
            )
        })?;

        Ok(DenseMatrix {
            rows: rows as usize,
            cols: cols as usize,
            data,
        })
    }

    pub fn compute_totals_forward(
        &mut self,
        resp_disc: &str,
        resp_var: &str,
        dv_disc: &str,
        dv_var: &str,
    ) -> Result<DenseMatrix, VinculumError> {
        let c_rd = CString::new(resp_disc).unwrap();
        let c_rv = CString::new(resp_var).unwrap();
        let c_dd = CString::new(dv_disc).unwrap();
        let c_dv = CString::new(dv_var).unwrap();

        let mut rows: c_int = 0;
        let mut cols: c_int = 0;

        check(unsafe {
            ffi::vinculum_compute_totals_forward(
                self.ptr,
                c_rd.as_ptr(),
                c_rv.as_ptr(),
                c_dd.as_ptr(),
                c_dv.as_ptr(),
                std::ptr::null_mut(),
                &mut rows,
                &mut cols,
            )
        })?;

        let mut data = vec![0.0f64; (rows as usize) * (cols as usize)];
        check(unsafe {
            ffi::vinculum_compute_totals_forward(
                self.ptr,
                c_rd.as_ptr(),
                c_rv.as_ptr(),
                c_dd.as_ptr(),
                c_dv.as_ptr(),
                data.as_mut_ptr(),
                &mut rows,
                &mut cols,
            )
        })?;

        Ok(DenseMatrix {
            rows: rows as usize,
            cols: cols as usize,
            data,
        })
    }
}

impl Drop for System {
    fn drop(&mut self) {
        unsafe {
            ffi::vinculum_system_destroy(self.ptr);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedforward_scalar() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 1)], &[("y", 1)]).unwrap();
        sys.add_discipline("D2", &[("y", 1)], &[("f", 1)]).unwrap();
        sys.connect("D1", "y", "D2", "y").unwrap();
        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("D2", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_sparse("D1", "y", "x", 1, 1, &[0], &[0], &[3.0]).unwrap();
        sys.set_partial_sparse("D2", "f", "y", 1, 1, &[0], &[0], &[2.0]).unwrap();

        let result = sys.compute_totals("D2", "f", "D1", "x").unwrap();
        assert_eq!(result.rows, 1);
        assert_eq!(result.cols, 1);
        assert!((result.data[0] - 6.0).abs() < 1e-12);

        let arr = result.to_ndarray();
        assert!((arr[[0, 0]] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn feedforward_vector() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 2)], &[("y", 3)]).unwrap();
        sys.add_discipline("D2", &[("y", 3)], &[("f", 1)]).unwrap();
        sys.connect("D1", "y", "D2", "y").unwrap();
        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("D2", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_dense("D1", "y", "x", 3, 2, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .unwrap();
        sys.set_partial_dense("D2", "f", "y", 1, 3, &[1.0, 0.5, 0.25])
            .unwrap();

        let result = sys.compute_totals("D2", "f", "D1", "x").unwrap();
        let arr = result.to_ndarray();
        assert!((arr[[0, 0]] - 3.75).abs() < 1e-12);
        assert!((arr[[0, 1]] - 5.5).abs() < 1e-12);
    }

    #[test]
    fn coupled_sellar() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 1), ("y2", 1)], &[("y1", 1)]).unwrap();
        sys.add_discipline("D2", &[("y1", 1)], &[("y2", 1)]).unwrap();
        sys.add_discipline("Obj", &[("y1", 1), ("y2", 1)], &[("f", 1)]).unwrap();

        sys.connect("D1", "y1", "D2", "y1").unwrap();
        sys.connect("D2", "y2", "D1", "y2").unwrap();
        sys.connect("D1", "y1", "Obj", "y1").unwrap();
        sys.connect("D2", "y2", "Obj", "y2").unwrap();

        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("Obj", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_sparse("D1", "y1", "x", 1, 1, &[0], &[0], &[1.0]).unwrap();
        sys.set_partial_sparse("D1", "y1", "y2", 1, 1, &[0], &[0], &[0.5]).unwrap();
        sys.set_partial_sparse("D2", "y2", "y1", 1, 1, &[0], &[0], &[0.3]).unwrap();
        sys.set_partial_sparse("Obj", "f", "y1", 1, 1, &[0], &[0], &[1.0]).unwrap();
        sys.set_partial_sparse("Obj", "f", "y2", 1, 1, &[0], &[0], &[1.0]).unwrap();

        let result = sys.compute_totals("Obj", "f", "D1", "x").unwrap();
        let expected = 1.3 / 0.85;
        assert!((result.data[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn forward_mode() {
        let mut sys = System::new();
        sys.add_discipline("D1", &[("x", 1)], &[("y", 1)]).unwrap();
        sys.add_discipline("D2", &[("y", 1)], &[("f", 1)]).unwrap();
        sys.connect("D1", "y", "D2", "y").unwrap();
        sys.add_design_variable("D1", "x").unwrap();
        sys.add_response("D2", "f").unwrap();
        sys.setup().unwrap();

        sys.set_partial_sparse("D1", "y", "x", 1, 1, &[0], &[0], &[3.0]).unwrap();
        sys.set_partial_sparse("D2", "f", "y", 1, 1, &[0], &[0], &[2.0]).unwrap();

        let result = sys.compute_totals_forward("D2", "f", "D1", "x").unwrap();
        assert!((result.data[0] - 6.0).abs() < 1e-12);
    }
}
