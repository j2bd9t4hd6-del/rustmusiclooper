//! duccfft FFI bindings and high-level FFT wrappers.
//!
//! Links against the duccfft C++ library compiled by `build.rs`.
//! duccfft uses the same algorithm as scipy 1.18.1 (duccfft 1.7.0),
//! so FFT output is bit-identical to Python.
//!
//! # Error handling
//!
//! C++ exceptions are caught at the FFI boundary and converted to
//! `Err(DuccFftError)` on the Rust side. The error message is available
//! via [`DuccFftError::message`].

use rustfft::num_complex::Complex;

/// Error from a duccfft C++ call.
#[derive(Debug, Clone)]
pub struct DuccFftError {
    pub message: String,
}

impl std::fmt::Display for DuccFftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "duccfft error: {}", self.message)
    }
}

impl std::error::Error for DuccFftError {}

unsafe extern "C" {
    fn ducc_c2c_f32(
        in_ptr: *const f32,
        out_ptr: *mut f32,
        n: usize,
        fwd: i32,
        fct: f32,
        nthreads: usize,
    ) -> i32;
    fn ducc_c2c_f64(
        in_ptr: *const f64,
        out_ptr: *mut f64,
        n: usize,
        fwd: i32,
        fct: f64,
        nthreads: usize,
    ) -> i32;
    fn ducc_r2c_f32(
        in_ptr: *const f32,
        out_ptr: *mut f32,
        n: usize,
        fwd: i32,
        fct: f32,
        nthreads: usize,
    ) -> i32;
    fn ducc_r2c_f64(
        in_ptr: *const f64,
        out_ptr: *mut f64,
        n: usize,
        fwd: i32,
        fct: f64,
        nthreads: usize,
    ) -> i32;
    fn ducc_c2r_f32(
        in_ptr: *const f32,
        out_ptr: *mut f32,
        n: usize,
        fwd: i32,
        fct: f32,
        nthreads: usize,
    ) -> i32;
    fn ducc_c2r_f64(
        in_ptr: *const f64,
        out_ptr: *mut f64,
        n: usize,
        fwd: i32,
        fct: f64,
        nthreads: usize,
    ) -> i32;
    fn ducc_get_error() -> *const std::ffi::c_char;
}

fn check_result(rc: i32) -> Result<(), DuccFftError> {
    if rc == 0 {
        Ok(())
    } else {
        let msg = unsafe {
            let ptr = ducc_get_error();
            if ptr.is_null() {
                "unknown duccfft error".to_string()
            } else {
                std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(DuccFftError { message: msg })
    }
}

/// Complex-to-complex FFT (f64). In-place: `in` and `out` can alias.
/// `fwd=true`: forward FFT, `fwd=false`: inverse FFT.
/// `fct`: multiplication factor applied to the result.
pub fn c2c_f64(
    in_out: &mut [Complex<f64>],
    n: usize,
    fwd: bool,
    fct: f64,
) -> Result<(), DuccFftError> {
    let ptr = in_out.as_mut_ptr() as *mut f64;
    let rc = unsafe { ducc_c2c_f64(ptr, ptr, n, fwd as i32, fct, 1) };
    check_result(rc)
}

/// Complex-to-complex FFT (f32). In-place.
pub fn c2c_f32(
    in_out: &mut [Complex<f32>],
    n: usize,
    fwd: bool,
    fct: f32,
) -> Result<(), DuccFftError> {
    let ptr = in_out.as_mut_ptr() as *mut f32;
    let rc = unsafe { ducc_c2c_f32(ptr, ptr, n, fwd as i32, fct, 1) };
    check_result(rc)
}

/// Real-to-complex FFT (f64). `input` has `n` real values,
/// `output` has `n/2+1` complex values.
pub fn r2c_f64(
    input: &[f64],
    output: &mut [Complex<f64>],
    n: usize,
    fwd: bool,
    fct: f64,
) -> Result<(), DuccFftError> {
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr() as *mut f64;
    let rc = unsafe { ducc_r2c_f64(in_ptr, out_ptr, n, fwd as i32, fct, 1) };
    check_result(rc)
}

/// Real-to-complex FFT (f32).
pub fn r2c_f32(
    input: &[f32],
    output: &mut [Complex<f32>],
    n: usize,
    fwd: bool,
    fct: f32,
) -> Result<(), DuccFftError> {
    let in_ptr = input.as_ptr();
    let out_ptr = output.as_mut_ptr() as *mut f32;
    let rc = unsafe { ducc_r2c_f32(in_ptr, out_ptr, n, fwd as i32, fct, 1) };
    check_result(rc)
}

/// Complex-to-real FFT (f64). `input` has `n/2+1` complex values,
/// `output` has `n` real values.
pub fn c2r_f64(
    input: &[Complex<f64>],
    output: &mut [f64],
    n: usize,
    fwd: bool,
    fct: f64,
) -> Result<(), DuccFftError> {
    let in_ptr = input.as_ptr() as *const f64;
    let out_ptr = output.as_mut_ptr();
    let rc = unsafe { ducc_c2r_f64(in_ptr, out_ptr, n, fwd as i32, fct, 1) };
    check_result(rc)
}

/// Complex-to-real FFT (f32).
pub fn c2r_f32(
    input: &[Complex<f32>],
    output: &mut [f32],
    n: usize,
    fwd: bool,
    fct: f32,
) -> Result<(), DuccFftError> {
    let in_ptr = input.as_ptr() as *const f32;
    let out_ptr = output.as_mut_ptr();
    let rc = unsafe { ducc_c2r_f32(in_ptr, out_ptr, n, fwd as i32, fct, 1) };
    check_result(rc)
}
