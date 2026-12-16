// duccfft C binding for Rust FFI.
// BSD-3-Clause OR GPL-2.0-or-later (see LICENSE).
// Compiled with MSVC C++ and linked into the Rust binary via Cargo.
//
// DUCC0_NO_SIMD: disable SIMD (type_index comparison across MSVC modules
//                can fail with AVX intrinsics).
// DUCC0_NO_FFT_CACHE: disable static plan cache (avoids static local
//                variables whose destructors run at process exit, which
//                can crash in Rust-linked binaries).

// #define DUCC0_NO_SIMD  // SIMD enabled for performance
#define DUCC0_NO_FFT_CACHE

#include <cstddef>
#include <complex>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include "ducc0/fft/fft.h"
#include "ducc0/infra/mav.h"

using namespace ducc0;

namespace {
using shape_t = detail_mav::fmav_info::shape_t;

shape_t make_shape_1d(size_t n) {
    return shape_t{1, n};
}

shape_t make_axes_1d() {
    return shape_t{1, 0};
}

}  // namespace

extern "C" {

// Error buffer: C++ side writes exception message here on failure.
// The buffer is 512 bytes; the last byte is always NUL-terminated.
static char ducc_error_buf[512];

const char* ducc_get_error() {
    return ducc_error_buf;
}

void ducc_set_error(const char* msg) {
    size_t len = msg ? strlen(msg) : 0;
    if (len >= 512) len = 511;
    memcpy(ducc_error_buf, msg, len);
    ducc_error_buf[len] = '\0';
}

void ducc_clear_error() {
    ducc_error_buf[0] = '\0';
}

// Helper macro: wrap FFT call in try/catch, return 0 on success, -1 on failure.
#define DUCC_FFT_TRY(CALL) \
    ducc_clear_error(); \
    try { \
        CALL \
        return 0; \
    } catch (const std::exception &e) { \
        ducc_set_error(e.what()); \
        return -1; \
    } catch (...) { \
        ducc_set_error("unknown C++ exception"); \
        return -1; \
    }

int ducc_c2c_f32(const float* in, float* out, size_t n, int fwd, float fct, size_t nthreads) {
    DUCC_FFT_TRY({
        auto shp = make_shape_1d(n);
        auto axes = make_axes_1d();
        auto in_arr = detail_mav::cfmav<std::complex<float>>(
            reinterpret_cast<const std::complex<float>*>(in), shp);
        auto out_arr = detail_mav::vfmav<std::complex<float>>(
            reinterpret_cast<std::complex<float>*>(out), shp);
        detail_fft::c2c(in_arr, out_arr, axes, fwd != 0, fct, nthreads);
    })
}

int ducc_c2c_f64(const double* in, double* out, size_t n, int fwd, double fct, size_t nthreads) {
    DUCC_FFT_TRY({
        auto shp = make_shape_1d(n);
        auto axes = make_axes_1d();
        auto in_arr = detail_mav::cfmav<std::complex<double>>(
            reinterpret_cast<const std::complex<double>*>(in), shp);
        auto out_arr = detail_mav::vfmav<std::complex<double>>(
            reinterpret_cast<std::complex<double>*>(out), shp);
        detail_fft::c2c(in_arr, out_arr, axes, fwd != 0, fct, nthreads);
    })
}

// r2c/c2r implemented via c2c to avoid TmpStorage heap corruption.
// r2c: treat input as complex (imag=0), run c2c FFT, copy n/2+1 complex to output.
// c2r: expand n/2+1 complex to n complex with Hermitian symmetry, run c2c IFFT, copy reals.

int ducc_r2c_f32(const float* in, float* out, size_t n, int fwd, float fct, size_t nthreads) {
    DUCC_FFT_TRY({
        auto shp = make_shape_1d(n);
        auto axes = make_axes_1d();
        auto* in_c = new std::complex<float>[n];
        auto* out_c = new std::complex<float>[n];
        for (size_t i = 0; i < n; i++)
            in_c[i] = std::complex<float>(in[i], 0.0f);
        auto in_arr = detail_mav::cfmav<std::complex<float>>(in_c, shp);
        auto out_arr = detail_mav::vfmav<std::complex<float>>(out_c, shp);
        detail_fft::c2c(in_arr, out_arr, axes, fwd != 0, fct, nthreads);
        size_t out_n = n/2 + 1;
        auto* out_complex = reinterpret_cast<std::complex<float>*>(out);
        for (size_t i = 0; i < out_n; i++)
            out_complex[i] = out_c[i];
        delete[] in_c;
        delete[] out_c;
    })
}

int ducc_r2c_f64(const double* in, double* out, size_t n, int fwd, double fct, size_t nthreads) {
    DUCC_FFT_TRY({
        auto shp = make_shape_1d(n);
        auto axes = make_axes_1d();
        auto* in_c = new std::complex<double>[n];
        auto* out_c = new std::complex<double>[n];
        for (size_t i = 0; i < n; i++)
            in_c[i] = std::complex<double>(in[i], 0.0);
        auto in_arr = detail_mav::cfmav<std::complex<double>>(in_c, shp);
        auto out_arr = detail_mav::vfmav<std::complex<double>>(out_c, shp);
        detail_fft::c2c(in_arr, out_arr, axes, fwd != 0, fct, nthreads);
        size_t out_n = n/2 + 1;
        auto* out_complex = reinterpret_cast<std::complex<double>*>(out);
        for (size_t i = 0; i < out_n; i++)
            out_complex[i] = out_c[i];
        delete[] in_c;
        delete[] out_c;
    })
}

int ducc_c2r_f32(const float* in, float* out, size_t n, int fwd, float fct, size_t nthreads) {
    DUCC_FFT_TRY({
        auto shp = make_shape_1d(n);
        auto axes = make_axes_1d();
        size_t in_n = n/2 + 1;
        auto* in_c = new std::complex<float>[n];
        auto* out_c = new std::complex<float>[n];
        auto* in_complex = reinterpret_cast<const std::complex<float>*>(in);
        in_c[0] = in_complex[0];
        for (size_t i = 1; i < in_n; i++) {
            in_c[i] = in_complex[i];
            if (i < n - i)
                in_c[n - i] = std::conj(in_complex[i]);
        }
        auto in_arr = detail_mav::cfmav<std::complex<float>>(in_c, shp);
        auto out_arr = detail_mav::vfmav<std::complex<float>>(out_c, shp);
        detail_fft::c2c(in_arr, out_arr, axes, fwd != 0, fct, nthreads);
        for (size_t i = 0; i < n; i++)
            out[i] = out_c[i].real();
        delete[] in_c;
        delete[] out_c;
    })
}

int ducc_c2r_f64(const double* in, double* out, size_t n, int fwd, double fct, size_t nthreads) {
    DUCC_FFT_TRY({
        auto shp = make_shape_1d(n);
        auto axes = make_axes_1d();
        size_t in_n = n/2 + 1;
        auto* in_c = new std::complex<double>[n];
        auto* out_c = new std::complex<double>[n];
        auto* in_complex = reinterpret_cast<const std::complex<double>*>(in);
        in_c[0] = in_complex[0];
        for (size_t i = 1; i < in_n; i++) {
            in_c[i] = in_complex[i];
            if (i < n - i)
                in_c[n - i] = std::conj(in_complex[i]);
        }
        auto in_arr = detail_mav::cfmav<std::complex<double>>(in_c, shp);
        auto out_arr = detail_mav::vfmav<std::complex<double>>(out_c, shp);
        detail_fft::c2c(in_arr, out_arr, axes, fwd != 0, fct, nthreads);
        for (size_t i = 0; i < n; i++)
            out[i] = out_c[i].real();
        delete[] in_c;
        delete[] out_c;
    })
}

}  // extern "C"
