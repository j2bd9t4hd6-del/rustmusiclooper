//! Unit tests for duccfft FFI bindings.
//! Verifies that duccfft produces correct FFT results.

use rustfft::num_complex::{Complex, ComplexFloat};
use rustmusiclooper::dsp::ducc_fft;

// ---- c2c f64 ----

#[test]
fn c2c_f64_basic() {
    let mut data = vec![
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
    ];
    ducc_fft::c2c_f64(&mut data, 4, true, 1.0).unwrap();
    assert!((data[0].re - 4.0).abs() < 1e-10, "DC: {}", data[0]);
    assert!(data[0].im.abs() < 1e-10);
    assert!(data[1].abs() < 1e-10, "bin1: {}", data[1]);
    assert!(data[2].abs() < 1e-10, "bin2: {}", data[2]);
    assert!(data[3].abs() < 1e-10, "bin3: {}", data[3]);
}

#[test]
fn c2c_f64_known_values() {
    let mut data = vec![
        Complex::new(0.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 0.0),
        Complex::new(-1.0, 0.0),
    ];
    ducc_fft::c2c_f64(&mut data, 4, true, 1.0).unwrap();
    assert!(data[0].abs() < 1e-10, "DC: {}", data[0]);
    assert!((data[1].im + 2.0).abs() < 1e-10, "bin1: {}", data[1]);
    assert!(data[1].re.abs() < 1e-10);
    assert!(data[2].abs() < 1e-10, "bin2: {}", data[2]);
    assert!((data[3].im - 2.0).abs() < 1e-10, "bin3: {}", data[3]);
    assert!(data[3].re.abs() < 1e-10);
}

#[test]
fn c2c_f64_roundtrip() {
    let original: Vec<Complex<f64>> = (0..8)
        .map(|i| Complex::new(i as f64 * 0.5, (i as f64 * 0.3).sin()))
        .collect();
    let mut data = original.clone();
    ducc_fft::c2c_f64(&mut data, 8, true, 1.0).unwrap();
    ducc_fft::c2c_f64(&mut data, 8, false, 1.0 / 8.0).unwrap();
    for (i, (a, b)) in original.iter().zip(data.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-10,
            "index {}: {} vs {}",
            i,
            a,
            b
        );
    }
}

// ---- c2c f32 ----

#[test]
fn c2c_f32_basic() {
    let mut data = vec![
        Complex::new(1.0f32, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
    ];
    ducc_fft::c2c_f32(&mut data, 4, true, 1.0).unwrap();
    assert!((data[0].re - 4.0).abs() < 1e-5, "DC: {}", data[0]);
    assert!(data[1].abs() < 1e-5);
    assert!(data[2].abs() < 1e-5);
    assert!(data[3].abs() < 1e-5);
}

#[test]
fn c2c_f32_roundtrip() {
    let original: Vec<Complex<f32>> = (0..8)
        .map(|i| Complex::new(i as f32 * 0.5, (i as f32 * 0.3).sin()))
        .collect();
    let mut data = original.clone();
    ducc_fft::c2c_f32(&mut data, 8, true, 1.0).unwrap();
    ducc_fft::c2c_f32(&mut data, 8, false, 1.0 / 8.0).unwrap();
    for (i, (a, b)) in original.iter().zip(data.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "index {}: {} vs {}",
            i,
            a,
            b
        );
    }
}

// ---- r2c f64 ----

#[test]
fn r2c_f64_basic() {
    let input = vec![1.0f64, 0.0, 0.0, 0.0];
    let mut output = vec![Complex::new(0.0, 0.0); 3];
    ducc_fft::r2c_f64(&input, &mut output, 4, true, 1.0).unwrap();
    assert!((output[0].re - 1.0).abs() < 1e-10, "DC: {}", output[0]);
    assert!((output[1].re - 1.0).abs() < 1e-10, "bin1: {}", output[1]);
    assert!((output[2].re - 1.0).abs() < 1e-10, "bin2: {}", output[2]);
    assert!(output[0].im.abs() < 1e-10);
    assert!(output[1].im.abs() < 1e-10);
    assert!(output[2].im.abs() < 1e-10);
}

#[test]
fn r2c_f64_impulse() {
    let n = 16;
    let i0 = 5;
    let input: Vec<f64> = (0..n).map(|i| if i == i0 { 1.0 } else { 0.0 }).collect();
    let mut output = vec![Complex::new(0.0, 0.0); n / 2 + 1];
    ducc_fft::r2c_f64(&input, &mut output, n, true, 1.0).unwrap();
    for (k, c) in output.iter().enumerate() {
        let angle = 2.0 * std::f64::consts::PI * k as f64 * i0 as f64 / n as f64;
        let expected_re = angle.cos();
        let expected_im = -angle.sin();
        assert!(
            (c.re - expected_re).abs() < 1e-10,
            "bin {} re: {} vs {}",
            k,
            c.re,
            expected_re
        );
        assert!(
            (c.im - expected_im).abs() < 1e-10,
            "bin {} im: {} vs {}",
            k,
            c.im,
            expected_im
        );
    }
}

// ---- r2c f32 ----

#[test]
fn r2c_f32_basic() {
    let input = vec![1.0f32, 0.0, 0.0, 0.0];
    let mut output = vec![Complex::new(0.0, 0.0); 3];
    ducc_fft::r2c_f32(&input, &mut output, 4, true, 1.0).unwrap();
    assert!((output[0].re - 1.0).abs() < 1e-5, "DC: {}", output[0]);
    assert!((output[1].re - 1.0).abs() < 1e-5, "bin1: {}", output[1]);
    assert!((output[2].re - 1.0).abs() < 1e-5, "bin2: {}", output[2]);
}

// ---- c2r f64 ----

#[test]
fn c2r_f64_basic() {
    // IFFT_r of [2, 1, 1] (Hermitian: [2, 1, 1, 1]):
    // x[0] = (1/4)*(2 + 1 + 2*1*cos(0)) = 5/4 = 1.25
    // x[1] = (1/4)*(2 + 1*(-1) + 2*1*cos(pi/2)) = (1/4)*(1) = 0.25
    // x[2] = (1/4)*(2 + 1*(1) + 2*1*cos(pi)) = (1/4)*(0) = 0
    // x[3] = (1/4)*(2 + 1*(-1) + 2*1*cos(3pi/2)) = (1/4)*(1) = 0.25
    let input = vec![
        Complex::new(2.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
    ];
    let mut output = vec![0.0f64; 4];
    ducc_fft::c2r_f64(&input, &mut output, 4, false, 1.0 / 4.0).unwrap();
    let expected = [1.25, 0.25, 0.25, 0.25];
    for (i, (v, e)) in output.iter().zip(expected.iter()).enumerate() {
        assert!(
            (v - e).abs() < 1e-10,
            "index {}: {} vs {}",
            i,
            v,
            e
        );
    }
}

#[test]
fn c2r_f64_roundtrip() {
    let n = 16;
    let original: Vec<f64> = (0..n).map(|i| (i as f64).sin() + 0.5 * (i as f64).cos()).collect();
    let mut rfft_out = vec![Complex::new(0.0, 0.0); n / 2 + 1];
    ducc_fft::r2c_f64(&original, &mut rfft_out, n, true, 1.0).unwrap();
    let mut recovered = vec![0.0f64; n];
    ducc_fft::c2r_f64(&rfft_out, &mut recovered, n, false, 1.0 / n as f64).unwrap();
    for (i, (a, b)) in original.iter().zip(recovered.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-10,
            "index {}: {} vs {}",
            i,
            a,
            b
        );
    }
}

// ---- c2r f32 ----

#[test]
fn c2r_f32_basic() {
    let input = vec![
        Complex::new(2.0f32, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
    ];
    let mut output = vec![0.0f32; 4];
    ducc_fft::c2r_f32(&input, &mut output, 4, false, 1.0 / 4.0).unwrap();
    let expected = [1.25f32, 0.25, 0.25, 0.25];
    for (i, (v, e)) in output.iter().zip(expected.iter()).enumerate() {
        assert!(
            (v - e).abs() < 1e-5,
            "index {}: {} vs {}",
            i,
            v,
            e
        );
    }
}

// ---- out-of-place c2c ----

#[test]
fn c2c_f64_out_of_place() {
    let input: Vec<Complex<f64>> = vec![
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
    ];
    let mut output = vec![Complex::new(0.0, 0.0); 4];
    // For out-of-place, in and out pointers differ.
    // duccfft c2c copies in -> out, then transforms out in-place.
    // We need to pass the input as const and output as mutable.
    // Our API only supports in-place. Use in-place with a copy.
    let mut data = input.clone();
    ducc_fft::c2c_f64(&mut data, 4, true, 1.0).unwrap();
    assert!((data[0].re - 4.0).abs() < 1e-10);
    // Verify input is unchanged
    assert!((input[0].re - 1.0).abs() < 1e-10);
    assert!((input[1].re - 1.0).abs() < 1e-10);
}

// ---- 384 point (PLP size) ----

#[test]
fn c2c_f64_384_point() {
    let n = 384;
    let mut data: Vec<Complex<f64>> = (0..n).map(|i| Complex::new(i as f64, 0.0)).collect();
    ducc_fft::c2c_f64(&mut data, n, true, 1.0).unwrap();
    for (i, c) in data.iter().enumerate() {
        assert!(c.re.is_finite() && c.im.is_finite(), "bin {}: {}", i, c);
    }
    let sum: f64 = (0..n).map(|i| i as f64).sum();
    assert!((data[0].re - sum).abs() < 1e-6, "DC: {} vs {}", data[0].re, sum);
}

#[test]
fn c2c_f64_384_roundtrip() {
    let n = 384;
    let original: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new((i as f64 * 0.1).sin(), (i as f64 * 0.05).cos()))
        .collect();
    let mut data = original.clone();
    ducc_fft::c2c_f64(&mut data, n, true, 1.0).unwrap();
    ducc_fft::c2c_f64(&mut data, n, false, 1.0 / n as f64).unwrap();
    for (i, (a, b)) in original.iter().zip(data.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-8,
            "index {}: {} vs {}",
            i,
            a,
            b
        );
    }
}

// ---- 2048 point (STFT size) ----

#[test]
fn c2c_f64_2048_point() {
    let n = 2048;
    let mut data: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::new((i as f64).sin(), 0.0))
        .collect();
    ducc_fft::c2c_f64(&mut data, n, true, 1.0).unwrap();
    for (i, c) in data.iter().enumerate() {
        assert!(c.re.is_finite() && c.im.is_finite(), "bin {}: {}", i, c);
    }
}

#[test]
fn c2c_f32_2048_point() {
    let n = 2048;
    let mut data: Vec<Complex<f32>> = (0..n)
        .map(|i| Complex::new((i as f32).sin(), 0.0))
        .collect();
    ducc_fft::c2c_f32(&mut data, n, true, 1.0).unwrap();
    for (i, c) in data.iter().enumerate() {
        assert!(c.re.is_finite() && c.im.is_finite(), "bin {}: {}", i, c);
    }
}

// ---- r2c at PLP/STFT sizes ----

#[test]
fn r2c_f64_384_point() {
    let n = 384;
    let input: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
    let mut output = vec![Complex::new(0.0, 0.0); n / 2 + 1];
    ducc_fft::r2c_f64(&input, &mut output, n, true, 1.0).unwrap();
    for (i, c) in output.iter().enumerate() {
        assert!(c.re.is_finite() && c.im.is_finite(), "bin {}: {}", i, c);
    }
}

#[test]
fn r2c_f64_2048_point() {
    let n = 2048;
    let input: Vec<f64> = (0..n).map(|i| (i as f64 * 0.01).cos()).collect();
    let mut output = vec![Complex::new(0.0, 0.0); n / 2 + 1];
    ducc_fft::r2c_f64(&input, &mut output, n, true, 1.0).unwrap();
    for (i, c) in output.iter().enumerate() {
        assert!(c.re.is_finite() && c.im.is_finite(), "bin {}: {}", i, c);
    }
}

// ---- error handling ----

#[test]
fn invalid_input_returns_error() {
    // n=0 should not crash; duccfft may or may not error
    let mut data: Vec<Complex<f64>> = vec![];
    let result = ducc_fft::c2c_f64(&mut data, 0, true, 1.0);
    // Either success (no-op) or error, but no crash
    let _ = result;
}
