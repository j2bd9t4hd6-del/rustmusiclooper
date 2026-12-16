use rustmusiclooper::dsp::ducc_fft;
use rustfft::num_complex::{Complex, ComplexFloat};
use serde_json::Value;
use std::fs;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: compare_python_fft <reference_json>");
        std::process::exit(1);
    }
    let json_str = fs::read_to_string(&args[1]).unwrap();
    let data: Value = serde_json::from_str(&json_str).unwrap();

    compare_c2c_f64(&data, "c2c_f64_2048_input", "c2c_f64_2048_output", 2048);
    compare_c2c_f64(&data, "c2c_f64_384_input", "c2c_f64_384_output", 384);
    compare_r2c_f64(&data, "r2c_f64_2048_input", "r2c_f64_2048_output", 2048);
    compare_r2c_f64(&data, "r2c_f64_384_input", "r2c_f64_384_output", 384);

    println!("\nAll comparisons done.");
}

fn parse_complex(v: &Value) -> Complex<f64> {
    let arr = v.as_array().unwrap();
    Complex::new(arr[0].as_f64().unwrap(), arr[1].as_f64().unwrap())
}

fn compare_complex(
    name: &str,
    rust_out: &[Complex<f64>],
    py_out: &[Complex<f64>],
) {
    let (max_abs, max_rel, bit_exact) = rust_out
        .iter()
        .zip(py_out.iter())
        .fold((0.0f64, 0.0f64, 0u32), |(ma, mr, be), (r, p)| {
            let err = (r - p).abs();
            let denom = p.abs().max(1e-30);
            let rel = err / denom;
            let exact = if r.re.to_bits() == p.re.to_bits() && r.im.to_bits() == p.im.to_bits() {
                be + 1
            } else {
                be
            };
            (ma.max(err), mr.max(rel), exact)
        });
    println!(
        "{}: max_abs={:.3e}, max_rel={:.3e}, bit_exact={}/{}",
        name, max_abs, max_rel, bit_exact, rust_out.len()
    );
}

fn compare_c2c_f64(data: &Value, input_key: &str, output_key: &str, n: usize) {
    let input: Vec<Complex<f64>> = data[input_key]
        .as_array()
        .unwrap()
        .iter()
        .map(parse_complex)
        .collect();
    let py_output: Vec<Complex<f64>> = data[output_key]
        .as_array()
        .unwrap()
        .iter()
        .map(parse_complex)
        .collect();

    let mut rust_input = input.clone();
    ducc_fft::c2c_f64(&mut rust_input, n, true, 1.0).unwrap();

    compare_complex(input_key, &rust_input, &py_output);
}

fn compare_r2c_f64(data: &Value, input_key: &str, output_key: &str, n: usize) {
    let input: Vec<f64> = data[input_key]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let py_output: Vec<Complex<f64>> = data[output_key]
        .as_array()
        .unwrap()
        .iter()
        .map(parse_complex)
        .collect();

    let mut rust_output = vec![Complex::new(0.0, 0.0); n / 2 + 1];
    ducc_fft::r2c_f64(&input, &mut rust_output, n, true, 1.0).unwrap();

    compare_complex(input_key, &rust_output, &py_output);
}
