use rustmusiclooper::dsp::ducc_fft;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use std::time::Instant;

fn bench_ducc_c2c_f64(n: usize, iters: usize) -> f64 {
    let mut buf: Vec<Complex<f64>> = (0..n).map(|i| Complex::new(i as f64 * 0.1, i as f64 * 0.05)).collect();
    // warmup
    for _ in 0..3 { ducc_fft::c2c_f64(&mut buf, n, true, 1.0).unwrap(); }
    let start = Instant::now();
    for _ in 0..iters { ducc_fft::c2c_f64(&mut buf, n, true, 1.0).unwrap(); }
    let elapsed = start.elapsed();
    elapsed.as_secs_f64() / iters as f64 * 1e6 // microseconds
}

fn bench_ducc_c2c_f32(n: usize, iters: usize) -> f64 {
    let mut buf: Vec<Complex<f32>> = (0..n).map(|i| Complex::new(i as f32 * 0.1, i as f32 * 0.05)).collect();
    for _ in 0..3 { ducc_fft::c2c_f32(&mut buf, n, true, 1.0).unwrap(); }
    let start = Instant::now();
    for _ in 0..iters { ducc_fft::c2c_f32(&mut buf, n, true, 1.0).unwrap(); }
    let elapsed = start.elapsed();
    elapsed.as_secs_f64() / iters as f64 * 1e6
}

fn bench_rustfft_c2c_f64(n: usize, iters: usize) -> f64 {
    let mut buf: Vec<Complex<f64>> = (0..n).map(|i| Complex::new(i as f64 * 0.1, i as f64 * 0.05)).collect();
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n);
    for _ in 0..3 { fft.process(&mut buf); }
    let start = Instant::now();
    for _ in 0..iters { fft.process(&mut buf); }
    let elapsed = start.elapsed();
    elapsed.as_secs_f64() / iters as f64 * 1e6
}

fn bench_rustfft_c2c_f32(n: usize, iters: usize) -> f64 {
    let mut buf: Vec<Complex<f32>> = (0..n).map(|i| Complex::new(i as f32 * 0.1, i as f32 * 0.05)).collect();
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n);
    for _ in 0..3 { fft.process(&mut buf); }
    let start = Instant::now();
    for _ in 0..iters { fft.process(&mut buf); }
    let elapsed = start.elapsed();
    elapsed.as_secs_f64() / iters as f64 * 1e6
}

fn main() {
    let sizes = vec![(384, 10000), (2048, 2000)];
    println!("{:>6} | {:>16} | {:>16} | {:>16} | {:>16}", "n", "ducc_c2c_f64", "rustfft_f64", "ducc_c2c_f32", "rustfft_f32");
    println!("{}", "-".repeat(80));
    for (n, iters) in sizes {
        let d64 = bench_ducc_c2c_f64(n, iters);
        let r64 = bench_rustfft_c2c_f64(n, iters);
        let d32 = bench_ducc_c2c_f32(n, iters);
        let r32 = bench_rustfft_c2c_f32(n, iters);
        println!("{:>6} | {:>14.2} us | {:>14.2} us | {:>14.2} us | {:>14.2} us", n, d64, r64, d32, r32);
    }
}
