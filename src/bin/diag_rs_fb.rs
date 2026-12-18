fn main() {
    let sr = 48000.0f64;
    let n_fft = 2048;
    let n_bins = n_fft / 2 + 1;
    let fb = rustmusiclooper::dsp::chroma::chroma_filterbank_f32(sr, n_fft, 0.0, 12);
    
    // Print column 0, 100, 500
    for &j in &[0, 100, 500] {
        let vals: Vec<String> = (0..12).map(|c| format!("{:.10e}", fb[c * n_bins + j])).collect();
        println!("Col {}: {}", j, vals.join(" "));
    }
    // Column norms
    for j in 0..5 {
        let ss: f64 = (0..12).map(|c| { let v = fb[c * n_bins + j] as f64; v * v }).sum();
        println!("Col norm {}: {:.10e}", j, ss.sqrt());
    }
}
