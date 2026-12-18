fn main() {
    let audio_path = std::env::args().nth(1).unwrap();

    let audio = rustmusiclooper::audio::load(&audio_path).expect("failed to load audio");
    let n_bins = rustmusiclooper::analysis::N_FFT / 2 + 1;
    let rate = audio.rate;
    let n_frames = audio.audio.len() / rustmusiclooper::analysis::HOP_LENGTH + 1;

    // f32 STFT
    let window = rustmusiclooper::dsp::window::hann_periodic(rustmusiclooper::analysis::N_FFT);
    let stft_f32 = rustmusiclooper::dsp::stft::stft_centered_f32(&audio.audio, rustmusiclooper::analysis::N_FFT, rustmusiclooper::analysis::HOP_LENGTH, &window);
    let s_power_f32 = rustmusiclooper::dsp::stft::power_from_stft_f32(&stft_f32);
    let s_power_f64: Vec<f64> = s_power_f32.iter().map(|&v| v as f64).collect();
    let est_tuning = rustmusiclooper::dsp::tuning::estimate_tuning(&s_power_f64, n_bins, n_frames, 22050.0, rustmusiclooper::analysis::N_FFT);
    let chroma_fb = rustmusiclooper::dsp::chroma::chroma_filterbank_f32(22050.0, rustmusiclooper::analysis::N_FFT, est_tuning, rustmusiclooper::analysis::N_CHROMA);
    let chroma_f32 = rustmusiclooper::dsp::chroma::chroma_stft_f32_from_f32(&s_power_f32, n_bins, n_frames, &chroma_fb, rustmusiclooper::analysis::N_CHROMA);

    // BPM - need to compute this. Let's use the same pipeline.
    // For simplicity, use the known bpm from Python: 129.19921875
    let bpm = 129.19921875f64;
    let beats_per_second = bpm / 60.0;
    let seconds_to_test = 12.0 / beats_per_second;
    let test_offset = (seconds_to_test * rate as f64 / rustmusiclooper::analysis::HOP_LENGTH as f64) as usize;
    let test_offset = test_offset.min(n_frames);

    println!("n_frames={}", n_frames);
    println!("bpm={:.6}", bpm);
    println!("seconds_to_test={:.4}", seconds_to_test);
    println!("test_offset={}", test_offset);

    // Test pair: b1=468, b2=15898
    let b1 = 468usize;
    let b2 = 15898usize;

    // Print chroma values
    let col1: Vec<f32> = (0..12).map(|c| chroma_f32[c * n_frames + b1]).collect();
    let col2: Vec<f32> = (0..12).map(|c| chroma_f32[c * n_frames + b2]).collect();
    println!("chroma[:, b1] = {:?}", col1);
    println!("chroma[:, b2] = {:?}", col2);

    // Cosine sim at b1, b2
    let dot: f32 = (0..12).map(|c| col1[c] * col2[c]).sum();
    let norm1: f32 = (0..12).map(|c| col1[c] * col1[c]).sum::<f32>().sqrt();
    let norm2: f32 = (0..12).map(|c| col2[c] * col2[c]).sum::<f32>().sqrt();
    println!("cosine_sim(b1,b2) = {:.6}", dot / (norm1 * norm2));

    // Compute the lookahead score manually
    let weights: Vec<f32> = {
        let start = 2.max(test_offset / 12);
        let ratio = (1.0f32 / start as f32).ln() / (test_offset - 1) as f32;
        (0..test_offset).map(|i| start as f32 * ratio.powi(i as i32)).collect()
    };
    println!("weights len={}, first 5: {:?}", weights.len(), &weights[..5.min(weights.len())]);

    // Compute cosine sim for first 10 frames
    for k in 0..10 {
        let s1 = b1 + k;
        let s2 = b2 + k;
        let d: f32 = (0..12).map(|c| chroma_f32[c * n_frames + s1] * chroma_f32[c * n_frames + s2]).sum();
        let a: f32 = (0..12).map(|c| { let x = chroma_f32[c * n_frames + s1]; x * x }).sum();
        let b: f32 = (0..12).map(|c| { let y = chroma_f32[c * n_frames + s2]; y * y }).sum();
        let cs = d / (a.sqrt() * b.sqrt()).max(1e-10f32);
        println!("  k={}: cosine_sim={:.6}", k, cs);
    }
}
