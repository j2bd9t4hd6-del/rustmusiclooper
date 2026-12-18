fn main() {
    let audio_path = std::env::args().nth(1).unwrap();
    let frames: Vec<usize> = vec![0, 1, 2, 100, 500, 1000];

    let audio = rustmusiclooper::audio::load(&audio_path).expect("failed to load audio");
    
    let n_bins = rustmusiclooper::analysis::N_FFT / 2 + 1;
    
    // f32 STFT (matching Python's complex64)
    let window = rustmusiclooper::dsp::window::hann_periodic(rustmusiclooper::analysis::N_FFT);
    let stft_f32 = rustmusiclooper::dsp::stft::stft_centered_f32(&audio.audio, rustmusiclooper::analysis::N_FFT, rustmusiclooper::analysis::HOP_LENGTH, &window);
    let n_frames = stft_f32.n_frames;
    let s_power_f32 = rustmusiclooper::dsp::stft::power_from_stft_f32(&stft_f32);
    
    // Tuning estimation with sr=22050 (matching Python default)
    let s_power_f64: Vec<f64> = s_power_f32.iter().map(|&v| v as f64).collect();
    let est_tuning = rustmusiclooper::dsp::tuning::estimate_tuning(&s_power_f64, n_bins, n_frames, 22050.0, rustmusiclooper::analysis::N_FFT);
    
    // Chroma filterbank with sr=22050
    let chroma_fb = rustmusiclooper::dsp::chroma::chroma_filterbank_f32(22050.0, rustmusiclooper::analysis::N_FFT, est_tuning, rustmusiclooper::analysis::N_CHROMA);
    let chroma_f32 = rustmusiclooper::dsp::chroma::chroma_stft_f32_from_f32(&s_power_f32, n_bins, n_frames, &chroma_fb, rustmusiclooper::analysis::N_CHROMA);
    
    println!("n_frames={}", n_frames);
    println!("est_tuning={:.6} (sr=22050)", est_tuning);
    
    for &f in &frames {
        let col: Vec<f32> = (0..12).map(|c| chroma_f32[c * n_frames + f]).collect();
        let vals: Vec<String> = col.iter().map(|v| format!("{:.10e}", v)).collect();
        println!("CHROMA_FRAME_{}: {}", f, vals.join(" "));
    }
}
