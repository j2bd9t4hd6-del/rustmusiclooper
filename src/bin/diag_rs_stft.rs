fn main() {
    let audio_path = std::env::args().nth(1).unwrap();

    let audio = rustmusiclooper::audio::load(&audio_path).expect("failed to load audio");
    
    let n_bins = rustmusiclooper::analysis::N_FFT / 2 + 1;
    let rate = audio.rate;
    
    // STFT
    let window = rustmusiclooper::dsp::window::hann_periodic(rustmusiclooper::analysis::N_FFT);
    let stft = rustmusiclooper::dsp::stft::stft_centered(&audio.audio, rustmusiclooper::analysis::N_FFT, rustmusiclooper::analysis::HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = rustmusiclooper::dsp::stft::power_from_stft(&stft);
    
    println!("n_frames={}", n_frames);
    println!("S_power[0:3, 0:3]:");
    for f in 0..3 {
        let vals: Vec<String> = (0..3).map(|t| format!("{:.5}", s_power[f * n_frames + t])).collect();
        println!("  [{}]", vals.join(", "));
    }
    println!("S_power[100:103, 0:3]:");
    for f in 100..103 {
        let vals: Vec<String> = (0..3).map(|t| format!("{:.5}", s_power[f * n_frames + t])).collect();
        println!("  [{}]", vals.join(", "));
    }
    println!("S_power[500:503, 0:3]:");
    for f in 500..503 {
        let vals: Vec<String> = (0..3).map(|t| format!("{:.5}", s_power[f * n_frames + t])).collect();
        println!("  [{}]", vals.join(", "));
    }
}
