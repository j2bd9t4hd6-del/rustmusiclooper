//! Test: compare Rust and Python tuning estimates.
//!
//! Usage: cargo run --release --bin test_tuning_rs <audio_path>

use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: test_tuning_rs <audio_path>");
        std::process::exit(2);
    }
    let audio_path = &args[1];

    let audio = rustmusiclooper::audio::load(audio_path).expect("load audio");
    let rate = audio.rate;

    use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH};
    use rustmusiclooper::dsp::stft::{stft_centered, power_from_stft};
    use rustmusiclooper::dsp::window::hann_periodic;
    use rustmusiclooper::dsp::tuning;

    let n_bins = N_FFT / 2 + 1;
    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);

    let est = tuning::estimate_tuning(&s_power, n_bins, n_frames, rate as f64, N_FFT);
    println!("Rust estimated tuning: {:.4}", est);
}
