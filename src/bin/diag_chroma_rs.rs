//! Diagnostic: export chroma and power values from Rust for comparison.
//!
//! Usage: cargo run --release --bin diag_chroma_rs <audio_path> <output_dir>

use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: diag_chroma_rs <audio_path> <output_dir>");
        std::process::exit(2);
    }
    let audio_path = &args[1];
    let out_dir = &args[2];

    let audio = rustmusiclooper::audio::load(audio_path).expect("load audio");
    let rate = audio.rate;

    use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS, N_CHROMA};
    use rustmusiclooper::dsp::stft::{stft_centered, power_from_stft};
    use rustmusiclooper::dsp::chroma::{chroma_filterbank_f32, chroma_stft_f32};
    use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
    use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
    use rustmusiclooper::dsp::window::hann_periodic;
    use rustmusiclooper::dsp::power_db::power_to_db_ref_median;
    use rustmusiclooper::dsp::onset::onset_strength;

    let n_bins = N_FFT / 2 + 1;

    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);

    let est_tuning = rustmusiclooper::dsp::tuning::estimate_tuning(&s_power, n_bins, n_frames, rate as f64, N_FFT);
    let chroma_fb = chroma_filterbank_f32(rate as f64, N_FFT, est_tuning, N_CHROMA);
    let chroma_f32 = chroma_stft_f32(&s_power, n_bins, n_frames, &chroma_fb, N_CHROMA);
    let chroma: Vec<f64> = chroma_f32.iter().map(|&v| v as f64).collect();

    let freqs = fft_frequencies(rate as f64, N_FFT);
    let mut s_weighted = s_power.clone();
    perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);

    let mel_fb = mel_filterbank(rate as f64, N_FFT, N_MELS, 0.0, 8000.0);
    let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);

    let mut power_db = s_weighted.clone();
    power_to_db_ref_median(&mut power_db);

    let env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);

    let bpm = rustmusiclooper::dsp::tempo::estimate_tempo(&env, rate as f64, HOP_LENGTH);
    let beats_dp = rustmusiclooper::dsp::beat_track::beat_track(&env, rate as f64, HOP_LENGTH, bpm);
    let pulse = rustmusiclooper::dsp::plp::plp(&env, rate as f64, HOP_LENGTH);
    let beats_plp = rustmusiclooper::dsp::plp::localmax(&pulse);

    let mut beats: Vec<usize> = beats_dp.clone();
    beats.extend_from_slice(&beats_plp);
    beats.sort_unstable();
    beats.dedup();

    println!("bpm={:.1} beats_dp={} beats_plp={} beats_union={}", bpm, beats_dp.len(), beats_plp.len(), beats.len());
    println!("n_frames={}", n_frames);

    // Save chroma as f64 (row-major: chroma[c * n_frames + t])
    let chroma_path = Path::new(out_dir).join("rs_diag_chroma.bin");
    let chroma_bytes: Vec<u8> = chroma.iter().flat_map(|v| v.to_ne_bytes()).collect();
    std::fs::write(&chroma_path, &chroma_bytes).unwrap();
    println!("saved {}", chroma_path.display());

    // Save s_power as f64
    let s_power_path = Path::new(out_dir).join("rs_diag_s_power.bin");
    let s_power_bytes: Vec<u8> = s_power.iter().flat_map(|v| v.to_ne_bytes()).collect();
    std::fs::write(&s_power_path, &s_power_bytes).unwrap();
    println!("saved {}", s_power_path.display());

    // Save s_weighted as f64
    let s_weighted_path = Path::new(out_dir).join("rs_diag_s_weighted.bin");
    let s_weighted_bytes: Vec<u8> = s_weighted.iter().flat_map(|v| v.to_ne_bytes()).collect();
    std::fs::write(&s_weighted_path, &s_weighted_bytes).unwrap();
    println!("saved {}", s_weighted_path.display());

    // Save power_db as f64
    let power_db_path = Path::new(out_dir).join("rs_diag_power_db.bin");
    let power_db_bytes: Vec<u8> = power_db.iter().flat_map(|v| v.to_ne_bytes()).collect();
    std::fs::write(&power_db_path, &power_db_bytes).unwrap();
    println!("saved {}", power_db_path.display());

    // Save beats as u64
    let beats_path = Path::new(out_dir).join("rs_diag_beats.bin");
    let beats_bytes: Vec<u8> = beats.iter().flat_map(|v| (*v as u64).to_ne_bytes()).collect();
    std::fs::write(&beats_path, &beats_bytes).unwrap();
    println!("saved {} ({} beats)", beats_path.display(), beats.len());

    // Print chroma at specific frames (first 20 beats)
    println!("\nChroma at first 20 beat frames:");
    println!("{:5} | {}", "frame", (0..N_CHROMA).map(|c| format!("c{:02}", c)).collect::<Vec<_>>().join(" "));
    for &b in beats.iter().take(20) {
        let vals: Vec<String> = (0..N_CHROMA).map(|c| format!("{:.4}", chroma[c * n_frames + b])).collect();
        println!("{:5} | {}", b, vals.join(" "));
    }

    // Print s_power max at specific frames
    println!("\nS_power max at first 20 beat frames:");
    for &b in beats.iter().take(20) {
        let mx = (0..n_bins).map(|f| s_power[f * n_frames + b]).fold(0.0f64, f64::max);
        println!("{:5} | s_power_max={:.6}", b, mx);
    }
}
