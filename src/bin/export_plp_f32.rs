use rustmusiclooper::audio;
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::stft::{power_from_stft, stft_centered};
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
use rustmusiclooper::dsp::window::hann_periodic;
use rustmusiclooper::dsp::plp;
use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS};
use std::io::Write;

fn main() {
    let path = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav";
    let audio = audio::load(path).expect("load");
    let rate = audio.rate as f64;
    let n_bins = N_FFT / 2 + 1;
    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);

    let freqs = fft_frequencies(rate, N_FFT);
    let mut s_weighted = s_power.clone();
    perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);

    let mel_fb = mel_filterbank(rate, N_FFT, N_MELS, 0.0, 8000.0);
    let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);

    let env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);

    // f32 PLP
    let env_f32: Vec<f32> = env.iter().map(|&v| v as f32).collect();
    let pulse_f32 = plp::plp_f32(&env_f32, HOP_LENGTH);
    let lm_f32 = plp::localmax_f32(&pulse_f32);
    println!("f32 PLP: pulse len={}, localmax={}", pulse_f32.len(), lm_f32.len());

    // f64 PLP (for reference)
    let pulse_f64 = plp::plp(&env, rate, HOP_LENGTH);
    let lm_f64 = plp::localmax(&pulse_f64);
    println!("f64 PLP: pulse len={}, localmax={}", pulse_f64.len(), lm_f64.len());

    // Export f32 pulse
    let mut f = std::fs::File::create(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\rs_pulse_f32.bin").expect("create");
    let bytes: Vec<u8> = pulse_f32.iter().flat_map(|&v| v.to_le_bytes()).collect();
    f.write_all(&bytes).expect("write");
    println!("saved rs_pulse_f32.bin");

    // Export localmax indices
    for (name, lm) in [("f32", &lm_f32), ("f64", &lm_f64)] {
        let mut f = std::fs::File::create(format!(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\rs_localmax_{}.bin", name)).expect("create");
        let bytes: Vec<u8> = lm.iter().flat_map(|&v| v.to_le_bytes()).collect();
        f.write_all(&bytes).expect("write");
        println!("saved rs_localmax_{}.bin ({} peaks)", name, lm.len());
    }
}
