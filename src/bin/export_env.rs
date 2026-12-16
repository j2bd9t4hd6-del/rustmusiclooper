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
    println!("env len={}", env.len());

    let pulse = plp::plp(&env, rate, HOP_LENGTH);
    println!("pulse len={}", pulse.len());

    // Export env and pulse as f64 binary
    let mut f = std::fs::File::create(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\rs_onset_env.bin").expect("create");
    let bytes: Vec<u8> = env.iter().flat_map(|&v| v.to_le_bytes()).collect();
    f.write_all(&bytes).expect("write");
    println!("saved rs_onset_env.bin ({} bytes)", bytes.len());

    let mut f = std::fs::File::create(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\rs_pulse.bin").expect("create");
    let bytes: Vec<u8> = pulse.iter().flat_map(|&v| v.to_le_bytes()).collect();
    f.write_all(&bytes).expect("write");
    println!("saved rs_pulse.bin ({} bytes)", bytes.len());
}
