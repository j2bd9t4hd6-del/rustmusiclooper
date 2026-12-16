use rustmusiclooper::audio;
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::stft::{power_from_stft, stft_centered};
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
use rustmusiclooper::dsp::window::hann_periodic;
use rustmusiclooper::dsp::plp;
use rustmusiclooper::dsp::beat_track;
use rustmusiclooper::dsp::tempo;
use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS};
use std::io::Write;

const OUT: &str = r"C:\Projects\Rust\rustmusiclooper_testaudiofile";

fn analyze(path: &str, tag: &str) {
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
    let onset_env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);

    let pulse = plp::plp(&onset_env, rate, HOP_LENGTH);
    let lm = plp::localmax(&pulse);

    let bpm = tempo::estimate_tempo(&onset_env, rate, HOP_LENGTH);
    let beats_dp = beat_track::beat_track(&onset_env, rate, HOP_LENGTH, bpm);

    let mut beats: Vec<usize> = beats_dp.clone();
    beats.extend_from_slice(&lm);
    beats.sort_unstable();
    beats.dedup();

    println!("{}: bpm={:.2} beats_dp={} beats_plp={} beats_union={}", tag, bpm, beats_dp.len(), lm.len(), beats.len());

    // Save
    let pulse_bytes: Vec<u8> = pulse.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_{tag}_pulse.bin")).expect("create");
    f.write_all(&pulse_bytes).expect("write");

    let lm_bytes: Vec<u8> = lm.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_{tag}_lm.bin")).expect("create");
    f.write_all(&lm_bytes).expect("write");

    let union_bytes: Vec<u8> = beats.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_{tag}_union.bin")).expect("create");
    f.write_all(&union_bytes).expect("write");
}

fn main() {
    let dir = r"C:\Projects\Rust\rustmusiclooper_testaudiofile";
    for (f, tag) in [
        ("test_audio_gooddaycommander.wav", "gooddaycommander"),
        ("test_audio_journy.m4a", "journy"),
    ] {
        analyze(&format!("{dir}/{f}"), tag);
    }
}
