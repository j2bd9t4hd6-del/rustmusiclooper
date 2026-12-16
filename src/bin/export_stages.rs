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
use rustfft::num_complex::Complex;
use rustfft::num_complex::ComplexFloat;
use std::io::Write;

const OUT: &str = r"C:\Projects\Rust\rustmusiclooper_testaudiofile";
const FT_WIN: usize = 384;

fn save_f32(name: &str, data: &[f32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/{name}")).expect("create");
    f.write_all(&bytes).expect("write");
    println!("  saved {name} ({} f32)", data.len());
}

fn save_f64(name: &str, data: &[f64]) {
    let bytes: Vec<u8> = data.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/{name}")).expect("create");
    f.write_all(&bytes).expect("write");
    println!("  saved {name} ({} f64)", data.len());
}

fn save_complex64(name: &str, data: &[Complex<f64>]) {
    let mut bytes = Vec::with_capacity(data.len() * 16);
    for c in data {
        bytes.extend_from_slice(&c.re.to_le_bytes());
        bytes.extend_from_slice(&c.im.to_le_bytes());
    }
    let mut f = std::fs::File::create(format!("{OUT}/{name}")).expect("create");
    f.write_all(&bytes).expect("write");
    println!("  saved {name} ({} complex128)", data.len());
}

fn save_complex64_f32_source(name: &str, data: &[Complex<f32>]) {
    let mut bytes = Vec::with_capacity(data.len() * 16);
    for c in data {
        bytes.extend_from_slice(&(c.re as f64).to_le_bytes());
        bytes.extend_from_slice(&(c.im as f64).to_le_bytes());
    }
    let mut f = std::fs::File::create(format!("{OUT}/{name}")).expect("create");
    f.write_all(&bytes).expect("write");
    println!("  saved {name} ({} complex64->128)", data.len());
}

fn main() {
    let path = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav";
    let audio = audio::load(path).expect("load");
    let rate = audio.rate as f64;
    let n_bins = N_FFT / 2 + 1;
    println!("audio: len={} rate={}", audio.audio.len(), rate);

    // --- Stage 1: STFT (f32 input -> f64 complex, matching Python's f32->f32 but we use f64) ---
    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);
    println!("STFT: n_frames={n_frames} n_bins={n_bins}");
    save_complex64("rs_01_stft.bin", &stft.data);
    save_f64("rs_01_s_power.bin", &s_power);

    // --- Stage 2: Perceptual weighting ---
    let freqs = fft_frequencies(rate, N_FFT);
    let mut s_weighted = s_power.clone();
    perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);
    save_f64("rs_02_freqs.bin", &freqs);
    save_f64("rs_02_s_weighed.bin", &s_weighted);

    // --- Stage 3: Mel + Onset ---
    let mel_fb = mel_filterbank(rate, N_FFT, N_MELS, 0.0, 8000.0);
    let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);
    let onset_env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);
    save_f64("rs_03_mel_spec.bin", &mel_spec);
    save_f64("rs_03_onset_env.bin", &onset_env);

    // --- Stage 4: Fourier tempogram (f64 PLP path) ---
    let half = FT_WIN / 2;
    let n_bins_ft = FT_WIN / 2 + 1;
    let n_ft_frames = onset_env.len() + 1;
    // Periodic Hann (matching librosa stft)
    let ft_window: Vec<f64> = (0..FT_WIN)
        .map(|k| 0.5f64 - 0.5f64 * (std::f64::consts::TAU * k as f64 / FT_WIN as f64).cos())
        .collect();

    let mut ftgram = vec![Complex::new(0.0f64, 0.0f64); n_bins_ft * n_ft_frames];
    for t in 0..n_ft_frames {
        let frame_start = t as i64 - half as i64;
        let mut buf = vec![Complex::new(0.0f64, 0.0f64); FT_WIN];
        for i in 0..FT_WIN {
            let idx = frame_start + i as i64;
            let sample = if idx >= 0 && (idx as usize) < onset_env.len() {
                onset_env[idx as usize]
            } else {
                0.0
            };
            buf[i] = Complex::new(sample * ft_window[i], 0.0);
        }
        rustmusiclooper::dsp::ducc_fft::c2c_f64(&mut buf, FT_WIN, true, 1.0).unwrap();
        let base = t * n_bins_ft;
        for f in 0..n_bins_ft {
            ftgram[base + f] = buf[f];
        }
    }

    let sr_eff = 22050.0f64;
    let tf: Vec<f64> = (0..n_bins_ft)
        .map(|k| (k as f64) * (sr_eff * 60.0 / HOP_LENGTH as f64) / FT_WIN as f64)
        .collect();

    save_complex64("rs_04_ftgram_raw.bin", &ftgram);
    save_f64("rs_04_tempo_freqs.bin", &tf);
    save_f64("rs_04_ft_window.bin", &ft_window);

    // --- Stage 5: Mask + Peak + Phase normalize ---
    let mut ft_masked = ftgram.clone();
    for t in 0..n_ft_frames {
        for f in 0..n_bins_ft {
            let bpm = tf[f];
            if bpm < 30.0 || bpm > 300.0 {
                ft_masked[t * n_bins_ft + f] = Complex::new(0.0, 0.0);
            }
        }
    }
    save_complex64("rs_05_ftgram_masked.bin", &ft_masked);

    for t in 0..n_ft_frames {
        let mut peak = 0.0f64;
        for f in 0..n_bins_ft {
            let mag = (1e6f64 * ft_masked[t * n_bins_ft + f].abs()).ln_1p();
            peak = peak.max(mag);
        }
        for f in 0..n_bins_ft {
            let mag = (1e6f64 * ft_masked[t * n_bins_ft + f].abs()).ln_1p();
            if mag < peak {
                ft_masked[t * n_bins_ft + f] = Complex::new(0.0, 0.0);
            }
        }
    }
    save_complex64("rs_05_ftgram_peak.bin", &ft_masked);

    // Phase normalize (per-frame, matching librosa)
    let mut ft_norm = ft_masked.clone();
    for t in 0..n_ft_frames {
        let frame_max = (0..n_bins_ft)
            .map(|f| ft_masked[t * n_bins_ft + f].abs())
            .fold(0.0f64, f64::max);
        let denom = (1e-10f64).sqrt() + frame_max;
        for f in 0..n_bins_ft {
            ft_norm[t * n_bins_ft + f] /= denom;
        }
    }
    save_complex64("rs_05_ftgram_norm.bin", &ft_norm);

    // ISTFT window (periodic)
    let ifft_window: Vec<f64> = (0..FT_WIN)
        .map(|k| 0.5f64 - 0.5f64 * (std::f64::consts::TAU * k as f64 / FT_WIN as f64).cos())
        .collect();
    save_f64("rs_05_ifft_window.bin", &ifft_window);

    // --- Stage 6: PLP (use the production plp function) ---
    let pulse_norm = plp::plp(&onset_env, rate, HOP_LENGTH);
    save_f64("rs_06_pulse_norm.bin", &pulse_norm);

    // Localmax
    let lm_idx = plp::localmax(&pulse_norm);
    let lm_bytes: Vec<u8> = lm_idx.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_06_localmax_idx.bin")).expect("create");
    f.write_all(&lm_bytes).expect("write");
    println!("localmax: count={}", lm_idx.len());

    // --- Stage 7: beat_track + beats_union ---
    let bpm = tempo::estimate_tempo(&onset_env, rate, HOP_LENGTH);
    let beats_dp = beat_track::beat_track(&onset_env, rate, HOP_LENGTH, bpm);
    println!("bpm={:.2} beats_dp={} beats_plp={}", bpm, beats_dp.len(), lm_idx.len());

    let mut beats: Vec<usize> = beats_dp.clone();
    beats.extend_from_slice(&lm_idx);
    beats.sort_unstable();
    beats.dedup();

    let dp_bytes: Vec<u8> = beats_dp.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_07_beats_dp.bin")).expect("create");
    f.write_all(&dp_bytes).expect("write");

    let plp_bytes: Vec<u8> = lm_idx.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_07_beats_plp.bin")).expect("create");
    f.write_all(&plp_bytes).expect("write");

    let union_bytes: Vec<u8> = beats.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_07_beats_union.bin")).expect("create");
    f.write_all(&union_bytes).expect("write");
    println!("beats_union={}", beats.len());

    println!("\nAll Rust stages exported.");
}
