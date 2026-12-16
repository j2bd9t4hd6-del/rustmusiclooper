use rustmusiclooper::audio;
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::stft::{power_from_stft, stft_centered};
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak, a_weighting};
use rustmusiclooper::dsp::window::hann_periodic;
use rustmusiclooper::dsp::power_db::power_to_db_ref_peak;
use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use rustfft::num_complex::ComplexFloat;
use std::io::Write;

const OUT: &str = r"C:\Projects\Rust\rustmusiclooper_testaudiofile";
const FT_WIN_LENGTH: usize = 384;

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

fn save_complex(name: &str, data: &[Complex<f32>]) {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for c in data {
        bytes.extend_from_slice(&c.re.to_le_bytes());
        bytes.extend_from_slice(&c.im.to_le_bytes());
    }
    let mut f = std::fs::File::create(format!("{OUT}/{name}")).expect("create");
    f.write_all(&bytes).expect("write");
    println!("  saved {name} ({} complex64)", data.len());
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

fn main() {
    let path = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav";
    let audio = audio::load(path).expect("load");
    let rate = audio.rate as f64;
    let n_bins = N_FFT / 2 + 1;

    // --- Task 1: STFT ---
    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);

    // Convert complex64 STFT to f32 pairs for export
    // Our STFT is already f64 complex; export as f64
    save_complex64("rs_01_stft.bin", &stft.data);
    save_f64("rs_01_s_power.bin", &s_power);
    save_f32("rs_01_window.bin", &window);
    println!("Task 1: STFT n_frames={n_frames}");

    // --- Task 2: Perceptual Weighting ---
    let freqs = fft_frequencies(rate, N_FFT);
    let aw = a_weighting(&freqs);
    // power_to_db (ref=peak) on s_power
    let mut pdb = s_power.clone();
    power_to_db_ref_peak(&mut pdb);
    // S_weighed = pdb + offset
    let mut s_weighted = pdb.clone();
    for t in 0..n_frames {
        for f in 0..n_bins {
            s_weighted[f * n_frames + t] += aw[f];
        }
    }

    save_f64("rs_02_freqs.bin", &freqs);
    save_f64("rs_02_a_weighting.bin", &aw);
    save_f64("rs_02_power_to_db.bin", &pdb);
    save_f64("rs_02_s_weighted.bin", &s_weighted);
    println!("Task 2: freqs len={}", freqs.len());

    // --- Task 3: Mel + Onset ---
    let mel_fb = mel_filterbank(rate, N_FFT, N_MELS, 0.0, 8000.0);
    let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);
    let onset_env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);

    save_f64("rs_03_mel_fb.bin", &mel_fb);
    save_f64("rs_03_mel_spec.bin", &mel_spec);
    save_f64("rs_03_onset_env.bin", &onset_env);
    println!("Task 3: mel_spec len={}, onset len={}", mel_spec.len(), onset_env.len());

    // --- Task 4: Fourier Tempogram ---
    let n_fft_ft = FT_WIN_LENGTH;
    let half = n_fft_ft / 2;
    let n_bins_ft = n_fft_ft / 2 + 1;
    let n_ft_frames = onset_env.len() + 1;

    // Symmetric Hann window (matching librosa get_window("hann", 384, fftbins=False))
    let ft_window: Vec<f64> = (0..n_fft_ft)
        .map(|k| 0.5f64 - 0.5f64 * (std::f64::consts::TAU * k as f64 / (n_fft_ft - 1) as f64).cos())
        .collect();

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n_fft_ft);

    let mut ftgram = vec![Complex::new(0.0f64, 0.0f64); n_bins_ft * n_ft_frames];
    for t in 0..n_ft_frames {
        let frame_start = t as i64 - half as i64;
        let mut buf = vec![Complex::new(0.0f64, 0.0f64); n_fft_ft];
        for i in 0..n_fft_ft {
            let idx = frame_start + i as i64;
            let sample = if idx >= 0 && (idx as usize) < onset_env.len() {
                onset_env[idx as usize]
            } else {
                0.0
            };
            buf[i] = Complex::new(sample * ft_window[i], 0.0);
        }
        fft.process(&mut buf);
        let base = t * n_bins_ft;
        for f in 0..n_bins_ft {
            ftgram[base + f] = buf[f];
        }
    }

    // Tempo frequencies
    let sr_eff = 22050.0f64;
    let tf: Vec<f64> = (0..n_bins_ft)
        .map(|k| (k as f64) * (sr_eff * 60.0 / HOP_LENGTH as f64) / n_fft_ft as f64)
        .collect();

    save_complex64("rs_04_ftgram_raw.bin", &ftgram);
    save_f64("rs_04_tempo_freqs.bin", &tf);
    save_f64("rs_04_ft_window.bin", &ft_window);
    println!("Task 4: ftgram frames={n_ft_frames}");

    // --- Task 5: ISTFT intermediate ---
    // Mask
    let mut ft_masked = ftgram.clone();
    for t in 0..n_ft_frames {
        for f in 0..n_bins_ft {
            let bpm = tf[f];
            if bpm < 30.0 || bpm > 300.0 {
                ft_masked[t * n_bins_ft + f] = Complex::new(0.0, 0.0);
            }
        }
    }
    // Peak filter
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
    // Phase normalize (global max)
    let global_max = ft_masked.iter().map(|c| c.abs()).fold(0.0f64, f64::max);
    let denom = (1e-10f64).sqrt() + global_max;
    let mut ft_norm = ft_masked.clone();
    for c in ft_norm.iter_mut() {
        *c /= denom;
    }

    // ifft_window (periodic, matching librosa get_window("hann", 384, fftbins=True))
    let ifft_window: Vec<f64> = (0..n_fft_ft)
        .map(|k| 0.5f64 - 0.5f64 * (std::f64::consts::TAU * k as f64 / n_fft_ft as f64).cos())
        .collect();

    // window_sumsquare (f32, matching librosa default dtype=np.float32)
    let ws_len = n_fft_ft + 1 * (n_ft_frames - 1);
    let mut ws: Vec<f32> = vec![0.0f32; ws_len];
    for t in 0..n_ft_frames {
        let start = t * 1;
        for i in 0..n_fft_ft {
            let idx = start + i;
            if idx < ws_len {
                ws[idx] += ifft_window[i] as f32 * ifft_window[i] as f32;
            }
        }
    }

    save_complex64("rs_05_ftgram_masked.bin", &ft_masked);
    save_complex64("rs_05_ftgram_norm.bin", &ft_norm);
    save_f64("rs_05_ifft_window.bin", &ifft_window);
    save_f32("rs_05_window_sumsquare.bin", &ws);
    println!("Task 5: ws len={ws_len}");

    // --- Task 6: ISTFT + PLP output ---
    // ISTFT with center=True
    let n = onset_env.len();
    let start_frame = (half / 1).max(1);
    let mut planner2 = FftPlanner::new();
    let ifft = planner2.plan_fft_inverse(n_fft_ft);

    let mut frames = vec![vec![0.0f64; n_fft_ft]; n_ft_frames];
    for t in 0..n_ft_frames {
        let mut buf = vec![Complex::new(0.0f64, 0.0f64); n_fft_ft];
        let base = t * n_bins_ft;
        for f in 0..n_bins_ft {
            buf[f] = ft_norm[base + f];
        }
        for f in 1..(n_fft_ft / 2) {
            buf[n_fft_ft - f] = Complex::new(buf[f].re, -buf[f].im);
        }
        ifft.process(&mut buf);
        for i in 0..n_fft_ft {
            frames[t][i] = buf[i].re * ifft_window[i];
        }
    }

    let head_len = n_fft_ft + 1 * (start_frame - 1);
    let mut head_buffer = vec![0.0f64; head_len];
    for t in 0..start_frame {
        for i in 0..n_fft_ft {
            head_buffer[t + i] += frames[t][i];
        }
    }

    let offset = start_frame * 1 - half;
    let main_len = n_fft_ft + 1 * (n_ft_frames - start_frame - 1);
    let total_raw = half + main_len;
    let mut y = vec![0.0f64; total_raw.max(n)];

    let head_copy_len = (head_len - half).min(y.len());
    for i in 0..head_copy_len {
        y[i] = head_buffer[half + i];
    }

    for t in start_frame..n_ft_frames {
        let frame_pos = (t - start_frame) * 1;
        let write_start = frame_pos + offset;
        for i in 0..n_fft_ft {
            let idx = write_start + i;
            if idx < y.len() {
                y[idx] += frames[t][i];
            }
        }
    }

    // Normalize by window_sumsquare (f32!)
    for i in 0..y.len() {
        let ws_idx = i + half;
        if ws_idx < ws.len() && ws[ws_idx] > f32::EPSILON {
            y[i] /= ws[ws_idx] as f64;
        }
    }

    let pulse_raw: Vec<f64> = y.into_iter().take(n).collect();

    // Clip + normalize
    let mut pulse: Vec<f64> = pulse_raw.iter().map(|&v| v.max(0.0)).collect();
    let mx = pulse.iter().cloned().fold(0.0f64, f64::max);
    if mx > 1e-10f64 {
        for v in pulse.iter_mut() {
            *v /= mx;
        }
    }

    // Localmax
    let mut lm_idx = Vec::new();
    for i in 1..pulse.len() {
        let left = pulse[i] > pulse[i - 1];
        let right = if i == pulse.len() - 1 { true } else { pulse[i] >= pulse[i + 1] };
        if left && right {
            lm_idx.push(i);
        }
    }

    save_f64("rs_06_pulse_raw.bin", &pulse_raw);
    save_f64("rs_06_pulse_norm.bin", &pulse);
    let lm_bytes: Vec<u8> = lm_idx.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_06_localmax_idx.bin")).expect("create");
    f.write_all(&lm_bytes).expect("write");
    println!("Task 6: pulse len={}, localmax={}", pulse.len(), lm_idx.len());

    println!("\nAll arrays saved.");
}
