//! Tempo (BPM) estimation matching librosa's `feature.tempo`.
//!
//! Pipeline (1:1 with librosa):
//!   1. `tempogram(onset_envelope, sr, hop_length, win_length)`:
//!        - center=True: pad with `linear_ramp` (win_length//2 each side)
//!        - frame with hop=1, window with symmetric Hann (fftbins=True)
//!        - FFT autocorrelate each frame, normalize to l-infinity
//!   2. `aggregate = np.mean(tg, axis=-1)` (global tempogram)
//!   3. `tempo_frequencies(win_length)`: bpms[k] = 60*sr/(hop*k)
//!   4. Weight with pseudo-log-normal prior (start_bpm=120, std_bpm=1.0,
//!      max_tempo=320), argmax of `log1p(1e6*tg) + logprior`.

use crate::dsp::ducc_fft;

const AC_SIZE: f64 = 8.0;
const START_BPM: f64 = 120.0;
const STD_BPM: f64 = 1.0;
const MAX_TEMPO: f64 = 320.0;

/// Estimate the global tempo (BPM) from an onset strength envelope.
///
/// Matches `librosa.beat.beat_track(onset_envelope=env)` which calls
/// `librosa.feature.tempo` with the DEFAULT `sr=22050` (PyMusicLooper does
/// not pass `sr` to `beat_track`).
pub fn estimate_tempo(env: &[f64], _sr: f64, hop_length: usize) -> f64 {
    let sr = 22050.0f64;
    let n = env.len();
    if n < 4 {
        return START_BPM;
    }

    let win_length = (AC_SIZE * sr / hop_length as f64) as usize;
    let win_length = win_length.max(2);

    let tg = tempogram(env, win_length);

    let n_frames = tg.len() / win_length;
    let mut global = vec![0.0f64; win_length];
    for k in 0..win_length {
        let mut acc = 0.0f64;
        for t in 0..n_frames {
            acc += tg[k * n_frames + t];
        }
        global[k] = acc / n_frames as f64;
    }

    let bpms: Vec<f64> = (1..win_length)
        .map(|k| 60.0 * sr / (hop_length as f64 * k as f64))
        .collect();

    let log_start = (START_BPM).log2();
    let max_idx = (1..win_length)
        .find(|&k| 60.0 * sr / (hop_length as f64 * k as f64) < MAX_TEMPO)
        .map(|k| k - 1)
        .unwrap_or(0);
    let logprior: Vec<f64> = (1..win_length)
        .map(|k| {
            let bpm = 60.0 * sr / (hop_length as f64 * k as f64);
            if k < max_idx {
                f64::NEG_INFINITY
            } else {
                let d = (bpm.log2() - log_start) / STD_BPM;
                -0.5 * d * d
            }
        })
        .collect();

    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for k in 1..win_length {
        let tg_val = global[k];
        if tg_val.is_nan() {
            continue;
        }
        let score = (1e6 * tg_val + 1.0).ln() + logprior[k - 1];
        if score > best_score {
            best_score = score;
            best_idx = k - 1;
        }
    }

    bpms[best_idx]
}

/// `librosa.feature.tempogram(onset_envelope, win_length, center=True,
/// window="hann", norm=np.inf)`.
///
/// Returns `[win_length][n]` row-major (lag, frame), l-infinity normalized.
///
/// Optimized: a single complex buffer `spec` is reused across frames and is
/// filled *directly* with the windowed real samples (imag = 0), avoiding the
/// previous per-frame `buf -> spec` complex copy. The power spectrum
/// `|X[k]|^2` is computed in-place, then the inverse FFT uses the same buffer.
fn tempogram(env: &[f64], win_length: usize) -> Vec<f64> {
    let n = env.len();

    let pad = win_length / 2;
    let mut padded = vec![0.0f64; n + 2 * pad];
    for i in 0..pad {
        let frac = (i as f64 + 1.0) / (pad as f64 + 1.0);
        padded[i] = env[0] * frac;
    }
    padded[pad..pad + n].copy_from_slice(env);
    for i in 0..pad {
        let frac = (i as f64 + 1.0) / (pad as f64 + 1.0);
        padded[pad + n + i] = env[n - 1] * (1.0 - frac);
    }

    let window = symmetric_hann(win_length);

    let mut out = vec![0.0f64; win_length * n];

    let fft_len = next_fast_len(2 * win_length - 1);

    // Single reused complex buffer (avoids per-frame allocation + copy).
    let mut spec = vec![rustfft::num_complex::Complex::new(0.0, 0.0); fft_len];

    for t in 0..n {
        // Fill the windowed real frame directly into `spec` (imag = 0).
        for k in 0..win_length {
            spec[k] = rustfft::num_complex::Complex::new(padded[t + k] * window[k], 0.0);
        }
        for k in win_length..fft_len {
            spec[k] = rustfft::num_complex::Complex::new(0.0, 0.0);
        }

        // Forward FFT, then in-place power spectrum |X[k]|^2 (real).
        ducc_fft::c2c_f64(&mut spec, fft_len, true, 1.0).unwrap();
        for c in spec.iter_mut() {
            let p = c.re * c.re + c.im * c.im;
            *c = rustfft::num_complex::Complex::new(p, 0.0);
        }

        // Inverse FFT -> autocorrelation (real part).
        ducc_fft::c2c_f64(&mut spec, fft_len, false, 1.0 / fft_len as f64).unwrap();
        for k in 0..win_length {
            out[k * n + t] = spec[k].re;
        }

        // Normalize by max (l-infinity norm).
        let mut mx = f64::NEG_INFINITY;
        for k in 0..win_length {
            let v = out[k * n + t];
            if v > mx {
                mx = v;
            }
        }
        if mx > 0.0 && mx.is_finite() {
            for k in 0..win_length {
                out[k * n + t] /= mx;
            }
        }
    }

    out
}

/// Symmetric Hann window (scipy `get_window("hann", N, fftbins=True)`):
/// `w[k] = 0.5 - 0.5 * cos(2*pi*k / (N-1))`, k = 0..N-1.
fn symmetric_hann(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0f64; n];
    }
    let denom = (n - 1) as f64;
    (0..n)
        .map(|k| 0.5 - 0.5 * (std::f64::consts::TAU * k as f64 / denom).cos())
        .collect()
}

/// Approximate scipy.fft.next_fast_len: round up to a highly composite number.
/// For our purposes (autocorrelation length ~1500), rounding up to the next
/// power of 2 is sufficient and gives identical autocorrelation results.
fn next_fast_len(n: usize) -> usize {
    n.next_power_of_two()
}
