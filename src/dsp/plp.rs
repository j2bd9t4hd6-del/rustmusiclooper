//! Predominant Local Pulse (PLP) estimation, matching librosa's `beat.plp`.
//!
//! Pipeline (Grosche & Muller 2011):
//!   1. Compute the Fourier tempogram (STFT of the onset envelope with
//!      `n_fft=win_length`, `hop_length=1`, Hann window, center=True).
//!   2. Mask out tempo bins below `tempo_min` and above `tempo_max`.
//!   3. Keep only the peak bin per frame (zero out everything below the max).
//!   4. Normalize to retain phase information only.
//!   5. Invert with ISTFT (center=True, Griffin-Lim) to get the pulse curve.
//!   6. Clip negatives and normalize.
//!
//! The local maxima of the returned pulse are additional beat candidates that
//! PyMusicLooper unions with the DP `beat_track` results.

use crate::dsp::window::hann_periodic;
use rustfft::num_complex::Complex;
use rustfft::num_complex::ComplexFloat;
use rustfft::FftPlanner;

const TINY: f64 = 1e-10;

/// Default PLP parameters (librosa defaults).
pub const WIN_LENGTH: usize = 384;
pub const TEMPO_MIN: f64 = 30.0;
pub const TEMPO_MAX: f64 = 300.0;

/// Compute the predominant local pulse from an onset strength envelope.
///
/// Matches `librosa.beat.plp(onset_envelope=env)` which uses the DEFAULT
/// `sr=22050` (PyMusicLooper does not pass `sr` to `plp`).
pub fn plp(env: &[f32], _sr: f32, hop_length: usize) -> Vec<f32> {
    plp_inner(env, hop_length)
}

fn plp_inner(env: &[f32], hop_length: usize) -> Vec<f32> {
    let n = env.len();
    if n < 4 {
        return vec![0.0f32; n];
    }

    let n_fft = WIN_LENGTH;
    let half = n_fft / 2;

    // --- 1. Fourier tempogram: STFT with center=True, hop=1, window="hann" ---
    let win: Vec<f64> = hann_periodic(n_fft).into_iter().map(|w| w as f64).collect();
    let n_bins = n_fft / 2 + 1;
    // center=True: padded length = n + 2*half = n + n_fft
    // n_frames = (n + n_fft - n_fft) // 1 + 1 = n + 1
    let n_frames = n + 1;

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n_fft);

    // Build the Fourier tempogram: `[n_bins][n_frames]`.
    // Frame t is centered at env[t-half], covering env[t-half .. t-half+n_fft].
    // With zero-padding: env indices < 0 or >= n are 0.
    let mut ftgram = vec![Complex::new(0.0f64, 0.0f64); n_bins * n_frames];
    for t in 0..n_frames {
        let frame_start = t as i64 - half as i64;
        let mut buf = vec![Complex::new(0.0f64, 0.0f64); n_fft];
        for i in 0..n_fft {
            let idx = frame_start + i as i64;
            let sample = if idx >= 0 && (idx as usize) < n {
                env[idx as usize] as f64
            } else {
                0.0
            };
            buf[i] = Complex::new(sample * win[i], 0.0);
        }
        fft.process(&mut buf);
        let base = t * n_bins;
        for f in 0..n_bins {
            ftgram[base + f] = buf[f];
        }
    }

    // --- 2. Tempo masking ---
    // PyMusicLooper doesn't pass sr to plp, so librosa uses default sr=22050
    let sr_eff = 22050.0f64;
    let tempo_freqs: Vec<f64> = (0..n_bins)
        .map(|k| (k as f64) * (sr_eff * 60.0 / hop_length as f64) / n_fft as f64)
        .collect();

    for t in 0..n_frames {
        for f in 0..n_bins {
            let bpm = tempo_freqs[f];
            if bpm < TEMPO_MIN || bpm > TEMPO_MAX {
                ftgram[t * n_bins + f] = Complex::new(0.0, 0.0);
            }
        }
    }

    // --- 3. Peak-only filter (discard below peak) ---
    let mut ftmag = vec![0.0f64; n_bins * n_frames];
    for i in 0..ftgram.len() {
        let c = &ftgram[i];
        ftmag[i] = (1e6f64 * c.abs()).ln_1p();
    }

    for t in 0..n_frames {
        let mut peak = 0.0f64;
        for f in 0..n_bins {
            peak = peak.max(ftmag[t * n_bins + f]);
        }
        for f in 0..n_bins {
            if ftmag[t * n_bins + f] < peak {
                ftgram[t * n_bins + f] = Complex::new(0.0, 0.0);
            }
        }
    }

    // --- 4. Phase normalize ---
    for t in 0..n_frames {
        let mut mx = 0.0f64;
        for f in 0..n_bins {
            mx = mx.max(ftgram[t * n_bins + f].abs());
        }
        let denom = TINY.sqrt() + mx;
        for f in 0..n_bins {
            ftgram[t * n_bins + f] /= denom;
        }
    }

    // --- 5. ISTFT with center=True (matching librosa.istft) ---
    let pulse_raw = istft_centered(&ftgram, n_fft, 1, &win, Some(n));

    // --- 6. Clip negatives + normalize ---
    let mut pulse = vec![0.0f32; n];
    for i in 0..n {
        let v = pulse_raw.get(i).copied().unwrap_or(0.0);
        pulse[i] = v.max(0.0) as f32;
    }
    let mx = pulse.iter().cloned().fold(0.0f32, f32::max);
    if mx > 1e-10f32 {
        for v in pulse.iter_mut() {
            *v /= mx;
        }
    }

    pulse
}

/// Inverse STFT with center=True, matching librosa's `istft` implementation.
///
/// librosa's istft with center=True:
/// - start_frame = ceil(n_fft/2 / hop_length) = n_fft/2 (for hop=1)
/// - Head block: overlap-add frames [0..start_frame) into a buffer, then
///   read from offset n_fft/2.
/// - Main block: overlap-add frames [start_frame..n_frames) at
///   offset = start_frame * hop - n_fft/2.
/// - Normalize by sum of squared window (also centered).
fn istft_centered(
    spectrum: &[Complex<f64>],
    n_fft: usize,
    hop_length: usize,
    window: &[f64],
    length: Option<usize>,
) -> Vec<f64> {
    debug_assert_eq!(window.len(), n_fft);
    let n_bins = n_fft / 2 + 1;
    let n_frames = spectrum.len() / n_bins;
    let half = n_fft / 2;

    let mut planner = FftPlanner::new();
    let ifft = planner.plan_fft_inverse(n_fft);

    let target_len = length.unwrap_or(0);

    // start_frame: first frame that doesn't depend on padding
    let start_frame = (half / hop_length).max(1);

    // Pre-compute the inverse FFT of each frame (real output)
    let mut frames = vec![vec![0.0f64; n_fft]; n_frames];
    for t in 0..n_frames {
        let mut buf = vec![Complex::new(0.0f64, 0.0f64); n_fft];
        let base = t * n_bins;
        for f in 0..n_bins {
            buf[f] = spectrum[base + f];
        }
        for f in 1..(n_fft / 2) {
            buf[n_fft - f] = Complex::new(buf[f].re, -buf[f].im);
        }
        ifft.process(&mut buf);
        for i in 0..n_fft {
            frames[t][i] = buf[i].re * window[i];
        }
    }

    // Head buffer: overlap-add frames [0..start_frame)
    let head_len = n_fft + hop_length * (start_frame - 1);
    let mut head_buffer = vec![0.0f64; head_len];
    for t in 0..start_frame {
        let offset = t * hop_length;
        for i in 0..n_fft {
            head_buffer[offset + i] += frames[t][i];
        }
    }

    // Main output buffer
    // offset compensates for frame alignment: start_frame * hop - n_fft/2
    let offset = start_frame * hop_length - half;
    let main_len = n_fft + hop_length * (n_frames - start_frame - 1);
    let total_raw = half + main_len; // full unpadded length

    let mut y = vec![0.0f64; total_raw.max(target_len)];

    // Copy head: y[0..] = head_buffer[half..]
    let head_copy_len = (head_len - half).min(y.len());
    for i in 0..head_copy_len {
        y[i] = head_buffer[half + i];
    }

    // Main block: overlap-add frames [start_frame..n_frames)
    for t in start_frame..n_frames {
        let frame_pos = (t - start_frame) * hop_length;
        let write_start = frame_pos + offset;
        for i in 0..n_fft {
            let idx = write_start + i;
            if idx < y.len() {
                y[idx] += frames[t][i];
            }
        }
    }

    // Normalize by sum of squared window (centered)
    // ifft_window_sum: for each position, sum of window[i]^2 over all frames covering it
    // With center=True, start = n_fft/2
    let mut window_sum = vec![0.0f64; total_raw.max(target_len)];
    for t in 0..n_frames {
        let frame_pos = t * hop_length;
        for i in 0..n_fft {
            let idx = frame_pos + i;
            if idx < window_sum.len() {
                window_sum[idx] += window[i] * window[i];
            }
        }
    }
    // Center: shift by half, fix_length to target
    for i in 0..y.len() {
        let ws_idx = i + half;
        if ws_idx < window_sum.len() && window_sum[ws_idx] > f64::EPSILON {
            y[i] /= window_sum[ws_idx];
        }
    }

    // Truncate to target length
    if let Some(len) = length {
        y.truncate(len.min(y.len()));
    }

    y
}

/// Find local maxima of a signal (librosa.util.localmax).
///
/// An element `x[i]` is a local maximum if `x[i] > x[i-1]` and
/// `x[i] >= x[i+1]`. The first element is never a local maximum.
/// Returns the indices (ascending).
pub fn localmax(x: &[f32]) -> Vec<usize> {
    let n = x.len();
    if n < 2 {
        return vec![];
    }
    let mut out = Vec::new();
    for i in 1..n {
        let left = x[i] > x[i - 1];
        let right = if i == n - 1 { true } else { x[i] >= x[i + 1] };
        if left && right {
            out.push(i);
        }
    }
    out
}
