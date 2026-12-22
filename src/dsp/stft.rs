//! STFT matching `librosa.stft(y, n_fft=2048, hop_length=512, win_length=n_fft,
//! window='hann', center=True, pad_mode='constant')`.
//!
//! Returns the complex spectrum in column-major-ish layout: `S[f][t]` is the
//! FFT coefficient for frequency bin `f` at frame `t`. Only the real-input
//! `1 + n_fft/2` bins are kept (equivalent to `np.fft.rfft` / `scipy.fft.rfft`).
//!
//! Frame count for center=True with zero padding is:
//!     n_frames = (n + n_fft) // hop_length + 1
//! where `n` is the (unpadded) signal length, matching librosa's
//! `start_k = ceil(n_fft // 2 / hop_length)` head + `tail_k` tail logic.

use crate::dsp::ducc_fft;
use rustfft::num_complex::Complex;

/// Result of an STFT: `spectrum[f][t]`, complex128, `n_fft/2+1` frequency bins.
pub struct StftOutput {
    pub n_fft: usize,
    pub hop_length: usize,
    /// `[n_fft/2 + 1][n_frames]`
    pub data: Vec<rustfft::num_complex::Complex<f64>>,
    pub n_frames: usize,
}

pub fn stft_centered(y: &[f32], n_fft: usize, hop_length: usize, window: &[f32]) -> StftOutput {
    debug_assert_eq!(window.len(), n_fft);
    let n = y.len();
    let n_bins = n_fft / 2 + 1;
    let n_frames = n / hop_length + 1;

    let mut spectrum = vec![rustfft::num_complex::Complex::new(0.0f64, 0.0f64); n_bins * n_frames];

    // Reuse a single frame buffer across frames (avoids per-frame allocation).
    let mut frame_buf = vec![rustfft::num_complex::Complex::new(0.0f64, 0.0f64); n_fft];

    let pad = n_fft / 2;
    let pad_n = pad + n;
    for t in 0..n_frames {
        let base = t * hop_length;
        // Fill the windowed frame (imag part stays 0 from the previous frame's
        // reset below, but we set it explicitly here for clarity/correctness).
        for i in 0..n_fft {
            let padded_idx = base + i;
            let sample = if padded_idx >= pad && padded_idx < pad_n {
                y[padded_idx - pad] as f64
            } else {
                0.0
            };
            frame_buf[i] = rustfft::num_complex::Complex::new(sample * window[i] as f64, 0.0);
        }

        ducc_fft::c2c_f64(&mut frame_buf, n_fft, true, 1.0).unwrap();

        for f in 0..n_bins {
            spectrum[f * n_frames + t] = frame_buf[f];
        }
    }

    StftOutput {
        n_fft,
        hop_length,
        data: spectrum,
        n_frames,
    }
}

/// Real-valued power spectrogram `|S|^2`, matching `S_power = np.abs(S) ** 2`.
/// Layout `[n_fft/2+1][n_frames]` as `Vec<f64>`.
pub fn power_from_stft(stft: &StftOutput) -> Vec<f64> {
    let n_bins = stft.n_fft / 2 + 1;
    let mut power = vec![0.0f64; n_bins * stft.n_frames];
    for (i, c) in stft.data.iter().enumerate() {
        power[i] = c.re * c.re + c.im * c.im;
    }
    power
}

/// f32 STFT matching `librosa.stft` which uses complex64 (scipy/numpy f32 FFT).
pub struct StftOutputF32 {
    pub n_fft: usize,
    pub hop_length: usize,
    /// `[n_fft/2 + 1][n_frames]`
    pub data: Vec<Complex<f32>>,
    pub n_frames: usize,
}

pub fn stft_centered_f32(y: &[f32], n_fft: usize, hop_length: usize, window: &[f32]) -> StftOutputF32 {
    debug_assert_eq!(window.len(), n_fft);
    let n = y.len();
    let n_bins = n_fft / 2 + 1;
    let n_frames = n / hop_length + 1;

    let mut spectrum = vec![Complex::new(0.0f32, 0.0f32); n_bins * n_frames];

    // Reuse a single frame buffer across frames (avoids per-frame allocation).
    let mut frame_buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];

    let pad = n_fft / 2;
    let pad_n = pad + n;
    for t in 0..n_frames {
        let base = t * hop_length;
        for i in 0..n_fft {
            let padded_idx = base + i;
            let sample = if padded_idx >= pad && padded_idx < pad_n {
                y[padded_idx - pad] * window[i]
            } else {
                0.0
            };
            frame_buf[i] = Complex::new(sample, 0.0);
        }

        ducc_fft::c2c_f32(&mut frame_buf, n_fft, true, 1.0).unwrap();

        for f in 0..n_bins {
            spectrum[f * n_frames + t] = frame_buf[f];
        }
    }

    StftOutputF32 {
        n_fft,
        hop_length,
        data: spectrum,
        n_frames,
    }
}

/// f32 power spectrogram `|S|^2` matching Python's `np.abs(S)**2` (float32).
pub fn power_from_stft_f32(stft: &StftOutputF32) -> Vec<f32> {
    let mut power = vec![0.0f32; stft.data.len()];
    for (i, c) in stft.data.iter().enumerate() {
        power[i] = c.re * c.re + c.im * c.im;
    }
    power
}

/// Inverse STFT (Griffin-Lim reconstruction), matching
/// `librosa.core.istft(stft_matrix, hop_length, n_fft, window='hann',
/// center=True, length=None)`.
///
/// The input `spectrum` is `[n_fft/2+1][n_frames]` (row-major, same layout as
/// `StftOutput::data`). The window is applied per-frame, frames are overlapped
/// with the given `hop_length`, and the output is normalized by the squared
/// window sum.
pub fn istft(
    spectrum: &[Complex<f32>],
    n_fft: usize,
    hop_length: usize,
    window: &[f32],
    length: Option<usize>,
) -> Vec<f32> {
    debug_assert_eq!(window.len(), n_fft);
    let n_bins = n_fft / 2 + 1;
    let n_frames = spectrum.len() / n_bins;

    let out_len = ((n_frames - 1) * hop_length + n_fft).max(1);
    let mut out = vec![0.0f32; out_len];
    let mut norm = vec![0.0f32; out_len];

    for t in 0..n_frames {
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
        let base = t * n_bins;
        for f in 0..n_bins {
            buf[f] = spectrum[base + f];
        }
        for f in 1..(n_fft / 2) {
            buf[n_fft - f] = Complex::new(buf[f].re, -buf[f].im);
        }

        ducc_fft::c2c_f32(&mut buf, n_fft, false, 1.0 / n_fft as f32).unwrap();

        let frame_start = t * hop_length;
        for i in 0..n_fft {
            let idx = frame_start + i;
            if idx < out_len {
                let w = window[i];
                out[idx] += buf[i].re * w;
                norm[idx] += w * w;
            }
        }
    }

    for i in 0..out_len {
        if norm[i] > f32::EPSILON {
            out[i] /= norm[i];
        }
    }

    let target = length.unwrap_or(out_len);
    out.truncate(target.min(out_len));
    out
}
