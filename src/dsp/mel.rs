//! Mel filterbank matching `librosa.filters.mel(sr, n_fft, n_mels, fmin, fmax,
//! htk=False, norm='slaney')` and `librosa.feature.melspectrogram(S, sr, ...)`.
//!
//! librosa uses the Slaney (Auditory Toolbox) mel scale by default (htk=False):
//!     linear  below 1 kHz:  mel = f / (200/3)
//!     log     above 1 kHz:  mel = min_log_mel + log(f/1000)/logstep
//! with `mel_frequencies` doing a linear spacing in the *mel* domain between
//! `hz_to_mel(fmin)` and `hz_to_mel(fmax)`, then `mel_to_hz` back to Hz.

use crate::dsp::weighting::fft_frequencies;

/// Build the mel filterbank matrix `[n_mels][n_fft/2+1]` (row-major), matching
/// `librosa.filters.mel` with `norm='slaney'`.
pub fn mel_filterbank(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f64> {
    let n_bins = n_fft / 2 + 1;
    let fftfreqs: Vec<f64> = fft_frequencies(sr, n_fft);

    let mel_f = mel_frequencies(n_mels + 2, fmin, fmax);
    let fdiff: Vec<f64> = (0..(n_mels + 1))
        .map(|k| mel_f[k + 1] - mel_f[k])
        .collect();

    let mut weights = vec![0.0f64; n_mels * n_bins];
    for i in 0..n_mels {
        for (j, &fr) in fftfreqs.iter().enumerate() {
            let lower = -(mel_f[i] - fr) / fdiff[i];
            let upper = (mel_f[i + 2] - fr) / fdiff[i + 1];
            weights[i * n_bins + j] = lower.min(upper).max(0.0);
        }
    }

    for i in 0..n_mels {
        let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for j in 0..n_bins {
            weights[i * n_bins + j] *= enorm;
        }
    }

    weights
}

fn mel_frequencies(n_mels: usize, fmin: f64, fmax: f64) -> Vec<f64> {
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);
    if n_mels == 1 {
        return vec![mel_to_hz(mel_min)];
    }
    let step = (mel_max - mel_min) / (n_mels as f64 - 1.0);
    (0..n_mels)
        .map(|i| mel_to_hz(mel_min + step * i as f64))
        .collect()
}

fn hz_to_mel(f: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 1000.0 / (200.0 / 3.0);
    const LOGSTEP_V: f64 = 0.06875177742094912;
    if f >= MIN_LOG_HZ {
        MIN_LOG_MEL + (f / MIN_LOG_HZ).ln() / LOGSTEP_V
    } else {
        f / F_SP
    }
}

fn mel_to_hz(m: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 1000.0 / (200.0 / 3.0);
    const LOGSTEP_V: f64 = 0.06875177742094912;
    if m >= MIN_LOG_MEL {
        MIN_LOG_HZ * (LOGSTEP_V * (m - MIN_LOG_MEL)).exp()
    } else {
        F_SP * m
    }
}

/// Map a power matrix `[n_fft/2+1][n_frames]` through the mel filterbank,
/// producing `[n_mels][n_frames]` (row-major). Mirrors
/// `np.einsum('...ft,mf->...mt', S, mel_basis)`.
///
/// Optimized: the loop is re-ordered to `f` (outer) → `t` (inner) so each power
/// row is read contiguously (column-major layout) and each output row is
/// written contiguously. For each `(f, m)` the update `out[m,t] += w * power[f,t]`
/// is a vectorizable multiply-add over `t`, which the compiler auto-vectorizes.
/// The arithmetic is the same f64 multiply-add per (m, f, t) term; only the
/// reduction order over `f` differs from the original (t-outer) loop, so
/// results are identical up to floating-point rounding.
pub fn melspectrogram(
    power: &[f64],
    n_bins: usize,
    n_frames: usize,
    melfb: &[f64],
    n_mels: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_mels * n_frames];

    for f in 0..n_bins {
        let power_row = &power[f * n_frames..(f + 1) * n_frames];
        for m in 0..n_mels {
            let w = melfb[m * n_bins + f];
            if w == 0.0 {
                continue;
            }
            let out_row = &mut out[m * n_frames..(m + 1) * n_frames];
            for (o, &p) in out_row.iter_mut().zip(power_row.iter()) {
                *o += w * p;
            }
        }
    }
    out
}
