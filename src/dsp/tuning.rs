//! Tuning estimation matching librosa's `estimate_tuning`.
//!
//! Pipeline:
//!   1. `piptrack(S, sr, n_fft)`: parabolic interpolation pitch tracking
//!      on the magnitude spectrogram. Finds local maxima in [fmin, fmax]
//!      above `threshold * max(S, axis=freq)`, refines with parabolic
//!      interpolation, outputs (pitch, magnitude) pairs.
//!   2. `pitch_tuning(pitches)`: histogram the residual of
//!      `12 * hz_to_octs(pitch) mod 1` and return the peak bin center.

/// Default piptrack parameters (librosa defaults).
const FMIN: f64 = 150.0;
const FMAX: f64 = 4000.0;
const THRESHOLD: f64 = 0.1;
const RESOLUTION: f64 = 0.01;
const BINS_PER_OCTAVE: f64 = 12.0;

/// Estimate the tuning of a power spectrogram, matching
/// `librosa.estimate_tuning(S=S_power, sr=sr)`.
///
/// Returns the tuning in fractions of a bin, in `[-0.5, 0.5)`.
pub fn estimate_tuning(s_power: &[f64], n_bins: usize, n_frames: usize, sr: f64, n_fft: usize) -> f64 {
    let (pitches, mags) = piptrack(s_power, n_bins, n_frames, sr, n_fft);

    let positive_mags: Vec<f64> = pitches
        .iter()
        .zip(mags.iter())
        .filter(|&(p, _)| *p > 0.0)
        .map(|(_, &m)| m)
        .collect();

    let threshold_mag = if positive_mags.is_empty() {
        0.0
    } else {
        let mut sorted = positive_mags;
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let n = sorted.len();
        if n % 2 == 1 {
            sorted[n / 2]
        } else {
            (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5
        }
    };

    let selected: Vec<f64> = pitches
        .iter()
        .zip(mags.iter())
        .filter(|&(p, &m)| *p > 0.0 && m >= threshold_mag)
        .map(|(&p, _)| p)
        .collect();

    pitch_tuning(&selected)
}

/// Parabolic interpolation pitch tracking, matching `librosa.piptrack`.
///
/// Returns (pitches, magnitudes) as flat arrays of length `n_bins * n_frames`.
/// `pitches[f * n_frames + t]` is the instantaneous frequency at bin `f`, time `t`,
/// or 0 if not a local max above threshold.
///
/// Optimized: single pass over (t, f) computing parabolic shift, gradient,
/// dskew, and local-max detection in one loop (was 3 separate passes).
fn piptrack(
    mag: &[f64],
    n_bins: usize,
    n_frames: usize,
    sr: f64,
    n_fft: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = n_bins * n_frames;

    let freq_mask: Vec<bool> = (0..n_bins)
        .map(|f| {
            let freq = f as f64 * sr / n_fft as f64;
            FMIN <= freq && freq < FMAX
        })
        .collect();

    let mut pitches = vec![0.0f64; n];
    let mut mags = vec![0.0f64; n];

    let freq_per_bin = sr / n_fft as f64;

    for t in 0..n_frames {
        let col_max = (0..n_bins)
            .map(|f| mag[f * n_frames + t])
            .fold(0.0f64, f64::max);
        let ref_value = THRESHOLD * col_max;

        for f in 1..n_bins.saturating_sub(1) {
            if !freq_mask[f] {
                continue;
            }
            let idx = f * n_frames + t;
            let val = mag[idx];
            if val <= ref_value {
                continue;
            }
            let xm1 = mag[(f - 1) * n_frames + t];
            let x1 = mag[(f + 1) * n_frames + t];

            // Local max: mag[f] > mag[f-1] and mag[f] >= mag[f+1]
            if !(val > xm1 && val >= x1) {
                continue;
            }

            // Parabolic interpolation (inlined)
            let a = x1 + xm1 - 2.0 * val;
            let b = (x1 - xm1) * 0.5;
            let shift = if b.abs() >= a.abs() {
                0.0
            } else {
                -b / a
            };

            // Gradient + dskew (inlined)
            let gradient = (x1 - xm1) * 0.5;
            let dskew = 0.5 * gradient * shift;

            pitches[idx] = (f as f64 + shift) * freq_per_bin;
            mags[idx] = val + dskew;
        }
    }

    (pitches, mags)
}

/// Estimate tuning from a collection of pitches, matching `librosa.pitch_tuning`.
fn pitch_tuning(pitches: &[f64]) -> f64 {
    let freqs: Vec<f64> = pitches.iter().copied().filter(|&f| f > 0.0).collect();
    if freqs.is_empty() {
        return 0.0;
    }

    let a440 = 440.0;
    let residuals: Vec<f64> = freqs
        .iter()
        .map(|&f| {
            let octs = (f / (a440 / 16.0)).log2();
            let r = (BINS_PER_OCTAVE * octs).rem_euclid(1.0);
            if r >= 0.5 {
                r - 1.0
            } else {
                r
            }
        })
        .collect();

    if residuals.is_empty() {
        return 0.0;
    }

    let n_edges = ((1.0 / RESOLUTION).ceil() as usize) + 1;
    let n_hbins = n_edges - 1;
    let bin_width = 1.0 / n_hbins as f64;
    let bin_start = -0.5f64;

    let mut counts = vec![0u64; n_hbins];
    for &r in &residuals {
        let idx = ((r - bin_start) / bin_width).floor() as usize;
        let idx = idx.min(n_hbins - 1);
        counts[idx] += 1;
    }

    let mut best_idx = 0usize;
    let mut best_count = 0u64;
    for (i, &c) in counts.iter().enumerate() {
        if c > best_count {
            best_count = c;
            best_idx = i;
        }
    }

    bin_start + best_idx as f64 * bin_width
}
