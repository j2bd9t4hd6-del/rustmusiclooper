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
    // piptrack uses np.abs(S) which is a no-op for positive power values.
    // So we pass the power values directly as "magnitudes".
    let (pitches, mags) = piptrack(s_power, n_bins, n_frames, sr, n_fft);

    // Filter: keep pitches where mag >= median(mag[pitch > 0])
    let positive_mags: Vec<f64> = pitches
        .iter()
        .zip(mags.iter())
        .filter(|&(p, _)| *p > 0.0)
        .map(|(_, &m)| m)
        .collect();

    let threshold_mag = if positive_mags.is_empty() {
        0.0
    } else {
        let mut sorted = positive_mags.clone();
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
fn piptrack(
    mag: &[f64],
    n_bins: usize,
    n_frames: usize,
    sr: f64,
    n_fft: usize,
) -> (Vec<f64>, Vec<f64>) {
    let fft_freqs: Vec<f64> = (0..n_bins).map(|k| k as f64 * sr / n_fft as f64).collect();

    // Frequency mask: fmin <= freq < fmax
    let freq_mask: Vec<bool> = fft_freqs
        .iter()
        .map(|&f| FMIN <= f && f < FMAX)
        .collect();

    // Gradient along frequency axis: avg[f, t] = (mag[f+1, t] - mag[f-1, t]) / 2
    // with edge handling (forward/backward difference at edges)
    let mut avg = vec![0.0f64; n_bins * n_frames];
    for t in 0..n_frames {
        for f in 0..n_bins {
            let idx = f * n_frames + t;
            let center = mag[idx];
            let above = if f + 1 < n_bins { mag[(f + 1) * n_frames + t] } else { center };
            let below = if f > 0 { mag[(f - 1) * n_frames + t] } else { center };
            avg[idx] = (above - below) * 0.5;
        }
    }

    // Parabolic interpolation shift
    let shift = parabolic_interpolation(mag, n_bins, n_frames);

    // dskew = 0.5 * avg * shift
    let mut dskew = vec![0.0f64; n_bins * n_frames];
    for i in 0..n_bins * n_frames {
        dskew[i] = 0.5 * avg[i] * shift[i];
    }

    let mut pitches = vec![0.0f64; n_bins * n_frames];
    let mut mags = vec![0.0f64; n_bins * n_frames];

    for t in 0..n_frames {
        // ref_value = threshold * max(mag[:, t])
        let col_max = (0..n_bins)
            .map(|f| mag[f * n_frames + t])
            .fold(0.0f64, f64::max);
        let ref_value = THRESHOLD * col_max;

        // Find local maxima in the frequency direction above ref_value
        for f in 0..n_bins {
            if !freq_mask[f] {
                continue;
            }
            let idx = f * n_frames + t;
            let val = mag[idx];
            if val <= ref_value {
                continue;
            }
            // Local max check: mag[f] >= mag[f-1] and mag[f] >= mag[f+1]
            // (librosa's localmax: x[i] > x[i-1] and x[i] >= x[i+1])
            let is_lmax = if f == 0 {
                false
            } else if f == n_bins - 1 {
                val > mag[(f - 1) * n_frames + t]
            } else {
                val > mag[(f - 1) * n_frames + t] && val >= mag[(f + 1) * n_frames + t]
            };
            if is_lmax {
                pitches[idx] = (f as f64 + shift[idx]) * sr / n_fft as f64;
                mags[idx] = val + dskew[idx];
            }
        }
    }

    (pitches, mags)
}

/// Piecewise parabolic interpolation, matching `_parabolic_interpolation`.
///
/// For each bin `f`, the shift is:
///   a = x[f+1] + x[f-1] - 2*x[f]
///   b = (x[f+1] - x[f-1]) / 2
///   if |b| >= |a|: shift = 0
///   else: shift = -b / a
///
/// Edge bins (f=0, f=n-1) get shift=0.
fn parabolic_interpolation(mag: &[f64], n_bins: usize, n_frames: usize) -> Vec<f64> {
    let mut shifts = vec![0.0f64; n_bins * n_frames];
    for t in 0..n_frames {
        for f in 1..n_bins.saturating_sub(1) {
            let idx = f * n_frames + t;
            let x0 = mag[idx];
            let x1 = mag[(f + 1) * n_frames + t];
            let xm1 = mag[(f - 1) * n_frames + t];
            let a = x1 + xm1 - 2.0 * x0;
            let b = (x1 - xm1) * 0.5;
            if b.abs() >= a.abs() {
                shifts[idx] = 0.0;
            } else {
                shifts[idx] = -b / a;
            }
        }
    }
    shifts
}

/// Estimate tuning from a collection of pitches, matching `librosa.pitch_tuning`.
fn pitch_tuning(pitches: &[f64]) -> f64 {
    // Filter out DC
    let freqs: Vec<f64> = pitches.iter().copied().filter(|&f| f > 0.0).collect();
    if freqs.is_empty() {
        return 0.0;
    }

    // residual = mod(12 * hz_to_octs(f), 1.0)
    let a440 = 440.0;
    let mut residuals: Vec<f64> = freqs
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

    // Histogram: bins from -0.5 to 0.5, matching np.linspace(-0.5, 0.5, n)
    // n = ceil(1/resolution) + 1, so there are n-1 bins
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

    // Find peak
    let mut best_idx = 0usize;
    let mut best_count = 0u64;
    for (i, &c) in counts.iter().enumerate() {
        if c > best_count {
            best_count = c;
            best_idx = i;
        }
    }

    // Return the LEFT edge of the peak bin (matching np.histogram behavior)
    bin_start + best_idx as f64 * bin_width
}
