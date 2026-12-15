//! Dynamic programming beat tracker matching librosa's `beat.beat_track`.
//!
//! Implements the method of Ellis (2007):
//!   1. Normalize the onset envelope by its standard deviation.
//!   2. Smooth with a Gaussian window (local score) sized to the estimated
//!      beat period.
//!   3. Run a dynamic program that picks the highest-scoring path of beats
//!      spaced approximately one beat period apart.
//!   4. Backtrack from the best terminal beat to recover the beat sequence.
//!   5. Trim weak leading/trailing beats.
//!
//! Uses f64 internally to match librosa's numba float64 precision.

const TIGHTNESS: f64 = 100.0;
const TINY: f64 = 1e-10;

/// Detect beats (frame indices, ascending) from an onset strength envelope
/// and an estimated tempo.
///
/// Matches `librosa.beat.beat_track(onset_envelope=env, sr=22050, hop_length=hop,
/// start_bpm=bpm)` with default `tightness=100`, `trim=True`.
/// PyMusicLooper doesn't pass `sr` to `beat_track`, so librosa uses default `sr=22050`.
pub fn beat_track(env: &[f32], _sr: f32, hop_length: usize, bpm: f32) -> Vec<usize> {
    // PyMusicLooper doesn't pass sr, so librosa uses default sr=22050
    let sr = 22050.0f64;
    let n = env.len();
    if n < 4 || bpm <= 0.0 {
        return vec![];
    }

    let bpm_f64 = bpm as f64;
    let frame_rate = sr / hop_length as f64;
    let frames_per_beat = (frame_rate * 60.0 / bpm_f64).round() as usize;
    if frames_per_beat < 2 {
        return vec![];
    }

    // --- 1. Normalize onsets by std ---
    let std = env_std_f64(env);
    let norm = std + TINY;
    let env_norm: Vec<f64> = env.iter().map(|&v| v as f64 / norm).collect();

    // --- 2. Local score (Gaussian same-convolution) ---
    let localscore = beat_local_score_f64(&env_norm, frames_per_beat);

    // --- 3. Dynamic programming ---
    let (backlink, cumscore) = beat_track_dp_f64(&localscore, frames_per_beat);

    // --- 4. Backtrack ---
    let tail = last_beat_f64(&cumscore);
    let mut beats = vec![false; n];
    dp_backtrack(&backlink, tail, &mut beats);

    // --- 5. Trim weak leading/trailing beats ---
    trim_beats_f64(&localscore, &mut beats, true);

    (0..n).filter(|&i| beats[i]).collect()
}

/// `librosa.beat.__normalize_onsets`: `onsets / (std + tiny)`.
fn env_std_f64(env: &[f32]) -> f64 {
    let n = env.len() as f64;
    if n < 2.0 {
        return 0.0;
    }
    let mean = env.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = env.iter().map(|&v| {
        let d = v as f64 - mean;
        d * d
    }).sum::<f64>()
        / (n - 1.0);
    var.sqrt()
}

/// `librosa.beat.__beat_local_score`: Gaussian same-mode convolution.
fn beat_local_score_f64(env: &[f64], frames_per_beat: usize) -> Vec<f64> {
    let n = env.len();
    let fpb = frames_per_beat;
    let k_len = 2 * fpb + 1;
    let center = fpb;

    let window: Vec<f64> = (0..k_len)
        .map(|k| {
            let x = (k as f64 - center as f64) * 32.0 / fpb as f64;
            (-0.5 * x * x).exp()
        })
        .collect();

    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for (k, &w) in window.iter().enumerate() {
            let j = i as i64 + center as i64 - k as i64;
            if j < 0 || j >= n as i64 {
                continue;
            }
            acc += w * env[j as usize];
        }
        out[i] = acc;
    }
    out
}

/// `librosa.beat.__beat_track_dp`: the core dynamic program.
fn beat_track_dp_f64(
    localscore: &[f64],
    frames_per_beat: usize,
) -> (Vec<i64>, Vec<f64>) {
    let n = localscore.len();
    let fpb = frames_per_beat as f64;
    let score_thresh = 0.01 * localscore.iter().cloned().fold(0.0f64, f64::max);

    let mut backlink = vec![-1i64; n];
    let mut cumscore = vec![0.0f64; n];

    backlink[0] = -1;
    cumscore[0] = localscore[0];

    let mut first_beat = true;

    for i in 1..n {
        let score_i = localscore[i];
        let mut best_score = f64::NEG_INFINITY;
        let mut best_loc: i64 = -1;

        // Match Python's range(start, end, -1): start >= loc > end
        let start = i as i64 - (fpb / 2.0).round() as i64;
        let end = i as i64 - 2 * frames_per_beat as i64 - 1;

        let mut loc = start;
        while loc > end {
            if loc < 0 {
                break;
            }
            let dist = i as i64 - loc;
            let penalty = (dist as f64).ln() - fpb.ln();
            let score = cumscore[loc as usize] - TIGHTNESS * penalty * penalty;
            if score > best_score {
                best_score = score;
                best_loc = loc;
            }
            loc -= 1;
        }

        if best_loc >= 0 {
            cumscore[i] = score_i + best_score;
        } else {
            cumscore[i] = score_i;
        }

        if first_beat && score_i < score_thresh {
            backlink[i] = -1;
        } else {
            backlink[i] = best_loc;
            first_beat = false;
        }
    }

    (backlink, cumscore)
}

/// `librosa.beat.__last_beat`: find the terminal beat position.
fn last_beat_f64(cumscore: &[f64]) -> usize {
    let n = cumscore.len();
    if n == 0 {
        return 0;
    }

    let mut lmax_values: Vec<f64> = Vec::new();
    for i in 1..n.saturating_sub(1) {
        if cumscore[i] > cumscore[i - 1] && cumscore[i] >= cumscore[i + 1] {
            lmax_values.push(cumscore[i]);
        }
    }
    if n >= 2 && cumscore[n - 1] > cumscore[n - 2] {
        lmax_values.push(cumscore[n - 1]);
    }

    if lmax_values.is_empty() {
        return n - 1;
    }

    let mut sorted = lmax_values.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) * 0.5
    };
    let threshold = 0.5 * median;

    let mut tail = n - 1;
    for i in (0..n).rev() {
        let is_lmax = if i == 0 {
            false
        } else if i == n - 1 {
            cumscore[i] > cumscore[i - 1]
        } else {
            cumscore[i] > cumscore[i - 1] && cumscore[i] >= cumscore[i + 1]
        };
        if is_lmax && cumscore[i] >= threshold {
            tail = i;
            break;
        }
    }

    tail
}

/// `librosa.beat.__dp_backtrack`: follow backlinks from `tail` to mark beats.
fn dp_backtrack(backlink: &[i64], tail: usize, beats: &mut [bool]) {
    let mut n = tail as i64;
    while n >= 0 {
        beats[n as usize] = true;
        n = backlink[n as usize];
    }
}

/// `librosa.beat.__trim_beats`: remove weak leading/trailing beats.
fn trim_beats_f64(localscore: &[f64], beats: &mut [bool], trim: bool) {
    if !trim {
        return;
    }

    let n = localscore.len();
    if n == 0 {
        return;
    }

    let beat_scores: Vec<f64> = (0..n).filter(|&i| beats[i]).map(|i| localscore[i]).collect();
    if beat_scores.is_empty() {
        return;
    }

    // np.hanning(5) = [0, 0.35, 0.85, 0.35, 0] (NOT normalized)
    // But librosa uses np.convolve with this window
    // np.hanning(5) = 0.5 - 0.5*cos(2*pi*n/4) for n=0..4
    // = [0.0, 0.1464..., 0.5, 0.1464..., 0.0]
    // Wait, let me compute: hanning(M) = 0.5 - 0.5*cos(2*pi*n/(M-1)) for n=0..M-1
    // hanning(5) = [0.5-0.5*cos(0), 0.5-0.5*cos(pi/2), 0.5-0.5*cos(pi), 0.5-0.5*cos(3pi/2), 0.5-0.5*cos(2pi)]
    // = [0, 0.5, 1.0, 0.5, 0]
    // Actually numpy's hanning(M) = 0.5 - 0.5*cos(2*pi*n/(M-1)) for n=0..M-1
    // hanning(5): n=0: 0.5-0.5*1=0, n=1: 0.5-0.5*0=0.5, n=2: 0.5-0.5*(-1)=1, n=3: 0.5-0.5*0=0.5, n=4: 0
    let w = [0.0f64, 0.5, 1.0, 0.5, 0.0];
    // smooth = convolve(beat_scores, w, mode='same')
    // np.convolve(a, v, 'same') returns the central part of the full convolution
    // full length = len(a) + len(w) - 1
    // same starts at (len(w) - 1) // 2
    let full_len = beat_scores.len() + w.len() - 1;
    let mut full = vec![0.0f64; full_len];
    for i in 0..beat_scores.len() {
        for (k, &wk) in w.iter().enumerate() {
            full[i + k] += beat_scores[i] * wk;
        }
    }
    let start = (w.len() - 1) / 2;
    let smooth: Vec<f64> = full[start..start + beat_scores.len()].to_vec();

    let rms = (smooth.iter().map(|v| v * v).sum::<f64>() / smooth.len() as f64).sqrt();
    let threshold = 0.5 * rms;

    // Trim leading: while localscore[n] <= threshold, beats[n] = False
    let mut i = 0usize;
    while i < n && localscore[i] <= threshold {
        beats[i] = false;
        i += 1;
    }

    // Trim trailing
    let mut i = n - 1;
    loop {
        if localscore[i] <= threshold {
            beats[i] = false;
        } else {
            break;
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
}
