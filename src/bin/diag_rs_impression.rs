fn main() {
    let audio_path = std::env::args().nth(1).unwrap();

    let audio = rustmusiclooper::audio::load(&audio_path).expect("failed to load audio");
    let n_bins = rustmusiclooper::analysis::N_FFT / 2 + 1;
    let rate = audio.rate;

    // ---- f32 STFT + chroma (matching Python) ----
    let window = rustmusiclooper::dsp::window::hann_periodic(rustmusiclooper::analysis::N_FFT);
    let stft_f32 = rustmusiclooper::dsp::stft::stft_centered_f32(&audio.audio, rustmusiclooper::analysis::N_FFT, rustmusiclooper::analysis::HOP_LENGTH, &window);
    let n_frames = stft_f32.n_frames;
    let s_power_f32 = rustmusiclooper::dsp::stft::power_from_stft_f32(&stft_f32);
    let s_power_f64: Vec<f64> = s_power_f32.iter().map(|&v| v as f64).collect();
    let est_tuning = rustmusiclooper::dsp::tuning::estimate_tuning(&s_power_f64, n_bins, n_frames, 22050.0, rustmusiclooper::analysis::N_FFT);
    let chroma_fb = rustmusiclooper::dsp::chroma::chroma_filterbank_f32(22050.0, rustmusiclooper::analysis::N_FFT, est_tuning, rustmusiclooper::analysis::N_CHROMA);
    let chroma_f32 = rustmusiclooper::dsp::chroma::chroma_stft_f32_from_f32(&s_power_f32, n_bins, n_frames, &chroma_fb, rustmusiclooper::analysis::N_CHROMA);
    let chroma: Vec<f64> = chroma_f32.iter().map(|&v| v as f64).collect();

    // ---- beats (replicate pipeline) ----
    let s_power = rustmusiclooper::dsp::stft::power_from_stft(&rustmusiclooper::dsp::stft::stft_centered(&audio.audio, rustmusiclooper::analysis::N_FFT, rustmusiclooper::analysis::HOP_LENGTH, &window));
    let freqs = rustmusiclooper::dsp::weighting::fft_frequencies(rate as f64, rustmusiclooper::analysis::N_FFT);
    let mut s_weighted = s_power.clone();
    rustmusiclooper::dsp::weighting::perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);
    let mel_fb = rustmusiclooper::dsp::mel::mel_filterbank(rate as f64, rustmusiclooper::analysis::N_FFT, rustmusiclooper::analysis::N_MELS, 0.0, 8000.0);
    let mel_spec = rustmusiclooper::dsp::mel::melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, rustmusiclooper::analysis::N_MELS);
    let env = rustmusiclooper::dsp::onset::onset_strength(&mel_spec, rustmusiclooper::analysis::N_MELS, n_frames, rustmusiclooper::analysis::N_FFT, rustmusiclooper::analysis::HOP_LENGTH, false);
    let bpm = rustmusiclooper::dsp::tempo::estimate_tempo(&env, rate as f64, rustmusiclooper::analysis::HOP_LENGTH);
    let beats_dp = rustmusiclooper::dsp::beat_track::beat_track(&env, rate as f64, rustmusiclooper::analysis::HOP_LENGTH, bpm);
    let pulse = rustmusiclooper::dsp::plp::plp(&env, rate as f64, rustmusiclooper::analysis::HOP_LENGTH);
    let beats_plp = rustmusiclooper::dsp::plp::localmax(&pulse);
    let mut beats: Vec<usize> = beats_dp;
    beats.extend_from_slice(&beats_plp);
    beats.sort_unstable();
    beats.dedup();

    println!("n_frames={} bpm={:.6} beats={}", n_frames, bpm, beats.len());

    // ---- candidate pairs ----
    let total_duration_frames = (audio.total_duration * rate as f64 / rustmusiclooper::analysis::HOP_LENGTH as f64) as usize;
    let min_loop_duration = (0.35 * audio.total_duration * rate as f64 / rustmusiclooper::analysis::HOP_LENGTH as f64) as usize;
    let min_loop_duration = min_loop_duration.max(1);
    let max_loop_duration = total_duration_frames;

    // Reuse the lib's find_candidate_pairs via a small re-implementation isn't accessible;
    // instead call detect_loop_points with disable_pruning and debug to get raw, but we need
    // per-candidate scores. We'll re-implement candidate gen + scoring here for diagnostics.
    const ACCEPTABLE_NOTE_DEVIATION: f64 = 0.0875;
    const ACCEPTABLE_LOUDNESS_DIFFERENCE: f64 = 0.5;
    const N_CHROMA: usize = 12;
    const HOP: usize = 512;

    let norm12 = |v: &[f64]| -> f64 { (v.iter().map(|x| x * x).sum::<f64>()).sqrt() };

    let mut deviation = vec![0.0f64; beats.len()];
    for (idx, &b) in beats.iter().enumerate() {
        let col: Vec<f64> = (0..N_CHROMA).map(|c| chroma[c * n_frames + b] * ACCEPTABLE_NOTE_DEVIATION).collect();
        deviation[idx] = norm12(&col);
    }

    struct Cand { sf: usize, ef: usize, nd: f64, ld: f64, score: f32 }
    let mut cands: Vec<Cand> = Vec::new();
    for (idx, &loop_end) in beats.iter().enumerate() {
        for &loop_start in &beats {
            let ll = loop_end as i64 - loop_start as i64;
            if ll < min_loop_duration as i64 { break; }
            if ll > max_loop_duration as i64 { continue; }
            let mut diff = vec![0.0f64; N_CHROMA];
            for c in 0..N_CHROMA { diff[c] = chroma[c * n_frames + loop_end] - chroma[c * n_frames + loop_start]; }
            let nd = norm12(&diff);
            if nd <= deviation[idx] {
                let mut mx_end = f64::MIN; let mut mx_start = f64::MIN;
                for f in 0..n_bins {
                    let ve = s_weighted[f * n_frames + loop_end];
                    let vs = s_weighted[f * n_frames + loop_start];
                    if ve > mx_end { mx_end = ve; }
                    if vs > mx_start { mx_start = vs; }
                }
                let ld = (mx_end - mx_start).abs();
                if ld <= ACCEPTABLE_LOUDNESS_DIFFERENCE {
                    cands.push(Cand { sf: loop_start, ef: loop_end, nd, ld, score: 0.0 });
                }
            }
        }
    }
    println!("candidates={}", cands.len());

    // ---- scoring (f32, matching Python) ----
    let num_test_beats = 12;
    let beats_per_second = bpm / 60.0;
    let seconds_to_test = num_test_beats as f64 / beats_per_second;
    let mut test_offset = (seconds_to_test * rate as f64 / HOP as f64) as usize;
    if test_offset > n_frames { test_offset = n_frames / 4; }
    println!("test_offset={}", test_offset);

    // geomspace weights (f64 then cast to f32 to match Python's f32 geomspace)
    let start = 2.max(test_offset / num_test_beats);
    let start_f = start as f64;
    let stop_f = 1.0f64;
    let ratio = (stop_f / start_f).powf(1.0 / (test_offset - 1) as f64);
    let weights: Vec<f32> = (0..test_offset).map(|i| (start_f * ratio.powi(i as i32)) as f32).collect();

    let cosine_sim_frame = |sf: usize, s2: usize| -> f32 {
        let mut d = 0.0f32; let mut a = 0.0f32; let mut b = 0.0f32;
        for c in 0..N_CHROMA {
            let x = chroma_f32[c * n_frames + sf];
            let y = chroma_f32[c * n_frames + s2];
            d += x * y; a += x * x; b += y * y;
        }
        d / (a.sqrt() * b.sqrt()).max(1e-10f32)
    };

    let weighted_avg = |vals: &[f32], w: &[f32]| -> f32 {
        let n = vals.len().min(w.len());
        let mut num = 0.0f32; let mut den = 0.0f32;
        for i in 0..n { num += vals[i] * w[i]; den += w[i]; }
        if den > 0.0 { num / den } else { 0.0 }
    };

    let subseq = |b1: usize, b2: usize, offset: i64, w: &[f32]| -> f32 {
        let test_length = offset.unsigned_abs() as usize;
        let (s1, e1, s2, max_off) = if offset < 0 {
            let off = (-offset).min(b1 as i64).min(b2 as i64) as i64;
            (b1 - off as usize, b1, b2 - off as usize, off as usize)
        } else {
            let e1 = (b1 + test_length).min(n_frames);
            let e2 = (b2 + test_length).min(n_frames);
            let o = (e1 - b1).min(e2 - b2);
            (b1, b1 + o, b2, o)
        };
        let len = e1 - s1;
        if len == 0 { return 0.0; }
        let mut sims = vec![0.0f32; len];
        for k in 0..len { sims[k] = cosine_sim_frame(s1 + k, s2 + k); }
        if max_off < test_length {
            let mut padded = vec![0.0f32; test_length];
            padded[..max_off].copy_from_slice(&sims);
            weighted_avg(&padded, w)
        } else {
            weighted_avg(&sims, w)
        }
    };

    let rev_weights: Vec<f32> = weights.iter().rev().cloned().collect();
    for c in cands.iter_mut() {
        let la = subseq(c.sf, c.ef, test_offset as i64, &weights);
        let lb = subseq(c.sf, c.ef, -(test_offset as i64), &rev_weights);
        c.score = la.max(lb);
    }

    cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    println!("\nTOP 12 (sorted by score):");
    for (i, c) in cands.iter().take(12).enumerate() {
        println!("  rank={:2} sf={} ef={} s={} e={} score={:.12} nd={:.8} ld={:.8}",
            i, c.sf, c.ef, c.sf * HOP, c.ef * HOP, c.score as f64, c.nd, c.ld);
    }
}
