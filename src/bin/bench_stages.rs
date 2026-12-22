//! Measure per-stage timing of the Rust analysis pipeline (mirrors Python stage bench).
//!
//! Usage: cargo run --release --bin bench_stages <audio_path> [iterations]
//!
//! Stages: stft, weight, mel, chroma, powerdb, onset, beat, candidates, scoring
//! (scoring = prune + chroma-similarity score + sort, matching Python's
//!  _assess_and_filter_loop_pairs; prioritize_duration is a no-op so skipped)

use rustmusiclooper::analysis::{find_candidate_pairs, CandidatePair, N_FFT, HOP_LENGTH, N_MELS, N_CHROMA};

use rustmusiclooper::audio;
use rustmusiclooper::dsp::beat_track;
use rustmusiclooper::dsp::chroma::{chroma_filterbank_f32, chroma_stft_f32_from_f32};
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::plp;
use rustmusiclooper::dsp::power_db::power_to_db_ref_median;
use rustmusiclooper::dsp::stft::{power_from_stft_f32, stft_centered_f32};
use rustmusiclooper::dsp::tempo;
use rustmusiclooper::dsp::tuning;
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
use rustmusiclooper::dsp::window::hann_periodic;
use std::time::Instant;

fn median(v: &mut Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn weighted_avg(vals: &[f32], w: &[f32]) -> f32 {
    let n = vals.len().min(w.len());
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for i in 0..n {
        num += vals[i] * w[i];
        den += w[i];
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return sorted[0];
    }
    let idx = p / 100.0 * (n as f64 - 1.0);
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = idx - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn geomspace(num: usize, start: usize, stop: usize) -> Vec<f64> {
    if num == 0 {
        return vec![];
    }
    if num == 1 {
        return vec![start as f64];
    }
    let (start_f, stop_f) = (start as f64, stop as f64);
    let ratio = if start_f > 0.0 && stop_f > 0.0 {
        (stop_f / start_f).powf(1.0 / (num - 1) as f64)
    } else {
        1.0
    };
    (0..num).map(|i| start_f * ratio.powi(i as i32)).collect()
}

fn subseq_sim(chroma: &[f32], n_frames: usize, b1: usize, b2: usize, offset: i64, w: &[f32]) -> f32 {
    let test_length = offset.unsigned_abs() as usize;
    let (s1, e1, s2, _e2, max_offset) = if offset < 0 {
        let off = (-offset).min(b1 as i64).min(b2 as i64) as i64;
        (b1 - off as usize, b1, b2 - off as usize, b2, off as usize)
    } else {
        let e1 = (b1 + test_length).min(n_frames);
        let e2 = (b2 + test_length).min(n_frames);
        let o = (e1 - b1).min(e2 - b2);
        (b1, b1 + o, b2, b2 + o, o)
    };
    let len = e1 - s1;
    if len == 0 {
        return 0.0;
    }
    let mut sims = vec![0.0f32; len];
    for k in 0..len {
        let (mut d, mut a, mut b) = (0.0f32, 0.0f32, 0.0f32);
        for c in 0..N_CHROMA {
            let x = chroma[c * n_frames + s1 + k];
            let y = chroma[c * n_frames + s2 + k];
            d += x * y;
            a += x * x;
            b += y * y;
        }
        sims[k] = d / (a.sqrt() * b.sqrt()).max(1e-10f32);
    }
    if max_offset < test_length {
        let mut padded = vec![0.0f32; test_length];
        padded[..max_offset].copy_from_slice(&sims);
        weighted_avg(&padded, w)
    } else {
        weighted_avg(&sims, w)
    }
}

/// prune + score (mirrors Python _assess_and_filter_loop_pairs, minus zero-crossing)
fn assess_score(chroma: &[f32], n_frames: usize, rate: usize, bpm: f64, cands: &[CandidatePair]) -> usize {
    let n_in = cands.len();
    let pruned: Vec<&CandidatePair> = if cands.len() >= 100 {
        let db: Vec<f64> = cands.iter().map(|p| p.loudness_difference).collect();
        let nd: Vec<f64> = cands.iter().map(|p| p.note_distance).collect();
        let db_pos: Vec<f64> = db.iter().filter(|&&v| v > 1e-3).copied().collect();
        let nd_pos: Vec<f64> = nd.iter().filter(|&&v| v > 1e-3).copied().collect();
        let mut db_s = db_pos.clone();
        db_s.sort_by(|a, b| a.total_cmp(b));
        let db_thr_raw = if db_s.len() > 3 { percentile(&db_s, 50.0) } else { db.iter().cloned().fold(f64::MIN, f64::max) };
        let mut nd_s = nd_pos.clone();
        nd_s.sort_by(|a, b| a.total_cmp(b));
        let nd_thr = if nd_s.len() > 3 { percentile(&nd_s, 75.0) } else { nd.iter().cloned().fold(f64::MIN, f64::max) };
        let db_thr = 0.25f64.max(db_thr_raw);
        cands.iter().filter(|p| p.loudness_difference <= db_thr && p.note_distance <= nd_thr).collect()
    } else {
        cands.iter().collect()
    };
    let n_out = pruned.len();

    let bps = bpm / 60.0;
    let secs_test = 12.0 / bps;
    let mut test_off = (secs_test * rate as f64 / HOP_LENGTH as f64) as usize;
    if test_off > n_frames {
        test_off = n_frames / 4;
    }
    let weights = geomspace(test_off, 2.max(test_off / 12), 1);
    let w: Vec<f32> = weights.iter().map(|&v| v as f32).collect();
    let rev: Vec<f32> = w.iter().rev().cloned().collect();

    let mut scores: Vec<f64> = Vec::with_capacity(pruned.len());
    for c in &pruned {
        let la = subseq_sim(chroma, n_frames, c.start_frame, c.end_frame, test_off as i64, &w);
        let lb = subseq_sim(chroma, n_frames, c.start_frame, c.end_frame, -(test_off as i64), &rev);
        scores.push(la.max(lb) as f64);
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    n_out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: bench_stages <audio_path> [iterations]");
        std::process::exit(1);
    }
    let path = args[1].as_str();
    let iterations: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5).max(2);

    let audio = audio::load(path).expect("load failed");
    let rate = audio.rate;
    let n_bins = N_FFT / 2 + 1;
    let window = hann_periodic(N_FFT);

    println!("Bench: {}", path);
    println!("Iterations: {} (first is warmup)", iterations);
    println!("{:14} {:>10}", "stage", "median_ms");
    println!("{}", "-".repeat(26));

    let (mut stfts, mut weights, mut mels, mut tunings, mut chromas, mut powerdbs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut onsets, mut beats, mut beats_plp, mut beats_plp2, mut cands, mut scores) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut info = String::new();

    for i in 0..iterations {
        // STFT stage: single f32 STFT (matches librosa's complex64). The f64
        // power is promoted from the f32 result (librosa's downstream DSP runs
        // in f64).
        let t = Instant::now();
        let stft_f32 = stft_centered_f32(&audio.audio, N_FFT, HOP_LENGTH, &window);
        stfts.push(t.elapsed().as_secs_f64() * 1000.0);
        let n_frames = stft_f32.n_frames;
        let s_power_f32 = power_from_stft_f32(&stft_f32);
        let s_power_f64_fb: Vec<f64> = s_power_f32.iter().map(|&v| v as f64).collect();

        let t = Instant::now();
        let freqs = fft_frequencies(rate as f64, N_FFT);
        let mut s_weighted = s_power_f64_fb.clone();
        perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);
        weights.push(t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let mel_fb = mel_filterbank(rate as f64, N_FFT, N_MELS, 0.0, 8000.0);
        let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);
        mels.push(t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let est = tuning::estimate_tuning(&s_power_f64_fb, n_bins, n_frames, 22050.0, N_FFT);
        tunings.push(t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let cf = chroma_filterbank_f32(22050.0, N_FFT, est, N_CHROMA);
        let chroma_f32 = chroma_stft_f32_from_f32(&s_power_f32, n_bins, n_frames, &cf, N_CHROMA);
        chromas.push(t.elapsed().as_secs_f64() * 1000.0);
        let chroma: Vec<f64> = chroma_f32.iter().map(|&v| v as f64).collect();

        let t = Instant::now();
        let mut power_db = s_weighted.clone();
        power_to_db_ref_median(&mut power_db);
        powerdbs.push(t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);
        onsets.push(t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let bpm = tempo::estimate_tempo(&env, rate as f64, HOP_LENGTH);
        beats.push(t.elapsed().as_secs_f64() * 1000.0);
        let t = Instant::now();
        let bd = beat_track::beat_track(&env, rate as f64, HOP_LENGTH, bpm);
        beats_plp.push(t.elapsed().as_secs_f64() * 1000.0);
        let t = Instant::now();
        let pl = plp::plp(&env, rate as f64, HOP_LENGTH);
        let bp = plp::localmax(&pl);
        let mut ba: Vec<usize> = bd;
        ba.extend_from_slice(&bp);
        ba.sort_unstable();
        ba.dedup();
        beats_plp2.push(t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let total_frames = (audio.total_duration * rate as f64 / HOP_LENGTH as f64) as usize;
        let min_secs = (0.35f32 as f64 * audio.total_duration) as i64;
        let min_frames = (min_secs as f64 * rate as f64 / HOP_LENGTH as f64) as usize;
        let candidates = find_candidate_pairs(&chroma, &power_db, n_frames, n_bins, &ba, min_frames.max(1), total_frames, false);
        cands.push(t.elapsed().as_secs_f64() * 1000.0);

        let t = Instant::now();
        let n_out = assess_score(&chroma_f32, n_frames, rate, bpm, &candidates);
        scores.push(t.elapsed().as_secs_f64() * 1000.0);
        if i == 0 {
            info = format!("n_frames={} n_beats={} n_cand_in={} n_cand_out={}", n_frames, ba.len(), candidates.len(), n_out);
        }
    }

    println!("{}", info);
    for (name, vals) in [
        ("stft", &mut stfts), ("weight", &mut weights), ("mel", &mut mels),
        ("tuning", &mut tunings), ("chroma", &mut chromas), ("powerdb", &mut powerdbs),
        ("onset", &mut onsets), ("tempo", &mut beats), ("beat_track", &mut beats_plp),
        ("plp", &mut beats_plp2), ("candidates", &mut cands), ("scoring", &mut scores),
    ] {
        let med = median(vals);
        println!("{:14} {:10.1}", name, med);
    }
    println!("{}", "-".repeat(26));
    let total: f64 = [stfts, weights, mels, tunings, chromas, powerdbs, onsets, beats, beats_plp, beats_plp2, cands, scores].iter().map(|v| {
        let mut vv = v.clone();
        median(&mut vv)
    }).sum();
    println!("{:14} {:10.1}", "TOTAL", total);
}
