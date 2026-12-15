use rustmusiclooper::audio;
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::stft::{power_from_stft, stft_centered};
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
use rustmusiclooper::dsp::window::hann_periodic;
use rustmusiclooper::dsp::plp;
use rustmusiclooper::dsp::tempo;
use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS};

fn main() {
    let path = r"C:\Users\atsug\GlintedAlchemyStarsSoundCollection.wav";
    let audio = audio::load(path).expect("load");
    let n_bins = N_FFT / 2 + 1;
    let rate = audio.rate as f32;
    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);

    let freqs = fft_frequencies(audio.rate as f64, N_FFT);
    let mut s_weighted = s_power.clone();
    perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);

    let mel_fb = mel_filterbank(audio.rate as f64, N_FFT, N_MELS, 0.0, 8000.0);
    let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);

    let env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);
    let mean = env.iter().map(|&v| v as f64).sum::<f64>() / env.len() as f64;
    let std = (env.iter().map(|&v| { let d = v as f64 - mean; d * d }).sum::<f64>() / env.len() as f64).sqrt();
    let max = env.iter().cloned().fold(0.0f32, f32::max);
    println!("rust n_frames {}", n_frames);
    println!("rust onset mean {:.6} std {:.6} max {:.6}", mean, std, max);
    let env_str: Vec<String> = env[..20.min(env.len())].iter().map(|v| format!("{:.6}", v)).collect();
    println!("rust onset[0:20] = [{}]", env_str.join(" "));
    let start = 190.min(env.len());
    let end = 200.min(env.len());
    let env_str2: Vec<String> = env[start..end].iter().map(|v| format!("{:.6}", v)).collect();
    println!("rust onset[190:200] = [{}]", env_str2.join(" "));

    let bpm = tempo::estimate_tempo(&env, rate, HOP_LENGTH);
    println!("rust bpm {:.4}", bpm);

    let frames_per_beat = (22050.0 / HOP_LENGTH as f32 * 60.0 / bpm).round() as usize;
    println!("frames_per_beat = {}", frames_per_beat);

    // Replicate beat_track internals
    let norm = env_std_f64(&env);
    let onsets_norm: Vec<f64> = env.iter().map(|&v| v as f64 / (norm + 1e-10)).collect();
    
    let fpb = frames_per_beat;
    let k_len = 2 * fpb + 1;
    let center = fpb;
    let window: Vec<f64> = (0..k_len)
        .map(|k| {
            let x = (k as f64 - center as f64) * 32.0 / fpb as f64;
            (-0.5 * x * x).exp()
        })
        .collect();
    
    let n = onsets_norm.len();
    let mut localscore = vec![0.0f64; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for (k, &w) in window.iter().enumerate() {
            let j = i as i64 + center as i64 - k as i64;
            if j >= 0 && j < n as i64 {
                acc += w * onsets_norm[j as usize];
            }
        }
        localscore[i] = acc;
    }
    
    let score_thresh = 0.01 * localscore.iter().cloned().fold(0.0f64, f64::max);
    // println!("score_thresh = {:.10}", score_thresh);
    // println!("localscore[0:5] = {:?}", &localscore[0..5]);
    // println!("localscore.max = {:.10}", localscore.iter().cloned().fold(0.0f64, f64::max));
    
    // Check first_beat logic
    // let mut fb_count = 0;
    // let mut fb_examples = Vec::new();
    // for i in 1..n {
    //     let score_i = localscore[i];
    //     if score_i < score_thresh {
    //         fb_count += 1;
    //         if fb_examples.len() < 10 {
    //             fb_examples.push((i, score_i));
    //         }
    //     }
    // }
    // println!("frames with score_i < thresh: {}", fb_count);
    // println!("examples: {:?}", fb_examples);
    
    let tightness = 100.0f64;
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
        let start = i as i64 - (fpb as f64 / 2.0).round() as i64;
        let end = i as i64 - 2 * fpb as i64 - 1;
        
        let mut loc = start;
        while loc > end {
            if loc < 0 { break; }
            let dist = i as i64 - loc;
            let penalty = (dist as f64).ln() - (fpb as f64).ln();
            let score = cumscore[loc as usize] - tightness * penalty * penalty;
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
        
        // Debug: print backlink for specific iterations
        // if i <= 60 && (i % 5 == 0 || i == 42 || i == 43 || i == 44) {
        //     println!("i={}, score_i={:.6}, start={}, end={}, best_loc={}, backlink={}", i, score_i, start, end, best_loc, backlink[i]);
        // }
    }
    
    // Find tail
    let mut lmax_mask = vec![false; n];
    for i in 0..n {
        if i == 0 {
            lmax_mask[i] = false;
        } else if i == n - 1 {
            lmax_mask[i] = cumscore[i] > cumscore[i - 1];
        } else {
            lmax_mask[i] = cumscore[i] > cumscore[i - 1] && cumscore[i] >= cumscore[i + 1];
        }
    }
    
    let mut lmax_values = vec![0.0f64];
    for i in 1..n.saturating_sub(1) {
        if lmax_mask[i] {
            lmax_values.push(cumscore[i]);
        }
    }
    if n >= 2 && lmax_mask[n - 1] {
        lmax_values.push(cumscore[n - 1]);
    }
    
    let mut sorted = lmax_values.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) * 0.5
    };
    let threshold = 0.5 * median;
    // println!("lmax count = {}, median = {:.10}, threshold = {:.10}", lmax_values.len(), median, threshold);
    
    let mut tail = n - 1;
    for i in (0..n).rev() {
        if lmax_mask[i] && cumscore[i] >= threshold {
            tail = i;
            break;
        }
    }
    // println!("tail = {}", tail);
    // println!("cumscore[tail] = {:.10}", cumscore[tail]);
    // println!("cumscore[tail-1] = {:.10}", cumscore[tail.saturating_sub(1)]);
    // println!("cumscore[tail+1] = {:.10}", cumscore.get(tail + 1).copied().unwrap_or(f64::NEG_INFINITY));
    
    // Backtrack
    let mut beats = vec![false; n];
    let mut nn = tail as i64;
    while nn >= 0 {
        beats[nn as usize] = true;
        nn = backlink[nn as usize];
    }
    
    // Print first 20 beats before trim
    // let beats_before_trim: Vec<usize> = (0..n).filter(|&i| beats[i]).collect();
    // println!("beats before trim (first 20): {:?}", &beats_before_trim[..beats_before_trim.len().min(20)]);
    // println!("beats before trim (last 10): {:?}", &beats_before_trim[beats_before_trim.len().saturating_sub(10)..]);
    
    // Trim
    let w = [0.05f64, 0.35, 0.5, 0.35, 0.05];
    let beat_scores: Vec<f64> = (0..n).filter(|&i| beats[i]).map(|i| localscore[i]).collect();
    let mut smooth = vec![0.0f64; beat_scores.len()];
    for i in 0..beat_scores.len() {
        let mut acc = 0.0f64;
        for (k, &wk) in w.iter().enumerate() {
            let j = i as i32 + k as i32 - 2;
            if j >= 0 && j < beat_scores.len() as i32 {
                acc += wk * beat_scores[j as usize];
            }
        }
        smooth[i] = acc;
    }
    let rms = (smooth.iter().map(|v| v * v).sum::<f64>() / smooth.len() as f64).sqrt();
    let trim_threshold = 0.5 * rms;
    
    // Trim leading beats (match librosa: while localscore[n] <= threshold)
    let mut i = 0;
    while i < n {
        if beats[i] && localscore[i] > trim_threshold {
            break;
        }
        beats[i] = false;
        i += 1;
    }
    
    // Trim trailing beats
    let mut i = n - 1;
    loop {
        if beats[i] && localscore[i] > trim_threshold {
            break;
        }
        beats[i] = false;
        if i == 0 { break; }
        i -= 1;
    }
    
    let beats_final: Vec<usize> = (0..n).filter(|&i| beats[i]).collect();
    println!("n_beats_dp = {}", beats_final.len());
    println!("first 10 dp = {:?}", &beats_final[..beats_final.len().min(10)]);
    println!("last 5 dp = {:?}", &beats_final[beats_final.len().saturating_sub(5)..]);
    
    // PLP
    let pulse = plp::plp(&env, rate, HOP_LENGTH);
    let beats_plp = plp::localmax(&pulse);
    println!("n_beats_plp = {}", beats_plp.len());
    println!("first 10 plp = {:?}", &beats_plp[..beats_plp.len().min(10)]);
    println!("last 5 plp = {:?}", &beats_plp[beats_plp.len().saturating_sub(5)..]);
    // Print pulse for comparison with librosa
    let n_print = 30.min(pulse.len());
    let pulse_str: Vec<String> = pulse[..n_print].iter().map(|v| format!("{:.4}", v)).collect();
    println!("pulse[0:30] = [{}]", pulse_str.join(" "));
    let n_print2 = 30.min(pulse.len().saturating_sub(192));
    let start2 = 192;
    let pulse_str2: Vec<String> = pulse[start2..start2+n_print2].iter().map(|v| format!("{:.4}", v)).collect();
    println!("pulse[192:222] = [{}]", pulse_str2.join(" "));
    let n_print3 = 30.min(pulse.len().saturating_sub(218));
    let start3 = 218;
    let pulse_str3: Vec<String> = pulse[start3..start3+n_print3].iter().map(|v| format!("{:.4}", v)).collect();
    println!("pulse[218:248] = [{}]", pulse_str3.join(" "));
    
    // Union
    let mut beats: Vec<usize> = beats_final.clone();
    beats.extend_from_slice(&beats_plp);
    beats.sort_unstable();
    beats.dedup();
    println!("n_beats_union = {}", beats.len());
}

fn env_std_f64(env: &[f32]) -> f64 {
    let n = env.len() as f64;
    if n < 2.0 { return 0.0; }
    let mean = env.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = env.iter().map(|&v| {
        let d = v as f64 - mean;
        d * d
    }).sum::<f64>() / (n - 1.0);
    var.sqrt()
}
