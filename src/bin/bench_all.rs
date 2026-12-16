use rustmusiclooper::audio;
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::stft::{power_from_stft, stft_centered};
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
use rustmusiclooper::dsp::window::hann_periodic;
use rustmusiclooper::dsp::plp;
use rustmusiclooper::dsp::beat_track;
use rustmusiclooper::dsp::tempo;
use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS};
use std::io::Write;
use std::time::Instant;

const OUT: &str = r"C:\Projects\Rust\rustmusiclooper_testaudiofile";

fn analyze(path: &str, tag_safe: &str) -> Option<(f64, usize, usize, usize, f64)> {
    let t0 = Instant::now();
    let audio = audio::load(path).ok()?;
    let t_load = t0.elapsed().as_secs_f64();
    let rate = audio.rate as f64;
    let n_bins = N_FFT / 2 + 1;

    let t0 = Instant::now();
    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);
    let freqs = fft_frequencies(rate, N_FFT);
    let mut s_weighted = s_power.clone();
    perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);
    let mel_fb = mel_filterbank(rate, N_FFT, N_MELS, 0.0, 8000.0);
    let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);
    let onset_env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);
    let t_feat = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let pulse = plp::plp(&onset_env, rate, HOP_LENGTH);
    let lm = plp::localmax(&pulse);
    let t_plp = t0.elapsed().as_secs_f64();

    let t0 = Instant::now();
    let bpm = tempo::estimate_tempo(&onset_env, rate, HOP_LENGTH);
    let beats_dp = beat_track::beat_track(&onset_env, rate, HOP_LENGTH, bpm);
    let t_beat = t0.elapsed().as_secs_f64();

    let mut beats: Vec<usize> = beats_dp.clone();
    beats.extend_from_slice(&lm);
    beats.sort_unstable();
    beats.dedup();

    let total = t_load + t_feat + t_plp + t_beat;

    // Save
    let pulse_bytes: Vec<u8> = pulse.iter().flat_map(|&v| v.to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_{tag_safe}_pulse.bin")).expect("create");
    f.write_all(&pulse_bytes).expect("write");

    let lm_bytes: Vec<u8> = lm.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_{tag_safe}_lm.bin")).expect("create");
    f.write_all(&lm_bytes).expect("write");

    let union_bytes: Vec<u8> = beats.iter().flat_map(|&v| (v as f64).to_le_bytes()).collect();
    let mut f = std::fs::File::create(format!("{OUT}/rs_{tag_safe}_union.bin")).expect("create");
    f.write_all(&union_bytes).expect("write");

    Some((bpm, beats_dp.len(), lm.len(), beats.len(), total))
}

fn main() {
    let dir = OUT;
    let files: Vec<String> = std::fs::read_dir(dir)
        .expect("read dir")
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name().to_string_lossy().to_string();
            name.starts_with("test_audio_")
                && (name.ends_with(".wav") || name.ends_with(".mp3") || name.ends_with(".m4a"))
        })
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();

    let mut results = Vec::new();
    let mut sorted_files = files.clone();
    sorted_files.sort();
    for f in sorted_files.iter() {
        // Remove "test_audio_" prefix and all extensions
        let base = f.strip_prefix("test_audio_").unwrap_or(f.as_str());
        let mut tag = base.to_string();
        for ext in [".wav", ".mp3", ".m4a", ".flac", ".ogg"] {
            if tag.ends_with(ext) {
                tag.truncate(tag.len() - ext.len());
                break;
            }
        }
        let tag_safe = tag.replace('&', "_and_").replace(' ', "_");
        let path = format!("{dir}/{f}");
        print!("{}: ", f);
        match analyze(&path, &tag_safe) {
            Some((bpm, dp, plp_n, union, total)) => {
                println!("bpm={:.1} dp={} plp={} union={} total={:.1}s", bpm, dp, plp_n, union, total);
                results.push((f.clone(), bpm, dp, plp_n, union, total));
            }
            None => {
                println!("LOAD FAILED");
            }
        }
    }

    println!("\nSummary: {} files", results.len());
}
