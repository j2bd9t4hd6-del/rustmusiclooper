use rustmusiclooper::audio;
use rustmusiclooper::dsp::window::hann_symmetric;
use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS};
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::stft::{power_from_stft, stft_centered};
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
use rustmusiclooper::dsp::window::hann_periodic;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use rustfft::num_complex::ComplexFloat;
use std::io::Write;

const WIN_LENGTH: usize = 384;
const TEMPO_MIN: f64 = 30.0;
const TEMPO_MAX: f64 = 300.0;

fn main() {
    let path = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav";
    let audio = audio::load(path).expect("load");
    let rate = audio.rate as f64;
    let n_bins_stft = N_FFT / 2 + 1;
    let window = hann_periodic(N_FFT);
    let stft = stft_centered(&audio.audio, N_FFT, HOP_LENGTH, &window);
    let n_frames = stft.n_frames;
    let s_power = power_from_stft(&stft);

    let freqs = fft_frequencies(rate, N_FFT);
    let mut s_weighted = s_power.clone();
    perceptual_weighting_peak(&mut s_weighted, n_bins_stft, &freqs);

    let mel_fb = mel_filterbank(rate, N_FFT, N_MELS, 0.0, 8000.0);
    let mel_spec = melspectrogram(&s_weighted, n_bins_stft, n_frames, &mel_fb, N_MELS);

    let env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);
    let n = env.len();
    println!("env len={}", n);

    // Fourier tempogram (same as plp_inner step 1)
    let n_fft = WIN_LENGTH;
    let half = n_fft / 2;
    let n_bins = n_fft / 2 + 1;
    let n_ft_frames = n + 1;
    let win = hann_symmetric(n_fft);

    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(n_fft);

    let mut ftgram = vec![Complex::new(0.0f64, 0.0f64); n_bins * n_ft_frames];
    for t in 0..n_ft_frames {
        let frame_start = t as i64 - half as i64;
        let mut buf = vec![Complex::new(0.0f64, 0.0f64); n_fft];
        for i in 0..n_fft {
            let idx = frame_start + i as i64;
            let sample = if idx >= 0 && (idx as usize) < n {
                env[idx as usize]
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

    // Tempo masking
    let sr_eff = 22050.0f64;
    let tempo_freqs: Vec<f64> = (0..n_bins)
        .map(|k| (k as f64) * (sr_eff * 60.0 / HOP_LENGTH as f64) / n_fft as f64)
        .collect();
    println!("tempo_freqs[0:5] = {:?}", &tempo_freqs[0..5]);
    println!("tempo_freqs[-5:] = {:?}", &tempo_freqs[n_bins-5..]);

    let mut n_masked_min = 0;
    let mut n_masked_max = 0;
    for t in 0..n_ft_frames {
        for f in 0..n_bins {
            let bpm = tempo_freqs[f];
            if bpm < TEMPO_MIN {
                n_masked_min += 1;
                ftgram[t * n_bins + f] = Complex::new(0.0, 0.0);
            } else if bpm > TEMPO_MAX {
                n_masked_max += 1;
                ftgram[t * n_bins + f] = Complex::new(0.0, 0.0);
            }
        }
    }
    println!("masked: min={n_masked_min}, max={n_masked_max}");

    // Peak filter
    for t in 0..n_ft_frames {
        let mut peak = 0.0f64;
        for f in 0..n_bins {
            let mag = (1e6f64 * ftgram[t * n_bins + f].abs()).ln_1p();
            peak = peak.max(mag);
        }
        for f in 0..n_bins {
            let mag = (1e6f64 * ftgram[t * n_bins + f].abs()).ln_1p();
            if mag < peak {
                ftgram[t * n_bins + f] = Complex::new(0.0, 0.0);
            }
        }
    }

    // Phase normalize
    for t in 0..n_ft_frames {
        let mut mx = 0.0f64;
        for f in 0..n_bins {
            mx = mx.max(ftgram[t * n_bins + f].abs());
        }
        let denom = (1e-10f64).sqrt() + mx;
        for f in 0..n_bins {
            ftgram[t * n_bins + f] /= denom;
        }
    }

    // Export
    println!("ftgram[0,0:5] = {:?}", &ftgram[0..5]);
    println!("ftgram[5,0:5] = {:?}", &ftgram[5*n_bins..5*n_bins+5]);

    let mut f = std::fs::File::create(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\rs_ftgram.bin").expect("create");
    for c in &ftgram {
        f.write_all(&c.re.to_le_bytes()).expect("write");
        f.write_all(&c.im.to_le_bytes()).expect("write");
    }
    println!("saved rs_ftgram.bin ({} complex128 values)", ftgram.len());
}
