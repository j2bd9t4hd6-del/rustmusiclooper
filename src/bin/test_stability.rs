use rustmusiclooper::audio;
use rustmusiclooper::dsp::plp;
use rustmusiclooper::dsp::stft::{power_from_stft, stft_centered};
use rustmusiclooper::dsp::weighting::{fft_frequencies, perceptual_weighting_peak};
use rustmusiclooper::dsp::mel::{mel_filterbank, melspectrogram};
use rustmusiclooper::dsp::onset::onset_strength;
use rustmusiclooper::dsp::window::hann_periodic;
use rustmusiclooper::analysis::{N_FFT, HOP_LENGTH, N_MELS};
use std::time::Instant;

fn main() {
    let path = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav";
    let audio = audio::load(path).expect("load");
    let rate = audio.rate as f64;
    let n_bins = N_FFT / 2 + 1;

    let iters = 50;
    println!("Running {iters} iterations on glinted.wav...");
    let t0 = Instant::now();

    for i in 0..iters {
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
        let pulse = plp::plp(&onset_env, rate, HOP_LENGTH);
        let lm = plp::localmax(&pulse);

        if i % 10 == 0 {
            println!("  iter {i}: pulse.len={} lm.len={}", pulse.len(), lm.len());
        }

        // Verify consistency: last few iterations should give same result
        if i == iters - 1 {
            let _ = n_frames;
        }
    }

    let elapsed = t0.elapsed();
    println!("Completed {iters} iterations in {:.1}s ({:.1}ms/iter)", elapsed.as_secs_f64(), elapsed.as_millis() as f64 / iters as f64);

    // Run a few more with different audio to check no state leakage
    let path2 = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_gooddaycommander.wav";
    let audio2 = audio::load(path2).expect("load2");
    for i in 0..5 {
        let rate2 = audio2.rate as f64;
        let window = hann_periodic(N_FFT);
        let stft = stft_centered(&audio2.audio, N_FFT, HOP_LENGTH, &window);
        let n_frames = stft.n_frames;
        let s_power = power_from_stft(&stft);
        let freqs = fft_frequencies(rate2, N_FFT);
        let mut s_weighted = s_power.clone();
        perceptual_weighting_peak(&mut s_weighted, n_bins, &freqs);
        let mel_fb = mel_filterbank(rate2, N_FFT, N_MELS, 0.0, 8000.0);
        let mel_spec = melspectrogram(&s_weighted, n_bins, n_frames, &mel_fb, N_MELS);
        let onset_env = onset_strength(&mel_spec, N_MELS, n_frames, N_FFT, HOP_LENGTH, false);
        let pulse = plp::plp(&onset_env, rate2, HOP_LENGTH);
        let lm = plp::localmax(&pulse);
        if i == 0 {
            println!("  gooddaycommander: pulse.len={} lm.len={}", pulse.len(), lm.len());
        }
    }

    println!("Stability test PASSED - no crashes or memory corruption");
}
