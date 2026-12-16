#!/usr/bin/env python3
"""Export all PyMusicLooper PLP pipeline intermediate stages as .bin files."""
import sys
import numpy as np
import librosa
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "musiclooperAPI"))

OUT = Path(r"C:\Projects\Rust\rustmusiclooper_testaudiofile")
AUDIO = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav"

def save_f32(name, arr):
    arr = np.asarray(arr, dtype=np.float32)
    arr.tofile(OUT / name)
    print(f"  saved {name} shape={arr.shape} dtype={arr.dtype}")

def save_f64(name, arr):
    arr = np.asarray(arr, dtype=np.float64)
    arr.tofile(OUT / name)
    print(f"  saved {name} shape={arr.shape} dtype={arr.dtype}")

def save_complex(name, arr):
    arr = np.asarray(arr)
    # save as interleaved re/im
    buf = np.empty(arr.size * 2, dtype=arr.real.dtype)
    buf[0::2] = arr.real.ravel()
    buf[1::2] = arr.imag.ravel()
    buf.tofile(OUT / name)
    print(f"  saved {name} shape={arr.shape} dtype={arr.dtype}")

def main():
    # Load audio exactly like PyMusicLooper
    raw, sr = librosa.load(AUDIO, sr=None, mono=False)
    mono = librosa.core.to_mono(raw)
    mono = mono / np.max(np.abs(mono))
    audio, trim_offset = librosa.effects.trim(mono, top_db=40)
    print(f"audio: len={len(audio)} sr={sr} trim_offset={trim_offset} dtype={audio.dtype}")

    n_fft = 2048
    hop_length = 512
    n_mels = 128

    # --- Stage 1: STFT ---
    S = librosa.core.stft(y=audio)
    print(f"STFT: shape={S.shape} dtype={S.dtype}")
    save_complex("py_01_stft.bin", S)

    # --- Stage 2: S_power ---
    S_power = np.abs(S) ** 2
    print(f"S_power: shape={S_power.shape} dtype={S_power.dtype}")
    save_f32("py_01_s_power.bin", S_power)

    # --- Stage 3: Perceptual weighting ---
    freqs = librosa.fft_frequencies(sr=sr)
    S_weighed = librosa.core.perceptual_weighting(S=S_power, frequencies=freqs)
    print(f"freqs: shape={freqs.shape} dtype={freqs.dtype}")
    print(f"S_weighed: shape={S_weighed.shape} dtype={S_weighed.dtype}")
    save_f64("py_02_freqs.bin", freqs)
    save_f64("py_02_s_weighed.bin", S_weighed)

    # --- Stage 4: Mel spectrogram ---
    mel_spec = librosa.feature.melspectrogram(S=S_weighed, sr=sr, n_mels=n_mels, fmax=8000)
    print(f"mel_spec: shape={mel_spec.shape} dtype={mel_spec.dtype}")
    save_f64("py_03_mel_spec.bin", mel_spec)

    # --- Stage 5: Onset strength ---
    onset_env = librosa.onset.onset_strength(S=mel_spec)
    print(f"onset_env: shape={onset_env.shape} dtype={onset_env.dtype}")
    save_f64("py_03_onset_env.bin", onset_env)

    # --- Stage 6: PLP internals ---
    # Fourier tempogram (STFT of onset envelope, n_fft=384, hop=1, center=True, window='hann')
    win_length = 384
    ftgram = librosa.feature.fourier_tempogram(onset_envelope=onset_env, sr=22050, hop_length=hop_length, win_length=win_length)
    print(f"ftgram_raw: shape={ftgram.shape} dtype={ftgram.dtype}")
    save_complex("py_04_ftgram_raw.bin", ftgram)

    # Tempo frequencies
    tempo_freqs = librosa.core.fourier_tempo_frequencies(sr=22050, hop_length=hop_length, win_length=win_length)
    save_f64("py_04_tempo_freqs.bin", tempo_freqs)

    # Mask
    ft_masked = ftgram.copy()
    ft_masked[..., tempo_freqs < 30, :] = 0
    ft_masked[..., tempo_freqs > 300, :] = 0
    save_complex("py_05_ftgram_masked.bin", ft_masked)

    # Peak filter
    ftmag = np.log1p(1e6 * np.abs(ft_masked))
    peak_values = ftmag.max(axis=-2, keepdims=True)
    ft_masked[ftmag < peak_values] = 0
    save_complex("py_05_ftgram_peak.bin", ft_masked)

    # Phase normalize
    ft_norm = ft_masked / (librosa.util.tiny(ft_masked) ** 0.5 + np.abs(ft_masked.max(axis=-2, keepdims=True)))
    save_complex("py_05_ftgram_norm.bin", ft_norm)

    # Window used by fourier_tempogram (periodic hann, fftbins=True)
    import scipy.signal
    window = scipy.signal.get_window("hann", win_length, fftbins=True)
    save_f64("py_04_ft_window.bin", window)

    # ISTFT window (periodic hann)
    ifft_window = scipy.signal.get_window("hann", win_length, fftbins=True)
    save_f64("py_05_ifft_window.bin", ifft_window)

    # --- Stage 7: ISTFT ---
    pulse_raw = librosa.core.istft(ft_norm, hop_length=1, n_fft=win_length, length=onset_env.shape[-1])
    print(f"pulse_raw: shape={pulse_raw.shape} dtype={pulse_raw.dtype}")
    save_f64("py_06_pulse_raw.bin", pulse_raw)

    # --- Stage 8: Clip + normalize ---
    pulse = np.clip(pulse_raw, 0, None)
    pulse = librosa.util.normalize(pulse, axis=-1)
    print(f"pulse_norm: shape={pulse.shape} dtype={pulse.dtype}")
    save_f64("py_06_pulse_norm.bin", pulse)

    # --- Stage 9: Localmax ---
    lm = librosa.util.localmax(pulse)
    lm_idx = np.flatnonzero(lm)
    save_f64("py_06_localmax_idx.bin", lm_idx.astype(np.int64))
    print(f"localmax: count={len(lm_idx)}")

    # --- Stage 10: beat_track + beats_union ---
    try:
        bpm, beats_dp = librosa.beat.beat_track(onset_envelope=onset_env)
        if isinstance(bpm, np.ndarray):
            bpm = bpm[0]
        beats_plp = lm_idx
        beats_union = np.union1d(beats_dp, beats_plp)
        beats_union = np.sort(beats_union)
        print(f"bpm={bpm:.2f} beats_dp={len(beats_dp)} beats_plp={len(beats_plp)} beats_union={len(beats_union)}")
        save_f64("py_07_beats_dp.bin", beats_dp.astype(np.int64))
        save_f64("py_07_beats_plp.bin", beats_plp.astype(np.int64))
        save_f64("py_07_beats_union.bin", beats_union.astype(np.int64))
    except Exception as e:
        print(f"beat_track failed: {e}")

    print("\nAll Python stages exported.")

if __name__ == "__main__":
    main()
