#!/usr/bin/env python3
"""Test whether estimated tuning explains the chroma difference."""
import numpy as np
import librosa
import os

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
rs_power = np.fromfile(os.path.join(OUT, "rs_diag_s_power.bin"), dtype=np.float64).reshape(1025, -1).astype(np.float32)
rate = 48000

# Estimate tuning
tuning = librosa.estimate_tuning(S=rs_power, sr=rate)
print(f"Estimated tuning: {tuning:.6f}")

# Chroma with estimated tuning
fb_est = librosa.filters.chroma(sr=rate, n_fft=2048, tuning=tuning, n_chroma=12)
raw = np.einsum("cf,ft->ct", fb_est, rs_power, optimize=True)
mx = np.abs(raw).max(axis=0, keepdims=True)
mx[mx == 0] = 1
chroma_est = (raw / mx).astype(np.float64)

# Compare with actual Python chroma
py_chroma = np.fromfile(os.path.join(OUT, "py_diag_chroma.bin"), dtype=np.float64).reshape(12, -1)
print(f"Max diff (est tuning vs py): {np.abs(py_chroma - chroma_est).max():.10f}")

# Chroma with tuning=0
fb_0 = librosa.filters.chroma(sr=rate, n_fft=2048, tuning=0.0, n_chroma=12)
raw0 = np.einsum("cf,ft->ct", fb_0, rs_power, optimize=True)
mx0 = np.abs(raw0).max(axis=0, keepdims=True)
mx0[mx0 == 0] = 1
chroma_0 = (raw0 / mx0).astype(np.float64)
print(f"Max diff (tuning=0 vs py):   {np.abs(py_chroma - chroma_0).max():.10f}")

# Also check: what does librosa.chroma_stft do internally?
# It calls estimate_tuning, then filters.chroma with that tuning
# Let's verify by calling chroma_stft directly on S_power
# But chroma_stft expects S (power spectrogram), not S from STFT
# Actually, chroma_stft(S=S_power) should work
chroma_direct = librosa.feature.chroma_stft(S=rs_power, sr=rate)
chroma_direct = chroma_direct.astype(np.float64)
print(f"Max diff (chroma_stft vs py): {np.abs(py_chroma - chroma_direct).max():.10f}")

# Compare chroma_stft with our manual est-tuning
print(f"Max diff (chroma_stft vs manual_est): {np.abs(chroma_direct - chroma_est).max():.10f}")
