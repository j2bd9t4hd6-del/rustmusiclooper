#!/usr/bin/env python3
"""Diagnostic: test whether the chroma difference is from float32 rounding
or from the filterbank itself.

Strategy:
1. Load Python S_power (float64, from Rust export)
2. Compute chroma using librosa (float32 pipeline)
3. Compute chroma manually using the same filterbank but in float64
4. Compare all three
"""
import numpy as np
import os
import sys

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
import librosa

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

# Load S_power from Rust export (float64, same as what Rust uses)
rs_power = np.fromfile(os.path.join(OUT, "rs_diag_s_power.bin"), dtype=np.float64).reshape(1025, -1)
n_frames = rs_power.shape[1]
print(f"n_frames={n_frames}")

# Method 1: librosa chroma_stft (float32 pipeline)
# Need to reconstruct S from S_power to feed into librosa
# Actually, let's just use the S_power directly with a manual einsum
# using librosa's chroma filterbank

rate = 48000
n_fft = 2048
n_chroma = 12

# Get librosa's chroma filterbank
fb = librosa.filters.chroma(
    sr=rate, n_fft=n_fft, tuning=0.0, n_chroma=n_chroma
)
print(f"librosa filterbank shape: {fb.shape}")

# Method 2: Manual einsum in float64
# librosa does: raw_chroma = np.einsum('cf,ft->ct', chromafb, S_power)
# where chromafb is [n_chroma, n_fft//2+1] and S_power is [n_fft//2+1, n_frames]
chroma_f64 = np.einsum('cf,ft->ct', fb.astype(np.float64), rs_power)
# L-inf normalize per frame
mx = np.abs(chroma_f64).max(axis=0, keepdims=True)
mx[mx == 0] = 1.0
chroma_f64_norm = chroma_f64 / mx
print(f"manual f64 chroma shape: {chroma_f64_norm.shape}")

# Method 3: librosa chroma_stft (float32 pipeline)
# We need S, not S_power. Let's reconstruct a fake S where |S|^2 = S_power
# This is an approximation - S = sqrt(S_power) with arbitrary phase
# Better: just compare the filterbank application
# Actually, librosa.chroma_stft(S=S_power) takes power directly
# Let's check: does librosa.chroma_stft take S or S_power?
# From librosa docs: chroma_stft(S=...) takes the power spectrogram
# But internally it does: raw_chroma = np.einsum('cf,ft->ct', chromafb, S)
# where S is the power spectrogram (real-valued)

# The key question: does librosa compute in float32 or float64?
# librosa.load returns float32 by default
# S_power = np.abs(S)**2 is float32
# chromafb is float32
# einsum of float32 arrays = float32 result

# Let's verify: compute chroma in float32 manually
fb_f32 = fb.astype(np.float32)
power_f32 = rs_power.astype(np.float32)
chroma_f32 = np.einsum('cf,ft->ct', fb_f32, power_f32)
mx32 = np.abs(chroma_f32).max(axis=0, keepdims=True)
mx32[mx32 == 0] = 1.0
chroma_f32_norm = (chroma_f32 / mx32).astype(np.float64)
print(f"manual f32 chroma shape: {chroma_f32_norm.shape}")

# Load the actual Python chroma (from diag_chroma.py which used librosa)
py_chroma = np.fromfile(os.path.join(OUT, "py_diag_chroma.bin"), dtype=np.float64).reshape(12, -1)

# Compare
print(f"\nComparison at frame 0:")
print(f"  py_chroma:    {py_chroma[:, 0]}")
print(f"  manual_f64:   {chroma_f64_norm[:, 0]}")
print(f"  manual_f32:   {chroma_f32_norm[:, 0]}")

print(f"\nMax abs diff:")
print(f"  py vs manual_f64: {np.abs(py_chroma - chroma_f64_norm).max():.10f}")
print(f"  py vs manual_f32: {np.abs(py_chroma - chroma_f32_norm).max():.10f}")
print(f"  f64 vs f32:       {np.abs(chroma_f64_norm - chroma_f32_norm).max():.10f}")

# Check if the filterbank from Rust matches
# Load Rust filterbank - we don't have it saved, but we can check
# by comparing the einsum result
print(f"\nFilterbank stats:")
print(f"  fb shape: {fb.shape}")
print(f"  fb dtype: {fb.dtype}")
print(f"  fb max: {fb.max():.6f}")
print(f"  fb min: {fb.min():.6f}")
print(f"  fb sum per col (first 5): {fb.sum(axis=0)[:5]}")

# Test: does the filterbank sum to 1 per column? (should be L2 normalized)
col_norms = np.linalg.norm(fb, axis=0)
print(f"  col norms: min={col_norms.min():.6f} max={col_norms.max():.6f}")
print(f"  cols not normalized (|norm-1|>0.01): {(np.abs(col_norms-1)>0.01).sum()}")
