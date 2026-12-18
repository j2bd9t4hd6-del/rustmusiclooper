#!/usr/bin/env python3
"""Compare chroma values at specific beat positions between Python and Rust."""
import sys
import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio
from pymusiclooper.analysis import _analyze_audio

AUDIO = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_armageddon.wav"
mlaudio = MLAudio(AUDIO)
chroma, power_db, bpm, beats = _analyze_audio(mlaudio)

print(f"beats type: {beats.dtype}, shape: {beats.shape}")
print(f"First 10 beats: {beats[:10]}")
print(f"Chroma dtype: {chroma.dtype}")

# Print chroma columns at a few beat positions
for b in [0, 100, 500, 1000]:
    col = chroma[:, b]
    print(f"chroma[:, {b}] = {col}")
    print(f"  abs sum = {np.sum(np.abs(col)):.10f}")
    print(f"  norm = {np.sqrt(np.sum(col**2)):.10f}")

# Compute deviation for first 5 beats
ACCEPTABLE_NOTE_DEVIATION = 0.0875
for idx in range(5):
    b = beats[idx]
    col = chroma[:, b] * ACCEPTABLE_NOTE_DEVIATION
    dev = np.sqrt(np.sum(col**2))
    print(f"deviation[{idx}] (beat={b}) = {dev:.10f}")

# Now let's find pairs where Python and Rust disagree
# We need the Rust chroma too. Let's export a few values for comparison.
print("\n--- Export for Rust comparison ---")
for b in [0, 1, 2, 100, 500, 1000]:
    col = chroma[:, b]
    vals = " ".join(f"{v:.10e}" for v in col)
    print(f"CHROMA_FRAME_{b}: {vals}")
