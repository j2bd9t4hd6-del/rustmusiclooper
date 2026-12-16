#!/usr/bin/env python3
"""Compare power_db values between Python and Rust at specific frames."""
import numpy as np
import os
import sys

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
import librosa
from pymusiclooper.audio import MLAudio

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
AUDIO = os.path.join(OUT, "test_audio_armageddon.wav")

# Load Rust power_db
rs_power_db = np.fromfile(os.path.join(OUT, "rs_diag_power_db.bin"), dtype=np.float64).reshape(1025, -1)
print(f"Rust power_db shape: {rs_power_db.shape}")

# Compute Python power_db
mlaudio = MLAudio(AUDIO)
audio = mlaudio.audio
rate = mlaudio.rate

S = librosa.core.stft(y=audio)
S_power = np.abs(S) ** 2
freqs = librosa.fft_frequencies(sr=rate)
S_weighed = librosa.core.perceptual_weighting(S=S_power, frequencies=freqs)
power_db = librosa.power_to_db(S_weighed, ref=np.median)
print(f"Python power_db shape: {power_db.shape}")

# Compare
diff = np.abs(py_power_db - rs_power_db) if 'py_power_db' in dir() else np.abs(power_db.astype(np.float64) - rs_power_db)
print(f"\nPower_db max diff: {diff.max():.6f}")
print(f"Power_db mean diff: {diff.mean():.6f}")

# Show max values at specific frames
frames = [5111, 10519, 12311]
print(f"\n{'frame':>5} | {'py_pdb_max':>10} | {'rs_pdb_max':>10} | {'diff':>10}")
for f in frames:
    if f < power_db.shape[1]:
        py_max = power_db[:, f].max()
        rs_max = rs_power_db[:, f].max()
        print(f"{f:5d} | {py_max:10.4f} | {rs_max:10.4f} | {py_max-rs_max:10.4f}")

# Check: how many pairs pass the loudness test in Python?
# Using the same beats as Rust
rs_beats = np.fromfile(os.path.join(OUT, "rs_diag_beats.bin"), dtype=np.uint64).astype(np.int64)
print(f"\nRust beats: {len(rs_beats)}")

# Replicate candidate generation with Rust beats and Python power_db/chroma
py_chroma = np.fromfile(os.path.join(OUT, "py_diag_chroma.bin"), dtype=np.float64).reshape(12, -1)

ACCEPTABLE_NOTE_DEVIATION = 0.0875
ACCEPTABLE_LOUDNESS_DIFFERENCE = 0.5

min_dur = int(0.35 * mlaudio.total_duration * rate / 512)
max_dur = int(mlaudio.total_duration * rate / 512)
print(f"min_dur={min_dur} max_dur={max_dur}")

deviation = np.sqrt(np.sum((py_chroma[:, rs_beats] * ACCEPTABLE_NOTE_DEVIATION) ** 2, axis=0))

n_pass = 0
n_note_fail = 0
n_loud_fail = 0
for idx, loop_end in enumerate(rs_beats):
    for loop_start in rs_beats:
        loop_length = loop_end - loop_start
        if loop_length < min_dur:
            break
        if loop_length > max_dur:
            continue
        note_distance = np.sqrt(np.sum((py_chroma[:, loop_end] - py_chroma[:, loop_start]) ** 2))
        if note_distance <= deviation[idx]:
            loud_diff = abs(power_db[:, loop_end].max() - power_db[:, loop_start].max())
            if loud_diff <= ACCEPTABLE_LOUDNESS_DIFFERENCE:
                n_pass += 1
            else:
                n_loud_fail += 1
        else:
            n_note_fail += 1

print(f"\nWith Rust beats + Python chroma/power_db:")
print(f"  pass={n_pass} note_fail={n_note_fail} loud_fail={n_loud_fail}")
