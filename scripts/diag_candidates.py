#!/usr/bin/env python3
"""Investigate specific candidate pairs that are in Python but not Rust (WAV only).

For each Python-only pair, check:
1. Are both start and end frames in the beats list?
2. What are the note_distance and deviation?
3. What is the loudness_difference?
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
HOP = 512

# Load Rust beats
rs_beats = np.fromfile(os.path.join(OUT, "rs_diag_beats.bin"), dtype=np.uint64).astype(np.int64)

# Load Python chroma (f32, from librosa)
py_chroma = np.fromfile(os.path.join(OUT, "py_diag_chroma.bin"), dtype=np.float64).reshape(12, -1)

# Load Python power_db
import librosa
AUDIO = os.path.join(OUT, "test_audio_armageddon.wav")
mlaudio = MLAudio(AUDIO)
audio = mlaudio.audio
rate = mlaudio.rate
S = librosa.core.stft(y=audio)
S_power = np.abs(S) ** 2
freqs = librosa.fft_frequencies(sr=rate)
S_weighed = librosa.core.perceptual_weighting(S=S_power, frequencies=freqs)
power_db = librosa.power_to_db(S_weighed, ref=np.median)

# Load the Python and Rust loop results
with open(os.path.join(OUT, "py_armageddon_wav_loop.json")) as fh:
    py_data = json.load(fh)
with open(os.path.join(OUT, "rs_armageddon_wav_loop.json")) as fh:
    rs_data = json.load(fh)

py_pairs = {}
for p in py_data["pairs"]:
    sf = p["loop_start_sample"] // HOP
    ef = p["loop_end_sample"] // HOP
    py_pairs[(sf, ef)] = p

rs_pairs = set()
for p in rs_data["pairs"]:
    sf = p["loop_start_sample"] // HOP
    ef = p["loop_end_sample"] // HOP
    rs_pairs.add((sf, ef))

py_only = [k for k in py_pairs if k not in rs_pairs]
print(f"Python-only pairs: {len(py_only)}")
print(f"Rust beats count: {len(rs_beats)}")

# Check: are the frames in the beats list?
beats_set = set(rs_beats.tolist())
print(f"\nChecking Python-only pairs:")
print(f"{'(start,end)':>20s} {'start_in_beats':>14s} {'end_in_beats':>12s} {'nd':>8s} {'dev':>8s} {'ld':>8s} {'reason'}")
for (sf, ef) in sorted(py_only)[:20]:
    start_in = sf in beats_set
    end_in = ef in beats_set
    # Compute note distance and deviation
    nd = np.sqrt(np.sum((py_chroma[:, ef] - py_chroma[:, sf]) ** 2))
    dev = np.sqrt(np.sum((py_chroma[:, ef] * 0.0875) ** 2))
    ld = abs(power_db[:, ef].max() - power_db[:, sf].max())
    
    if not start_in or not end_in:
        reason = "NOT IN BEATS"
    elif nd > dev:
        reason = f"nd>{dev:.4f}"
    elif ld > 0.5:
        reason = f"ld>0.5"
    else:
        reason = "?"
    
    print(
        f"{str((sf,ef)):>20s} {str(start_in):>14s} {str(end_in):>12s} "
        f"{nd:8.4f} {dev:8.4f} {ld:8.4f} {reason}"
    )
