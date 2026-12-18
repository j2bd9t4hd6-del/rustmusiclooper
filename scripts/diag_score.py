#!/usr/bin/env python3
"""Diagnose score difference for a specific pair (using frame indices)."""
import sys
import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio
from pymusiclooper.analysis import _analyze_audio, _calculate_loop_score, _weights, _calculate_subseq_beat_similarity

AUDIO = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_journy.wav"
mlaudio = MLAudio(AUDIO)
chroma, power_db, bpm, beats = _analyze_audio(mlaudio)

# Frame indices (converted from samples)
b1, b2 = 468, 15898
print(f"b1={b1}, b2={b2} (frames)")
print(f"chroma shape: {chroma.shape} dtype={chroma.dtype}")
print(f"bpm={bpm}")

num_test_beats = 12
beats_per_second = bpm / 60.0
seconds_to_test = num_test_beats / beats_per_second
test_offset = mlaudio.samples_to_frames(int(seconds_to_test * mlaudio.rate))
if test_offset > chroma.shape[-1]:
    test_offset = chroma.shape[-1] // 4
print(f"test_offset={test_offset}")

weights = _weights(test_offset, start=max(2, test_offset // num_test_beats), stop=1)
print(f"weights len={len(weights)}, first 5: {weights[:5]}")

score = _calculate_loop_score(b1, b2, chroma, test_duration=test_offset, weights=weights)
print(f"Python score: {score:.6f}")

lookahead = _calculate_subseq_beat_similarity(b1, b2, chroma, test_offset, weights=weights)
lookbehind = _calculate_subseq_beat_similarity(b1, b2, chroma, -test_offset, weights=weights[::-1])
print(f"lookahead={lookahead:.6f} lookbehind={lookbehind:.6f}")

# Check chroma values
print(f"\nchroma[:, {b1}] = {chroma[:, b1]}")
print(f"chroma[:, {b2}] = {chroma[:, b2]}")
cs = np.dot(chroma[:, b1], chroma[:, b2]) / (np.linalg.norm(chroma[:, b1]) * np.linalg.norm(chroma[:, b2]))
print(f"cosine_sim(b1,b2) = {cs:.6f}")

# Check what Rust would compute
# The issue might be in the test_offset calculation
print(f"\ntest_offset details:")
print(f"  seconds_to_test = {seconds_to_test:.4f}")
print(f"  int(seconds_to_test * rate) = {int(seconds_to_test * mlaudio.rate)}")
print(f"  samples_to_frames({int(seconds_to_test * mlaudio.rate)}) = {mlaudio.samples_to_frames(int(seconds_to_test * mlaudio.rate))}")
