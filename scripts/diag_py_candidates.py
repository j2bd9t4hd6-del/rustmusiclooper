#!/usr/bin/env python3
"""Run Python's internal _find_candidate_pairs with debug output."""
import sys
import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio
from pymusiclooper.analysis import _find_candidate_pairs, _analyze_audio

AUDIO = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_armageddon.wav"
mlaudio = MLAudio(AUDIO)

chroma, power_db, bpm, beats = _analyze_audio(mlaudio)
print(f"bpm={bpm:.1f} beats={len(beats)}")
print(f"chroma shape: {chroma.shape} dtype={chroma.dtype}")
print(f"power_db shape: {power_db.shape} dtype={power_db.dtype}")

# Compute min/max duration the same way as find_best_loop_points
min_loop_duration = mlaudio.seconds_to_frames(
    int(0.35 * mlaudio.total_duration)
)
max_loop_duration = mlaudio.seconds_to_frames(mlaudio.total_duration)
min_loop_duration = max(1, min_loop_duration)
print(f"min_dur={min_loop_duration} max_dur={max_loop_duration}")

# Run candidate generation
candidates = _find_candidate_pairs(chroma, power_db, beats, min_loop_duration, max_loop_duration)
print(f"candidates: {len(candidates)}")

# Now let's count the failures manually
ACCEPTABLE_NOTE_DEVIATION = 0.0875
ACCEPTABLE_LOUDNESS_DIFFERENCE = 0.5
deviation = np.sqrt(np.sum((chroma[:, beats] * ACCEPTABLE_NOTE_DEVIATION) ** 2, axis=0))

n_pass = 0
n_note_fail = 0
n_loud_fail = 0
for idx, loop_end in enumerate(beats):
    for loop_start in beats:
        loop_length = loop_end - loop_start
        if loop_length < min_loop_duration:
            break
        if loop_length > max_loop_duration:
            continue
        note_distance = np.sqrt(np.sum((chroma[:, loop_end] - chroma[:, loop_start]) ** 2))
        if note_distance <= deviation[idx]:
            loud_diff = abs(power_db[:, loop_end].max() - power_db[:, loop_start].max())
            if loud_diff <= ACCEPTABLE_LOUDNESS_DIFFERENCE:
                n_pass += 1
            else:
                n_loud_fail += 1
        else:
            n_note_fail += 1

print(f"manual: pass={n_pass} note_fail={n_note_fail} loud_fail={n_loud_fail}")
print(f"total checked: {n_pass + n_note_fail + n_loud_fail}")
