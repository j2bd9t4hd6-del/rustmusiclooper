#!/usr/bin/env python3
"""Replicate Python prioritize_duration debug for impression."""
import sys
import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio
from pymusiclooper.analysis import (
    _analyze_audio, _find_candidate_pairs, _prune_candidates,
    _calculate_loop_score, _weights, _prioritize_duration, LoopPair,
)

AUDIO = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_impression.wav"
mlaudio = MLAudio(AUDIO)
chroma, power_db, bpm, beats = _analyze_audio(mlaudio)

min_loop_duration = max(1, mlaudio.seconds_to_frames(int(0.35 * mlaudio.total_duration)))
max_loop_duration = mlaudio.seconds_to_frames(mlaudio.total_duration)
unproc = _find_candidate_pairs(chroma, power_db, beats, min_loop_duration, max_loop_duration)
candidates = [
    LoopPair(_loop_start_frame_idx=t[0], _loop_end_frame_idx=t[1],
             note_distance=t[2], loudness_difference=t[3])
    for t in unproc
]
print(f"pre-prune={len(candidates)}")

num_test_beats = 12
beats_per_second = bpm / 60
seconds_to_test = num_test_beats / beats_per_second
test_offset = mlaudio.samples_to_frames(int(seconds_to_test * mlaudio.rate))
if test_offset > chroma.shape[-1]:
    test_offset = chroma.shape[-1] // 4
weights = _weights(test_offset, start=max(2, test_offset // num_test_beats), stop=1)

# Prune (matching the real pipeline which prunes when >=100)
candidates = _prune_candidates(candidates)
print(f"post-prune={len(candidates)}")

for pair in candidates:
    pair.score = _calculate_loop_score(
        int(pair._loop_start_frame_idx), int(pair._loop_end_frame_idx),
        chroma, test_duration=test_offset, weights=weights,
    )

candidates = sorted(candidates, reverse=True, key=lambda x: x.score)

# Replicate _prioritize_duration debug
db = np.array([p.loudness_difference for p in candidates])
db_threshold = np.median(db)
score_arr = np.array([p.score for p in candidates])
score_threshold = np.percentile(score_arr, 90)
score_threshold = max(score_threshold, candidates[0].score - 1e-4)
print(f"n={len(candidates)} db_threshold(median)={db_threshold:.8f} score_threshold={score_threshold:.12f} top_score={candidates[0].score:.12f}")

# Manually trace
duration_max = 0
duration_argmax = 0
for idx, pair in enumerate(candidates):
    if pair.score < score_threshold:
        break
    duration = pair._loop_end_frame_idx - pair._loop_start_frame_idx
    if duration > duration_max and pair.loudness_difference <= db_threshold:
        duration_max = duration
        duration_argmax = idx
print(f"argmax={duration_argmax} -> sf={candidates[duration_argmax]._loop_start_frame_idx} ld={candidates[duration_argmax].loudness_difference:.8f}")

# Top 5 pre
print("\nTOP 5 pre-prioritize:")
for i, p in enumerate(candidates[:5]):
    print(f"  rank={i} sf={p._loop_start_frame_idx} ef={p._loop_end_frame_idx} dur={p._loop_end_frame_idx-p._loop_start_frame_idx} score={p.score:.12f} ld={p.loudness_difference:.8f}")
