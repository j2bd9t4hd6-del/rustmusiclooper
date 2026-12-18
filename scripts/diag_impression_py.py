#!/usr/bin/env python3
"""Dump impression top candidates with full precision from Python."""
import sys
import json
import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio
from pymusiclooper.analysis import (
    _analyze_audio, _find_candidate_pairs, _prune_candidates,
    _calculate_loop_score, _weights, _prioritize_duration,
    _assess_and_filter_loop_pairs,
)
from pymusiclooper.analysis import LoopPair

AUDIO = r"C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_impression.wav"
mlaudio = MLAudio(AUDIO)
chroma, power_db, bpm, beats = _analyze_audio(mlaudio)
print(f"bpm={bpm!r} beats={len(beats)} chroma={chroma.shape} dtype={chroma.dtype}")

min_loop_duration = max(1, mlaudio.seconds_to_frames(int(0.35 * mlaudio.total_duration)))
max_loop_duration = mlaudio.seconds_to_frames(mlaudio.total_duration)
unproc = _find_candidate_pairs(chroma, power_db, beats, min_loop_duration, max_loop_duration)
print(f"candidates pre-prune={len(unproc)}")

candidates = [
    LoopPair(_loop_start_frame_idx=t[0], _loop_end_frame_idx=t[1],
             note_distance=t[2], loudness_difference=t[3])
    for t in unproc
]

# Replicate _assess_and_filter_loop_pairs (without pruning to keep all 724 for comparison)
num_test_beats = 12
beats_per_second = bpm / 60
seconds_to_test = num_test_beats / beats_per_second
test_offset = mlaudio.samples_to_frames(int(seconds_to_test * mlaudio.rate))
if test_offset > chroma.shape[-1]:
    test_offset = chroma.shape[-1] // 4
print(f"test_offset={test_offset}")

weights = _weights(test_offset, start=max(2, test_offset // num_test_beats), stop=1)

# Score all candidates (no pruning, to compare full ranking)
for pair in candidates:
    pair.score = _calculate_loop_score(
        int(pair._loop_start_frame_idx), int(pair._loop_end_frame_idx),
        chroma, test_duration=test_offset, weights=weights,
    )

candidates = sorted(candidates, reverse=True, key=lambda x: x.score)
print("\nTOP 12 (sorted by score, before prioritize_duration):")
for i, pair in enumerate(candidates[:12]):
    s = pair._loop_start_frame_idx * 512
    e = pair._loop_end_frame_idx * 512
    print(f"  rank={i:2d} sf={pair._loop_start_frame_idx} ef={pair._loop_end_frame_idx} "
          f"s={s} e={e} score={pair.score:.12f} nd={pair.note_distance:.8f} ld={pair.loudness_difference:.8f}")

_prioritize_duration(candidates)
print("\nTOP 12 (after prioritize_duration):")
for i, pair in enumerate(candidates[:12]):
    s = pair._loop_start_frame_idx * 512
    e = pair._loop_end_frame_idx * 512
    print(f"  rank={i:2d} sf={pair._loop_start_frame_idx} ef={pair._loop_end_frame_idx} "
          f"s={s} e={e} score={pair.score:.12f} nd={pair.note_distance:.8f} ld={pair.loudness_difference:.8f}")

hop = 512
# Save full list
out = {
    "bpm": float(bpm),
    "n_beats": len(beats),
    "test_offset": test_offset,
    "n_candidates": len(candidates),
    "pairs": [
        {
            "start_frame": int(p._loop_start_frame_idx),
            "end_frame": int(p._loop_end_frame_idx),
            "start_sample": int(p._loop_start_frame_idx * hop),
            "end_sample": int(p._loop_end_frame_idx * hop),
            "score": float(p.score),
            "note_distance": float(p.note_distance),
            "loudness_difference": float(p.loudness_difference),
        }
        for p in candidates
    ],
}
with open(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\py_impression_dump.json", "w") as f:
    json.dump(out, f)
print("\nSaved py_impression_dump.json")
