#!/usr/bin/env python3
"""Compare candidate counts between Python and Rust for all test files."""
import sys
import os
import glob
import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio
from pymusiclooper.analysis import _analyze_audio, _find_candidate_pairs

AUDIO_DIR = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

files = (
    sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
    + sorted(glob.glob(os.path.join(AUDIO_DIR, "*.mp3")))
    + sorted(glob.glob(os.path.join(AUDIO_DIR, "*.m4a")))
)

for f in files:
    name = os.path.basename(f)
    try:
        mlaudio = MLAudio(f)
        chroma, power_db, bpm, beats = _analyze_audio(mlaudio)
        if beats is None or len(beats) == 0:
            print(f"{name}: no beats")
            continue
        min_loop_duration = mlaudio.seconds_to_frames(int(0.35 * mlaudio.total_duration))
        max_loop_duration = mlaudio.seconds_to_frames(mlaudio.total_duration)
        min_loop_duration = max(1, min_loop_duration)
        candidates = _find_candidate_pairs(chroma, power_db, beats, min_loop_duration, max_loop_duration)
        print(f"{name}: candidates={len(candidates)}")
    except Exception as e:
        print(f"{name}: ERROR {e}")
