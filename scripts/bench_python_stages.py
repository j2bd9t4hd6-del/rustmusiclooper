"""PyMusicLooper (Python) per-stage benchmark.

Measures the main analysis stages (STFT, weighting, mel, chroma, power_db,
onset, beat, candidates, scoring) for comparison with Rust.

Usage:
    python scripts/bench_python_stages.py <audio_path> [--iterations N]
"""

import os
import sys
import time
import statistics

sys.path.insert(0, r"C:\Projects\musiclooperAPI")

import librosa
import numpy as np
from pymusiclooper.audio import MLAudio
from pymusiclooper.analysis import _find_candidate_pairs, _assess_and_filter_loop_pairs, _prioritize_duration


def bench_stages(filepath: str, iterations: int):
    # load (once, outside timing for consistency)
    mlaudio = MLAudio(filepath)

    stages = {}
    for i in range(iterations):
        t0 = time.perf_counter()
        S = librosa.core.stft(y=mlaudio.audio)
        t_stft = time.perf_counter() - t0

        t1 = time.perf_counter()
        S_power = np.abs(S) ** 2
        S_weighed = librosa.core.perceptual_weighting(
            S=S_power, frequencies=librosa.fft_frequencies(sr=mlaudio.rate)
        )
        t_weight = time.perf_counter() - t1

        t2 = time.perf_counter()
        mel_spectrogram = librosa.feature.melspectrogram(
            S=S_weighed, sr=mlaudio.rate, n_mels=128, fmax=8000
        )
        t_mel = time.perf_counter() - t2

        t3 = time.perf_counter()
        chroma = librosa.feature.chroma_stft(S=S_power)
        t_chroma = time.perf_counter() - t3

        t4 = time.perf_counter()
        power_db = librosa.power_to_db(S_weighed, ref=np.median)
        t_powerdb = time.perf_counter() - t4

        t5 = time.perf_counter()
        onset_env = librosa.onset.onset_strength(S=mel_spectrogram)
        t_onset = time.perf_counter() - t5

        t6 = time.perf_counter()
        pulse = librosa.beat.plp(onset_envelope=onset_env)
        beats_plp = np.flatnonzero(librosa.util.localmax(pulse))
        bpm, beats = librosa.beat.beat_track(onset_envelope=onset_env)
        beats = np.union1d(beats, beats_plp)
        beats = np.sort(beats)
        if isinstance(bpm, np.ndarray):
            bpm = bpm[0]
        t_beat = time.perf_counter() - t6

        t7 = time.perf_counter()
        min_loop_duration = max(1, mlaudio.seconds_to_frames(int(0.35 * mlaudio.total_duration)))
        max_loop_duration = mlaudio.seconds_to_frames(mlaudio.total_duration)
        unproc = _find_candidate_pairs(chroma, power_db, beats, min_loop_duration, max_loop_duration)
        from pymusiclooper.analysis import LoopPair
        candidate_pairs = [
            LoopPair(_loop_start_frame_idx=t[0], _loop_end_frame_idx=t[1],
                     note_distance=t[2], loudness_difference=t[3])
            for t in unproc
        ]
        t_cand = time.perf_counter() - t7

        t8 = time.perf_counter()
        filtered = _assess_and_filter_loop_pairs(mlaudio, chroma, bpm, candidate_pairs, False)
        if len(filtered) > 1:
            _prioritize_duration(filtered)
        t_score = time.perf_counter() - t8

        stages.setdefault("stft", []).append(t_stft * 1000)
        stages.setdefault("weight", []).append(t_weight * 1000)
        stages.setdefault("mel", []).append(t_mel * 1000)
        stages.setdefault("chroma", []).append(t_chroma * 1000)
        stages.setdefault("powerdb", []).append(t_powerdb * 1000)
        stages.setdefault("onset", []).append(t_onset * 1000)
        stages.setdefault("beat", []).append(t_beat * 1000)
        stages.setdefault("candidates", []).append(t_cand * 1000)
        stages.setdefault("scoring", []).append(t_score * 1000)

    return stages


def main():
    if len(sys.argv) < 2:
        print("Usage: bench_python_stages.py <audio_path> [--iterations N]")
        sys.exit(1)
    filepath = sys.argv[1]
    iterations = 5
    args = sys.argv[2:]
    for i, a in enumerate(args):
        if a == "--iterations" and i + 1 < len(args):
            iterations = int(args[i + 1])

    print(f"Python stage bench: {filepath}")
    print(f"Iterations: {iterations} (first is warmup)")
    print()

    stages = bench_stages(filepath, iterations)

    stage_names = ["stft", "weight", "mel", "chroma", "powerdb", "onset", "beat", "candidates", "scoring"]
    print(f"{'stage':14} {'median_ms':>10} {'mean_ms':>10}")
    print("-" * 36)
    total_median = 0.0
    for name in stage_names:
        vals = stages[name][1:]  # exclude warmup
        med = statistics.median(vals)
        mean = statistics.mean(vals)
        total_median += med
        print(f"{name:14} {med:10.1f} {mean:10.1f}")
    print("-" * 36)
    print(f"{'TOTAL':14} {total_median:10.1f}")


if __name__ == "__main__":
    main()
