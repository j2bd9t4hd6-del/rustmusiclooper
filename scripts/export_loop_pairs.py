#!/usr/bin/env python3
"""Run PyMusicLooper loop detection on all test audio files and save results as JSON.

Usage:
    python export_loop_pairs.py [output_dir]

Each output file is named <tag>_py_loop.json and contains:
    {
        "meta": { "rate": ..., "n_pairs": ..., "total_duration": ..., ... },
        "bpm": 123.4,
        "beats_union": [0, 42, ...],
        "pairs": [
            {
                "loop_start_sample": 0,
                "loop_end_sample": 100000,
                "loop_start_seconds": 0.0,
                "loop_end_seconds": 2.0833,
                "score": 0.95,
                "note_distance": 0.01,
                "loudness_difference": 0.1
            },
            ...
        ]
    }
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")

from pymusiclooper.core import MusicLooper
from pymusiclooper.audio import MLAudio

OUT_DIR = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
AUDIO_DIR = OUT_DIR


def safe_tag(name: str) -> str:
    base = name.replace("test_audio_", "")
    for ext in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
        if base.endswith(ext):
            fmt = ext[1:]
            base = base[: -len(ext)]
            return (base.replace("&", "_and_").replace(" ", "_") + "_" + fmt)
    return base.replace("&", "_and_").replace(" ", "_")


def detect_beats_for_export(mlaudio):
    """Re-run beat detection to capture bpm and beats_union for diagnostics."""
    import librosa

    onset_env = librosa.onset.onset_strength(S=mlaudio._mel_spec) if hasattr(mlaudio, "_mel_spec") else None
    # Fallback: recompute from audio
    S = librosa.core.stft(y=mlaudio.audio)
    S_power = np.abs(S) ** 2
    S_weighed = librosa.core.perceptual_weighting(
        S=S_power, frequencies=librosa.fft_frequencies(sr=mlaudio.rate)
    )
    mel_spec = librosa.feature.melspectrogram(
        S=S_weighed, sr=mlaudio.rate, n_mels=128, fmax=8000
    )
    onset_env = librosa.onset.onset_strength(S=mel_spec)
    pulse = librosa.beat.plp(onset_envelope=onset_env)
    beats_plp = np.flatnonzero(librosa.util.localmax(pulse))
    try:
        bpm, beats_dp = librosa.beat.beat_track(onset_envelope=onset_env)
        if isinstance(bpm, np.ndarray):
            bpm = float(bpm[0])
        else:
            bpm = float(bpm)
    except Exception:
        bpm = 0.0
        beats_dp = np.array([], dtype=int)
    beats_union = np.sort(np.union1d(beats_dp, beats_plp))
    return bpm, beats_union.astype(np.int64)


def process_file(filepath: str) -> dict:
    tag = safe_tag(os.path.basename(filepath))
    t0 = time.perf_counter()

    looper = MusicLooper(filepath)
    mlaudio = looper.mlaudio

    # Capture beat detection info
    bpm, beats_union = detect_beats_for_export(mlaudio)

    # Run full loop detection with disable_pruning to get all candidates
    pairs = looper.find_loop_pairs(
        min_duration_multiplier=0.35,
        min_loop_duration=None,
        max_loop_duration=None,
        approx_loop_start=None,
        approx_loop_end=None,
        brute_force=False,
        disable_pruning=True,
    )

    elapsed = time.perf_counter() - t0

    records = []
    for p in pairs:
        records.append(
            {
                "loop_start_sample": int(p.loop_start),
                "loop_end_sample": int(p.loop_end),
                "loop_start_seconds": float(p.loop_start) / float(mlaudio.rate),
                "loop_end_seconds": float(p.loop_end) / float(mlaudio.rate),
                "score": float(p.score),
                "note_distance": float(p.note_distance),
                "loudness_difference": float(p.loudness_difference),
            }
        )

    records.sort(key=lambda r: r["score"], reverse=True)

    result = {
        "tag": tag,
        "meta": {
            "filepath": filepath,
            "rate": int(mlaudio.rate),
            "n_channels": int(mlaudio.n_channels),
            "total_samples": int(mlaudio.length),
            "total_duration": float(mlaudio.total_duration),
            "trim_offset": int(mlaudio.trim_offset),
            "n_pairs": len(records),
        },
        "bpm": bpm,
        "beats_union_count": int(len(beats_union)),
        "pairs": records,
        "elapsed_seconds": elapsed,
    }

    out_path = os.path.join(OUT_DIR, f"py_{tag}_loop.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    top = records[0] if records else None
    if top:
        print(
            f"  {tag:35s} sr={mlaudio.rate:5d} bpm={bpm:6.1f} "
            f"beats={len(beats_union):5d} pairs={len(records):4d} "
            f"top=({top['loop_start_seconds']:.2f}s-{top['loop_end_seconds']:.2f}s) "
            f"score={top['score']:.4f}  [{elapsed:.1f}s]"
        )
    else:
        print(f"  {tag:35s} NO PAIRS  [{elapsed:.1f}s]")

    return result


def main():
    files = sorted(
        f
        for f in os.listdir(AUDIO_DIR)
        if f.startswith("test_audio_") and f.endswith((".wav", ".mp3", ".m4a"))
    )

    if not files:
        print(f"No test audio files found in {AUDIO_DIR}")
        sys.exit(1)

    print(f"Processing {len(files)} files...\n")

    results = []
    for f in files:
        filepath = os.path.join(AUDIO_DIR, f)
        print(f"Processing: {f}")
        try:
            r = process_file(filepath)
            results.append(r)
        except Exception as e:
            print(f"  {f}: ERROR: {e}")

    print(f"\n{'=' * 70}")
    print(f"Summary: {len(results)}/{len(files)} files processed successfully")
    for r in results:
        top = r["pairs"][0] if r["pairs"] else None
        if top:
            print(
                f"  {r['tag']:35s} pairs={r['meta']['n_pairs']:4d}  "
                f"top_score={top['score']:.4f}  "
                f"duration={top['loop_end_seconds'] - top['loop_start_seconds']:.2f}s"
            )
        else:
            print(f"  {r['tag']:35s} NO PAIRS")


if __name__ == "__main__":
    main()
