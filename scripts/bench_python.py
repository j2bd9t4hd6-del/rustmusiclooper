"""PyMusicLooper (Python) speed benchmark.

Measures decode+analysis time for each of the 25 test audio files,
matching the Rust CLI's detect_loop_points (load + find_loop_pairs).

Usage:
    python scripts/bench_python.py [--iterations N] [--out PATH]

Output: JSON file with per-track timings (ms) and statistics.
"""

import json
import os
import sys
import time
import statistics

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "musiclooperAPI"))

from pymusiclooper.core import MusicLooper

AUDIO_DIR = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

# 25 test tracks (track_name, extension)
# babbler_and_soda+journey has only m4a (filename uses & not _ and + not _)
TRACKS = [
    ("armageddon", "m4a"),
    ("armageddon", "mp3"),
    ("armageddon", "wav"),
    ("babbler_and_soda+journey", "m4a"),  # file: test_audio_babbler&soda+journey.m4a
    ("backtonormal", "m4a"),
    ("backtonormal", "mp3"),
    ("backtonormal", "wav"),
    ("epicjazzymoods", "m4a"),
    ("epicjazzymoods", "mp3"),
    ("epicjazzymoods", "wav"),
    ("glinted", "m4a"),
    ("glinted", "mp3"),
    ("glinted", "wav"),
    ("gooddaycommander", "m4a"),
    ("gooddaycommander", "mp3"),
    ("gooddaycommander", "wav"),
    ("gooddaycommander_long", "m4a"),
    ("gooddaycommander_long", "mp3"),
    ("gooddaycommander_long", "wav"),
    ("impression", "m4a"),
    ("impression", "mp3"),
    ("impression", "wav"),
    ("journy", "m4a"),
    ("journy", "mp3"),
    ("journy", "wav"),
    ("languor", "m4a"),
    ("languor", "mp3"),
    ("languor", "wav"),
]


def audio_path(track: str, ext: str) -> str:
    """Map track name to actual file path."""
    if track == "babbler_and_soda+journey":
        return os.path.join(AUDIO_DIR, "test_audio_babbler&soda+journey.m4a")
    return os.path.join(AUDIO_DIR, f"test_audio_{track}.{ext}")


def bench_one(path: str, iterations: int):
    """Run decode+analysis `iterations` times, return list of (decode_ms, analysis_ms, total_ms)."""
    results = []
    for i in range(iterations):
        # decode: MLAudio (librosa.load + mono + normalize + trim)
        t0 = time.perf_counter()
        looper = MusicLooper(path)
        t1 = time.perf_counter()
        # analysis: find_loop_pairs (default params: min_duration_multiplier=0.35)
        pairs = looper.find_loop_pairs()
        t2 = time.perf_counter()

        decode_ms = (t1 - t0) * 1000.0
        analysis_ms = (t2 - t1) * 1000.0
        total_ms = (t2 - t0) * 1000.0
        results.append({
            "iter": i,
            "decode_ms": round(decode_ms, 2),
            "analysis_ms": round(analysis_ms, 2),
            "total_ms": round(total_ms, 2),
            "n_pairs": len(pairs),
        })
    return results


def main():
    iterations = 5
    out_path = os.path.join(
        os.path.dirname(__file__), "..", "perf_data", "python_bench.json"
    )
    out_path = os.path.normpath(out_path)

    # parse args
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--iterations" and i + 1 < len(args):
            iterations = int(args[i + 1])
        elif a == "--out" and i + 1 < len(args):
            out_path = args[i + 1]

    print(f"Benchmarking PyMusicLooper (Python) with {iterations} iterations per track")
    print(f"Output: {out_path}")
    print()

    all_results = {}
    for idx, (track, ext) in enumerate(TRACKS):
        path = audio_path(track, ext)
        label = f"{track}_{ext}"
        if not os.path.exists(path):
            print(f"  [{idx+1:2d}/{len(TRACKS)}] {label:36s} SKIPPED (file not found)")
            all_results[label] = {"status": "missing", "path": path}
            continue

        print(f"  [{idx+1:2d}/{len(TRACKS)}] {label:36s} ", end="", flush=True)
        results = bench_one(path, iterations)

        # stats: exclude first iteration (warmup: numba JIT, librosa lazy-load, OS cache)
        warm = results[1:]
        total_ms_list = [r["total_ms"] for r in warm]
        decode_ms_list = [r["decode_ms"] for r in warm]
        analysis_ms_list = [r["analysis_ms"] for r in warm]

        stats = {
            "path": path,
            "n_pairs": results[0]["n_pairs"],
            "total_ms": {
                "all": [r["total_ms"] for r in results],
                "warmup_excluded": total_ms_list,
                "median": round(statistics.median(total_ms_list), 2),
                "mean": round(statistics.mean(total_ms_list), 2),
                "min": round(min(total_ms_list), 2),
                "max": round(max(total_ms_list), 2),
            },
            "decode_ms": {
                "median": round(statistics.median(decode_ms_list), 2),
                "mean": round(statistics.mean(decode_ms_list), 2),
                "min": round(min(decode_ms_list), 2),
            },
            "analysis_ms": {
                "median": round(statistics.median(analysis_ms_list), 2),
                "mean": round(statistics.mean(analysis_ms_list), 2),
                "min": round(min(analysis_ms_list), 2),
            },
            "detail": results,
        }
        all_results[label] = stats
        print(f"median={stats['total_ms']['median']:8.1f}ms  "
              f"(decode={stats['decode_ms']['median']:7.1f} + "
              f"analysis={stats['analysis_ms']['median']:7.1f})  "
              f"n_pairs={stats['n_pairs']}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
