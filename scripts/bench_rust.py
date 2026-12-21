"""Rust musiclooper (Release) speed benchmark.

Measures total wall time for the Rust CLI binary (detect_loop_points:
load + analysis) for each of the 25 test audio files, matching the
Python bench_python.py track list and statistics.

Usage:
    python scripts/bench_rust.py [--iterations N] [--out PATH]

Output: JSON file with per-track timings (ms) and statistics (same format as python_bench.json).
"""

import json
import os
import statistics
import subprocess
import sys
import time

AUDIO_DIR = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
RUST_EXE = r"C:\Projects\Rust\rustmusiclooper\target\release\rustmusiclooper.exe"

# 25 test tracks (track_name, extension) -- same as bench_python.py
TRACKS = [
    ("armageddon", "m4a"),
    ("armageddon", "mp3"),
    ("armageddon", "wav"),
    ("babbler_and_soda+journey", "m4a"),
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
    if track == "babbler_and_soda+journey":
        return os.path.join(AUDIO_DIR, "test_audio_babbler&soda+journey.m4a")
    return os.path.join(AUDIO_DIR, f"test_audio_{track}.{ext}")


def run_once(path: str):
    """Run the Rust CLI once, return (total_ms, n_pairs, meta_line)."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [RUST_EXE, path],
        capture_output=True,
        text=True,
    )
    t1 = time.perf_counter()
    total_ms = (t1 - t0) * 1000.0

    if proc.returncode != 0:
        raise RuntimeError(f"Rust CLI failed (rc={proc.returncode}): {proc.stderr.strip()}")

    # Parse n_pairs from stderr meta line
    n_pairs = 0
    meta_line = ""
    for line in proc.stderr.splitlines():
        if line.startswith("meta:"):
            meta_line = line
            for tok in line.split():
                if tok.startswith("n_pairs="):
                    n_pairs = int(tok.split("=")[1])
                    break

    return total_ms, n_pairs, meta_line


def bench_one(path: str, iterations: int):
    results = []
    for i in range(iterations):
        total_ms, n_pairs, meta_line = run_once(path)
        results.append({
            "iter": i,
            "total_ms": round(total_ms, 2),
            "n_pairs": n_pairs,
            "meta": meta_line,
        })
    return results


def main():
    iterations = 5
    out_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "perf_data", "rust_bench.json")
    )

    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--iterations" and i + 1 < len(args):
            iterations = int(args[i + 1])
        elif a == "--out" and i + 1 < len(args):
            out_path = args[i + 1]

    print(f"Benchmarking Rust musiclooper (Release) with {iterations} iterations per track")
    print(f"Binary: {RUST_EXE}")
    print(f"Output: {out_path}")
    print()

    if not os.path.exists(RUST_EXE):
        print(f"ERROR: Rust binary not found at {RUST_EXE}")
        print("Build it first: cargo build --release")
        sys.exit(1)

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

        warm = results[1:]
        total_ms_list = [r["total_ms"] for r in warm]

        stats = {
            "path": path,
            "n_pairs": results[0]["n_pairs"],
            "meta": results[0]["meta"],
            "total_ms": {
                "all": [r["total_ms"] for r in results],
                "warmup_excluded": total_ms_list,
                "median": round(statistics.median(total_ms_list), 2),
                "mean": round(statistics.mean(total_ms_list), 2),
                "min": round(min(total_ms_list), 2),
                "max": round(max(total_ms_list), 2),
            },
            "detail": results,
        }
        all_results[label] = stats
        print(f"median={stats['total_ms']['median']:8.1f}ms  n_pairs={stats['n_pairs']}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
