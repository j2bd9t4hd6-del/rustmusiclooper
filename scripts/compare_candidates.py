#!/usr/bin/env python3
"""Compare candidate sets between Python and Rust.

For each (start_frame, end_frame) pair, check:
- In Python only
- In Rust only
- In both
And for pairs in both, compare note_distance and loudness_difference.
"""
import json
import os

import numpy as np

OUT_DIR = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
HOP = 512


def load_pairs(path):
    with open(path) as fh:
        data = json.load(fh)
    pairs = {}
    for p in data["pairs"]:
        # Convert sample positions to frame positions
        sf = p["loop_start_sample"] // HOP
        ef = p["loop_end_sample"] // HOP
        pairs[(sf, ef)] = p
    return pairs


def main():
    tags = set()
    for f in os.listdir(OUT_DIR):
        if f.startswith("py_") and f.endswith("_loop.json"):
            tag = f[3:-len("_loop.json")]
            tags.add(tag)
    tags = sorted(tags)

    print(f"{'tag':35s} {'py_n':>5s} {'rs_n':>5s} {'both':>5s} {'py_only':>7s} {'rs_only':>7s}")
    print("-" * 75)

    for tag in tags:
        py_path = os.path.join(OUT_DIR, f"py_{tag}_loop.json")
        rs_path = os.path.join(OUT_DIR, f"rs_{tag}_loop.json")
        if not os.path.exists(py_path) or not os.path.exists(rs_path):
            continue

        py_pairs = load_pairs(py_path)
        rs_pairs = load_pairs(rs_path)

        py_keys = set(py_pairs.keys())
        rs_keys = set(rs_pairs.keys())

        both = py_keys & rs_keys
        py_only = py_keys - rs_keys
        rs_only = rs_keys - py_keys

        print(
            f"{tag:35s} {len(py_keys):5d} {len(rs_keys):5d} {len(both):5d} "
            f"{len(py_only):7d} {len(rs_only):7d}"
        )

        # For a few files, show details of the differences
        if len(rs_only) > 0 and len(rs_only) < 20:
            print(f"  Rust-only pairs (first 5):")
            for k in sorted(rs_only)[:5]:
                p = rs_pairs[k]
                print(
                    f"    ({k[0]},{k[1]}) score={p['score']:.4f} "
                    f"nd={p['note_distance']:.6f} ld={p['loudness_difference']:.6f}"
                )

        if len(py_only) > 0 and len(py_only) < 20:
            print(f"  Python-only pairs (first 5):")
            for k in sorted(py_only)[:5]:
                p = py_pairs[k]
                print(
                    f"    ({k[0]},{k[1]}) score={p['score']:.4f} "
                    f"nd={p['note_distance']:.6f} ld={p['loudness_difference']:.6f}"
                )

        # For pairs in both, check score differences
        if both:
            score_diffs = []
            for k in both:
                sd = abs(py_pairs[k]["score"] - rs_pairs[k]["score"])
                score_diffs.append(sd)
            if score_diffs:
                print(
                    f"  Score diff (both): mean={np.mean(score_diffs):.6f} "
                    f"max={np.max(score_diffs):.6f} "
                    f">0.01={sum(1 for d in score_diffs if d > 0.01)}"
                )


if __name__ == "__main__":
    main()
