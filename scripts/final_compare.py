#!/usr/bin/env python3
"""Final comparison: Rust vs Python loop detection results.

Reports:
1. Position match (exact sample match of top pair)
2. Position match (any pair within tolerance)
3. Score correlation
4. Candidate count comparison
5. BPM comparison
"""
import json
import os
import sys

import numpy as np

OUT_DIR = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

# For WAV files (no decode difference), we can use exact position matching
# For compressed formats, small decode differences are expected
TOL_EXACT = 0        # exact sample match
TOL_SAMPLES = 512 * 4  # ~20ms at 48kHz = 4 hop-lengths (for compressed)


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def main():
    tags = set()
    for f in os.listdir(OUT_DIR):
        if f.startswith("py_") and f.endswith("_loop.json"):
            tag = f[3:-len("_loop.json")]
            tags.add(tag)
    tags = sorted(tags)

    print("=" * 100)
    print("Rust vs Python Loop Point Detection Comparison")
    print("=" * 100)
    print()

    # Header
    print(f"{'tag':35s} {'fmt':4s} {'py_n':>5s} {'rs_n':>5s} {'top_match':>9s} {'best_match':>10s} {'score_corr':>10s} {'note':>30s}")
    print("-" * 100)

    n_exact_top = 0
    n_exact_best = 0
    n_total = 0
    n_wav = 0
    n_comp = 0

    results = []

    for tag in tags:
        py_path = os.path.join(OUT_DIR, f"py_{tag}_loop.json")
        rs_path = os.path.join(OUT_DIR, f"rs_{tag}_loop.json")

        if not os.path.exists(py_path) or not os.path.exists(rs_path):
            print(f"{tag:35s} MISSING")
            continue

        py = load_json(py_path)
        rs = load_json(rs_path)

        py_pairs = py.get("pairs", [])
        rs_pairs = rs.get("pairs", [])

        if not py_pairs or not rs_pairs:
            print(f"{tag:35s} {'?':4s} {len(py_pairs):5d} {len(rs_pairs):5d} {'EMPTY':>9s}")
            continue

        n_total += 1

        # Determine format
        is_wav = "wav" in tag.lower()
        if is_wav:
            n_wav += 1
            fmt = "wav"
            tol = TOL_EXACT
        else:
            n_comp += 1
            fmt = "cmp"
            tol = TOL_SAMPLES

        # Top pair comparison
        py_top = py_pairs[0]
        rs_top = rs_pairs[0]
        top_ds = abs(rs_top["loop_start_sample"] - py_top["loop_start_sample"])
        top_de = abs(rs_top["loop_end_sample"] - py_top["loop_end_sample"])
        top_dsc = abs(rs_top["score"] - py_top["score"])
        top_match = top_ds <= tol and top_de <= tol

        if top_match:
            n_exact_top += 1

        # Find best matching pair
        best_match = None
        best_key = None
        for rp in rs_pairs:
            for pp in py_pairs:
                ds = abs(rp["loop_start_sample"] - pp["loop_start_sample"])
                de = abs(rp["loop_end_sample"] - pp["loop_end_sample"])
                key = ds + de
                if best_key is None or key < best_key:
                    best_key = key
                    best_match = {"rp": rp, "pp": pp, "ds": ds, "de": de,
                                  "dsc": abs(rp["score"] - pp["score"])}

        best_pos_match = best_match["ds"] <= tol and best_match["de"] <= tol
        if best_pos_match:
            n_exact_best += 1

        # Score correlation (top 50 pairs)
        rs_scores = [p["score"] for p in rs_pairs[:50]]
        py_scores = [p["score"] for p in py_pairs[:50]]
        n = min(len(rs_scores), len(py_scores))
        if n >= 2:
            corr = float(np.corrcoef(rs_scores[:n], py_scores[:n])[0, 1])
        else:
            corr = None

        # Note
        if top_match and best_pos_match:
            note = "EXACT MATCH"
        elif best_pos_match:
            note = f"best_match dsc={best_match['dsc']:.4f}"
        else:
            note = f"no pos match best_ds={best_match['ds']}"

        corr_s = f"{corr:.4f}" if corr is not None else "  n/a"

        print(f"{tag:35s} {fmt:4s} {len(py_pairs):5d} {len(rs_pairs):5d} "
              f"{'YES' if top_match else 'NO':>9s} "
              f"{'YES' if best_pos_match else 'NO':>10s} "
              f"{corr_s:>10s} {note:>30s}")

        if not top_match:
            print(f"  top: py=({py_top['loop_start_sample']},{py_top['loop_end_sample']},{py_top['score']:.4f}) "
                  f"rs=({rs_top['loop_start_sample']},{rs_top['loop_end_sample']},{rs_top['score']:.4f}) "
                  f"ds={top_ds} de={top_de} dsc={top_dsc:.4f}")

        results.append({
            "tag": tag,
            "fmt": fmt,
            "py_n": len(py_pairs),
            "rs_n": len(rs_pairs),
            "top_match": top_match,
            "best_match": best_pos_match,
            "best_ds": best_match["ds"],
            "best_de": best_match["de"],
            "best_dsc": best_match["dsc"],
            "score_corr": corr,
        })

    print("-" * 100)
    print(f"Total: {n_total}  (WAV: {n_wav}, Compressed: {n_comp})")
    print(f"Top pair exact match: {n_exact_top}/{n_total}")
    print(f"Best pair exact position match: {n_exact_best}/{n_total}")
    print()

    # Summary by format
    for label, subset in [("WAV", [r for r in results if r["fmt"] == "wav"]),
                           ("Compressed", [r for r in results if r["fmt"] == "cmp"])]:
        if not subset:
            continue
        n = len(subset)
        top_m = sum(1 for r in subset if r["top_match"])
        best_m = sum(1 for r in subset if r["best_match"])
        corr = [r["score_corr"] for r in subset if r["score_corr"] is not None]
        corr_s = f"{np.mean(corr):.4f}" if corr else "n/a"
        print(f"  {label:12s}: {n} files, top_match={top_m}/{n}, best_match={best_m}/{n}, score_corr={corr_s}")


if __name__ == "__main__":
    main()
