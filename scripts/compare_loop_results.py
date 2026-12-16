#!/usr/bin/env python3
"""Compare Rust and Python loop detection results.

Usage:
    python compare_loop_results.py [output_dir]

For each audio tag, reads:
    py_<tag>_loop.json   (Python results)
    rs_<tag>_loop.json   (Rust results)

Compares:
    1. Top loop pair: start/end position, score
    2. All pairs: position and score overlap
    3. Beat union count (diagnostic)
    4. BPM (diagnostic)
"""
import json
import os
import sys

import numpy as np

OUT_DIR = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

# Tolerances for "matching" loop pairs
# The Rust and Python decoders (symphonia vs ffmpeg) produce slightly different
# audio, which can shift loop positions. For WAV files (no decode difference),
# we can use tighter tolerances.
TOL_SAMPLES_WAV = 512 * 4       # ~20ms at 48kHz = 4 hop-lengths
TOL_SAMPLES_COMPRESSED = 512 * 8  # ~40ms at 48kHz = 8 hop-lengths
TOL_SCORE = 0.05


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def compare_pair(rust_pair: dict, py_pair: dict, tol_samples: int) -> dict:
    ds = abs(rust_pair["loop_start_sample"] - py_pair["loop_start_sample"])
    de = abs(rust_pair["loop_end_sample"] - py_pair["loop_end_sample"])
    dsc = abs(rust_pair["score"] - py_pair["score"])
    return {
        "ds": ds,
        "de": de,
        "dsc": dsc,
        "match": ds <= tol_samples and de <= tol_samples and dsc <= TOL_SCORE,
    }


def find_best_match(rust_pairs: list, py_pairs: list, tol_samples: int) -> dict:
    """Find the best matching pair between Rust and Python results."""
    if not rust_pairs or not py_pairs:
        return None

    best = None
    for rp in rust_pairs:
        for pp in py_pairs:
            c = compare_pair(rp, pp, tol_samples)
            key = c["ds"] + c["de"]
            if best is None or key < best["key"]:
                best = {
                    "rust": rp,
                    "py": pp,
                    "ds": c["ds"],
                    "de": c["de"],
                    "dsc": c["dsc"],
                    "match": c["match"],
                    "key": key,
                }
    return best


def compare_tag(tag: str) -> dict:
    py_path = os.path.join(OUT_DIR, f"py_{tag}_loop.json")
    rs_path = os.path.join(OUT_DIR, f"rs_{tag}_loop.json")

    if not os.path.exists(py_path) or not os.path.exists(rs_path):
        return {"tag": tag, "status": "MISSING"}

    py = load_json(py_path)
    rs = load_json(rs_path)

    is_wav = tag.endswith("_wav") or "wav" in tag.lower()
    tol = TOL_SAMPLES_WAV if is_wav else TOL_SAMPLES_COMPRESSED

    py_pairs = py.get("pairs", [])
    rs_pairs = rs.get("pairs", [])

    if not py_pairs or not rs_pairs:
        return {
            "tag": tag,
            "status": "EMPTY" if not py_pairs and not rs_pairs else "PARTIAL",
            "py_n": len(py_pairs),
            "rs_n": len(rs_pairs),
        }

    # Top pair comparison
    py_top = py_pairs[0]
    rs_top = rs_pairs[0]
    top_c = compare_pair(rs_top, py_top, tol)

    # Best match (any pair)
    best = find_best_match(rs_pairs, py_pairs, tol)

    # Score correlation
    if len(rs_pairs) >= 2 and len(py_pairs) >= 2:
        rs_scores = [p["score"] for p in rs_pairs[:50]]
        py_scores = [p["score"] for p in py_pairs[:50]]
        n = min(len(rs_scores), len(py_scores))
        if n >= 2:
            corr = np.corrcoef(rs_scores[:n], py_scores[:n])[0, 1]
        else:
            corr = None
    else:
        corr = None

    return {
        "tag": tag,
        "status": "OK",
        "is_wav": is_wav,
        "tol": tol,
        "py_n": len(py_pairs),
        "rs_n": len(rs_pairs),
        "py_top": py_top,
        "rs_top": rs_top,
        "top_match": top_c["match"],
        "top_ds": top_c["ds"],
        "top_de": top_c["de"],
        "top_dsc": top_c["dsc"],
        "best_match": best,
        "score_corr": corr,
        "py_bpm": py.get("bpm", 0),
        "rs_bpm_note": "n/a",
        "py_beats": py.get("beats_union_count", 0),
    }


def main():
    # Find all tags from Python results
    tags = set()
    for f in os.listdir(OUT_DIR):
        if f.startswith("py_") and f.endswith("_loop.json"):
            tag = f[3 : -len("_loop.json")]
            tags.add(tag)

    tags = sorted(tags)
    if not tags:
        print("No Python loop result files found.")
        sys.exit(1)

    # Header
    hdr = "%-35s %5s %5s %5s %5s %6s %6s %6s %6s %6s %6s" % (
        "tag",
        "py_n",
        "rs_n",
        "top_ds",
        "top_de",
        "top_dsc",
        "top_m",
        "best_ds",
        "best_de",
        "best_m",
        "corr",
    )
    print(hdr)
    print("-" * len(hdr))

    n_ok = 0
    n_top_match = 0
    n_best_match = 0
    n_missing = 0

    for tag in tags:
        r = compare_tag(tag)

        if r["status"] == "MISSING":
            print("%-35s MISSING" % tag)
            n_missing += 1
            continue

        if r["status"] in ("EMPTY", "PARTIAL"):
            print(
                "%-35s %s (py=%d rs=%d)"
                % (tag, r["status"], r.get("py_n", 0), r.get("rs_n", 0))
            )
            continue

        n_ok += 1

        top_m = "Y" if r["top_match"] else "N"
        best_m = "Y" if r["best_match"]["match"] else "N"
        if r["top_match"]:
            n_top_match += 1
        if r["best_match"]["match"]:
            n_best_match += 1

        corr_s = "%.3f" % r["score_corr"] if r["score_corr"] is not None else "  n/a"

        print(
            "%-35s %5d %5d %5d %5d %6.4f %6s %6d %6d %6s %6s"
            % (
                tag,
                r["py_n"],
                r["rs_n"],
                r["top_ds"],
                r["top_de"],
                r["top_dsc"],
                top_m,
                r["best_match"]["ds"],
                r["best_match"]["de"],
                best_m,
                corr_s,
            )
        )

        # Detail lines for mismatches
        if not r["top_match"]:
            py_top = r["py_top"]
            rs_top = r["rs_top"]
            print(
                "  TOP MISMATCH: py=(%d,%d,%.4f) rs=(%d,%d,%.4f) ds=%d de=%d dsc=%.4f"
                % (
                    py_top["loop_start_sample"],
                    py_top["loop_end_sample"],
                    py_top["score"],
                    rs_top["loop_start_sample"],
                    rs_top["loop_end_sample"],
                    rs_top["score"],
                    r["top_ds"],
                    r["top_de"],
                    r["top_dsc"],
                )
            )
            if r["best_match"]:
                bm = r["best_match"]
                print(
                    "  BEST MATCH:  py=(%d,%d,%.4f) rs=(%d,%d,%.4f) ds=%d de=%d dsc=%.4f %s"
                    % (
                        bm["py"]["loop_start_sample"],
                        bm["py"]["loop_end_sample"],
                        bm["py"]["score"],
                        bm["rust"]["loop_start_sample"],
                        bm["rust"]["loop_end_sample"],
                        bm["rust"]["score"],
                        bm["ds"],
                        bm["de"],
                        bm["dsc"],
                        "MATCH" if bm["match"] else "NO MATCH",
                    )
                )

    print("-" * len(hdr))
    print(
        "Total: %d  Top match: %d/%d  Best match: %d/%d  Missing: %d"
        % (n_ok, n_top_match, n_ok, n_best_match, n_ok, n_missing)
    )


if __name__ == "__main__":
    main()
