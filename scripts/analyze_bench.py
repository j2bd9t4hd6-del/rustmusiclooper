"""Analyze Python vs Rust benchmark results and compute speedups."""

import json
import os
import statistics

BASE = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "perf_data"))
PY_PATH = os.path.join(BASE, "python_bench.json")
RS_PATH = os.path.join(BASE, "rust_bench.json")


def main():
    with open(PY_PATH) as f:
        py = json.load(f)
    with open(RS_PATH) as f:
        rs = json.load(f)

    print(f"{'track':36} {'Py_med_ms':>10} {'Rust_med_ms':>12} {'Speedup':>8} {'Py_pairs':>9} {'Rust_pairs':>10}")
    print("-" * 90)
    speedups = []
    rows = []
    for label in py:
        if label not in rs or "total_ms" not in py[label] or "total_ms" not in rs[label]:
            continue
        pym = py[label]["total_ms"]["median"]
        rsm = rs[label]["total_ms"]["median"]
        sp = rsm / pym
        speedups.append(sp)
        rows.append((label, pym, rsm, sp, py[label]["n_pairs"], rs[label]["n_pairs"]))
        print(f"{label:36} {pym:10.1f} {rsm:12.1f} {sp:8.2f}x {py[label]['n_pairs']:9} {rs[label]['n_pairs']:10}")

    print("-" * 90)
    print(f"Geometric mean speedup: {statistics.geometric_mean(speedups):.3f}x")
    print(f"Median speedup:         {statistics.median(speedups):.3f}x")
    print(f"Mean speedup:           {statistics.mean(speedups):.3f}x")
    print(f"Min speedup:            {min(speedups):.3f}x")
    print(f"Max speedup:            {max(speedups):.3f}x")
    print(f"Tracks compared:        {len(speedups)}")

    # Total time comparison
    py_total = sum(py[l]["total_ms"]["median"] for l in py if "total_ms" in py[l])
    rs_total = sum(rs[l]["total_ms"]["median"] for l in rs if "total_ms" in rs[l])
    print(f"\nTotal median time (all tracks):")
    print(f"  Python: {py_total:.1f} ms ({py_total/1000:.2f} s)")
    print(f"  Rust:   {rs_total:.1f} ms ({rs_total/1000:.2f} s)")
    print(f"  Ratio:  {rs_total/py_total:.2f}x")

    # Decode vs analysis (Python only has decode breakdown)
    print(f"\nPython decode vs analysis (median):")
    for label in py:
        if "total_ms" not in py[label]:
            continue
        d = py[label]["decode_ms"]["median"]
        a = py[label]["analysis_ms"]["median"]
        t = py[label]["total_ms"]["median"]
        print(f"  {label:36} decode={d:8.1f}ms ({100*d/t:.1f}%)  analysis={a:8.1f}ms ({100*a/t:.1f}%)")

    # Save summary JSON
    summary = {
        "per_track": [
            {
                "track": r[0],
                "python_ms": r[1],
                "rust_ms": r[2],
                "speedup": r[3],
                "python_n_pairs": r[4],
                "rust_n_pairs": r[5],
            }
            for r in rows
        ],
        "geometric_mean_speedup": statistics.geometric_mean(speedups),
        "median_speedup": statistics.median(speedups),
        "mean_speedup": statistics.mean(speedups),
        "min_speedup": min(speedups),
        "max_speedup": max(speedups),
        "python_total_ms": py_total,
        "rust_total_ms": rs_total,
        "total_ratio": rs_total / py_total,
    }
    out_path = os.path.join(BASE, "summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {out_path}")


if __name__ == "__main__":
    main()
