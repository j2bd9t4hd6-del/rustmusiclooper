"""Compare all benchmark variants: pre-opt, mel-opt, mel+stft-opt, and Python."""
import json
import statistics

py = json.load(open("perf_data/python_bench.json"))
pre = json.load(open("perf_data/rust_bench_preopt.json"))
melopt = json.load(open("perf_data/rust_bench_melopt.json"))
final = json.load(open("perf_data/rust_bench.json"))

labels = [l for l in pre if "total_ms" in pre[l]]


def total(d):
    return sum(d[l]["total_ms"]["median"] for l in labels)


def geo_ratio(a, b):
    rs = [a[l]["total_ms"]["median"] / b[l]["total_ms"]["median"] for l in labels if "total_ms" in a.get(l, {}) and "total_ms" in b.get(l, {})]
    return statistics.geometric_mean(rs)


print("=== Overall totals (median, all 28 tracks) ===")
print(f"Python:        {total(py):10.0f} ms ({total(py)/1000:.2f} s)")
print(f"Rust pre-opt:  {total(pre):10.0f} ms ({total(pre)/1000:.2f} s)")
print(f"Rust mel-opt:  {total(melopt):10.0f} ms ({total(melopt)/1000:.2f} s)")
print(f"Rust final:    {total(final):10.0f} ms ({total(final)/1000:.2f} s)")

print()
print("=== Speedup ratios (geometric mean over 28 tracks) ===")
print(f"Python / Rust pre-opt:  {geo_ratio(py, pre):.3f}x  (>1 = Rust slower)")
print(f"Python / Rust mel-opt:  {geo_ratio(py, melopt):.3f}x")
print(f"Python / Rust final:    {geo_ratio(py, final):.3f}x")
print(f"Rust pre-opt / mel-opt: {geo_ratio(pre, melopt):.3f}x  (mel opt speedup)")
print(f"Rust mel-opt / final:   {geo_ratio(melopt, final):.3f}x  (stft opt speedup)")
print(f"Rust pre-opt / final:   {geo_ratio(pre, final):.3f}x  (total speedup)")

print()
print("=== Per-track: Python vs Rust final (median ms) ===")
print(f"{'track':36} {'Py_ms':>9} {'Rust_ms':>9} {'Py/Rust':>8}")
print("-" * 66)
for l in labels:
    if "total_ms" not in final.get(l, {}) or "total_ms" not in py.get(l, {}):
        continue
    p = py[l]["total_ms"]["median"]
    r = final[l]["total_ms"]["median"]
    print(f"{l:36} {p:9.1f} {r:9.1f} {p/r:7.2f}x")

print()
print("=== Per-track: pre-opt vs final (median ms) ===")
print(f"{'track':36} {'pre_ms':>9} {'final_ms':>9} {'speedup':>8}")
print("-" * 66)
for l in labels:
    if "total_ms" not in final.get(l, {}) or "total_ms" not in pre.get(l, {}):
        continue
    p = pre[l]["total_ms"]["median"]
    r = final[l]["total_ms"]["median"]
    print(f"{l:36} {p:9.1f} {r:9.1f} {p/r:7.2f}x")
