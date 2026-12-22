"""Compare pre-optimization vs post-optimization Rust bench results."""
import json
import statistics

pre = json.load(open("perf_data/rust_bench_preopt.json"))
post = json.load(open("perf_data/rust_bench.json"))
py = json.load(open("perf_data/python_bench.json"))

print("=== Rust pre-opt vs post-opt (median ms) ===")
print(f"{'track':36} {'pre_ms':>10} {'post_ms':>10} {'speedup':>8}")
print("-" * 66)
speedups = []
for label in pre:
    if "total_ms" not in pre[label] or "total_ms" not in post[label]:
        continue
    p = pre[label]["total_ms"]["median"]
    q = post[label]["total_ms"]["median"]
    sp = p / q
    speedups.append(sp)
    print(f"{label:36} {p:10.1f} {q:10.1f} {sp:7.2f}x")
print("-" * 66)
print(f"Geometric mean Rust speedup (pre->post): {statistics.geometric_mean(speedups):.3f}x")
print(f"Median: {statistics.median(speedups):.3f}x   Mean: {statistics.mean(speedups):.3f}x")
pre_total = sum(pre[l]["total_ms"]["median"] for l in pre if "total_ms" in pre[l])
post_total = sum(post[l]["total_ms"]["median"] for l in post if "total_ms" in post[l])
print(f"Pre total:  {pre_total:.0f} ms ({pre_total/1000:.2f} s)")
print(f"Post total: {post_total:.0f} ms ({post_total/1000:.2f} s)")

print()
print("=== Python vs Rust POST-opt (median ms) ===")
print(f"{'track':36} {'Py_ms':>10} {'Rust_ms':>10} {'Py/Rust':>8}")
print("-" * 66)
ratios = []
for label in post:
    if "total_ms" not in post[label] or "total_ms" not in py.get(label, {}):
        continue
    r = post[label]["total_ms"]["median"]
    p = py[label]["total_ms"]["median"]
    ratio = p / r
    ratios.append(ratio)
    print(f"{label:36} {p:10.1f} {r:10.1f} {ratio:7.2f}x")
print("-" * 66)
print(f"Geometric mean Py/Rust (post): {statistics.geometric_mean(ratios):.3f}x")
print(f"  > 1.0 means Rust is FASTER than Python")
py_total = sum(py[l]["total_ms"]["median"] for l in py if "total_ms" in py[l])
print(f"Python total: {py_total:.0f} ms ({py_total/1000:.2f} s)")
print(f"Rust post total: {post_total:.0f} ms ({post_total/1000:.2f} s)")
print(f"Overall Py/Rust: {py_total/post_total:.2f}x")
