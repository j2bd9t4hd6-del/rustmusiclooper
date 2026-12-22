import json
import os

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(base, "perf_data", "python_bench.json")) as f:
    py = json.load(f)
with open(os.path.join(base, "perf_data", "rust_bench.json")) as f:
    rs = json.load(f)

rows = []
for key in py:
    if key in rs and "total_ms" in py[key] and "total_ms" in rs[key]:
        p = py[key]["total_ms"]["median"]
        r = rs[key]["total_ms"]["median"]
        rows.append((key, p, r, p / r if r > 0 else 0))

rows.sort(key=lambda x: x[0])
header = "{:36} {:>10} {:>10} {:>8}".format("track", "py_ms", "rs_ms", "speedup")
print(header)
print("-" * 68)
tot_p = tot_r = 0
for k, p, r, s in rows:
    print("{:36} {:10.1f} {:10.1f} {:8.2f}x".format(k, p, r, s))
    tot_p += p
    tot_r += r
print("-" * 68)
print("{:36} {:10.1f} {:10.1f} {:8.2f}x".format("TOTAL", tot_p, tot_r, tot_p / tot_r))
