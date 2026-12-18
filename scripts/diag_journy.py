#!/usr/bin/env python3
import json

with open(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\py_journy_wav_loop.json") as f:
    py = json.load(f)
with open(r"C:\Projects\Rust\rustmusiclooper_testaudiofile\rs_journy_wav_loop.json") as f:
    rs = json.load(f)

print("Python top 5:")
for p in py["pairs"][:5]:
    print(f"  ({p['loop_start_sample']}, {p['loop_end_sample']}) score={p['score']:.6f}")

print("Rust top 5:")
for p in rs["pairs"][:5]:
    print(f"  ({p['loop_start_sample']}, {p['loop_end_sample']}) score={p['score']:.6f}")

py_top = (py["pairs"][0]["loop_start_sample"], py["pairs"][0]["loop_end_sample"])
print(f"\nPython top: {py_top}")
for i, p in enumerate(rs["pairs"]):
    if (p["loop_start_sample"], p["loop_end_sample"]) == py_top:
        print(f"  Found in Rust at rank {i}: score={p['score']:.6f}")
        break
else:
    print("  NOT found in Rust")

rs_top = (rs["pairs"][0]["loop_start_sample"], rs["pairs"][0]["loop_end_sample"])
print(f"\nRust top: {rs_top}")
for i, p in enumerate(py["pairs"]):
    if (p["loop_start_sample"], p["loop_end_sample"]) == rs_top:
        print(f"  Found in Python at rank {i}: score={p['score']:.6f}")
        break
else:
    print("  NOT found in Python")
