#!/usr/bin/env python3
"""Compare Rust and Python chroma/S_power values at the same frames."""
import numpy as np
import os

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

py_chroma = np.fromfile(os.path.join(OUT, "py_diag_chroma.bin"), dtype=np.float64).reshape(12, -1)
rs_chroma = np.fromfile(os.path.join(OUT, "rs_diag_chroma.bin"), dtype=np.float64).reshape(12, -1)

py_power = np.fromfile(os.path.join(OUT, "py_diag_s_power.bin"), dtype=np.float64).reshape(-1, py_chroma.shape[1])
rs_power = np.fromfile(os.path.join(OUT, "rs_diag_s_power.bin"), dtype=np.float64).reshape(-1, rs_chroma.shape[1])

n_frames = py_chroma.shape[1]
print(f"n_frames: py={py_chroma.shape[1]} rs={rs_chroma.shape[1]}")
print(f"chroma shape: py={py_chroma.shape} rs={rs_chroma.shape}")
print(f"power shape:  py={py_power.shape} rs={rs_power.shape}")

# Chroma difference
chroma_diff = np.abs(py_chroma - rs_chroma)
print(f"\nChroma max diff: {chroma_diff.max():.10f}")
print(f"Chroma mean diff: {chroma_diff.mean():.10f}")
print(f"Chroma values where diff > 1e-6: {(chroma_diff > 1e-6).sum()} / {chroma_diff.size}")

# Show a few specific frames
frames_to_check = [4, 13, 22, 5111, 10519, 12311]
print(f"\n{'frame':>5} | {'py_max':>10} | {'rs_max':>10} | {'diff':>10} | max_chroma_diff")
for f in frames_to_check:
    if f < n_frames:
        py_max = py_chroma[:, f].max()
        rs_max = rs_chroma[:, f].max()
        d = np.abs(py_chroma[:, f] - rs_chroma[:, f]).max()
        print(f"{f:5d} | {py_max:10.6f} | {rs_max:10.6f} | {py_max-rs_max:10.6f} | {d:.10f}")

# Power difference
power_diff = np.abs(py_power - rs_power)
print(f"\nS_power max diff: {power_diff.max():.6f}")
print(f"S_power mean diff: {power_diff.mean():.6f}")
print(f"S_power relative max diff: {(power_diff / (np.abs(py_power) + 1e-10)).max():.6f}")

# Show power max at specific frames
print(f"\n{'frame':>5} | {'py_pmax':>12} | {'rs_pmax':>12} | {'diff':>12} | rel_diff")
for f in frames_to_check:
    if f < n_frames:
        py_pmax = py_power[:, f].max()
        rs_pmax = rs_power[:, f].max()
        d = py_pmax - rs_pmax
        rd = d / (py_pmax + 1e-10)
        print(f"{f:5d} | {py_pmax:12.4f} | {rs_pmax:12.4f} | {d:12.4f} | {rd:.6f}")

# Find the worst chroma difference frame
worst_frame = np.unravel_index(chroma_diff.argmax(), chroma_diff.shape)
print(f"\nWorst chroma diff at c={worst_frame[0]} f={worst_frame[1]}: py={py_chroma[worst_frame]:.10f} rs={rs_chroma[worst_frame]:.10f} diff={chroma_diff[worst_frame]:.10f}")
