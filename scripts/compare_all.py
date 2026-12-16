#!/usr/bin/env python3
"""Compare Python and Rust PLP results for all test audio files."""
import os
import numpy as np

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

def safe_tag(name):
    # Python tag: remove "test_audio_" prefix and ALL extensions
    # e.g. "test_audio_gooddaycommander.wav" -> "gooddaycommander"
    # e.g. "test_audio_babbler&soda+journey.m4a" -> "babbler_and_soda+journey"
    base = name.replace("test_audio_", "")
    # Remove all extensions (everything after first dot)
    for ext in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
        if base.endswith(ext):
            base = base[:-len(ext)]
            break
    return base.replace("&", "_and_").replace(" ", "_")

def compare_pair(tag):
    py_lm = os.path.join(OUT, "py_%s_lm.bin" % tag)
    rs_lm = os.path.join(OUT, "rs_%s_lm.bin" % tag)
    py_union = os.path.join(OUT, "py_%s_union.bin" % tag)
    rs_union = os.path.join(OUT, "rs_%s_union.bin" % tag)
    py_pulse = os.path.join(OUT, "py_%s_pulse.bin" % tag)
    rs_pulse = os.path.join(OUT, "rs_%s_pulse.bin" % tag)

    if not os.path.exists(py_lm) or not os.path.exists(rs_lm):
        return None

    py_lm_arr = np.fromfile(py_lm, dtype=np.int64)
    rs_lm_arr = np.fromfile(rs_lm, dtype=np.float64).astype(np.int64)
    py_u_arr = np.fromfile(py_union, dtype=np.int64)
    rs_u_arr = np.fromfile(rs_union, dtype=np.float64).astype(np.int64)

    pulse_max = 0.0
    if os.path.exists(py_pulse) and os.path.exists(rs_pulse):
        py_p = np.fromfile(py_pulse, dtype=np.float64)
        rs_p = np.fromfile(rs_pulse, dtype=np.float64)
        if len(py_p) == len(rs_p):
            pulse_max = float(np.max(np.abs(py_p - rs_p)))

    lm_match = int(np.sum(py_lm_arr == rs_lm_arr)) if len(py_lm_arr) == len(rs_lm_arr) else -1
    u_match = int(np.sum(py_u_arr == rs_u_arr)) if len(py_u_arr) == len(rs_u_arr) else -1
    u_exact = len(py_u_arr) == len(rs_u_arr) and np.array_equal(py_u_arr, rs_u_arr)

    return {
        "tag": tag,
        "py_lm": len(py_lm_arr),
        "rs_lm": len(rs_lm_arr),
        "lm_match": lm_match,
        "py_union": len(py_u_arr),
        "rs_union": len(rs_u_arr),
        "union_match": u_match,
        "union_exact": bool(u_exact),
        "pulse_max_abs": pulse_max,
    }

def main():
    dir = OUT
    files = sorted(
        f for f in os.listdir(dir)
        if f.startswith("test_audio_") and f.endswith((".wav", ".mp3", ".m4a"))
    )

    hdr = "%-45s %6s %6s %6s %6s %6s %6s %5s %12s" % (
        "file", "py_lm", "rs_lm", "lm_ok", "py_un", "rs_un", "un_ok", "exact", "pulse_max")
    print(hdr)
    print("-" * len(hdr))

    total = 0
    exact = 0
    for f in files:
        tag = safe_tag(f)
        r = compare_pair(tag)
        if r is None:
            print("%-45s %s" % (f, "NO_DATA (Rust failed or missing)"))
            continue
        total += 1
        if r["union_exact"]:
            exact += 1

        lm_ok = "OK" if r["lm_match"] >= 0 and r["lm_match"] == r["py_lm"] else "%d/%d" % (r["lm_match"], r["py_lm"])
        un_ok = "OK" if r["union_match"] >= 0 and r["union_match"] == r["py_union"] else "%d/%d" % (r["union_match"], r["py_union"])
        ex = "YES" if r["union_exact"] else "NO"

        print("%-45s %6d %6d %6s %6d %6d %6s %5s %12.2e" % (
            f, r["py_lm"], r["rs_lm"], lm_ok,
            r["py_union"], r["rs_union"], un_ok,
            ex, r["pulse_max_abs"]))

    print("-" * len(hdr))
    print("Total: %d  Exact union match: %d/%d" % (total, exact, total))

if __name__ == "__main__":
    main()
