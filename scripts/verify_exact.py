"""Verify 25/25 EXACT: compare Python reference (py_*_loop.json) vs
optimized Rust output (rs_*_loop.json) on best-pair (top, sorted by score).

Usage: python scripts/verify_exact.py
"""
import json
import os

BASE = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

# 25 tracks (track, ext) -- same as bench scripts
TRACKS = [
    ("armageddon", "m4a"), ("armageddon", "mp3"), ("armageddon", "wav"),
    ("babbler_and_soda+journey", "m4a"),
    ("backtonormal", "m4a"), ("backtonormal", "mp3"), ("backtonormal", "wav"),
    ("epicjazzymoods", "m4a"), ("epicjazzymoods", "mp3"), ("epicjazzymoods", "wav"),
    ("glinted", "m4a"), ("glinted", "mp3"), ("glinted", "wav"),
    ("gooddaycommander", "m4a"), ("gooddaycommander", "mp3"), ("gooddaycommander", "wav"),
    ("gooddaycommander_long", "m4a"), ("gooddaycommander_long", "mp3"), ("gooddaycommander_long", "wav"),
    ("impression", "m4a"), ("impression", "mp3"), ("impression", "wav"),
    ("journy", "m4a"), ("journy", "mp3"), ("journy", "wav"),
    ("languor", "m4a"), ("languor", "mp3"), ("languor", "wav"),
]


def rs_filename(track, ext):
    # export_loop_pairs safe_tag: replace & -> _and_
    tag = f"{track}_{ext}"
    tag = tag.replace("&", "_and_")
    return os.path.join(BASE, f"rs_{tag}_loop.json")


def py_filename(track, ext):
    tag = f"{track}_{ext}"
    return os.path.join(BASE, f"py_{tag}_loop.json")


def main():
    exact = near = diff = missing = 0
    rows = []
    for track, ext in TRACKS:
        pf = py_filename(track, ext)
        rf = rs_filename(track, ext)
        label = f"{track}_{ext}"
        if not (os.path.exists(pf) and os.path.exists(rf)):
            rows.append((label, "MISSING"))
            missing += 1
            continue
        py = json.load(open(pf))
        rs = json.load(open(rf))
        if not py.get("pairs") or not rs.get("pairs"):
            rows.append((label, "NOPAIRS"))
            continue
        p, r = py["pairs"][0], rs["pairs"][0]
        ds = r["loop_start_sample"] - p["loop_start_sample"]
        de = r["loop_end_sample"] - p["loop_end_sample"]
        if ds == 0 and de == 0:
            verdict = "EXACT"
            exact += 1
        elif abs(ds) <= 1024 and abs(de) <= 1024:
            verdict = f"NEAR({ds:+d},{de:+d})"
            near += 1
        else:
            verdict = f"DIFF({ds:+d},{de:+d})"
            diff += 1
        rows.append((label, verdict,
                     f"{p['loop_start_sample']}/{p['loop_end_sample']}",
                     f"{r['loop_start_sample']}/{r['loop_end_sample']}"))

    print(f"{'track':36} {'verdict':20} {'py s/e':26} {'rs s/e':26}")
    print("-" * 110)
    for row in rows:
        if len(row) == 2:
            print(f"{row[0]:36} {row[1]}")
        else:
            print(f"{row[0]:36} {row[1]:20} {row[2]:26} {row[3]:26}")
    print("-" * 110)
    total = exact + near + diff
    print(f"EXACT={exact}  NEAR(<=1024)={near}  DIFF={diff}  MISSING={missing}  total={total}")
    if total:
        print(f"Best-pair exact vs Python: {exact}/{total} = {100*exact/total:.1f}%")
    return exact, total


if __name__ == "__main__":
    exact, total = main()
    if exact != total:
        raise SystemExit(1)
