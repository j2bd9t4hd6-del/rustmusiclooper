#!/usr/bin/env python3
"""Compare BPM and beats between Python and Rust."""
import json, os

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
tags = ['armageddon', 'babbler_and_soda+journey', 'backtonormal', 'epicjazzymoods',
        'glinted', 'gooddaycommander', 'impression', 'journy', 'languor']

for tag in tags:
    py_path = os.path.join(OUT, f"py_{tag}_loop.json")
    if os.path.exists(py_path):
        with open(py_path) as fh:
            py = json.load(fh)
        bpm = py.get("bpm", "n/a")
        beats = py.get("beats_union_count", "n/a")
        print(f"{tag:35s} py_bpm={bpm:>8.2f} py_beats={beats}")
