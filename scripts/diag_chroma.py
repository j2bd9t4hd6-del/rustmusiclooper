#!/usr/bin/env python3
"""Diagnostic: compare chroma values between Python and Rust at specific frames.

Reads the Python-exported chroma (from a full pipeline run) and the
Rust-exported chroma, and prints the values at the top candidate frames.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
import librosa
from pymusiclooper.audio import MLAudio

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"
AUDIO = os.path.join(OUT, "test_audio_armageddon.wav")

def main():
    # Load audio the same way as PyMusicLooper
    mlaudio = MLAudio(AUDIO)
    audio = mlaudio.audio
    rate = mlaudio.rate

    n_fft = 2048
    hop_length = 512

    # Compute chroma
    S = librosa.core.stft(y=audio)
    S_power = np.abs(S) ** 2
    chroma = librosa.feature.chroma_stft(S=S_power, sr=rate)
    print(f"chroma shape: {chroma.shape} dtype={chroma.dtype}")

    # Compute onset, beats
    S_weighed = librosa.core.perceptual_weighting(
        S=S_power, frequencies=librosa.fft_frequencies(sr=rate)
    )
    mel_spec = librosa.feature.melspectrogram(
        S=S_weighed, sr=rate, n_mels=128, fmax=8000
    )
    onset_env = librosa.onset.onset_strength(S=mel_spec)
    pulse = librosa.beat.plp(onset_envelope=onset_env)
    beats_plp = np.flatnonzero(librosa.util.localmax(pulse))
    bpm, beats_dp = librosa.beat.beat_track(onset_envelope=onset_env)
    if isinstance(bpm, np.ndarray):
        bpm = float(bpm[0])
    bpm = float(bpm)
    beats = np.sort(np.union1d(beats_dp, beats_plp))
    print(f"bpm={bpm:.1f} beats_dp={len(beats_dp)} beats_plp={len(beats_plp)} beats_union={len(beats)}")

    # Load Rust results
    rs_path = os.path.join(OUT, "rs_armageddon_loop.json")
    with open(rs_path) as fh:
        rs = json.load(fh)
    rs_top = rs["pairs"][0] if rs["pairs"] else None
    if rs_top:
        rs_start_frame = rs_top["loop_start_sample"] // hop_length
        rs_end_frame = rs_top["loop_end_sample"] // hop_length
        print(f"\nRust top: start_frame={rs_start_frame} end_frame={rs_end_frame}")

        # Print chroma at these frames
        for c in range(12):
            print(f"  chroma[{c}] start={chroma[c, rs_start_frame]:.6f} end={chroma[c, rs_end_frame]:.6f} "
                  f"diff={chroma[c, rs_end_frame] - chroma[c, rs_start_frame]:+.6f}")

        note_dist = np.sqrt(np.sum((chroma[:, rs_end_frame] - chroma[:, rs_start_frame]) ** 2))
        deviation = np.sqrt(np.sum((chroma[:, rs_end_frame] * 0.0875) ** 2))
        print(f"  note_distance={note_dist:.6f} deviation={deviation:.6f} "
              f"pass={note_dist <= deviation}")

    # Load Python results
    py_path = os.path.join(OUT, "py_armageddon_loop.json")
    with open(py_path) as fh:
        py = json.load(fh)
    py_top = py["pairs"][0] if py["pairs"] else None
    if py_top:
        py_start_frame = py_top["loop_start_sample"] // hop_length
        py_end_frame = py_top["loop_end_sample"] // hop_length
        print(f"\nPython top: start_frame={py_start_frame} end_frame={py_end_frame}")

        for c in range(12):
            print(f"  chroma[{c}] start={chroma[c, py_start_frame]:.6f} end={chroma[c, py_end_frame]:.6f} "
                  f"diff={chroma[c, py_end_frame] - chroma[c, py_start_frame]:+.6f}")

        note_dist = np.sqrt(np.sum((chroma[:, py_end_frame] - chroma[:, py_start_frame]) ** 2))
        deviation = np.sqrt(np.sum((chroma[:, py_end_frame] * 0.0875) ** 2))
        print(f"  note_distance={note_dist:.6f} deviation={deviation:.6f} "
              f"pass={note_dist <= deviation}")

    # Now let's check: how many candidate pairs pass in Python?
    # Replicate _find_candidate_pairs
    ACCEPTABLE_NOTE_DEVIATION = 0.0875
    ACCEPTABLE_LOUDNESS_DIFFERENCE = 0.5

    # min/max loop duration
    min_dur = int(0.35 * mlaudio.total_duration * rate / hop_length)
    max_dur = int(mlaudio.total_duration * rate / hop_length)
    print(f"\nmin_dur={min_dur} frames ({min_dur*hop_length/rate:.1f}s) "
          f"max_dur={max_dur} frames ({max_dur*hop_length/rate:.1f}s)")

    deviation_arr = np.sqrt(np.sum((chroma[:, beats] * ACCEPTABLE_NOTE_DEVIATION) ** 2, axis=0))

    n_pass = 0
    n_note_fail = 0
    n_loud_fail = 0
    for idx, loop_end in enumerate(beats):
        for loop_start in beats:
            loop_length = loop_end - loop_start
            if loop_length < min_dur:
                break
            if loop_length > max_dur:
                continue
            note_distance = np.sqrt(np.sum((chroma[:, loop_end] - chroma[:, loop_start]) ** 2))
            if note_distance <= deviation_arr[idx]:
                # check loudness
                S_weighed_db = librosa.power_to_db(S_weighed, ref=np.median)
                loud_diff = abs(np.max(S_weighed_db[:, loop_end]) - np.max(S_weighed_db[:, loop_start]))
                if loud_diff <= ACCEPTABLE_LOUDNESS_DIFFERENCE:
                    n_pass += 1
                else:
                    n_loud_fail += 1
            else:
                n_note_fail += 1

    print(f"\nPython candidate pairs: pass={n_pass} note_fail={n_note_fail} loud_fail={n_loud_fail}")
    print(f"Total checked: {n_pass + n_note_fail + n_loud_fail}")

    # Save chroma for comparison
    chroma.astype(np.float64).tofile(os.path.join(OUT, "py_diag_chroma.bin"))
    S_power.astype(np.float64).tofile(os.path.join(OUT, "py_diag_s_power.bin"))
    print(f"\nSaved py_diag_chroma.bin ({chroma.size} values)")
    print(f"Saved py_diag_s_power.bin ({S_power.size} values)")

if __name__ == "__main__":
    main()
