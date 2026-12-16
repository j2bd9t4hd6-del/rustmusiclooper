#!/usr/bin/env python3
"""Export PLP results for all test audio files."""
import sys, os, time
import numpy as np
import librosa

sys.path.insert(0, r"C:\Projects\musiclooperAPI")
from pymusiclooper.audio import MLAudio

OUT = r"C:\Projects\Rust\rustmusiclooper_testaudiofile"

def analyze_and_export(filepath):
    basename = os.path.basename(filepath)
    tag = basename.replace("test_audio_", "").rsplit(".", 1)[0]
    # sanitize tag for filename
    tag_safe = tag.replace("&", "_and_").replace(" ", "_")

    t0 = time.perf_counter()
    mlaudio = MLAudio(filepath)
    t_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    S = librosa.core.stft(y=mlaudio.audio)
    S_power = np.abs(S) ** 2
    S_weighed = librosa.core.perceptual_weighting(
        S=S_power, frequencies=librosa.fft_frequencies(sr=mlaudio.rate)
    )
    mel_spec = librosa.feature.melspectrogram(
        S=S_weighed, sr=mlaudio.rate, n_mels=128, fmax=8000
    )
    t_feat = time.perf_counter() - t0

    t0 = time.perf_counter()
    onset_env = librosa.onset.onset_strength(S=mel_spec)
    pulse = librosa.beat.plp(onset_envelope=onset_env)
    lm = np.flatnonzero(librosa.util.localmax(pulse))
    t_plp = time.perf_counter() - t0

    t0 = time.perf_counter()
    try:
        bpm, beats_dp = librosa.beat.beat_track(onset_envelope=onset_env)
        if isinstance(bpm, np.ndarray):
            bpm = bpm[0]
        beats_union = np.sort(np.union1d(beats_dp, lm))
    except Exception as e:
        print(f"  {tag}: beat_track error: {e}")
        beats_union = lm
        beats_dp = np.array([], dtype=int)
        bpm = 0.0
    t_beat = time.perf_counter() - t0

    # Save results
    pulse.tofile(os.path.join(OUT, f"py_{tag_safe}_pulse.bin"))
    lm.astype(np.int64).tofile(os.path.join(OUT, f"py_{tag_safe}_lm.bin"))
    beats_union.astype(np.int64).tofile(os.path.join(OUT, f"py_{tag_safe}_union.bin"))

    total = t_load + t_feat + t_plp + t_beat
    print(
        f"{tag_safe:30s} sr={mlaudio.rate} load={t_load:.1f}s feat={t_feat:.1f}s "
        f"plp={t_plp:.1f}s beat={t_beat:.1f}s total={total:.1f}s "
        f"bpm={bpm:.1f} dp={len(beats_dp)} plp={len(lm)} union={len(beats_union)}"
    )
    return {
        "tag": tag_safe,
        "sr": mlaudio.rate,
        "bpm": bpm,
        "beats_dp": len(beats_dp),
        "beats_plp": len(lm),
        "beats_union": len(beats_union),
    }

def main():
    dir = OUT
    files = sorted(
        f for f in os.listdir(dir)
        if f.startswith("test_audio_") and f.endswith((".wav", ".mp3", ".m4a"))
    )
    results = []
    for f in files:
        filepath = os.path.join(dir, f)
        print(f"\nProcessing: {f}")
        try:
            r = analyze_and_export(filepath)
            results.append(r)
        except Exception as e:
            print(f"  {f}: ERROR: {e}")

    print(f"\n{'='*60}")
    print(f"Summary: {len(results)} files processed")
    for r in results:
        print(f"  {r['tag']:30s} sr={r['sr']:5d} bpm={r['bpm']:6.1f} union={r['beats_union']}")

if __name__ == "__main__":
    main()
