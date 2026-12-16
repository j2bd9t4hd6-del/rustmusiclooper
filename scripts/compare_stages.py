#!/usr/bin/env python3
"""Compare Python and Rust pipeline stage outputs."""
import numpy as np
from pathlib import Path

OUT = Path(r"C:\Projects\Rust\rustmusiclooper_testaudiofile")

def load_f64(name):
    return np.fromfile(OUT / name, dtype=np.float64)

def load_complex64(name):
    raw = np.fromfile(OUT / name, dtype=np.float64)
    c = complex(raw[0::2], raw[1::2])
    return c

def compare(name, py_arr, rs_arr, is_complex=False):
    print(f"\n{'='*60}")
    print(f"Stage: {name}")
    print(f"  py shape={py_arr.shape} dtype={py_arr.dtype}")
    print(f"  rs shape={rs_arr.shape} dtype={rs_arr.dtype}")

    if py_arr.shape != rs_arr.shape:
        print(f"  ** SHAPE MISMATCH **")
        return

    if is_complex:
        py_abs = np.abs(py_arr)
        rs_abs = np.abs(rs_arr)
        py_re = py_arr.real
        rs_re = rs_arr.real
        py_im = py_arr.imag
        rs_im = rs_arr.imag

        max_abs = np.max(np.abs(py_arr - rs_arr))
        mean_abs = np.mean(np.abs(py_arr - rs_arr))
        # Relative
        denom = np.maximum(np.abs(py_arr), 1e-30)
        rel = np.abs(py_arr - rs_arr) / denom
        max_rel = np.max(rel)
        # Bit-exact (compare re and im separately)
        py_re_bytes = np.ascontiguousarray(py_arr.real).view(np.uint8).tobytes()
        rs_re_bytes = np.ascontiguousarray(rs_arr.real).view(np.uint8).tobytes()
        py_im_bytes = np.ascontiguousarray(py_arr.imag).view(np.uint8).tobytes()
        rs_im_bytes = np.ascontiguousarray(rs_arr.imag).view(np.uint8).tobytes()
        re_match = sum(1 for a, b in zip(py_re_bytes, rs_re_bytes) if a == b) / len(py_re_bytes)
        im_match = sum(1 for a, b in zip(py_im_bytes, rs_im_bytes) if a == b) / len(py_im_bytes)
        bit_match = (re_match + im_match) / 2

        print(f"  max_abs={max_abs:.2e}  mean_abs={mean_abs:.2e}  max_rel={max_rel:.2e}")
        print(f"  bit_exact_re={re_match*100:.2f}%  bit_exact_im={im_match*100:.2f}%")

        # Find where max difference is
        diff = np.abs(py_arr - rs_arr)
        idx = np.unravel_index(np.argmax(diff), diff.shape)
        print(f"  max diff at {idx}: py={py_arr[idx]} rs={rs_arr[idx]}")
    else:
        max_abs = np.max(np.abs(py_arr - rs_arr))
        mean_abs = np.mean(np.abs(py_arr - rs_arr))
        denom = np.maximum(np.abs(py_arr), 1e-30)
        rel = np.abs(py_arr - rs_arr) / denom
        max_rel = np.max(rel)
        # Bit-exact (f64)
        py_bytes = np.ascontiguousarray(py_arr).view(np.uint8).tobytes()
        rs_bytes = np.ascontiguousarray(rs_arr).view(np.uint8).tobytes()
        bit_match = sum(1 for a, b in zip(py_bytes, rs_bytes) if a == b) / len(py_bytes)

        print(f"  max_abs={max_abs:.2e}  mean_abs={mean_abs:.2e}  max_rel={max_rel:.2e}")
        print(f"  bit_exact={bit_match*100:.2f}%")

        if max_abs > 0:
            idx = np.unravel_index(np.argmax(np.abs(py_arr - rs_arr)), py_arr.shape)
            print(f"  max diff at {idx}: py={py_arr[idx]} rs={rs_arr[idx]}")

def main():
    # --- Stage 1: STFT ---
    # Python STFT is C-order (1025, 14354) complex64
    # Rust STFT is f64 complex, layout [f*n_frames + t] (same as C-order)
    py_stft_raw = np.fromfile(OUT / "py_01_stft.bin", dtype=np.complex64)
    py_stft = py_stft_raw.reshape(1025, 14354)  # C-order
    rs_stft_raw = np.fromfile(OUT / "rs_01_stft.bin", dtype=np.float64)
    rs_stft_re = rs_stft_raw[0::2]
    rs_stft_im = rs_stft_raw[1::2]
    rs_stft = (rs_stft_re + 1j * rs_stft_im).reshape(1025, 14354)
    compare("01 STFT", py_stft, rs_stft, is_complex=True)

    # --- Stage 1: S_power ---
    py_sp = np.fromfile(OUT / "py_01_s_power.bin", dtype=np.float32).reshape(1025, 14354)
    rs_sp = np.fromfile(OUT / "rs_01_s_power.bin", dtype=np.float64).reshape(1025, 14354)
    compare("01 S_power", py_sp.astype(np.float64), rs_sp)

    # --- Stage 2: freqs ---
    py_f = np.fromfile(OUT / "py_02_freqs.bin", dtype=np.float64)
    rs_f = np.fromfile(OUT / "rs_02_freqs.bin", dtype=np.float64)
    compare("02 freqs", py_f, rs_f)

    # --- Stage 2: S_weighed ---
    py_sw = np.fromfile(OUT / "py_02_s_weighed.bin", dtype=np.float64).reshape(1025, 14354)
    rs_sw = np.fromfile(OUT / "rs_02_s_weighed.bin", dtype=np.float64).reshape(1025, 14354)
    compare("02 S_weighed", py_sw, rs_sw)

    # --- Stage 3: mel_spec ---
    py_mel = np.fromfile(OUT / "py_03_mel_spec.bin", dtype=np.float64).reshape(128, 14354)
    rs_mel = np.fromfile(OUT / "rs_03_mel_spec.bin", dtype=np.float64).reshape(128, 14354)
    compare("03 mel_spec", py_mel, rs_mel)

    # --- Stage 3: onset_env ---
    py_onset = np.fromfile(OUT / "py_03_onset_env.bin", dtype=np.float64)
    rs_onset = np.fromfile(OUT / "rs_03_onset_env.bin", dtype=np.float64)
    compare("03 onset_env", py_onset, rs_onset)

    # --- Stage 4: ftgram_raw ---
    # Python: (193, 14355) C-order complex128
    # Rust: [t*n_bins + f] = frame-major, needs transpose
    py_ft = np.fromfile(OUT / "py_04_ftgram_raw.bin", dtype=np.float64)
    py_ft = (py_ft[0::2] + 1j * py_ft[1::2]).reshape(193, 14355)
    rs_ft_raw = np.fromfile(OUT / "rs_04_ftgram_raw.bin", dtype=np.float64)
    rs_ft = (rs_ft_raw[0::2] + 1j * rs_ft_raw[1::2]).reshape(14355, 193)  # frame-major
    rs_ft = rs_ft.T  # transpose to (193, 14355)
    compare("04 ftgram_raw", py_ft, rs_ft, is_complex=True)

    # --- Stage 4: tempo_freqs ---
    py_tf = np.fromfile(OUT / "py_04_tempo_freqs.bin", dtype=np.float64)
    rs_tf = np.fromfile(OUT / "rs_04_tempo_freqs.bin", dtype=np.float64)
    compare("04 tempo_freqs", py_tf, rs_tf)

    # --- Stage 4: ft_window ---
    py_fw = np.fromfile(OUT / "py_04_ft_window.bin", dtype=np.float64)
    rs_fw = np.fromfile(OUT / "rs_04_ft_window.bin", dtype=np.float64)
    compare("04 ft_window", py_fw, rs_fw)

    # --- Stage 5: ftgram_masked ---
    py_m = np.fromfile(OUT / "py_05_ftgram_masked.bin", dtype=np.float64)
    py_m = (py_m[0::2] + 1j * py_m[1::2]).reshape(193, 14355)
    rs_m_raw = np.fromfile(OUT / "rs_05_ftgram_masked.bin", dtype=np.float64)
    rs_m = (rs_m_raw[0::2] + 1j * rs_m_raw[1::2]).reshape(14355, 193).T
    compare("05 ftgram_masked", py_m, rs_m, is_complex=True)

    # --- Stage 5: ftgram_peak ---
    py_p = np.fromfile(OUT / "py_05_ftgram_peak.bin", dtype=np.float64)
    py_p = (py_p[0::2] + 1j * py_p[1::2]).reshape(193, 14355)
    rs_p_raw = np.fromfile(OUT / "rs_05_ftgram_peak.bin", dtype=np.float64)
    rs_p = (rs_p_raw[0::2] + 1j * rs_p_raw[1::2]).reshape(14355, 193).T
    compare("05 ftgram_peak", py_p, rs_p, is_complex=True)

    # --- Stage 5: ftgram_norm ---
    py_n = np.fromfile(OUT / "py_05_ftgram_norm.bin", dtype=np.float64)
    py_n = (py_n[0::2] + 1j * py_n[1::2]).reshape(193, 14355)
    rs_n_raw = np.fromfile(OUT / "rs_05_ftgram_norm.bin", dtype=np.float64)
    rs_n = (rs_n_raw[0::2] + 1j * rs_n_raw[1::2]).reshape(14355, 193).T
    compare("05 ftgram_norm", py_n, rs_n, is_complex=True)

    # --- Stage 6: pulse_norm ---
    py_pulse = np.fromfile(OUT / "py_06_pulse_norm.bin", dtype=np.float64)
    rs_pulse = np.fromfile(OUT / "rs_06_pulse_norm.bin", dtype=np.float64)
    compare("06 pulse_norm", py_pulse, rs_pulse)

    # --- Stage 6: localmax ---
    py_lm = np.fromfile(OUT / "py_06_localmax_idx.bin", dtype=np.float64).astype(int)
    rs_lm = np.fromfile(OUT / "rs_06_localmax_idx.bin", dtype=np.float64).astype(int)
    print(f"\n{'='*60}")
    print(f"Stage: 06 localmax")
    print(f"  py count={len(py_lm)}  rs count={len(rs_lm)}")
    py_set = set(py_lm.tolist())
    rs_set = set(rs_lm.tolist())
    only_py = sorted(py_set - rs_set)
    only_rs = sorted(rs_set - py_set)
    print(f"  only in py: {only_py[:20]}{'...' if len(only_py)>20 else ''} (total {len(only_py)})")
    print(f"  only in rs: {only_rs[:20]}{'...' if len(only_rs)>20 else ''} (total {len(only_rs)})")

    # --- Stage 7: beats ---
    py_dp = np.fromfile(OUT / "py_07_beats_dp.bin", dtype=np.float64).astype(int)
    rs_dp = np.fromfile(OUT / "rs_07_beats_dp.bin", dtype=np.float64).astype(int)
    print(f"\n{'='*60}")
    print(f"Stage: 07 beats_dp")
    print(f"  py count={len(py_dp)}  rs count={len(rs_dp)}")
    if len(py_dp) == len(rs_dp):
        diffs = np.abs(py_dp - rs_dp)
        print(f"  max idx diff={np.max(diffs) if len(diffs)>0 else 0}  match={np.sum(py_dp==rs_dp)}/{len(py_dp)}")
    py_plp = np.fromfile(OUT / "py_07_beats_plp.bin", dtype=np.float64).astype(int)
    rs_plp = np.fromfile(OUT / "rs_07_beats_plp.bin", dtype=np.float64).astype(int)
    print(f"\nStage: 07 beats_plp")
    print(f"  py count={len(py_plp)}  rs count={len(rs_plp)}")
    py_u = np.fromfile(OUT / "py_07_beats_union.bin", dtype=np.float64).astype(int)
    rs_u = np.fromfile(OUT / "rs_07_beats_union.bin", dtype=np.float64).astype(int)
    print(f"\nStage: 07 beats_union")
    print(f"  py count={len(py_u)}  rs count={len(rs_u)}")
    if len(py_u) == len(rs_u):
        diffs = np.abs(py_u - rs_u)
        print(f"  max idx diff={np.max(diffs) if len(diffs)>0 else 0}  match={np.sum(py_u==rs_u)}/{len(py_u)}")
    else:
        py_set = set(py_u.tolist())
        rs_set = set(rs_u.tolist())
        only_py = sorted(py_set - rs_set)
        only_rs = sorted(rs_set - py_set)
        print(f"  only in py: {only_py[:20]}{'...' if len(only_py)>20 else ''}")
        print(f"  only in rs: {only_rs[:20]}{'...' if len(only_rs)>20 else ''}")

if __name__ == "__main__":
    main()
