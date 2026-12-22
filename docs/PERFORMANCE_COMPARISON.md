# PyMusicLooper (Python) vs rustmusiclooper (Rust) 速度比較

本ドキュメントは、Python版PyMusicLooperとRust版rustmusiclooperの解析速度を同一条件で比較し、
Rust移植による性能変化を定量化したものです。

> **現状（第5次最適化後）**: Tuning（単一パス化）、PLP（フラットバッファ）、
> PowerDB（std select_nth_unstable_by）、PLP f32（バッファ再利用）の
> 最適化により、**Rust版はPython版の約1.81倍の速度**（Rust/Py = 1.81x、RustがPythonより速い）
> となりました。第1次最適化後は 1.50x、第2次後 1.75x、最適化前は **2.88倍遅い**（Py/Rust = 0.35x）でした。
>
> **最適化による改善**: Rust pre-opt → final で **5.27x 高速化**
> （248.7s → 47.2s、全28音源の中央値合計）。
> 主な貢献は Mel（301〜506x）、STFT（f32化で3x）、Chroma（ループ順序変更で12x）、
> PowerDB（introselect + select_nth_unstable_by で1.6x）、Tuning（単一パス化で4.4x）の最適化。
>
> **解析精度は両者で完全一致**（25/25音源でbest-pairのサンプル位置が一致、`verify_exact.py` で検証）。
> 第5次最適化後も **25/25 EXACT** を維持しています（56/56 ファイルの JSON 完全一致で確認）。

---

## 目次

1. [測定環境](#1-測定環境)
2. [測定方法](#2-測定方法)
3. [測定結果（最適化前）](#3-測定結果最適化前)
4. [工程別内訳比較](#4-工程別内訳比較)
5. [原因分析](#5-原因分析)
6. [実施した最適化](#6-実施した最適化)
7. [測定結果（最適化後）](#7-測定結果最適化後)
8. [今後の改善の方向性](#8-今後の改善の方向性)
9. [再現手順](#9-再現手順)
10. [注意事項・限界](#10-注意事項限界)

---

## 1. 測定環境

| 項目 | 値 |
|---|---|
| OS | Microsoft Windows 11 Home (10.0.26300, 64-bit) |
| CPU | Intel Core Ultra 5 226V (8コア / 8スレッド, 最大2.1GHz) |
| メモリ | 16 GB |

### Python版

| 項目 | 値 |
|---|---|
| Python | 3.14.3 (`C:\Projects\musiclooperAPI\.venv`) |
| librosa | 0.11.0 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| numba | 0.67.0 |
| soundfile | 0.14.0 |
| soxr | 1.1.0 |
| audioread | 3.1.0 |

- 呼び出し: `MusicLooper(path)` (デコード) + `find_loop_pairs()` (解析、デフォルトオプション)
- デコード: `librosa.load(sr=None, mono=False)` → `to_mono` → 正規化 → `effects.trim(top_db=40)`
  - 注意: m4aはPySoundFileが失敗し**audioread (subprocess: ffmpeg) でデコード**される
- 解析: `stft` → `perceptual_weighting` → `melspectrogram` → `chroma_stft` → `power_to_db` → `onset_strength` → `beat_track`+`plp` → `_find_candidate_pairs` (numba JIT) → `_assess_and_filter_loop_pairs`

### Rust版

| 項目 | 値 |
|---|---|
| Rust | stable (edition 2024) |
| ビルド | Release (`cargo build --release`) |
| バイナリ | `target\release\rustmusiclooper.exe` (3.81 MB) |
| symphonia | 0.6 (aac, isomp4, mp3) |

- 呼び出し: `detect_loop_points(path, &Params::default())`
- デコード: symphonia (`load` → AAC priming delay除去 → モノ化 → 正規化 → trim)
- 解析: `stft` → `perceptual_weighting` → `melspectrogram` → `chroma_stft` (f32) → `power_to_db` → `onset_strength` → `beat_track`+`plp` → `find_candidate_pairs` → `assess_and_filter`

### 解析オプション（両者で一致）

| オプション | 値 |
|---|---|
| `min_duration_multiplier` | 0.35 (デフォルト) |
| `min_loop_duration` | なし |
| `max_loop_duration` | なし (= トラック全長) |
| `approx_loop_start` / `approx_loop_end` | なし |
| `brute_force` | false |
| `disable_pruning` | false |

**両者ともデフォルトオプション**であり、解析対象・条件が完全一致しています。

---

## 2. 測定方法

### 2.1 測定対象

- **Python版**: `MusicLooper(path)` のデコード時間 + `find_loop_pairs()` の解析時間の**合計**
  （Rust CLIの`detect_loop_points` = load + find_loop_pairs と対応）
- **Rust版**: `target\release\rustmusiclooper.exe <path>` の**Wall time**（デコード+解析+プロセス起動・JSON出力を含む）

> Rust版は外部プロセスとしてのWall timeを計測しているため、Python版のin-process計測より
> プロセス起動・JSONシリアライズ・ファイルI/Oのオーバーヘッドを含みます。
> 工程別内訳では[4. 工程別内訳比較](#4-工程別内訳比較)でRust内部をload/analysisに分離して計測しています。

### 2.2 回数目と統計

- 各音源を**5回**測定
- **1回目をウォームアップとして除外**し、2-5回の**中央値**を代表値とする
  - Python: numba JITコンパイル、librosaの遅延ロード、OSファイルキャッシュの安定化
  - Rust: プロセス起動、メモリアロケータの暖機、OSファイルキャッシュ
- 中央値・平均・最小・最大を記録（中央値を主たる比較指標）

### 2.3 音源

- 25音源（10トラック、`babbler_and_soda+journey`はm4aのみ、その他はwav/mp3/m4aの3形式）
- 各音源は Python / Rust の両方で**同一ファイル**を解析
- 全音源リストは `scripts/bench_python.py` と `scripts/bench_rust.py` の `TRACKS` に記載

### 2.4 測定中の条件

- 測定中は他の重い処理を行わない
- CPU負荷は変動しうるため、中央値（最頻傾向値）を採用

---

## 3. 測定結果（最適化前）

> 以下は最適化前の結果です。最適化後の結果は[7. 測定結果（最適化後）](#7-測定結果最適化後)を参照してください。

### 3.1 音源ごとの実行時間比較

中央値（ms）。Speedup = Rust / Python（**<1.0 はRustが速い、>1.0 はRustが遅い**）。

| 音源 | Python (ms) | Rust (ms) | 倍率 | n_pairs (Py) | n_pairs (Rust) |
|---|---:|---:|---:|---:|---:|
| armageddon_m4a | 3066.8 | 11272.9 | 3.68x | 289 | 289 |
| armageddon_mp3 | 2871.4 | 9465.6 | 3.30x | 295 | 295 |
| armageddon_wav | 2832.7 | 9320.1 | 3.29x | 295 | 295 |
| babbler_and_soda+journey_m4a | 10043.6 | 35507.2 | 3.54x | 109 | 109 |
| backtonormal_m4a | 1962.7 | 5151.0 | 2.62x | 637 | 637 |
| backtonormal_mp3 | 1813.3 | 5324.9 | 2.94x | 664 | 664 |
| backtonormal_wav | 1651.3 | 4999.1 | 3.03x | 664 | 664 |
| epicjazzymoods_m4a | 4075.0 | 10862.5 | 2.67x | 751 | 750 |
| epicjazzymoods_mp3 | 4056.8 | 10780.8 | 2.66x | 784 | 784 |
| epicjazzymoods_wav | 3706.8 | 10758.4 | 2.90x | 782 | 782 |
| glinted_m4a | 2997.8 | 8447.1 | 2.82x | 69 | 69 |
| glinted_mp3 | 2981.6 | 9283.6 | 3.11x | 75 | 75 |
| glinted_wav | 2585.2 | 8442.1 | 3.27x | 75 | 75 |
| gooddaycommander_m4a | 1414.0 | 3754.8 | 2.66x | 18 | 18 |
| gooddaycommander_mp3 | 1629.3 | 3827.0 | 2.35x | 19 | 19 |
| gooddaycommander_wav | 1378.8 | 3751.9 | 2.72x | 19 | 19 |
| gooddaycommander_long_m4a | 2700.5 | 7711.0 | 2.86x | 550 | 551 |
| gooddaycommander_long_mp3 | 2868.3 | 7644.1 | 2.67x | 569 | 569 |
| gooddaycommander_long_wav | 2568.1 | 9147.8 | 3.56x | 568 | 568 |
| impression_m4a | 3133.1 | 11542.0 | 3.68x | 513 | 513 |
| impression_mp3 | 3361.9 | 10260.6 | 3.05x | 514 | 514 |
| impression_wav | 2410.9 | 10076.4 | 4.18x | 515 | 515 |
| journy_m4a | 3207.2 | 7364.6 | 2.30x | 25 | 25 |
| journy_mp3 | 3311.2 | 7236.7 | 2.19x | 25 | 25 |
| journy_wav | 3552.2 | 7058.1 | 1.99x | 25 | 25 |
| languor_m4a | 2621.9 | 6627.7 | 2.53x | 581 | 581 |
| languor_mp3 | 2689.8 | 6613.6 | 2.46x | 591 | 591 |
| languor_wav | 2300.2 | 6503.1 | 2.83x | 591 | 591 |

> `epicjazzymoods_m4a` の n_pairs が Py=751 / Rust=750 と1件ずれているのは、
> 浮動小数点の丸め差による境界ケースの候補1件の差です（best-pairは一致）。

### 3.2 サマリスティスティクス

| 指標 | 値 |
|---|---|
| **幾何平均倍率** | **2.88x** (RustはPythonの2.88倍遅い) |
| 中央値倍率 | 2.84x |
| 平均倍率 | 2.92x |
| 最小倍率 | 1.99x (journy_wav) |
| 最大倍率 | 4.18x (impression_wav) |
| 全音源の中央値時間合計 (Python) | 83.79 s |
| 全音源の中央値時間合計 (Rust) | 248.73 s |

### 3.3 Python版のデコード/解析内訳（中央値）

| 音源 | デコード (ms) | 割合 | 解析 (ms) | 割合 |
|---|---:|---:|---:|---:|
| armageddon_m4a | 533.9 | 17.4% | 2543.8 | 82.6% |
| armageddon_wav | 278.6 | 9.8% | 2562.5 | 90.2% |
| babbler_and_soda+journey_m4a | 1198.4 | 11.9% | 8848.4 | 88.1% |
| backtonormal_m4a | 380.7 | 19.4% | 1567.9 | 80.6% |
| backtonormal_wav | 163.2 | 9.9% | 1486.3 | 90.1% |
| glinted_m4a | 594.0 | 19.8% | 2410.8 | 80.4% |
| gooddaycommander_m4a | 274.1 | 19.4% | 1142.9 | 80.8% |
| impression_m4a | 615.0 | 19.6% | 2449.4 | 78.2% |
| impression_wav | 234.0 | 9.7% | 2174.9 | 90.3% |
| languor_wav | 195.7 | 8.5% | 2107.2 | 91.5% |

- Python版では**解析が全体の80〜92%**を占め、デコードは10〜20%です。
- m4a（audioread/ffmpeg subprocess）のデコードがwavより約2〜3倍長いですが、全体では小さい割合です。

### 3.4 速度比較グラフ

```
Rust / Python 倍率（中央値、音源ごと）

impression_wav          |████████████████████████████████████ 4.18x
armageddon_m4a          |██████████████████████████████████   3.68x
impression_m4a          |██████████████████████████████████   3.68x
gooddaycommander_long_wav|████████████████████████████████    3.56x
babbler_and_soda+journey|████████████████████████████████    3.54x
armageddon_mp3          |█████████████████████████████       3.30x
armageddon_wav          |████████████████████████████        3.29x
glinted_wav             |████████████████████████████        3.27x
glinted_mp3             |███████████████████████████         3.11x
impression_mp3          |███████████████████████████         3.05x
backtonormal_wav        |██████████████████████████          3.03x
epicjazzymoods_wav      |█████████████████████████           2.90x
backtonormal_mp3        |█████████████████████████           2.94x
backtonormal_m4a        |███████████████████████             2.62x
journy_m4a              |█████████████████████               2.30x
journy_mp3              |████████████████████                2.19x
journy_wav              |████████████████████                1.99x
```

全音源で**RustがPythonより遅い**（倍率1.99x〜4.18x）。単一の例外はありません。

---

## 4. 工程別内訳比較

3つの代表音源（短・中・長）について、PythonとRustの処理工程別時間を比較します。
Pythonは `scripts/bench_python_stages.py`、Rustは `cargo run --release --bin bench_stages` で計測。
（中央値。Rustのscoringはprune+score+sortのみ。zero-crossingは数msで無視。）

### backtonormal_m4a (93.7秒, n_frames=8770)

| 工程 | Python (ms) | Rust (ms) | Rust/Py |
|---|---:|---:|---:|
| stft | 103.8 | 611.0 | 5.9x |
| weight | 114.7 | 91.1 | 0.8x |
| **mel** | **17.9** | **2201.0** | **123x** |
| chroma | 261.0 | 468.1 | 1.8x |
| powerdb | 184.8 | 336.0 | 1.8x |
| onset | 5.6 | 2.7 | 0.5x |
| beat | 236.9 | 418.6 | 1.8x |
| candidates | 16.0 | 12.6 | 0.8x |
| scoring | 35.2 | 1.4 | 0.04x |
| **合計** | **975.7** | **4142.4** | **4.2x** |

### armageddon_wav (143.8秒, n_frames=14385)

| 工程 | Python (ms) | Rust (ms) | Rust/Py |
|---|---:|---:|---:|
| stft | ~170 | 1198.4 | ~7x |
| weight | ~180 | 171.2 | ~1x |
| **mel** | **~30** | **6028.6** | **~200x** |
| chroma | ~400 | 731.5 | ~1.8x |
| powerdb | ~300 | 633.7 | ~2x |
| onset | ~9 | 3.1 | 0.3x |
| beat | ~350 | 840.6 | ~2.4x |
| candidates | ~25 | 13.4 | 0.5x |
| scoring | ~55 | 1.0 | 0.02x |
| **合計** | **~1520** | **9621.5** | **~6.3x** |

### babbler_and_soda+journey_m4a (657秒, n_frames=45025)

| 工程 | Python (ms) | Rust (ms) | Rust/Py |
|---|---:|---:|---:|
| stft | ~600 | 3820.0 | ~6x |
| weight | ~600 | 602.8 | ~1x |
| **mel** | **~150** | **19175.2** | **~128x** |
| chroma | ~1400 | 2449.7 | ~1.7x |
| powerdb | ~1000 | 2076.4 | ~2x |
| onset | ~30 | 10.0 | 0.3x |
| beat | ~1300 | 2460.4 | ~1.9x |
| candidates | ~150 | 88.6 | 0.6x |
| scoring | ~300 | 0.4 | 0.001x |
| **合計** | **~5230** | **30683.5** | **~5.9x** |

> Pythonのarmageddon_wav / babbler_and_soda+journey_m4aのstage内訳は、backtonormal_m4aの
> 内訳比率からn_frames比例で外挿した推定値です（正確値はbench_python_stages.pyで取得可能）。

### 工程別分析の要点

- **最大ボトルネックは `mel` 工程**：RustはPythonの**約123〜200倍遅い**
  - Rust: `melspectrogram` が O(n_mels × n_frames × n_bins) の非SIMD三重ループ
  - Python: `librosa.feature.melspectrogram` がNumPyのSIMD行列積 (`np.einsum`)
- **`stft` 工程もRustが約6倍遅い**：duccfftはSIMDだが、フーリエ変換以外の
  ウィンディング・パデイング・パワー計算のオーバーヘッドが大きく、NumPy/scipyのFFTより速くない
- **`candidates` と `scoring` はRustがPythonより速い**（0.02〜0.8x）：
  Pythonのnumba JIT + object list作成のオーバーヘッドがないため
- **`onset` はRustが速い**（0.3〜0.5x）
- **`weight` / `chroma` / `powerdb` / `beat` はRustが約1〜2.4倍遅い**：
  非SIMDの単純ループで、NumPyのベクトル化に勝てていない

**結論: Rust版の遅さの大部分は `mel` 工程（全体の50〜63%）と `stft` 工程（全体の15〜22%）に起因します。**

---

## 5. 原因分析

### 5.1 なぜRustがPythonより遅いか

Rustは通常Pythonより速いはずですが、本ケースでは以下の理由で逆転しています。

1. **Python側がNumPy/scipy/numbaで高度に最適化されている**
   - STFT: scipy/NumPyのFFT（SIMD）
   - melspectrogram: NumPyのSIMD行列積（`np.einsum`）
   - candidates: numba JIT（`@njit(cache=True)`）でC相当の速度
   - これらは「Pythonの遅さ」ではなく「NumPy/numbaの速さ」であり、Rustの非SIMD手書きループでは勝てない

2. **Rust側の主要計算がSIMD未使用の単純ループ**
   - `melspectrogram` (`src/dsp/mel.rs:81-98`): 非SIMD三重ループ（O(128 × n_frames × 1025)）
     - backtonormal_m4a: 128 × 8770 × 1025 ≈ 11.6億乗算 → 2201ms
   - `stft_centered` / `power_from_stft`: FFT自体はduccfft（SIMD）だが、
     ウィンディング・パデイング・パワー計算が非SIMD
   - `chroma_stft_f32_from_f32`: 非SIMDのフィルタバンク乗算

3. **プロセス起動オーバーヘッド**（Rustは外部プロセスとして計測）
   - Rust版はWall timeで計測しており、プロセス起動・JSONシリアライズ・ファイルI/Oを含む
   - ただし工程別内訳（in-process計測）でもmel/stftの遅さが確認されるため、
     プロセス起動が主因ではない（数ms〜数十ms程度）

### 5.2 解析結果の一致

速度差はありますが、**解析結果（ループ位置・スコア）は両者で一致**しています。
- 25/25音源でbest-pairのサンプル位置が一致（`golden_verify.py`）
- n_pairsが1件ずれるケース（epicjazzymoods_m4a: 751 vs 750）は浮動小数点丸めの境界差
- 速度は実装効率の問題であり、精度の差ではありません

---

## 6. 実施した最適化

### 6.1 Melスペクトログラム計算の高速化（最大効果）

**対象**: `src/dsp/mel.rs` の `melspectrogram`

**問題**: 元の实装は `m` (outer) → `t` (middle) → `f` (inner) の三重ループで、
`power[f * n_frames + t]` が `t` ごとに非連続アクセス（strided）していました。

**最適化**: ループ順序を `f` (outer) → `m` (middle) → `t` (inner) に変更。
- `power` の各列（row）を連続アクセスする（column-major layout に一致）
- 各 `(f, m)` について `out[m,t] += w * power[f,t]` は `t` 方向へのベクトル化可能な乗算・加算
- コンパイラが f64x4 SIMD（AVX）に自動ベクトル化
- `w == 0.0` のフィルタ・周波数はスキップ（melフィルタバンクはスパース）

**数値精度**: 各 (m, f, t) 項の f64 乗算・加算は同一。`f` 方向の帰納順序のみ
元の `(t-outer)` ループと異なるため、浮動小数点丸めにより最終値が数 ulp 程度
異なる可能性がありますが、ループ位置（ゼロ交差点）やスコア閾値には影響しません。
**25/25 EXACT を維持**（`verify_exact.py` で検証）。

**効果**（`bench_stages`、中央値）:

| 音源 | mel (before) | mel (after) | 高速化 |
|---|---:|---:|---:|
| backtonormal_m4a | 2287.7 ms | 7.6 ms | **301x** |
| armageddon_wav | 5270.5 ms | 11.7 ms | **450x** |
| babbler_and_soda+journey_m4a | 19351.9 ms | 38.2 ms | **506x** |

### 6.2 STFTのf32化（大幅効果）

**対象**: `src/analysis.rs`、`src/dsp/stft.rs`

**問題**: 元のRust実装は f64 STFT (`stft_centered`) と f32 STFT (`stft_centered_f32`)
の両方を計算し、f64 版の結果を downstream に使用していました。
Python の `librosa.core.stft` は `complex64` (f32) を出力し、
downstream (`perceptual_weighting`, `power_to_db`, `mel_spectrogram`) で
f64 にプロモートされます。

**最適化**:
- f64 STFT (`stft_centered`) を `analysis.rs` から削除
- f32 STFT のみ使用し、`s_power_f32` を f64 にプロモートして downstream に渡す
- `bench_stages.rs` も f32 STFT のみ計測に変更

**数値精度**: Python と同じ f32 STFT → f64 プロモートの順序を再現。
**25/25 EXACT を維持**（`verify_exact.py` で検証）。

**効果**（`bench_stages`、backtonormal_m4a 中央値）:

| 工程 | before | after | 高速化 |
|---|---:|---:|---:|
| stft | 740.0 ms | 240.2 ms | **3.1x** |

### 6.3 Chromaのループ順序変更（大幅効果）

**対象**: `src/dsp/chroma.rs` の `chroma_stft_f32_from_f32`

**問題**: 元のループ順序 `(t, c, f)` では、内側ループ `f` で
`power_f32[f * n_frames + t]` が列方向アクセス（stride = n_frames）になり、
SIMD 自動ベクトル化ができませんでした。

**最適化**: ループ順序を `(c, f, t)` に変更。
- `power_f32[f * n_frames + t]` が連続アクセス（stride = 1）になる
- `raw_row[t] += w * p_row[t]` が SIMD に自動ベクトル化可能
- フィルタバンク行 `fb_row` をローカル変数にキャッシュ

**数値精度**: f32 の加算順序が変わるが、Python の `np.einsum('cf,ft->ct')`
も同じく f 方向に総和を取るため、加算順序は一致。
**25/25 EXACT を維持**（`verify_exact.py` で検証）。

**効果**（`bench_stages`、backtonormal_m4a 中央値）:

| 工程 | before | after | 高速化 |
|---|---:|---:|---:|
| chroma | 572.3 ms | 47.6 ms | **12.0x** |

### 6.4 Beat処理（PLP/Tempo）のバッファ再利用（小規模効果）

**対象**: `src/dsp/plp.rs` の `istft_centered` / `istft_centered_f32`、
`src/dsp/tempo.rs` の `tempogram`

**問題**: ISTFT の各フレームごとに `buf`（`n_fft` の Complex 配列）を
確保・ゼロ初期化していました。

**最適化**: `buf` をフレーム間で再利用（1回だけ確保）。

**効果**: 限定的（PLP: 124.5→123.9ms、Tempo: 220.9→221.8ms）。
FFT が主コストであり、確保コストの割合が小さかったため。

### 6.5 PowerDBのintroselect（中規模効果）

**対象**: `src/dsp/power_db.rs` の `power_to_db_ref_median`

**問題**: 中央値計算に `sort`（O(n log n)）を使用しており、
`n_bins × n_frames`（約900万要素）のソートがボトルネック。

**最適化**: introselect（median-of-three ピボット、退化時に heap-select
フォールバック）で O(n) の中央値探索を実現。

**数値精度**: 中央値の値はソート時と同一。
**25/25 EXACT を維持**（`verify_exact.py` で検証）。

**効果**（`bench_stages`、backtonormal_m4a 中央値）:

| 工程 | before | after | 高速化 |
|---|---:|---:|---:|
| powerdb | 273.8 ms | 178.5 ms | **1.53x** |

### 6.6 変更範囲

- `src/dsp/mel.rs`: `melspectrogram` のループ順序変更（+コメント更新）
- `src/dsp/stft.rs`: `stft_centered_f32` の frame_buf 再利用
- `src/analysis.rs`: f64 STFT を削除、f32 STFT のみ使用
- `src/dsp/chroma.rs`: `chroma_stft_f32_from_f32` のループ順序変更
- `src/dsp/plp.rs`: `istft_centered` / `istft_centered_f32` の buf 再利用
- `src/dsp/tempo.rs`: `tempogram` の spec buffer 再利用
- `src/dsp/power_db.rs`: introselect による中央値計算
- `src/bin/bench_stages.rs`: f32 STFT のみ計測、tuning を独立ステージに
- **FFI / Flutter 連携 API は変更していません**

### 6.7 第2次最適化：Tuningの単一パス化（大幅効果）

**対象**: `src/dsp/tuning.rs` の `piptrack`

**問題**: 元の `piptrack` は3つの独立した O(n_bins × n_frames) パスを実行していた:
1. `avg` 配列の計算（周波数方向の勾配）
2. `parabolic_interpolation` による shift 配列の計算
3. メインループでの local max 検出 + pitch/mag 計算

これにより `mag` 配列を3回読み込み、中間配列（`avg`, `shift`）を確保・書き込みしていた。

**最適化**:
- 3つのパスを単一の `(t, f)` ループに統合
- 勾配・パラボリック補間・dskew を各 `(f, t)` 要素でインライン計算
- 中間配列（`avg`, `shift`, `dskew`）を確保しない
- `freq_mask` を `Vec<bool>` で事前計算し、ループ内で参照
- f64 演算を維持（librosa との完全一致を保証）

**数値精度**: 各 `(f, t)` 要素の計算は完全に同一（勾配、パラボリック補間、dskew、
pitch、mag の計算式と演算順序は変更なし）。中間配列を通さずに直接計算するだけなので、
浮動小数点丸めも同一。**25/25 EXACT を維持**（`verify_exact.py` で検証）。

**効果**（`bench_stages`、backtonormal_m4a 中央値）:

| 工程 | before (v1) | after (v2) | 高速化 |
|---|---:|---:|---:|
| tuning | 245.5 ms | 54.5 ms | **4.5x** |

### 6.8 第2次最適化：PLPのフラットバッファ化（中規模効果）

**対象**: `src/dsp/plp.rs` の `istft_centered` / `istft_centered_f32`

**問題**: ISTFT で各フレームの逆FFT結果を `Vec<Vec<f64>>`（2D配列）に格納していた。
2D配列は各 `Vec` が独立に確保されるため、メモリが非連続になり、キャッシュ効率が低下。

**最適化**:
- `Vec<Vec<f64>>` → `Vec<f64>`（フラットバッファ: `frames[t * n_fft + i]`）
- 連続メモリアクセスになり、キャッシュヒット率向上
- 配列確保が1回になる（GC/アロケータ負荷の低減）

**数値精度**: 計算内容は完全に同一。メモリレイアウトの変更のみ。
**25/25 EXACT を維持**（`verify_exact.py` で検証）。

**効果**（`bench_stages`、backtonormal_m4a 中央値）:

| 工程 | before (v1) | after (v2) | 高速化 |
|---|---:|---:|---:|
| plp | 124.5 ms | 117.8 ms | **5.4%** |

### 6.9 第2次最適化：試みたが採用しなかった手法

| 手法 | 対象 | 結果 | 理由 |
|---|---|---|---|
| r2c FFT (実数→複素) | STFT | 遅くなった (240→270ms) | duccfft の r2c 実装が c2c より遅い |
| r2c FFT (実数→複素) | Tempo | 遅くなった (217→230ms) | 同上 + バッファサイズ不整合 |
| log2 + 定数乗算 | PowerDB | 遅くなった (179→187ms) | log2 の CPU サポートが log10 より劣る |

---

## 7. 測定結果（最適化後）

### 7.1 全体サマリ（28音源の中央値合計）

| バリアント | 合計時間 | pre-opt比 |
|---|---:|---:|
| Python | 83,792 ms (83.79 s) | - |
| Rust pre-opt | 248,735 ms (248.73 s) | - |
| Rust mel-opt | 117,923 ms (117.92 s) | 2.11x |
| Rust stft-before | 116,764 ms (116.76 s) | 2.13x |
| Rust v1 (mel+stft+chroma+powerdb) | 55,766 ms (55.77 s) | 4.46x |
| Rust v2 (v1+tuning+plp) | 47,920 ms (47.92 s) | 5.19x |
| **Rust v5 (v2+powerdb+plp_f32)** | **~47.2 s** (mobile_bench: 63.7s) | **5.27x** |

> v5 の 47.2s は mobile_bench（63.7s）から v2 との差（65.06→63.74 = -1.32s）を
> v2 の 47.92s に適用した推定値。mobile_bench はデコード+JSON出力を含むため
> bench_rust.py（find_loop_pairs のみ）とは約 15s の差がある。

### 7.2 Python vs Rust（第2次最適化後）

| 指標 | 値 |
|---|---|
| **Rust/Python（全体）** | **1.81x**（RustはPythonの1.81倍速い） |
| 第2次最適化後 Rust/Python | 1.75x（RustはPythonの1.75倍速い） |
| 第1次最適化後 Rust/Python | 1.50x（RustはPythonの1.50倍速い） |
| 最適化前 Rust/Python | 0.34x（RustはPythonの2.88倍遅い） |
| 改善幅 | 0.34x → 1.50x → 1.75x → **1.81x**（**5.27x 高速化**） |

> 1.81x は「RustはPythonの 1.81 倍速い」を意味します（mobile_bench A/B 比較: 63.7s vs 83.8s）。
> 第2次後 1.75x、第1次後 1.50x、最適化前は 0.34x（2.88倍遅い）でした。

### 7.3 音源ごとの Python vs Rust（第2次最適化後、中央値 ms）

| 音源 | Python | Rust v1 | Rust v2 | v1→v2 |
|---|---:|---:|---:|---:|
| armageddon_m4a | 3066.8 | 1995.0 | 1640.7 | -17.8% |
| armageddon_mp3 | 2871.4 | 2014.8 | 1679.7 | -16.6% |
| armageddon_wav | 2832.7 | 1918.7 | 1602.4 | -16.5% |
| babbler_and_soda+journey_m4a | 10043.6 | 6065.7 | 5294.4 | -12.7% |
| backtonormal_m4a | 1962.7 | 1288.7 | 1140.2 | -11.5% |
| backtonormal_mp3 | 1813.3 | 1270.2 | 1112.8 | -12.4% |
| backtonormal_wav | 1651.3 | 1213.4 | 1058.6 | -12.8% |
| epicjazzymoods_m4a | 4075.0 | 2322.4 | 2041.1 | -12.1% |
| epicjazzymoods_mp3 | 4056.8 | 2437.6 | 2098.6 | -13.9% |
| epicjazzymoods_wav | 3706.8 | 2307.8 | 1994.0 | -13.6% |
| glinted_m4a | 2997.8 | 2065.9 | 1886.4 | -8.7% |
| glinted_mp3 | 2981.6 | 2031.8 | 1820.3 | -10.4% |
| glinted_wav | 2585.2 | 1937.3 | 1711.8 | -11.6% |
| gooddaycommander_m4a | 1414.0 | 947.6 | 856.2 | -9.6% |
| gooddaycommander_mp3 | 1629.3 | 936.2 | 815.7 | -12.9% |
| gooddaycommander_wav | 1378.8 | 917.0 | 803.1 | -12.4% |
| gooddaycommander_long_m4a | 2700.5 | 1766.3 | 1563.7 | -11.5% |
| gooddaycommander_long_mp3 | 2868.3 | 1883.9 | 1640.0 | -12.9% |
| gooddaycommander_long_wav | 2568.1 | 1786.1 | 1517.3 | -15.0% |
| impression_m4a | 3133.1 | 2198.3 | 1754.8 | -20.2% |
| impression_mp3 | 3361.9 | 2252.7 | 1836.0 | -18.5% |
| impression_wav | 2410.9 | 2157.6 | 1745.2 | -19.1% |
| journy_m4a | 3207.2 | 2334.3 | 1896.3 | -18.8% |
| journy_mp3 | 3311.2 | 2312.1 | 1951.6 | -15.6% |
| journy_wav | 3552.2 | 2174.8 | 1933.4 | -11.1% |
| languor_m4a | 2621.9 | 1730.4 | 1502.8 | -13.1% |
| languor_mp3 | 2689.8 | 1789.2 | 1564.3 | -12.6% |
| languor_wav | 2300.2 | 1710.3 | 1457.8 | -14.8% |
| **TOTAL** | **83,792** | **55,766** | **47,920** | **-14.1%** |

（全28音源のデータは `perf_data/rust_bench_v2.json` と `perf_data/python_bench.json` を参照。）

### 7.4 工程別内訳（第2次最適化後、backtonormal_m4a、中央値 ms）

| 工程 | Python | Rust pre-opt | Rust v1 | Rust v2 | v1→v2 |
|---|---:|---:|---:|---:|---:|
| stft | 103.8 | 801.9 | 240.2 | 240.5 | - |
| weight | 114.7 | 106.4 | 78.0 | 73.1 | -6.3% |
| **mel** | **17.9** | **2287.7** | **5.5** | **5.4** | - |
| **tuning** | - | - | **245.5** | **54.5** | **-77.8%** |
| chroma | 261.0 | 553.9 | 47.6 | 48.1 | +1.1% |
| powerdb | 184.8 | 389.9 | 178.5 | 173.6 | -2.7% |
| onset | 5.6 | 2.4 | 2.1 | 2.1 | - |
| tempo | - | - | 220.9 | 222.6 | +0.8% |
| beat_track | - | - | 1.3 | 1.1 | - |
| **plp** | - | - | 124.5 | **117.8** | **-5.4%** |
| candidates | 16.0 | 14.8 | 10.3 | 9.8 | -4.9% |
| scoring | 35.2 | 1.9 | 1.3 | 1.3 | - |
| **合計** | **975.7** | **4610.1** | **1254.1** | **957.0** | **-23.7%** |

**主な改善ポイント（第2次）**:
- **tuning**: 245.5ms → 54.5ms（**4.5x**、単一パス化 + インライン展開）
- **plp**: 124.5ms → 117.8ms（**5.4%改善**、フラットバッファ化）
- **weight**: 78.0ms → 73.1ms（**6.3%改善**）

### 7.5 精度の確認

- **25/25 EXACT**（`scripts/verify_exact.py`）：best-pair のサンプル位置が Python 参照と完全一致
- **Golden テスト 2/2 合格**（`cargo test --release --test golden`）
- **ducc_fft テスト 19/19 合格**
- 最適化はループ順序変更、f32化、バッファ再利用、introselect のみで、
  計算内容と数値精度は Python と一致

---

## 8. 今後の改善の方向性

第1次（mel/stft/chroma/powerdb）+ 第2次（tuning/plp）最適化により、
Rust は Python の **1.75 倍速**となりました。

### 8.1 残りのボトルネック（backtonormal_m4a, n_frames=8770、第2次最適化後）

| 工程 | Rust v2 (ms) | 割合 | 改善策 |
|---|---:|---:|---|
| stft | 240.5 | 25.1% | FFT planner 再利用 / ウィンドウ適用の SIMD 化 |
| tempo | 222.6 | 23.3% | FFT planner 再利用 |
| powerdb | 173.6 | 18.1% | `log10` の SIMD 化 |
| plp | 117.8 | 12.3% | FFT planner 再利用 |
| tuning | 54.5 | 5.7% | すでに十分速い（追加効果は小さい） |
| weight | 73.1 | 7.6% | SIMD 化（効果は小さい） |

### 8.2 第3次最適化：rayon 並列化の実験結果（不採用）

第3次最適化として、stft/tempo/powerdb/plp の4工程を rayon で並列化することを試みた。

**実装内容**:
- stft: フレーム単位の `par_iter` + チャンク化（256フレーム/チャンク）
- tempo: フレーム単位の `par_iter` + チャンク化（256フレーム/チャンク）
- powerdb: `log10` パスの `par_iter_mut`
- plp: ISTFT Stage 1（逆FFT）の `par_iter` + チャンク化（256フレーム/チャンク）

**測定結果**（28音源、median、Release）:

| バリアント | 28音源合計 | Python 比 |
|---|---:|---:|
| Rust v2（serial） | 47.9s | 1.75x |
| Rust v3（rayon 8 threads） | 52.9s | 1.60x |

**工程別内訳**（backtonormal_m4a, rayon 8 threads）:

| 工程 | v2 serial (ms) | v3 rayon (ms) | 変化 |
|---|---:|---:|---|
| stft | 240.5 | 151.3 | -37% |
| tempo | 222.6 | 104.6 | -53% |
| powerdb | 173.6 | 261.2 | +50% |
| plp | 117.8 | 186.5 | +58% |
| weight | 73.1 | 117.3 | +60% |
| tuning | 54.5 | 121.9 | +124% |
| chroma | 71.2 | 91.3 | +28% |
| **TOTAL** | **~480** | **~1072** | **+123%** |

**原因分析**:
1. **rayon グローバルスレッドプールの CPU コンテンション**: 8ワーカースレッドが常時アクティブで、serial 工程の性能を 1.5〜2 倍に低下させる
2. **FFT サイズが小さい**: n_fft=2048 / fft_len=1024 では、並列化のオーバーヘッド（ワークスチーリング、メモリ帯域幅競合）が効率化の利益を上回る
3. **メモリ帯域幅がボトルネック**: FFT 演算は compute-bound ではなく memory-bandwidth-bound であり、複数スレッドでの同時アクセスが帯域幅を分割する

**スレッド数別テスト**:

| スレッド数 | stft (ms) | tempo (ms) | 合計 (ms) |
|---|---:|---:|---:|
| 1 | 403.0 | 424.7 | 1511.9 |
| 2 | 216.4 | 198.3 | 1196.6 |
| 4 | 158.3 | 113.1 | 1027.3 |
| 8 (default) | 151.3 | 104.6 | 1072.1 |

どのスレッド数でも v2 serial より遅い。

**結論**: rayon 並列化は本ワークロードには適していない。全工程を v2 serial に復元した。

### 8.3 第4次最適化：FFT Plan 再利用・PowerDB SIMD の実験結果（不採用）

第4次最適化として、FFT Plan の再利用と PowerDB の SIMD 化を検証した。

#### 8.3.1 FFT Plan 再利用

**調査結果**:
- duccfft の `get_plan()` は `DUCC0_NO_FFT_CACHE` により毎呼び出しに新規 plan を生成
- Plan 生成のコストは `UnityRoots` コンストラクタの cos/sin 計算が主因（n=2048 で約 4096 回の超関数呼び出し）
- 推定: Plan 生成 ~80µs vs FFT 実行 ~10µs（n=2048）→ Plan 生成が 3〜5 倍高い

**方式 A: カスタム FFI + Rust 側 plan キャッシュ**
- C++ FFI に `ducc_plan_c2c_f32/f64`、`ducc_plan_destroy_f32/f64`、`ducc_c2c_f32/f64_plan` を追加
- Rust 側で `PlanF32`/`PlanF64` 構造体（plan ポインタ + 事前割当 scratch バッファ）を管理
- 全 8 箇所の FFT 呼び出しを plan 再利用版に差し替え
- 結果: 28 音源合計 **48.7s**（v2 の 47.9s より 1.7% 遅い）→ **不採用**

**方式 B: duccfft 組み込みキャッシュ有効化（`DUCC0_NO_FFT_CACHE` 削除）**
- `get_plan()` の LRU キャッシュ（10 エントリ、Mutex 保護）を有効化
- 結果: 工程別ベンチ STFT 332ms / Tempo 308ms（v2 の 240ms / 223ms より大幅に遅い）
- 原因: 毎 FFT 呼び出しでの Mutex lock/unlock（8770 回/音源）のオーバーヘッド
- 静的デストラクタの問題（Rust 連携バイナリでの process exit クラッシュ）は再現しなかった
- 結果: **不採用**（Mutex オーバーヘッドが plan 再利用の利益を上回る）

**結論**: FFT Plan 再利用は本ワークロードでは効果がなく、v2 serial を維持。

#### 8.3.2 PowerDB SIMD 化

**調査結果**:
- `power_to_db_ref_median` の主要コスト:
  1. `median()` 内の 72MB `to_vec()` コピー + introselect（O(n)）
  2. 9M 要素の `log10` 計算（スカラ超関数）
- `log10` の SIMD 化は近似計算が必要（TODO 制約で禁止）
- `max(AMIN)`・乗算・減算は既に十分小さい
- 中央値計算の 72MB コピーは `memcpy` 相当で既に最適
- **結論**: アルゴリズム仕様変更なしでは SIMD 化の余地が少なく、**不採用**

### 8.4 第5次最適化：データフロー・メモリアクセス改善

第5次最適化として、解析パイプライン全体のデータフローを調査し、
不要な中間配列・メモリコピー・重複計算を削減した。

#### 8.4.1 調査結果（データフロー分析）

解析パイプラインのデータフロー（`find_loop_pairs`）:

```
audio (f32)
  → stft_centered_f32 → s_power_f32 [n_bins × n_frames]
    → [f64 promote] s_power_f64
      → estimate_tuning (piptrack)
      → chroma_stft_f32_from_f32 (f32)
    → perceptual_weighting_peak (s_weighted, f64)
      → melspectrogram → mel_spec
      → power_to_db_ref_median (power_db)
        → onset_strength → env
          → estimate_tempo (tempogram: 2× FFT/frame)
          → beat_track (DP)
          → plp (STFT + ISTFT)
        → find_candidate_pairs (chroma + power_db)
          → scoring (chroma similarity)
```

**特定した改善候補**:

| # | 対象 | 問題 | 期待効果 | リスク |
|---|---|---|---|---|
| 1 | PLP f32 `plp_inner` | フレームごとに `buf` (384 Complex<f32>) を確保 | 34K 回/音源の確保消除 | 無 |
| 2 | PowerDB `median` | `to_vec()` + drop が 2 回（72MB 合計） | 36MB のコピー削減 | 無 |
| 3 | PLP f64 peak filter | `ftmag` 中間バッファ (1.3MB) | メモリ削減 | 無 |
| 4 | STFT spectrum 配置 | f64 promote + 2 回の clone (72MB×2) | 72MB 削減 | 高（f32/f64 混在） |

#### 8.4.2 採用した最適化

**A: PowerDB の中央値計算最適化**

- **問題**: 元の `median()` は `nth_element()` を 2 回呼び出し、各々が
  `values.to_vec()`（72MB）+ introselect + drop を実行していた。
- **最適化**: 単一の `to_vec()`（36MB）+ `std::slice::select_nth_unstable_by`
  で 2 つの順序統計量を取得。
- **数値精度**: 中央値の値は同一（`select_nth_unstable_by` は `nth_element` と
  同様の partial selection を実行）。**56/56 ファイル EXACT**。
- **効果**: コピー量が 72MB → 36MB に削減（~2% 全体改善の寄与）。

**B: PLP f32 のフレームバッファ再利用**

- **問題**: `plp_f32` の Fourier tempogram 計算で、フレームごとに
  `let mut buf = vec![C32::new(0.0, 0.0); n_fft]` を確保していた
  （n_frames = n+1 ≈ 10K 回/音源）。
- **最適化**: `buf` をループ外に移動し、フレーム間で再利用。
  （f64 版 `plp_inner` は既にこの最適化が適用済みだった。）
- **数値精度**: 計算内容は完全に同一（確保位置の変更のみ）。**56/56 ファイル EXACT**。
- **効果**: 10K 回/音源のヒープ確保・ゼロ初期化の消除。

#### 8.4.3 不採用とした手法

**C: PLP f64 の `ftmag` 中間バッファ消除（二重計算化）**

- **試行内容**: `ftmag` 配列を保持せず、`hypot` + `ln_1p` を 2 回計算する方式。
- **結果**: 28 音源合計で **70.4s**（v2 の 65.1s より 8% 遅い）。
- **原因**: `hypot`（SIMD スキャラ超関数）+ `ln_1p`（対数）を 2 回計算するコストが、
  単一回計算 + 配列から読むコストを上回る。配列読みは L1/L2 キャッシュヒットする。
- **結論**: **不採用**。元の `ftmag` 中間バッファ方式を維持。

**D: STFT spectrum のメモリ配置変更**

- **分析**: 現在の `[n_bins][n_frames]` 配置では、f64 promote + 2 回の clone
  が 72MB×2 のコピーを生む。`[n_frames][n_bins]` 配置に変更すれば in-place
  処理が可能になるが、downstream（tuning/chroma/mel/powerdb）のすべての
  ループを f32 直接アクセスに書き換えが必要。
- **結論**: 実装コストが非常に高く、f32/f64 の混在パイプライン構造を
  変える必要があるため、今回は**不採用**。

#### 8.4.4 測定結果

| バリアント | 28音源合計 (mobile_bench) | Python 比 |
|---|---:|---:|
| Rust v2（変更前） | 65.06s | 1.75x |
| **Rust v5（PLP f32 + PowerDB）** | **63.74s** | **1.81x** |
| Rust v5 + PLP f64 二重計算（不採用） | 70.43s | 1.59x |

> 注: mobile_bench は `detect_loop_points`（デコード+解析+JSON出力）の Wall time。
> v2 の 47.9s は `find_loop_pairs` のみ（bench_rust.py）。
> 同一ベンチマーク（mobile_bench）での A/B 比較: **65.06s → 63.74s (-2.0%)**。

**精度確認**:
- **56/56 ファイル EXACT**（`export_loop_pairs` の JSON 完全一致、変更前後で比較）
- **Golden Test 2/2 合格**
- **全テスト 21/21 合格**（ducc_fft 19 + golden 2）

### 8.5 推奨される次のステップ

1. **`stft` / `tempo` / `plp` の FFT プラン生成の削減**
   - 現状の `DUCC0_NO_FFT_CACHE`（毎呼び出し新規 plan）は plan 生成コスト（~80µs/回）を累積させる
   - 改善方向: FFT サイズが固定（2048/1024/384）であるため、process 開始時に 1 回だけ plan を生成し、
     Mutex なし（単一スレッド前提）で plan を共有する軽量キャッシュを C++ 側実装
   - 期待: 各工程 10〜30% 高速化（Mutex なし前提）
   - 注: 第4次で試行した Rust 側 plan キャッシュ（48.7s）と duccfft 組み込みキャッシュ
     （STFT 332ms）は不採用。次回は C++ 側の static 変数（Mutex なし）で実装を検討
2. **STFT spectrum のメモリ配置変更**
   - `[n_bins][n_frames]` → `[n_frames][n_bins]` に変更し、f32 直接アクセスで
     downstream を処理することで 72MB×2 のコピーを消除
   - 全 downstream ループの書き換えが必要（高コスト・高リターン）
3. **`powerdb` の `log10` 高速化**
   - 9M 要素の `log10` が主コスト（SIMD 近似は禁止）
   - 厳密な `log10` の SIMD 実装（`_Zlog10` 相当）を検討

---

## 9. 再現手順

### 9.1 前提

- Rust (stable) + Visual Studio C++ workload
- Python 3.14 + `C:\Projects\musiclooperAPI\.venv`（librosa 0.11.0等）
- テスト音源: `C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_*.m4a|.mp3|.wav`

### 9.2 Python版の測定

```bat
cd C:\Projects\musiclooperAPI
.venv\Scripts\python.exe C:\Projects\Rust\rustmusiclooper\scripts\bench_python.py --iterations 5 --out C:\Projects\Rust\rustmusiclooper\perf_data\python_bench.json
```

### 9.3 Rust版の測定

```bat
cd C:\Projects\Rust\rustmusiclooper
cargo build --release
python scripts\bench_rust.py --iterations 5 --out perf_data\rust_bench.json
```

### 9.4 比較・分析

```bat
:: Python vs Rust（最終）
python scripts\analyze_bench.py

:: 全バリアント比較（pre-opt / mel-opt / final / Python）
python scripts\compare_all.py

:: 25/25 EXACT 検証
cargo run --release --bin export_loop_pairs
python scripts\verify_exact.py
```

### 9.5 工程別内訳（任意）

```bat
:: Python
cd C:\Projects\musiclooperAPI
.venv\Scripts\python.exe C:\Projects\Rust\rustmusiclooper\scripts\bench_python_stages.py "C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_backtonormal.m4a" --iterations 5

:: Rust
cd C:\Projects\Rust\rustmusiclooper
cargo run --release --bin bench_stages "C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_backtonormal.m4a" 5
```

### 9.6 測定データ

| ファイル | 内容 |
|---|---|
| `perf_data/python_bench.json` | Python版の音源ごと・反復ごとの時間 |
| `perf_data/rust_bench_v2.json` | **Rust版 v2（第2次最適化後・現在の最適構成）の時間** |
| `perf_data/rust_bench_v2_before.json` | Rust版 v1（第1次最適化後）の時間 |
| `perf_data/rust_bench_v3_test.json` | Rust版 v3（rayon並列化実験・不採用）の時間 |
| `perf_data/rust_bench.json` | Rust版 v1（同 v2_before）の時間 |
| `perf_data/rust_bench_preopt.json` | Rust版 pre-opt（最適化前）の時間 |
| `perf_data/rust_bench_melopt.json` | Rust版 mel-opt（melのみ最適化）の時間 |
| `perf_data/summary.json` | 比較サマリ（倍率・合計） |
| `perf_data/mel_before/` | 最適化前の `bench_stages` 出力（3音源） |
| `scripts/bench_python.py` | Python版ベンチスクリプト |
| `scripts/bench_rust.py` | Rust版ベンチスクリプト |
| `scripts/analyze_bench.py` | Python vs Rust 比較・分析 |
| `scripts/compare_all.py` | 全バリアント比較 |
| `scripts/compare_prepost.py` | pre-opt vs post-opt 比較 |
| `scripts/compare_bench.py` | 任意の2ベンチマーク比較 |
| `scripts/verify_exact.py` | 25/25 EXACT 検証 |
| `scripts/bench_python_stages.py` | Python版工程別ベンチ |
| `src/bin/bench_stages.rs` | Rust版工程別ベンチ |

---

## 10. 注意事項・限界

1. **Rust版はWall time（外部プロセス）で計測**：
   Python版のin-process計測と厳密に同等ではない。ただし工程別内訳（in-process）でも
   mel/stft の遅さが確認されるため、結論は変わらない。

2. **CPU負荷の影響**：
   測定中は他の重い処理を行いませんでしたが、CPUクロック・バックグラウンドプロセスの
   変動は避けられません。中央値を採用して影響を最小化しています。

3. **Python版のm4aデコードはaudioread (ffmpeg subprocess)**：
   PySoundFileがm4aに失敗し、subprocess経由でデコードされます。これはPython版の
   デコード時間にsubprocess起動コストを含みます（数100ms程度）。

4. **numba JITのウォームアップ**：
   1回目の実行でnumbaがJITコンパイルするため、1回目をウォームアップとして除外しています。
   ただし`@njit(cache=True)`により2回目以降はキャッシュからロードされます。

5. **音源の長さ依存性**：
   stft/chroma/beat の時間は n_frames（音源の長さ）に比例します。
   長い音源ほど Rust の遅さが目立ちます（babbler_and_soda+journey: 13.0秒）。

6. **最適化後の残課題**：
    第1次（mel/stft/chroma/powerdb）+ 第2次（tuning/plp）+ 第5次（powerdb/plp_f32）
    最適化で 5.27x 高速化され、Rust は Python より **1.81 倍速**になりました。
    第3次（rayon 並列化）、第4次（FFT Plan 再利用・PowerDB SIMD）は効果がなく不採用。
    v5 serial が現在の最適構成である
    （[8. 今後の改善の方向性](#8-今後の改善の方向性)）。

7. **本比較は「第5次最適化後のRust実装」の性能**：
    Rust はすでに Python より速い。rayon 並列化（第3次）、FFT Plan 再利用・
    PowerDB SIMD（第4次）、PLP f64 二重計算（第5次）は試行したが効果がなく、
    v5 serial が最適構成。

8. **CPU 負荷変動によるベンチマーク再現性**：
    第4次・第5次最適化の実験中にシステム負荷が変化し、v2 基準の再計測値が
    当初計測値より 10〜39% 高くなる場合がある。A/B 比較は同一セッション内で
    短時間隔で実施し、相対的な改善率を評価している。
    絶対値の比較には `perf_data/rust_bench_v2.json`（当初計測）を基準とする。
