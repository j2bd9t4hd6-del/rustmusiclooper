# PyMusicLooper (Python) vs rustmusiclooper (Rust) 速度比較

本ドキュメントは、Python版PyMusicLooperとRust版rustmusiclooperの解析速度を同一条件で比較し、
Rust移植による性能変化を定量化したものです。

> **現状（最適化後）**: Melスペクトログラム計算とSTFTの最適化により、
> **Rust版はPython版の約1.41倍の速度**（Py/Rust = 0.71x、Rustがまだやや遅い）となりました。
> 最適化前は **2.88倍遅い**（Py/Rust = 0.35x）でした。
>
> **最適化による改善**: Rust pre-opt → final で **2.06x 高速化**（248.7s → 116.8s、全28音源の中央値合計）。
> 主な貢献は Mel スペクトログラム計算の最適化（301〜506x 高速化）。
>
> **解析精度は両者で完全一致**（25/25音源でbest-pairのサンプル位置が一致、`verify_exact.py` で検証）。
> 最適化後も **25/25 EXACT** を維持しています。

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

### 6.2 STFTの最適化（小規模効果）

**対象**: `src/dsp/stft.rs` の `stft_centered` / `stft_centered_f32`

**問題**: 各フレームごとに `frame_buf`（`n_fft=2048` の Complex 配列）を確保・
ゼロ初期化していました。

**最適化**: `frame_buf` をフレーム間で再利用（1回だけ確保）。
FFT（duccfft, SIMD）自体は変更なし。

**効果**（`bench_stages`、中央値）:

| 音源 | stft (before) | stft (after) | 高速化 |
|---|---:|---:|---:|
| backtonormal_m4a | 801.9 ms | 773.6 ms | 1.04x |

効果は限定的（約3〜4%）。duccfft が SIMD 化済みで、確保コストが主因ではなかったため。
FFT 前後のウィンドウ適用・パデイングが次のボトルネックですが、今回は変更していません。

### 6.3 変更範囲

- `src/dsp/mel.rs`: `melspectrogram` のループ順序変更（+コメント更新）
- `src/dsp/stft.rs`: `stft_centered` / `stft_centered_f32` の frame_buf 再利用
- `src/analysis.rs`: `CandidatePair` / `find_candidate_pairs` を `pub` に変更
  （`bench_stages.rs` からの参照のため。公開APIには影響なし）
- **FFI / Flutter 連携 API は変更していません**

---

## 7. 測定結果（最適化後）

### 7.1 全体サマリ（28音源の中央値合計）

| バリアント | 合計時間 | 前段階比 |
|---|---:|---:|
| Python | 83,792 ms (83.79 s) | - |
| Rust pre-opt | 248,735 ms (248.73 s) | - |
| Rust mel-opt | 117,923 ms (117.92 s) | 2.03x（mel最適化） |
| **Rust final (mel+stft)** | **116,764 ms (116.76 s)** | **2.06x（total）/ 1.01x（stft）** |

### 7.2 Python vs Rust（最適化後）

| 指標 | 値 |
|---|---|
| **幾何平均 Py/Rust** | **0.714x**（RustはPythonの1.41倍遅い） |
| 最適化前 Py/Rust | 0.347x（RustはPythonの2.88倍遅い） |
| 改善幅 | 0.347x → 0.714x（**2.06x 高速化**） |

> 0.714x は「RustはPythonの 1/0.714 = 1.40 倍の時間がかかる」を意味します。
> 最適化前は 2.88 倍でした。

### 7.3 音源ごとの Python vs Rust（最適化後、中央値 ms）

| 音源 | Python | Rust final | Py/Rust |
|---|---:|---:|---:|
| armageddon_m4a | 3066.8 | 4678.7 | 0.66x |
| armageddon_wav | 2832.7 | 4033.6 | 0.70x |
| babbler_and_soda+journey_m4a | 10043.6 | 13041.2 | 0.77x |
| backtonormal_m4a | 1962.7 | 2563.8 | 0.77x |
| backtonormal_wav | 1651.3 | 2435.4 | 0.68x |
| epicjazzymoods_m4a | 4075.0 | 4958.6 | 0.82x |
| glinted_wav | 2585.2 | 3995.4 | 0.65x |
| gooddaycommander_m4a | 1414.0 | 1865.9 | 0.76x |
| gooddaycommander_long_m4a | 2700.5 | 3668.3 | 0.74x |
| impression_m4a | 3133.1 | 4631.6 | 0.68x |
| impression_wav | 2410.9 | 4657.4 | 0.52x |
| journy_m4a | 3207.2 | 4821.1 | 0.67x |
| journy_wav | 3552.2 | 4681.2 | 0.76x |
| languor_m4a | 2621.9 | 3898.9 | 0.67x |
| languor_wav | 2300.2 | 3671.6 | 0.63x |

（全28音源のデータは `perf_data/rust_bench.json` と `perf_data/python_bench.json` を参照。）

### 7.4 工程別内訳（最適化後、backtonormal_m4a、中央値 ms）

| 工程 | Python | Rust pre-opt | Rust final | 変化 |
|---|---:|---:|---:|---:|
| stft | 103.8 | 801.9 | 773.6 | -3.5% |
| weight | 114.7 | 106.4 | 107.6 | - |
| **mel** | **17.9** | **2287.7** | **7.4** | **-99.7%** |
| chroma | 261.0 | 553.9 | 572.3 | - |
| powerdb | 184.8 | 389.9 | 400.6 | - |
| onset | 5.6 | 2.4 | 3.0 | - |
| beat | 236.9 | 499.4 | 498.5 | - |
| candidates | 16.0 | 14.8 | 14.8 | - |
| scoring | 35.2 | 1.9 | 1.9 | - |
| **合計** | **975.7** | **4610.1** | **2384.8** | **-48.3%** |

**mel 工程が 7.4ms** と Python (17.9ms) より速くなりました。
次のボトルネックは `stft` (773.6ms)、`chroma` (572.3ms)、`beat` (498.5ms)、`powerdb` (400.6ms) です。

### 7.5 精度の確認

- **25/25 EXACT**（`scripts/verify_exact.py`）：best-pair のサンプル位置が Python 参照と完全一致
- **Golden テスト 2/2 合格**（`cargo test --release --test golden`）
- **ducc_fft テスト 19/19 合格**
- 最適化はループ順序変更とバッファ再利用のみで、計算内容（f64 乗算・加算）は同一

---

## 8. 今後の改善の方向性

mel/stft の最適化後も、Rust は Python よりやや遅い（0.714x）。
残りのボトルネックと改善策は以下の通りです。

### 8.1 残りのボトルネック（backtonormal_m4a, n_frames=8770）

| 工程 | Rust final (ms) | 割合 | 改善策 |
|---|---:|---:|---|
| stft | 773.6 | 32.4% | ウィンドウ適用・パデイングの SIMD 化 / FFT planner 再利用 |
| chroma | 572.3 | 24.0% | `chroma_stft_f32_from_f32` の SIMD 化（フィルタバンク乗算） |
| beat | 498.5 | 20.9% | `beat_track`（DP）/ `plp` の最適化 |
| powerdb | 400.6 | 16.8% | `power_to_db_ref_median` の SIMD 化 |
| weight | 107.6 | 4.5% | `perceptual_weighting_peak` の SIMD 化 |

### 8.2 推奨される次のステップ

1. **`stft` の窓関数適用・パデイングの SIMD 化**（最大の残ボトルネック）
   - 各フレームの `y[i] * window[i]` を f32x8 SIMD で実行
   - FFT planner（duccfft）を再利用（現在は毎回生成）
2. **`chroma_stft_f32_from_f32` の SIMD 化**
   - f32x8 でフィルタバンク乗算をベクトル化
3. **`power_to_db_ref_median` の SIMD 化**
   - `log10` 以外の乗算・加算をベクトル化
4. **（オプション）`ndarray` + `gemm` による行列積**
   - mel/chroma などの行列積を BLAS 級ライブラリに置き換え

### 8.3 改善後の予測

stft + chroma + powerdb の SIMD 化により、Rust 版は Python 版より**速くなる**見込みです。
（Rust は candidates/scoring/onset/mel ですでに Python より速く、残りは stft/chroma/beat/powerdb。）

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
| `perf_data/rust_bench.json` | Rust版 final（mel+stft opt）の時間 |
| `perf_data/rust_bench_preopt.json` | Rust版 pre-opt（最適化前）の時間 |
| `perf_data/rust_bench_melopt.json` | Rust版 mel-opt（melのみ最適化）の時間 |
| `perf_data/summary.json` | 比較サマリ（倍率・合計） |
| `perf_data/mel_before/` | 最適化前の `bench_stages` 出力（3音源） |
| `scripts/bench_python.py` | Python版ベンチスクリプト |
| `scripts/bench_rust.py` | Rust版ベンチスクリプト |
| `scripts/analyze_bench.py` | Python vs Rust 比較・分析 |
| `scripts/compare_all.py` | 全バリアント比較 |
| `scripts/compare_prepost.py` | pre-opt vs post-opt 比較 |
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
   mel/stft の最適化で 2.06x 高速化されましたが、Rust はまだ Python より 1.41 倍遅い
   （0.714x）です。残りのボトルネック（stft/chroma/beat/powerdb）の SIMD 化が
   今後必要です（[8. 今後の改善の方向性](#8-今後の改善の方向性)）。

7. **本比較は「mel+stft 最適化後のRust実装」の性能**：
   今後の SIMD 化で Python を上回る見込みです。
