# PyMusicLooper (Python) vs rustmusiclooper (Rust) 速度比較

本ドキュメントは、Python版PyMusicLooperとRust版rustmusiclooperの解析速度を同一条件で比較し、
Rust移植による性能変化を定量化したものです。

> **重要**: 本比較の結果、**Rust版はPython版より約2.9倍遅い**ことが判明しました。
> 当初の期待（Rustが高速化）とは逆の結果です。原因と改善策を[5. 原因分析](#5-原因分析)に詳述します。
>
> **解析精度は両者で完全一致**（25/25音源でbest-pairのサンプル位置が一致）しているため、
> 速度差は実装効率の問題であり、精度の差ではありません。

---

## 目次

1. [測定環境](#1-測定環境)
2. [測定方法](#2-測定方法)
3. [測定結果](#3-測定結果)
4. [工程別内訳比較](#4-工程別内訳比較)
5. [原因分析](#5-原因分析)
6. [改善の方向性](#6-改善の方向性)
7. [再現手順](#7-再現手順)
8. [注意事項・限界](#8-注意事項限界)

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

## 3. 測定結果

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

## 6. 改善の方向性

Rust版をPython並み（またはそれ以上）に高速化するためには、以下の最適化が有効です。

### 6.1 最優先: `mel` 工程のSIMD化（最大効果）

- `melspectrogram` をSIMD化、または行列積ライブラリ（`gemm` / `ndarray` のGEMM）に置き換え
- 期待効果: melを 2201ms → 20〜50ms 程度に短縮（backtonormal_m4a）
- 全音源のRust時間を約40〜60%短縮可能

### 6.2 次優先: `stft` 工程の最適化

- ウィンディング・パデイングのSIMD化、またはin-place処理
- FFT計画（planner）の再利用（現在は毎回生成）
- 期待効果: stftを 611ms → 150〜200ms 程度

### 6.3 その他

- `chroma_stft_f32_from_f32` のSIMD化
- `power_from_stft` / `perceptual_weighting_peak` のSIMD化
- 全体で`ndarray` + `gemm` 等の行列積ライブラリへの移行を検討

### 6.4 改善後の予測

mel + stft のSIMD化により、Rust版はPython版より**速くなる**見込みです。
（Rustはcandidates/scoring/onsetですでにPythonより速く、mel/stftを除けばPythonと同等。）

---

## 7. 再現手順

### 7.1 前提

- Rust (stable) + Visual Studio C++ workload
- Python 3.14 + `C:\Projects\musiclooperAPI\.venv`（librosa 0.11.0等）
- テスト音源: `C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_*.m4a|.mp3|.wav`

### 7.2 Python版の測定

```bat
cd C:\Projects\musiclooperAPI
.venv\Scripts\python.exe C:\Projects\Rust\rustmusiclooper\scripts\bench_python.py --iterations 5 --out C:\Projects\Rust\rustmusiclooper\perf_data\python_bench.json
```

### 7.3 Rust版の測定

```bat
cd C:\Projects\Rust\rustmusiclooper
cargo build --release
python scripts\bench_rust.py --iterations 5 --out perf_data\rust_bench.json
```

### 7.4 比較・分析

```bat
python scripts\analyze_bench.py
```

- 出力: 音源ごとの比較表 + 倍率統計 + `perf_data\summary.json`

### 7.5 工程別内訳（任意）

```bat
:: Python
cd C:\Projects\musiclooperAPI
.venv\Scripts\python.exe C:\Projects\Rust\rustmusiclooper\scripts\bench_python_stages.py "C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_backtonormal.m4a" --iterations 5

:: Rust
cd C:\Projects\Rust\rustmusiclooper
cargo run --release --bin bench_stages "C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_backtonormal.m4a" 5
```

### 7.6 測定データ

| ファイル | 内容 |
|---|---|
| `perf_data/python_bench.json` | Python版の音源ごと・反復ごとの時間 |
| `perf_data/rust_bench.json` | Rust版の音源ごと・反復ごとの時間 |
| `perf_data/summary.json` | 比較サマリ（倍率・合計） |
| `scripts/bench_python.py` | Python版ベンチスクリプト |
| `scripts/bench_rust.py` | Rust版ベンチスクリプト |
| `scripts/analyze_bench.py` | 比較・分析スクリプト |
| `scripts/bench_python_stages.py` | Python版工程別ベンチ |
| `src/bin/bench_stages.rs` | Rust版工程別ベンチ |

---

## 8. 注意事項・限界

1. **Rust版はWall time（外部プロセス）で計測**：
   Python版のin-process計測と厳密に同等ではない。ただし工程別内訳（in-process）でも
   mel/stftの遅さが確認されるため、結論（mel/stftがボトルネック）は変わらない。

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
   mel/stft/candidatesの時間はn_frames（音源の長さ）に比例します。
   長い音源ほどRustの遅さが目立ちます（babbler_and_soda+journey: 35.5秒）。

6. **本比較は「現在のRust実装」の性能**：
   6. 改善の方向性 に記載したSIMD化を行えば、性能は大きく改善する見込みです。
   本結果は「移植直後の実装」の速度を示すものであり、Rustの潜在能力を示すものではありません。
