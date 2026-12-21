# rustmusiclooper CLI操作ガイド

このドキュメントは、`rustmusiclooper` CLIの使い方を整理したものです。
基本的な音声解析から開発・検証まで、必要な操作を一通り確認できます。

> **対象外**: `rustmusiclooper-ffi`（Flutter連携プロジェクト）のFFI/モバイル統合については、このガイドの対象外です。Flutter連携については `rustmusiclooper-ffi` の `docs/MOBILE_INTEGRATION.md` を参照してください。

> **動作確認環境**: Windows 11 / Rust (stable) / Visual Studio 2022 (C++ workload)。
> 本ドキュメントに「動作確認済み」とあるコマンドは、上記環境で実際に実行して確認しています。
> 仕様上の説明と動作確認済みのコマンドは、それぞれ明示しています。

---

## 目次

1. [概要](#1-概要)
2. [実行環境・ビルド方法](#2-実行環境ビルド方法)
3. [基本的なCLI操作](#3-基本的なcli操作)
4. [解析結果の説明](#4-解析結果の説明)
5. [開発・検証用コマンド](#5-開発検証用コマンド)
6. [トラブルシューティング](#6-トラブルシューティング)
7. [CLIと解析エンジンの処理範囲](#7-cliと解析エンジンの処理範囲)

---

## 1. 概要

`rustmusiclooper` は、PyMusicLooperのループポイント検出をRustで再実装したプロジェクトです。
CLIは単一のバイナリ `rustmusiclooper` として提供され、音声ファイルを引数に受け取り、
ループ候補をスコア降順でJSON配列として標準出力に出力します。

### CLIの位置づけ

- **CLIの役割**: 音声ファイルを読み込み、解析エンジン（`detect_loop_points`）を呼び出し、結果をJSONで出力する
- **解析エンジンの役割**: STFT → chroma → ビート検出 → ループ候補生成 → スコアリング → 零点交差補正（`src/analysis.rs`）
- CLIは解析ロジックを含まず、引数パース（`clap`）と入出力を担当します

### 出力仕様（要約）

| 項目 | 内容 |
|---|---|
| 標準出力 (stdout) | ループ候補のJSON配列（スコア降順）。`meta`は含まれない |
| 標準エラー (stderr) | `meta:` 行（レート・チャネル数・総サンプル数・総時間・トリムオフセット・候補数）。`--debug` の場合は診断情報も |
| 終了コード | 成功時は `0`。失敗時は非ゼロ（`Error: <メッセージ>` を stderr に出力） |

詳細は [3.4 出力仕様](#34-出力仕様) を参照。

---

## 2. 実行環境・ビルド方法

### 2.1 必要な環境

| 依存 | 用途 | 備考 |
|---|---|---|
| Rust (stable, edition 2024) | ビルド本体 | `rustc` / `cargo` |
| C++ コンパイラ | `vendor/duccfft`（FFI用FFTライブラリ）のビルド | Windows では Visual Studio の C++ workload（`cl.exe` + `vcvars64.bat`） |
| ネットワーク | 初回ビルド時のcrate取得 | crates.io |

- 主要依存crate: `symphonia`（音声デコード）, `clap`（CLI、`cli` feature）, `serde` / `serde_json`（JSON出力）, `anyhow`（エラー）, `rustfft`（FFT、テスト用）
- `vendor/duccfft` はC++ソースを同梱しており、`build.rs` が `vcvars64.bat` を探してコンパイルします。**VC++ が未インストールだとビルドが失敗します**（エラー: `MSVC vcvars64.bat not found`）。

### 2.2 リポジトリの取得

```bat
git clone https://github.com/j2bd9t4hd6-del/rustmusiclooper.git
cd rustmusiclooper
```

### 2.3 Debugビルド

```bat
cargo build
```

- 出力: `target\debug\rustmusiclooper.exe`
- 開発・デバッグ用。解析は遅くなります。

### 2.4 Releaseビルド

```bat
cargo build --release
```

- 出力: `target\release\rustmusiclooper.exe`
- 本番・パフォーマンス確認用。

### 2.5 ビルド済みバイナリの実行方法

```bat
target\release\rustmusiclooper.exe <音声ファイルのパス>
```

- PowerShell / cmd のどちらでも実行可能です。
- 絶対パスでも相対パスでも可。
- パスにスペースや特殊文字（`&` 等）を含む場合はダブルクォートで囲みます（[3.6 Windowsでのパス指定例](#36-windowsでのパス指定例) 参照）。

---

## 3. 基本的なCLI操作

### 3.1 ヘルプの表示方法

```bat
target\release\rustmusiclooper.exe --help
```

`-h` でも同じです。

<details>
<summary>出力例（動作確認済み）</summary>

```
Detect music loop points (PyMusicLooper re-implementation)

Usage: rustmusiclooper.exe [OPTIONS] <PATH>

Arguments:
  <PATH>  Path to the audio file (m4a/mp4/aac/wav/...)

Options:
      --min-duration-multiplier <MIN_DURATION_MULTIPLIER>
          Minimum loop duration as a multiplier of the track duration [default: 0.35]
      --min-loop-duration <MIN_LOOP_DURATION>
          Minimum loop duration in seconds (overrides --min-duration-multiplier)
      --max-loop-duration <MAX_LOOP_DURATION>
          Maximum loop duration in seconds
      --approx-loop-start <APPROX_LOOP_START>
          Approximate loop start in seconds (requires --approx-loop-end)
      --approx-loop-end <APPROX_LOOP_END>
          Approximate loop end in seconds (requires --approx-loop-start)
      --brute-force
          Check the entire track instead of detected beats (slow)
      --disable-pruning
          Return all candidate loop points without filtering
      --debug
          Emit intermediate diagnostics (bpm, beat count, onset stats) on stderr
      --compat-py
          Use f32 PLP to match librosa's float32 rounding exactly
  -h, --help
          Print help
```

</details>

### 3.2 バージョンの確認方法

**`--version` フラグは実装されていません。** バージョン情報は `Cargo.toml` の `version` フィールド（現在 `0.1.0`）のみで、CLIから直接出力する手段はありません。

```bat
# バージョン確認の代替（Cargo.toml を読む）
Get-Content Cargo.toml | Select-String "version"
```

### 3.3 音声ファイルを指定して解析する

最小のコマンドは音声ファイルのパス1つだけです。

```bat
target\release\rustmusiclooper.exe <音声ファイルのパス>
```

例:

```bat
target\release\rustmusiclooper.exe "C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_backtonormal.m4a"
```

#### 対応する音声形式

デコードは `symphonia` に委ねており、`Cargo.toml` で有効化された形式は以下の通りです:

| 形式 | 拡張子例 | 備考 |
|---|---|---|
| MP4 / M4A (AAC) | `.m4a`, `.mp4`, `.aac` | `symphonia` の `aac` / `isomp4` feature |
| MP3 | `.mp3` | `symphonia` の `mp3` feature |
| WAV (PCM) | `.wav` | `symphonia` のデフォルト |

- コンテナ形式は `symphonia` の `get_probe()` により自動判定されます。
- AAC（`.m4a` / `.aac`）は、symphonia の AAC デコーダが生み出すプリミングディレイ（1024サンプル分）を `src/audio.rs` が自動で除去します。ffmpeg との PCM 一致を維持するためです。
- **FLAC / OGG / 無音・破損ファイルは非対応**です（[6. トラブルシューティング](#6-トラブルシューティング) 参照）。
- サンプルレートはファイル依存（テスト音源は 44100 / 48000 Hz）。内部的にリサンプルは行われません（ファイルのレートのまま解析）。

### 3.4 出力仕様

#### 標準出力 (stdout): JSON配列

ループ候補を **スコア降順** で格納したJSON配列。各要素は以下のキーを持ちます:

| キー | 型 | 意味 |
|---|---|---|
| `loop_start_sample` | integer | ループ開始位置（サンプル数、零点交差補正済み） |
| `loop_end_sample` | integer | ループ終了位置（サンプル数、零点交差補正済み） |
| `loop_start_seconds` | number | ループ開始位置（秒） |
| `loop_end_seconds` | number | ループ終了位置（秒） |
| `score` | number | ループ類似度（0〜1、大きいほど良い） |

出力例（先頭3要素、動作確認済み）:

```json
[
  {"loop_start_sample":1642415,"loop_end_sample":3890219,"loop_start_seconds":34.217,"loop_end_seconds":81.046,"score":0.9981},
  {"loop_start_sample":1036618,"loop_end_sample":3284420,"loop_start_seconds":21.596,"loop_end_seconds":68.425,"score":0.9980},
  {"loop_start_sample":1089043,"loop_end_sample":3336599,"loop_start_seconds":22.688,"loop_end_seconds":69.512,"score":0.9980}
]
```

> stdout はJSON配列のみです。`meta` は stdout に含まれません（stderr に出力されます）。
> JSONのみを取得したい場合は stderr をリダイレクトしてください。

#### 標準エラー (stderr): メタ情報

```
meta: rate=48000 ch=2 total_samples=4496384 total_duration=93.675 trim_offset=0 n_pairs=637
```

| フィールド | 意味 |
|---|---|
| `rate` | サンプリングレート (Hz) |
| `ch` | チャネル数 |
| `total_samples` | 総サンプル数（トリム前のmono） |
| `total_duration` | 総時間（秒） |
| `trim_offset` | 先頭サイレンストリム分のオフセット（サンプル） |
| `n_pairs` | 出力されたループ候補数 |

`--debug` を付けると、さらに以下が stderr に出力されます:

```
debug: bpm=152.0 beats_dp=498 beats_plp=527 beats_union=692 onset: mean=0.0805 std=0.1405 max=1.3531
debug: find_candidate_pairs: beats=692 min_dur=3000 max_dur=8782 note_fail=103910 loud_fail=300 candidates=996 max_note_dist=2.8990 min_deviation=0.0909
debug: candidates (pre-prune) = 996
debug: candidates (post-prune) = 637
debug: prioritize_duration: n=637 db_threshold(median)=0.08768213 score_threshold=0.997952656651 top_score=0.998052656651 argmax=0
```

#### 終了コード

| 状況 | 終了コード | 出力 |
|---|---|---|
| 成功 | `0` | stdout: JSON / stderr: meta |
| ファイル不存在 | 非ゼロ | stderr: `Error: cannot read <path>: ...` |
| 破損・未対応形式 | 非ゼロ | stderr: `Error: probe failed: ...` |
| サンプルなし（空ファイル） | 非ゼロ | stderr: `Error: probe failed: ...` |

### 3.5 解析オプションの指定方法

すべてのオプションは任意です。デフォルトは `--min-duration-multiplier 0.35` のみで、それ以外は無効です。

| オプション | 型 | デフォルト | 意味 |
|---|---|---|---|
| `<PATH>` | 位置引数 | （必須） | 音声ファイルのパス |
| `--min-duration-multiplier` | f32 | `0.35` | 最小ループ長 = トラック長 × この値（秒換算後にフレーム数化）。`--min-loop-duration` 未指定時のみ有効 |
| `--min-loop-duration` | f32 (Option) | なし | 最小ループ長（秒）。`--min-duration-multiplier` を上書き |
| `--max-loop-duration` | f32 (Option) | なし（=トラック全長） | 最大ループ長（秒） |
| `--approx-loop-start` | f32 (Option) | なし | ループ開始のおおよその秒数。**`--approx-loop-end` とセットで指定する** |
| `--approx-loop-end` | f32 (Option) | なし | ループ終了のおおよその秒数。**`--approx-loop-start` とセットで指定する** |
| `--brute-force` | flag | 無効 | 検出ビートではなく全フレームをループ起点・終点候補として走査（**非常に遅い**） |
| `--disable-pruning` | flag | 無効 | 候補の絞り込み（pruning）を行わず全候補を出力 |
| `--debug` | flag | 無効 | 中間診断（bpm・ビート数・onstat 等）を stderr に出力 |
| `--compat-py` | flag | 無効 | f32 PLP を使用し、librosa の float32 丸めと完全一致させる |

#### オプションの挙動と注意点

- **`--min-loop-duration` と `--min-duration-multiplier` の優先関係**:
  `--min-loop-duration` を指定すると `--min-duration-multiplier` は無視されます。両方指定した場合は `--min-loop-duration` が優先。

- **`--approx-loop-start` / `--approx-loop-end`**:
  - 両方指定した場合: ビート検出をスキップし、approx の前後 ±2秒 の範囲のみを走査。結果は大幅に高速化・絞られます。
  - **片方のみ指定した場合は無視されます**（両方必要）。片方だけ渡してもエラーにはならず、通常解析（ビート検出あり）として実行されます（動作確認済み）。

- **`--brute-force`**:
  - 全フレームを候補として走査するため、候補数が数十倍〜百倍に増え、**処理時間が増大します**。
  - 例（動作確認済み）: 通常 `n_pairs=637` / 約1秒 → `--brute-force` で `n_pairs=10785` / 約6秒（約94秒のトラック）。
  - 開発・診断用。本番では避けた方がよいです。

- **`--disable-pruning`**:
  - 候補100個以上のときだけ pruning が有効になる仕組みがあり、`--disable-pruning` を付けると全候補を出力します。
  - 例（動作確認済み）: 通常 `n_pairs=637`（prune後） → `--disable-pruning` で `n_pairs=996`（prune前）。

- **`--compat-py`**:
  - Python (librosa) とのサンプル単位一致が必要な検証用途向け。通常使用では不要です。

#### オプション付き実行例（動作確認済み）

```bat
:: 最小ループ長を60秒に（60秒未満の候補は除外）
target\release\rustmusiclooper.exe --min-loop-duration 60 "...\test_audio_backtonormal.m4a"
:: => n_pairs=127（通常637から絞り込まれる）

:: ループ領域を30〜80秒付近に絞る
target\release\rustmusiclooper.exe --approx-loop-start 30 --approx-loop-end 80 "...\test_audio_backtonormal.m4a"
:: => n_pairs=237（通常637から絞り込まれる、top score=0.9976）

:: 全候補を出力（pruning無効）
target\release\rustmusiclooper.exe --disable-pruning "...\test_audio_backtonormal.m4a"
:: => n_pairs=996

:: 診断情報を出力
target\release\rustmusiclooper.exe --debug "...\test_audio_backtonormal.m4a"
:: => stderr に bpm / beats / candidates が追加出力
```

### 3.6 Windowsでのパス指定例

- **スペースを含むパス**: ダブルクォートで囲む。

  ```bat
  target\release\rustmusiclooper.exe "C:\My Documents\music\my song.m4a"
  ```

- **`&` や `+` を含むファイル名**: ダブルクォートで囲む。PowerShell では特に注意（`&` は特殊文字）。

  ```bat
  target\release\rustmusiclooper.exe "C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_babbler&soda+journey.m4a"
  ```

- **バックslashのパス**: 通常はそのまま可。ダブルクォート内でも問題ありません。

  ```bat
  target\release\rustmusiclooper.exe "C:\Projects\Rust\rustmusiclooper_testaudiofile\test_audio_glinted.wav"
  ```

- **PowerShell で stdout のみ取得したい場合**（stderr の `meta:` を抑える）:

  ```powershell
  target\release\rustmusiclooper.exe "path\to\file.m4a" 2>$null | ConvertFrom-Json
  ```

- **stderr のみ取得したい場合**（`--debug` 診断を確認）:

  ```powershell
  target\release\rustmusiclooper.exe --debug "path\to\file.m4a" 2>&1 1>$null
  ```

### 3.7 実際に動作確認したコマンド例

以下はすべて本環境で実行して確認したコマンドです。

| # | コマンド | 結果 |
|---|---|---|
| 1 | `rustmusiclooper.exe --help` | ヘルプ表示（[3.1](#31-ヘルプの表示方法) 参照） |
| 2 | `rustmusiclooper.exe test_audio_backtonormal.m4a` | 637候補、top: 34.217s〜81.046s / score 0.9981 |
| 3 | `rustmusiclooper.exe --min-loop-duration 60 ...` | 127候補に絞り込まれる |
| 4 | `rustmusiclooper.exe --approx-loop-start 30 --approx-loop-end 80 ...` | 237候補、top: 31.506s〜78.335s / score 0.9976 |
| 5 | `rustmusiclooper.exe --disable-pruning ...` | 996候補（prune前） |
| 6 | `rustmusiclooper.exe --brute-force ...` | 10785候補 / 約6秒 |
| 7 | `rustmusiclooper.exe --debug ...` | stderr に診断出力 |
| 8 | `rustmusiclooper.exe 存在しないファイル.m4a` | `Error: cannot read ...` |
| 9 | `rustmusiclooper.exe test_corrupted.wav` | `Error: probe failed: ...` |
| 10 | `rustmusiclooper.exe test_empty.wav` | `Error: probe failed: ...` |

---

## 4. 解析結果の説明

### 4.1 ループ開始位置・終了位置の意味

- **`loop_start_sample` / `loop_start_seconds`**: ループの開始位置。この位置から再生を開始します。
- **`loop_end_sample` / `loop_end_seconds`**: ループの終了位置。この位置でループを終了し、`loop_start` に戻ります。
- 再生するループ区間は `[loop_start, loop_end)` です（`loop_end` は含まない）。

### 4.2 時間・サンプル位置の単位

| 項目 | 単位 | 備考 |
|---|---|---|
| `loop_start_sample` / `loop_end_sample` | サンプル数 | サンプリングレート依存（例: 48000 Hz では 48000サンプル = 1秒） |
| `loop_start_seconds` / `loop_end_seconds` | 秒 | `サンプル数 / サンプリングレート` |
| サンプリングレート | Hz | `meta:` 行の `rate` で確認（例: 48000 / 44100） |

- サンプル位置は**零点交差補正済み**です。`src/dsp/zero_cross.rs` が、STFTフレーム境界で確定した位置から、実際の波形のゼロ交差点（再生のクリックノイズを最小化）にずらします。
- したがって、`loop_start_sample` は必ずしも `HOP_LENGTH(512)` の倍数とは限りません。

### 4.3 スコア（score）の意味

- **範囲**: 0〜1（理論上1.0が完全一致）
- **算出方法**: ループの開始点と終了点の近傍（約12ビート分）で chroma ベクトルのコサイン類似度を計算し、lookahead（前方）と lookbehind（後方）の大きい方を採用（`src/analysis.rs: calculate_loop_score_f32`）。
- **読み方**:
  - **0.99以上**: ループ開始点と終了点の音響的特徴が非常に似ており、自然なループになる可能性が高い
  - **0.9〜0.99**: 比較的良好
  - **0.9以下**: ループ境界での不自然さが大きくなる可能性
- スコアは「ループの自然さ」の指標であり、**絶対的な正解**ではありません。実際の聴覚確認が最終判断です。

### 4.4 複数の候補が出力される場合の読み方

- 出力は**スコア降順**のJSON配列です。**先頭（index 0）が最良候補**です。
- 候補数は音源によって大きく異なります（例: 18個〜1100個以上）。
- 通常解析（pruning有効）では、候補100個以上のとき percentile 基準で絞り込まれます（`src/analysis.rs: prune_candidates`）。
- **候補の読み方**:
  - 先頭候補が最良ですが、その後もスコアが近い候補が多数あります。
  - 実際のループ長・位置の制約（`--min-loop-duration` 等）で絞るのが実用的です。
  - `--disable-pruning` を付けると絞り込み前の全候補が得られますが、スコアが近い類似候補が大量に混在します。

### 4.5 解析結果を利用する際の注意点

- **stdout はJSON配列のみ**です。`meta`（レート・総時間・候補数）は stderr に出力されます。JSONのみ取得したい場合は stderr をリダイレクトしてください。
- **サンプル位置と秒の換算はサンプリングレート依存**です。異なるレート（44100 / 48000）のファイルで同じ秒数でもサンプル数は異なります。
- **零点交差補正**により、サンプル位置は STFT フレーム境界（512の倍数）とずれる場合があります。再生タイミングが1〜2サンプルずれる程度なので、通常は問題ありません。
- **AAC（.m4a / .aac）のPCMは symphonia 由来**です。ffmpeg とのサンプル単位の一致は `src/audio.rs` のプリミングディelay除去により保たれていますが、コーデックのバージョン差で数サンプルずれる可能性は残ります。
- **ループ長はファイルの総長を超えません**（デフォルトでは `max_loop_duration` = トラック全長）。
- **候補が0件になる場合**: 音源に明確なループ構造がない、または `--min-loop-duration` 等の制約が厳しすぎる可能性があります（[6. トラブルシューティング](#6-トラブルシューティング) 参照）。

---

## 5. 開発・検証用コマンド

### 5.1 全テストの実行方法

```bat
cargo test --release
```

- 実行されるテスト:
  - `tests/ducc_fft_test.rs` — duccfft FFI バインディングのFFT正しさ検証（19件）
  - `tests/golden.rs` — PyMusicLooper 参照結果とのゴールデン比較（2件）
- **テスト音源の要件**:
  - `tests/golden.rs` は `C:\Users\atsug\rust_test_audio.m4a` を参照します。**ファイルが存在しない場合はテストがスキップ**されます（失敗にはなりません）。
  - `tests/golden_rust_test_audio.json` はリポジトリに同梱されています。
- 実行結果例（動作確認済み）:
  ```
  test result: ok. 19 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
  test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
  ```

### 5.2 個別テストの実行方法

```bat
:: テスト名でフィルタ
cargo test --release -- test名

:: 例: golden テストのみ
cargo test --release -- golden

:: 例: 特定のFFTテスト
cargo test --release -- c2c_f64_basic

:: 指定ファイルのテストだけ（統合テスト）
cargo test --release --test ducc_fft
cargo test --release --test golden
```

- `--release` を外すと debug ビルドのテストが実行されます（FFIコンパイルが遅くなるため、`--release` が推奨）。

### 5.3 Goldenテストの実行方法

```bat
cargo test --release --test golden
```

- **前提**: `C:\Users\atsug\rust_test_audio.m4a` が必要です。存在しない場合はスキップされます。
- **判定基準**（`tests/golden.rs`）:
  - `golden_top_score`: トップ候補のスコア差が `TOL_SCORE = 0.03` 以内
  - `golden_matching_pair`: ゴールデン側の候補と類似（サンプル差200万以内・スコア差0.2以内）な候補が存在する
- AAC（m4a）は symphonia と ffmpeg でデコードが異なるため、許容誤差が緩めです（コメント参照）。
- 48kHz WAV 音源は主要なアラインメント対象です。

### 5.4 特定音源を使った解析・比較方法

#### 単一音源の解析

```bat
target\release\rustmusiclooper.exe "パス\to\音声.m4a"
```

#### 全テスト音源のループ結果一括出力（`export_loop_pairs`）

```bat
cargo run --release --bin export_loop_pairs
```

- `C:\Projects\Rust\rustmusiclooper_testaudiofile` 内の `test_audio_*.{wav,mp3,m4a}` を全部処理し、各ファイルの `sr / pairs / top位置 / score / 処理時間` を標準出力に出力します。
- 出力例（動作確認済み）:
  ```
  Processing 28 files...
    armageddon_m4a     sr=48000 pairs= 399 top=(31.13s-107.93s) score=0.9982 n=399  [9.4s]
    armageddon_mp3     sr=48000 pairs= 404 top=(35.42s-112.21s) score=0.9982 n=404  [9.3s]
    armageddon_wav     sr=48000 pairs= 404 top=(35.42s-112.21s) score=0.9982 n=404  [9.0s]
    ...
  ```
- 同一音源の m4a / mp3 / wav 変換版で結果がほぼ一致することを確認できます（コーデック差による微小差あり）。

#### Python 参照との比較

リポジトリにはPython参照との比較用スクリプトが同梱されています（`src/bin/` 内のPython参照生成用、`scripts/` 内の比較スクリプト）。主なものは:

- `compare_loop_results.py` — ループ結果の比較
- `compare_bpm.py` — BPM推定値の比較
- `compare_chroma.py` — chroma 特徴量の比較
- `final_compare.py` / `final_report.py` — 総合比較・レポート

（これらのスクリプトは開発環境での検証用です。CLIの操作対象ではありません。）

### 5.5 診断用バイナリの用途と実行方法

`src/bin/` には開発・診断用の補助バイナリが多数あります。これらは**通常の利用者向けではなく、開発・デバッグ用**です。

#### 解析パイプラインの中間結果エクスポート系

| バイナリ | 用途 | 実行方法 |
|---|---|---|
| `export_loop_pairs` | 全テスト音源のループ結果一括出力 | `cargo run --release --bin export_loop_pairs` |
| `export_all` | STFT / mel / onset 等の全中間結果を `testaudiofile` にf32/f64バイナリで保存 | `cargo run --release --bin export_all` |
| `export_stages` | 解析ステージごとの中間結果エクスポート | `cargo run --release --bin export_stages` |
| `export_env` | onset envelope のエクスポート | `cargo run --release --bin export_env` |
| `export_ftgram` | フーリエ・グラモンのエクスポート | `cargo run --release --bin export_ftgram` |
| `export_plp_f32` | f32 PLP のエクスポート | `cargo run --release --bin export_plp_f32` |
| `export_playback` | 再生用マルチチャネルPCMのエクスポート | `cargo run --release --bin export_playback` |

#### 診断・比較系

| バイナリ | 用途 | 実行方法 |
|---|---|---|
| `diag_chroma_rs` | Rust側 chroma / power をエクスポートしてPythonと比較 | `cargo run --release --bin diag_chroma_rs <audio_path> <output_dir>` |
| `diag_rs_chroma` | 特定フレーム（0,1,2,100,500,1000）のchroma値を出力 | `cargo run --release --bin diag_rs_chroma <audio_path>` |
| `diag_rs_fb` | chromaフィルタバンク（sr=48000, n_fft=2048）を出力 | `cargo run --release --bin diag_rs_fb` |
| `diag_rs_stft` | 特定フレームのSTFT値を出力 | `cargo run --release --bin diag_rs_stft <audio_path>` |
| `diag_rs_score` | ループスコア計算の中間値を出力 | `cargo run --release --bin diag_rs_score <audio_path>` |
| `diag_rs_impression` | 印象的なフレームの診断出力 | `cargo run --release --bin diag_rs_impression <audio_path>` |
| `diag_dump_pcm` | 生PCM（f32 LE, インターリーブ）をダンプしてデコーダ比較 | `cargo run --release --bin diag_dump_pcm <audio_path> <out_prefix>` |
| `diag3` | 中間ステージ診断 | `cargo run --release --bin diag3` |
| `compare_python_fft` | Python FFT参照との比較 | `cargo run --release --bin compare_python_fft` |

#### ベンチマーク系

| バイナリ | 用途 | 実行方法 |
|---|---|---|
| `bench_all` | 全テスト音源の解析時間・ピークメモリ計測 | `cargo run --release --bin bench_all` |
| `bench_fft` | duccfft vs rustfft のFFTベンチ | `cargo run --release --bin bench_fft` |
| `bench_multi` | マルチスレッドFFTベンチ | `cargo run --release --bin bench_multi` |
| `mobile_bench` | モバイルシナリオ（各種長さ）の解析時間・ピークメモリ | `cargo run --release --bin mobile_bench` |
| `test_stability` | glinted.wav を50反復し安定性確認 | `cargo run --release --bin test_stability` |

#### エラー・安定性テスト系

| バイナリ | 用途 | 実行方法 |
|---|---|---|
| `test_errors` | 空・破損・存在しないファイルのロードエラー確認 | `cargo run --release --bin test_errors` |
| `test_tuning_rs` | Rust vs Python のチューニング推定比較 | `cargo run --release --bin test_tuning_rs <audio_path>` |

> **注意**: 多くのbinは `C:\Projects\Rust\rustmusiclooper_testaudiofile` をハードコードした出力先・入力先を使用しています。自分の環境で実行する場合は、`src/bin/*.rs` の `const OUT` / `const AUDIO_DIR` を編集する必要があります。

### 5.6 デバッグ時に役立つコマンド

```bat
:: 1. 診断情報を出力してビート検出・候補生成を確認
target\release\rustmusiclooper.exe --debug "path\to\file.m4a" 2>&1 1>$null

:: 2. 全候補（pruning無効）でループ領域の広がりを見る
target\release\rustmusiclooper.exe --disable-pruning "path\to\file.m4a"

:: 3. ループ領域を推定位置に絞って高速化・確認
target\release\rustmusiclooper.exe --approx-loop-start 30 --approx-loop-end 80 "path\to\file.m4a"

:: 4. 最小ループ長で候補を絞り、現実的なループ長に絞る
target\release\rustmusiclooper.exe --min-loop-duration 30 --max-loop-duration 120 "path\to\file.m4a"

:: 5. 全テスト実行（変更後の回帰確認）
cargo test --release

:: 6. 特定音源の全テスト音源一括比較
cargo run --release --bin export_loop_pairs
```

---

## 6. トラブルシューティング

### 6.1 ビルドに失敗した場合

**症状**: `error: MSVC vcvars64.bat not found. Install Visual Studio with C++ workload.`

**原因**: `vendor/duccfft`（C++ FFTライブラリ）をコンパイルするのに C++ コンパイラが見つからない。

**対処**:
1. Visual Studio（2019 / 2022 / 18）に「C++ でデスクトップ開発」workload をインストールする。
2. `vcvars64.bat` が以下のいずれかに存在することを確認:
   - `C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat`
   - `C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat`
3. 異なるパスの場合は `build.rs` の `vcvars_candidates` 配列に追加する。

**他のビルドエラー**:
- `vendor/duccfft` のコンパイルに失敗: VC++ バージョンと `/arch:AVX` の互換性を確認。旧VC++ では `/arch:AVX` を外す。
- crate 取得に失敗: ネットワーク / プロキシ設定を確認。

### 6.2 音声ファイルを読み込めない場合

**症状**: `Error: cannot read <path>: <OSエラー>`

**原因**: ファイルが存在しない、またはアクセス権がない。

**対処**:
- パスを確認（スペース・特殊文字はクォートで囲む）。
- ファイルが読み取り可能か確認。
- 相対パスの場合はカレントディレクトリが正しいか確認。

**症状**: `Error: probe failed: unsupported feature: core (probe): no suitable format reader found`

**原因**: 対応していないフォーマット、または破損ファイル、空ファイル。

**対処**:
- 対応形式は **m4a / mp4 / aac / mp3 / wav** のみ（[3.3](#33-音声ファイルを指定して解析する) 参照）。
- FLAC / OGG / WMA / 無音ファイルは非対応です。
- 破損ファイル（ヘッダ不正）は読み込めません。
- 空ファイル（0バイト）も読み込めません。

**症状**: `Error: no audio samples decoded`

**原因**: ファイルはデコードできたがサンプルが0（音声が空）。

**対処**: 音源が正常か確認。

### 6.3 対応形式・サンプルレートに関する問題

- **対応形式**: m4a / mp4 / aac / mp3 / wav のみ。FLAC / OGG / WMA は非対応です。変換が必要なら ffmpeg で wav / mp3 に変換してください。
- **サンプルレート**: ファイルのレート（44100 / 48000 等）のまま解析されます。内部リサンプルは行われません。特定のレートが必要なら、事前に変換してください。
- **マルチチャネル**: ステレオ等のマルチチャネルは、解析用にチャネル平均でモノ化されます（`src/audio.rs`）。再生用PCMはオリジナルのマルチチャネルのまま保持されます。

### 6.4 解析結果が期待と異なる場合

- **候補が0件（空配列 `[]`）**:
  - 音源に明確なループ構造がない可能性があります。
  - `--min-loop-duration` / `--max-loop-duration` の制約が厳しすぎる可能性があります。制約を緩めて再試行。
  - `--brute-force` を付けて全フレーム走査で確認（候補が出るはず）。
  - `--debug` でビート検出・候補生成の中間値を確認。

- **ループ位置がずれている**:
  - AAC（.m4a / .aac）は symphonia と ffmpeg でデコードが数サンプルずれる可能性があります。wav を使えば一致します。
  - サンプリングレートの換算ミス（`サンプル数 / レート` で秒に換算）がないか確認。

- **スコアが低い（0.9未満）**:
  - 音源に明確なループがない、またはループ境界が不自然です。
  - 上位候補だけでなく、複数候補を聴覚で確認してください。
  - `--min-loop-duration` / `--max-loop-duration` で現実的なループ長に絞ると、スコアの高い候補が前面に出やすくなります。

- **処理時間が長い**:
  - 長いトラック・高音質（48kHz）ほど遅いです。
  - `--approx-loop-start` / `--approx-loop-end` でループ領域を絞ると大幅に高速化。
  - `--brute-force` は避ける（数十倍〜百倍の時間）。

### 6.5 Windowsのパスや実行環境に関する問題

- **パスにスペース / `&` / `+` がある**: ダブルクォートで囲む（[3.6](#36-windowsでのパス指定例) 参照）。
- **PowerShell で JSON を受け取れない**: stderr の `meta:` が混入しないよう `2>$null` を付け、`ConvertFrom-Json` でパースする。
  ```powershell
  target\release\rustmusiclooper.exe "file.m4a" 2>$null | ConvertFrom-Json
  ```
- **バイナリが見つからない**: `target\release\`（または `target\debug\`）に存在するか確認。`cargo build --release` で再ビルド。
- **エンコーディング**: 標準出力のJSONはUTF-8です。PowerShell の表示エンコーディングで文字化けする場合は、`[Console]::OutputEncoding = [Text.Encoding]::UTF8` を設定。

---

## 7. CLIと解析エンジンの処理範囲

CLI（`src/main.rs`）と解析エンジン（`src/lib.rs` + `src/analysis.rs`）の役割分担は以下の通りです。

### CLIが担当すること（`src/main.rs`）

- 引数のパース（`clap`）: パス・各オプションの受け取り
- `Params` 構造体の構築
- `detect_loop_points(path, params)` の呼び出し
- 結果の出力:
  - stdout: `pairs` のJSON配列（`meta` なし）
  - stderr: `meta:` 行
- エラー処理（`anyhow::Result` の propagation）

### 解析エンジンが担当すること（`src/lib.rs` / `src/analysis.rs`）

- 音声デコード（`src/audio.rs`, symphonia使用）:
  - ファイル読込 → デコード → AACプリミングディレイ除去 → モノ化 → 正規化 → サイレンストリム
- ループ検出パイプライン（`src/analysis.rs: find_loop_pairs`）:
  1. STFT（`N_FFT=2048`, `HOP_LENGTH=512`）
  2. 電力スペクトラム
  3. チューニング推定 → chroma（f32パイプライン, `sr=22050` 固定）
  4. 知覚加重電力（A重み付き）→ メルスペクトrogram
  5. onset envelope → BPM推定 → ビート追跡（DP + PLP）
  6. ループ候補生成（chroma + 電力dB の条件フィルタ）
  7. 候補pruning（100個以上のとき）
  8. スコアリング（lookahead/lookbehind のchroma類似度）
  9. 長さによる優先度付け（`prioritize_duration`）
  10. 零点交差補正（`nearest_zero_crossing`）→ サンプル位置 / 秒 の確定
- `AnalysisOutput`（`meta` + `pairs`）の返却

### 境界

- CLIは**解析ロジックを一切含みません**。引数パースと入出力のみです。
- 解析エンジンは `detect_loop_points` / `detect_loop_points_from_bytes` の2つのpublic関数で利用できます（`src/lib.rs`）。FFI（`rustmusiclooper_analyze` / `rustmusiclooper_free_string`）もエンジンに直接接続されています。
- CLIのオプションはすべて `Params` 構造体のフィールドに対応しています（`src/analysis.rs: Params`）。
