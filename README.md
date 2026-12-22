# rustmusiclooper

PyMusicLooperのループポイント検出をRustで再実装したプロジェクトです。
音声ファイル（m4a / mp3 / wav）を解析し、自然なループ開始・終了位置をスコア付きで検出します。

## 主な機能

- 音源からループ候補をスコア降順で検出（chroma類似度ベース）
- AAC / MP3 / WAV のデコード（symphonia）
- FFT は duccfft（SIMD対応）
- ビート検出（DP + PLP）と零点交差補正
- PyMusicLooper 参照とのサンプル単位の一致（25/25音源で検証済み）

## クイックスタート

```bat
:: ビルド（C++コンパイラが必要です）
cargo build --release

:: 音声ファイルを解析
target\release\rustmusiclooper.exe "path\to\music.m4a"
```

stdout にループ候補のJSON配列（スコア降順）が出力され、stderr にメタ情報が出力されます。

## ドキュメント

| ドキュメント | 内容 |
|---|---|
| [CLI操作ガイド](docs/CLI_GUIDE.md) | CLIの使い方（ビルド・解析・オプション・開発・トラブルシューティング） |
| [性能比較レポート](docs/PERFORMANCE_COMPARISON.md) | Python版との速度比較・Mel/STFT最適化結果（25音源、2.06x高速化） |
| [Mobile Flutter Integration Design](docs/MOBILE_INTEGRATION.md) | Flutter / iOS / Android 連携設計 |

- **CLIを利用する**: [`docs/CLI_GUIDE.md`](docs/CLI_GUIDE.md) を参照してください。
- **Flutter / モバイル連携**: `rustmusiclooper-ffi` プロジェクト（別リポジトリ）および `docs/MOBILE_INTEGRATION.md` を参照してください。

## 出力例

```json
[
  {"loop_start_sample":1642415,"loop_end_sample":3890219,"loop_start_seconds":34.217,"loop_end_seconds":81.046,"score":0.9981},
  {"loop_start_sample":1036618,"loop_end_sample":3284420,"loop_start_seconds":21.596,"loop_end_seconds":68.425,"score":0.9980}
]
```

stderr:
```
meta: rate=48000 ch=2 total_samples=4496384 total_duration=93.675 trim_offset=0 n_pairs=637
```

## 必要環境

- Rust (stable, edition 2024)
- C++ コンパイラ（`vendor/duccfft` のビルド用。Windows では Visual Studio の C++ workload）

詳細は [CLI操作ガイド](docs/CLI_GUIDE.md) の [2. 実行環境・ビルド方法](docs/CLI_GUIDE.md#2-実行環境ビルド方法) を参照。

## ライセンス

MIT
