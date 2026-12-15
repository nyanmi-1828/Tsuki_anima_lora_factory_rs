[English](README.md) | [日本語](README.ja.md)

# tsuki-anima-rs

**`tsuki-anima-rs`** は、**Anima 2B DiT**（`28 blocks`, `dim=2048`, `mlp_dim=8192`, `16 heads`, `ctx_dim=1024`）向けの **純 Rust + カスタム CUDA C++ LoRA 学習エンジン** です。**Python / PyTorch / C ランタイム依存ゼロ**、かつ **量子化ゼロ（精度劣化なし）** で動作します。

ストリーミング Safetensors I/O、画像前処理、純 Rust トークナイザ、Wan2.1 / Qwen-Image 3D 因果畳み込み VAE エンコード、Qwen3-0.6B + 6 層 LLMAdapter テキストエンコード、Canary Null-Space (`U0`) 保護、チェックポイント付き DiT 逆伝播、閉形式 Woodbury / Reduced-Rank Ridge (RRR) ソルバ、ComfyUI 互換 BF16 Safetensors LoRA 出力（`280` ペア / `840` テンソル）までを単一バイナリで完結させます。

---

## 主な特徴とアーキテクチャ

### 1. ランタイム依存ゼロの純 Rust 構成
- **単一バイナリ + CUDA Toolkit のみ**: Rust 側の直接依存は純 Rust の `image = "0.25"`（PNG/JPEG/WebP デコードと Lanczos3 リサイズ、推移的依存を含め計 `22` クレートすべてパーミッシブライセンス）のみ。Python、PyTorch、libtorch、C++ 製 SentencePiece 等は一切不要です。
- **低メモリ・ストリーミング I/O**（`src/safetensors.rs`）: ファイル全体の `mmap` / 一括展開を行わないストリーミング Safetensors リーダ＆アトミックライタを自前実装。
- **内蔵エンコーダ＆トークナイザ**:
  - `src/vae.rs`: Wan2.1 / Qwen-Image 3D Causal Conv VAE エンコーダ（静止画 `T = 1` 高速パス）。
  - `src/tokenizer_qwen.rs` / `src/tokenizer_t5.rs`: 純 Rust Qwen2.5/Qwen3 byte-level BPE および T5 SentencePiece Unigram トークナイザ。
  - `src/qwen3.rs` / `src/llm_adapter.rs`: 純 Rust + CUDA 実装の Qwen3-0.6B および 6 層 LLMAdapter。

### 2. 量子化なしの学習パイプライン
すべての高速化は **ビット完全一致（bit-exact）** または **CPU `f64` 同等精度** を維持して実装されています（ベース重み・活性は BF16、LoRA 重み・勾配・オプティマイザ状態は FP32、線形代数は FP64）：
- **Character モード（`--mode character`）**:
  - **Phase A（`src/phase_a.rs`）**: FFN 凍結・Attention のみのチェックポイント逆伝播（`AdamW`）、3 バケット Canary Null-Space (`U0`) 行空間射影（`src/canary.rs`）、Velocity アンカー正則化。
  - **Phase B（`src/phase_b.rs`）**: 低ノイズ領域の MLP 精密化（`YunagiNorMuon` / `AdamW`、Woodbury ウォームスタート対応）と Velocity Drift Ray Line Search（`src/line_search.rs`）。
- **Style モード（`--mode style`）**:
  - $O(1)$-VRAM Woodbury / Reduced-Rank Ridge (RRR) 閉形式ソルバ（`src/woodbury.rs`）＋ Equal-Drift NNQP 深さ別ブロック予算配分（`src/depth_budget.rs`）＋ Velocity Drift Ray Line Search（＋任意で精密化）。
- **分散低減タイムステップサンプリング（`src/timestep_sampler.rs`）**: `RayFlow` / `logit_normal` 重点サンプリングおよび GPU カウンタベース `SplitMix64` Rectified Flow ノイズ・ターゲット直接生成。

### 3. カスタム CUDA カーネル＆メモリ設計（`kernels/tsuki_cuda.cu`）
- **手書き SM 8.0+ Tensor Core FlashAttention-2**: Forward / Backward 双方を実装し、形状ごとの CUDA Event オートチューン（`TSUKI_FA2_BWD_MODE=auto` で 2-kernel `b64`/`b128`/`b32q64` と 1-kernel を実測選択）に対応。
- **ハードウェア適応型 VRAM 管理（`src/dit/workspace.rs`, `src/vram.rs`）**:
  - `--grad-ckpt <full|mlp|none|auto>` は実行時に `cudaMemGetInfo`（`dev.mem_info()`）から空き VRAM を照会し、`--vram-reserve-mb`（既定 `1536` MiB）を差し引いて自動構成するため、8 GB GPU（RTX 4060 等）から 22+ GB GPU（L4 等）まで単一バイナリで適応します。
  - 256B アライン静的 `VramArena`、キャパシティ再利用型 `LoraHCache`、空き VRAM 予算連動型 `MlpH1Cache` により、アスペクト比バケット切替（`cap_l`, `cap_ctx_len`）時も `cudaFree` / `cudaMalloc` なしでバッファを再利用します。
- **融合＆バッチ化 GPU 演算**:
  - ベース SA QKV 融合 GEMM（`TSUKI_BASE_QKV_FUSED=1`）、LoRA down 行列パック（`TSUKI_LORA_PACKED=1`）。
  - GPU 直接 RF ノイズ生成カーネル（`k_rf_noisy_splitmix64_bf16_f32`）とマルチテンソルバッチ化カーネル（`k_zero_f32_batch`, `k_sum_sq_f32_batch`, `k_adamw_step_fused_batch_f32`, `k_copy_bf16_batch`）。

---

## ベンチマーク実測（Google Colab L4, `sm_89`, 22 GiB, 72W TDP）

計測条件: `--mode character --rank 32 --alpha 32 --phase-a-steps 260 --phase-a-grad-accum 2 --phase-b-refine-steps 45 --seed 2026 --grad-ckpt auto --profile`（キャッシュ済み学習画像 14 枚、Canary 32 枚）

| バージョン | 合計時間 | ピーク VRAM | Final Canary Drift | 平均 GPU 使用率 | 平均 SM クロック / 電力 | 変更点・実測メモ |
|---|---:|---:|---:|---:|---:|---|
| **v6** | `752.825 s` | `11,492 MiB` | `0.018786` | — | — | 選択的 checkpointing ベースライン |
| **v8** | `686.618 s` | `14,236 MiB` | `0.018604` | `95.7%` | `1183.5 MHz` / `70.6 W` | FullFat ckpt、ベース SA QKV 融合、LoRA パック、`LoraHCache`、FA2 オートチューン |
| **v9** | `689.886 s` | `16,028 MiB` | `0.018604` | **`98.2%`** | `1156.7 MHz` / **`71.5 W`** | + `MlpH1Cache`（Phase B `Gelu`: `84 → 56 calls/pass`, `-28.4%`）、GPU `SplitMix64` RF、バッチ化カーネル、バケットキャッシュ再利用（ホスト隙間 `-7.38 s`） |

> [!NOTE]
> **v9** ではホスト側オーバーヘッド削減により GPU 使用率が `95.7%` → **`98.2%`** まで張り付いた結果、平均電力が L4 の **72 W TDP 上限** 近傍（`71.5 W`）に達し、平均 SM クロックが `2.26%` 低下（`1183.5 → 1156.7 MHz`）したため壁時計時間は横ばいとなりました（`final_canary_drift = 0.018604` は完全一致）。L4 ではすでに電力・演算律速に達しており、残ボトルネックの約 74.5% は **`BaseGemm` (~43.5%)** と **`Fa2Bwd` (~31.0%)** です。

---

## 動作要件とビルド

### 必要環境
- **NVIDIA GPU**: Compute Capability **>= SM 8.0**（Ampere / Ada / Hopper / Blackwell — FlashAttention-2 の `mma.sync` / `cp.async` 命令が必須）。
- **CUDA Toolkit**: `nvcc`, `cudart`, `cublas`, `cublasLt`（Linux CUDA 13.0 および Windows CUDA Toolkit で動作確認）。
- **Rust**: Stable Rust（2021 edition）。
- **Windows 環境**: MSVC Build Tools（VS 2022 / VS 18 の `cl.exe` + `lib.exe` + Windows 10 SDK、`build.rs` が自動検出）。

### ビルド手順
```bash
# 対象 GPU アーキテクチャを指定してリリースビルド（例: RTX 4060 / L4 は sm_89、RTX 3090 は sm_86、A100 は sm_80）
TSUKI_CUDA_ARCH=sm_89 cargo build --release
```
- `TSUKI_CUDA_ARCH` 未指定時、`build.rs` は `x86_64` で `sm_80,sm_86,sm_89`、`aarch64` で `sm_121` を既定値とします。

動作確認：
```bash
./target/release/tsuki-anima-rs probe
./target/release/tsuki-anima-rs selftest
```

---

## CLI の使い方

### サブコマンド一覧
- `probe` — CUDA デバイス、SM 数、BF16/FP8 対応、VRAM 容量を確認。
- `selftest` — CUDA カーネル、cuBLAS/cuBLASLt GEMM、BF16 キャスト、Safetensors、NaN 保持などの自己診断を実行。
- `inspect` — `.safetensors` ファイル内のテンソル名・dtype・shape を表示。
- `precompute` — 学習画像（VAE）とキャプション（Qwen3 + LLMAdapter）を事前エンコードして `.safetensors` キャッシュを生成（Canary 生成にも対応）。
- `train` — Anima DiT LoRA を学習（`--mode style|character`）し、ComfyUI 互換 `.safetensors` を出力。
- `encode-text` / `encode-image` / `dit-forward` / `dit-gradcheck` / `m32-parity` — 単体検証・パリティ確認用サブコマンド。

### 実行例
```bash
# 1. データセット＆Canary の事前エンコード
./target/release/tsuki-anima-rs precompute \
  --images-dir ./dataset_raw \
  --out-dir ./dataset_cache \
  --canary-out-dir ./canary_cache \
  --vae ./models/vae.safetensors \
  --qwen3 ./models/qwen3.safetensors \
  --dit ./models/anima_dit.safetensors \
  --qwen-tok-dir ./tokenizers/qwen \
  --t5-tok ./tokenizers/t5/spiece.model

# 2. 動的 activation checkpointing 付きで character LoRA を学習
./target/release/tsuki-anima-rs train \
  --dit ./models/anima_dit.safetensors \
  --cache-dir ./dataset_cache \
  --canary-dir ./canary_cache \
  --out ./out/my_anima_lora.safetensors \
  --report-json ./out/train_report.json \
  --mode character \
  --rank 32 --alpha 32 \
  --phase-a-steps 260 --phase-a-grad-accum 2 \
  --phase-b-refine-steps 45 \
  --grad-ckpt auto --vram-reserve-mb 1536
```
全オプションは `tsuki-anima-rs train --help` / `tsuki-anima-rs precompute --help` で確認できます。

### 環境変数

| 環境変数 | 既定値 | 説明 |
|---|---|---|
| `TSUKI_CUDA_ARCH` | `sm_80,sm_86,sm_89`（`aarch64` は `sm_121`） | ビルド対象の SM アーキテクチャ（カンマ区切り）。 |
| `TSUKI_BASE_QKV_FUSED` | `1` (`true`) | ベース SA Q/K/V 射影の 1 GEMM 融合を有効化。 |
| `TSUKI_LORA_PACKED` | `1` (`true`) | SA QKV / CA KV LoRA down 射影のパック化を有効化。 |
| `TSUKI_LORA_H_CACHE` | `1` (`true`) | LoRA 中間活性 `h` を forward/backward 間でキャッシュ。 |
| `TSUKI_MLP_H1_CACHE` | `1` (`true`) | 空き VRAM 予算内で Phase B の `gelu(z1)` (`h1`) をキャッシュ。 |
| `TSUKI_FULL_CACHE_SLIM` | `0` (`false`) | `--grad-ckpt auto` で `FullFat` (`0`) とスリム版 (`1`) を切替。 |
| `TSUKI_FA2_BWD_MODE` | `auto` | FA2 backward モード：`auto`, `1kernel`, `2kernel` / `b64`, `b128`, `b32q64`, `b64_b128`, `b128_b64`, `b32q64_b128`。 |
| `TSUKI_GEMM_BACKEND` | `cublas` | GEMM バックエンド（`cublas`, `lt` / `lt_autotune`, `lt_heuristic`）。 |
| `TSUKI_PROFILE` | `0` | CUDA Event プロファイラ有効化（`1`/`true`、`--profile` でも有効）。 |
| `TSUKI_CUDA_SYNC` | `0` | 全 CUDA 呼び出し後に同期してデバッグ（`1`/`true`）。 |

---

## テストとメモリ安全性検証

```bash
# リリース版単体テスト全実行（sm_89 実機確認: 87 passed, 0 failed, 2 ignored）
TSUKI_CUDA_ARCH=sm_89 cargo test --release

# lib 側テストバイナリに対する compute-sanitizer memcheck（bin 側バイナリではない点に注意）
compute-sanitizer --tool memcheck target/release/deps/tsuki_anima_rs-<lib_hash>.exe \
  dit::tests::test_h_caches_reuse_vram_across_bucket_reconfigure --exact --nocapture
```
> [!TIP]
> `Cargo.toml` には `[lib] tsuki_anima_rs` と `[[bin]] tsuki-anima-rs` の両方があるため、`compute-sanitizer` には `cargo test` 出力の `Running unittests src/lib.rs (...)` 側の実行ファイルを指定してください。

---

## ライセンス・依存クレート・権利表記

- **本プロジェクトのライセンス**: **MIT License**（[LICENSE](LICENSE) を参照）。
- **Rust 依存クレート**: `Cargo.lock` 内の全 22 クレート（直接依存 `image 0.25` および純 Rust 推移的依存）はすべてパーミッシブライセンス（`MIT`, `Apache-2.0`, `BSD-3-Clause`, `Zlib`, `0BSD`, `Unlicense`）であり、コピーレフト系依存は含みません。
- **NVIDIA CUDA Toolkit**: 本リポジトリは独自の CUDA C++ カーネル（`kernels/tsuki_cuda.cu`）を含み、ビルド時にユーザー環境の `cudart` / `cublas` / `cublasLt` へ動的リンクします。NVIDIA のバイナリやヘッダは再配布していないため、利用者は NVIDIA CUDA Toolkit EULA に従って利用してください。
- **モデル重み・トークナイザ**: 本リポジトリにはモデルの重みファイルやトークナイザファイルは同梱されません。Anima DiT、Qwen3、Wan2.1 VAE 等の各モデルは元の配布元のライセンスに従って各自ご用意ください。
- **互換性**: ComfyUI の Anima LoRA Safetensors 形式と互換性を持つ独立したクリーンルーム Rust/CUDA 実装です。
