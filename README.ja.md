[English](README.md) | [日本語](README.ja.md)

# Tsuki Anima LoRA Factory (`tsuki-anima-rs`) — `v0.2.1`

**Anima 2B DiT** 向けの、**Python・PyTorch・仮想環境（venv）不要**、かつ **量子化なし** で動く純 Rust + CUDA 製 LoRA 学習ツールです。

画像・キャプション・ベースモデルを用意するだけで、画像リサイズ、テキストエンコード、LoRA 学習、**ComfyUI でそのまま使える `.safetensors` 出力** までを単一の実行ファイルで完結できます。

- **環境構築がラク**: 直接の Rust 依存は純 Rust の `image` クレート 1 つだけ。Python や PyTorch の依存地獄は一切ありません（必要なのは NVIDIA CUDA Toolkit のみ）。
- **画質を落とさない（量子化ゼロ）**: ベース重み・活性は BF16、LoRA 重み・勾配・オプティマイザ状態は FP32、線形代数は FP64 で計算します。
- **8 GB 〜 24+ GB GPU に自動適応**: `--grad-ckpt auto` が実行時の空き VRAM を調べてキャッシュ量を自動調整するため、RTX 4060 (8 GB) でも L4 (22 GB) でも同じバイナリで動きます。
- **ベースモデルの破壊を防止**: Canary Null-Space (`U0`) 保護と Velocity-Drift ラインサーチにより、元の画風や構図能力を守りながら学習できます。

---

## 学習モードの選び方

| モード | 向いている用途 | 仕組み（ざっくり解説） |
|---|---|---|
| `--mode character` | キャラクター・衣装・特定モチーフ | `U0` 射影でベース知識を保護しつつ Attention 層を逆伝播で学習し、低ノイズ領域で MLP 層を追加調整します。 |
| `--mode style` | 画風・塗り・ライティング・雰囲気 | 閉形式の Woodbury / Reduced-Rank Ridge ソルバ＋深さ別予算配分＋ラインサーチで高速にスタイルを抽出します（追加調整も可）。 |

---

## 動作要件と事前に用意するもの

### システム要件
- **GPU**: Compute Capability **SM 8.0 以上** の NVIDIA GPU（RTX 30 / 40 / 50 シリーズ、L4、A100、H100 — FlashAttention-2 の Tensor Core 命令に必須）。
- **CUDA Toolkit**: `nvcc`, `cudart`, `cublas`, `cublasLt`（Linux CUDA 13.0 および Windows CUDA Toolkit で動作確認済み）。
- **Rust**: Stable Rust（2021 edition）。
- **Windows のみ**: Visual Studio / MSVC Build Tools（`cl.exe`, `lib.exe`, Windows 10 SDK。`build.rs` が自動検出します）。

### 各自で用意するモデル・トークナイザファイル
このリポジトリにはモデル本体は同梱されていません。以下を手元に用意してください：
1. **Anima 2B DiT**（`.safetensors`）
2. **Wan2.1 / Qwen-Image VAE**（`.safetensors`）
3. **Qwen3-0.6B テキストエンコーダ**（`.safetensors`）
4. **Qwen トークナイザのフォルダ**（中に `vocab.json` と `merges.txt` が入っているもの）
5. **T5 トークナイザファイル**（HuggingFace 形式の `tokenizer.json`）

---

## クイックスタート

### Step 1: クローンとビルド

```bash
git clone https://github.com/nyanmi-1828/Tsuki_anima_lora_factory_rs.git
cd Tsuki_anima_lora_factory_rs
```

お使いの GPU に合わせて `TSUKI_CUDA_ARCH` を指定してビルドします（未指定時は `x86_64` で `sm_80,sm_86,sm_89`、`aarch64` で `sm_121` 向けになります）：

| GPU の例 | `TSUKI_CUDA_ARCH` |
|---|---|
| A100 | `sm_80` |
| RTX 3060 / 3080 / 3090 | `sm_86` |
| RTX 4060 / 4070 / 4090 / NVIDIA L4 | `sm_89` |

```bash
TSUKI_CUDA_ARCH=sm_89 cargo build --release
```

ビルドできたら、GPU 認識とカーネル動作を自己診断で確認します：

```bash
./target/release/tsuki-anima-rs probe
./target/release/tsuki-anima-rs selftest
```

### Step 2: 学習データフォルダを用意する

学習用画像（`.png` / `.jpg` / `.jpeg` / `.webp`）と、同じファイル名・拡張子 `.txt` のキャプションファイルを 1 つのフォルダに並べます：

```text
dataset_raw/
├── sample_01.png
├── sample_01.txt
├── sample_02.jpg
├── sample_02.txt
└── ...
```

### Step 3: 事前エンコード（キャッシュ作成）

画像（VAE）とキャプション（Qwen3 + LLMAdapter）を最初にまとめてエンコードし、高速な `.safetensors` キャッシュとベース破壊監視用の Canary セットを作成します：

```bash
./target/release/tsuki-anima-rs precompute \
  --images-dir ./dataset_raw \
  --out-dir ./dataset_cache \
  --canary-out-dir ./canary_cache \
  --vae ./models/vae.safetensors \
  --qwen3 ./models/qwen3.safetensors \
  --dit ./models/anima_dit.safetensors \
  --qwen-tok-dir ./tokenizers/qwen \
  --t5-tok ./tokenizers/t5/tokenizer.json
```

### Step 4: LoRA を学習する

**キャラクター学習の例：**

```bash
./target/release/tsuki-anima-rs train \
  --dit ./models/anima_dit.safetensors \
  --cache-dir ./dataset_cache \
  --canary-dir ./canary_cache \
  --out ./out/my_character_lora.safetensors \
  --report-json ./out/train_report.json \
  --mode character \
  --rank 32 --alpha 32 \
  --phase-a-steps 260 --phase-a-grad-accum 2 \
  --phase-b-refine-steps 45 \
  --grad-ckpt auto --vram-reserve-mb 1536
```

**スタイル（画風）学習の例：**

```bash
./target/release/tsuki-anima-rs train \
  --dit ./models/anima_dit.safetensors \
  --cache-dir ./dataset_cache \
  --canary-dir ./canary_cache \
  --out ./out/my_style_lora.safetensors \
  --report-json ./out/train_report.json \
  --mode style \
  --rank 32 --alpha 32 \
  --grad-ckpt auto --vram-reserve-mb 1536
```

### Step 5: ComfyUI で使う

出力された `./out/my_character_lora.safetensors`（`280` ペア / `840` BF16 テンソル）を ComfyUI の `models/loras/` フォルダに入れれば、通常の LoRA ローダーノードからそのまま読み込めます。

---

## VRAM 調整と `v0.2.1` 実測パフォーマンス

### GPU メモリに合わせた調整
- `--grad-ckpt auto`（推奨）は実行時に `cudaMemGetInfo` で空き VRAM を取得し、`--vram-reserve-mb`（既定 `1536` MiB）を残した範囲で活性キャッシュを自動確保します。
- 手動で `full`（最小 VRAM）、`mlp`（MLP のみキャッシュ）、`none`（全 28 ブロックキャッシュ）や `--grad-ckpt-keep-blocks <N>`（キャッシュするブロック数上限）を指定することも可能です。

### `v0.2.1` 実測ベンチマーク（NVIDIA L4, `sm_89`, 22 GiB, 72W TDP）
計測条件: `--mode character`（`rank=32`, `alpha=32`, Phase A `260` steps × `grad_accum=2`, Phase B refine `45` steps, 学習画像 `14` 枚, Canary `32` 枚, `--grad-ckpt auto`）

| 計測項目 | `v0.1.0` 実測値 | `v0.2.0` 実測値 | `v0.2.1` 実測値 |
|---|---:|---:|---:|
| **合計実行時間** | `689.886 s`（約 11.5 分） | `660.690 s`（約 11.0 分） | **`653.309 s`**（約 10.9 分 / `v0.1.0` 比 **-36.6 s**・`v0.2.0` 比 **-7.4 s**） |
| **ピーク VRAM** | `16,028 MiB` | `16,030 MiB` | `16,030 MiB` |
| **Final Canary Drift** | `0.018604` | `0.019182` | `0.019112` |
| **平均 GPU 使用率** | `98.2%` | `96.8%` | `96.5%` |
| **平均消費電力 / SM クロック** | `71.5 W` / `1156.7 MHz` | `70.4 W` / `1223.4 MHz` | `69.7 W`（72W TDP 上限） / `1228.3 MHz` |

---

## 技術詳細（開発者向け）

<details>
<summary>アーキテクチャと学習アルゴリズム</summary>

- **対象モデル**: Anima 2B DiT（`28` blocks, `DIT_DIM=2048`, `DIT_MLP_DIM=8192`, `16` heads, `DIT_CTX_DIM=1024`）。出力 LoRA は `280` ペア（28 ブロック × 10 線形層: Self Q/K/V/Out, Cross Q/K/V/Out, MLP FC1/FC2）= `840` 個の ComfyUI 互換 BF16 テンソル。
- **モジュール構成 (`src/`)**:
  - `src/safetensors.rs`: ファイル全体の `mmap`/一括展開を行わないストリーミング Safetensors リーダ＆アトミックライタ。
  - `src/vae.rs`: Wan2.1 / Qwen-Image 3D 因果畳み込み VAE エンコーダ（静止画 `T = 1` 高速パス）。
  - `src/tokenizer_qwen.rs` / `src/tokenizer_t5.rs`: 純 Rust Qwen2.5/Qwen3 byte-level BPE（`vocab.json` + `merges.txt`）および T5 SentencePiece Unigram（`tokenizer.json`）トークナイザ。
  - `src/qwen3.rs` / `src/llm_adapter.rs`: 純 Rust + CUDA 実装の Qwen3-0.6B および 6 層 LLMAdapter。
  - `src/dit/` (`mod.rs`, `lora_ops.rs`, `workspace.rs`, `tests.rs`): 28 ブロック Anima DiT の Forward & チェックポイント付き Backward エンジン。
  - `src/canary.rs`: FP64 精度の 3 バケット Canary Null-Space (`U0`) 抽出・統合。
  - `src/phase_a.rs` / `src/phase_b.rs`: Attention のみチェックポイント学習（`AdamW` / `YunagiNorMuon`＋`U0` 行空間射影）と低ノイズ MLP 精密化。
  - `src/woodbury.rs`, `src/depth_budget.rs`, `src/line_search.rs`: $O(1)$-VRAM Woodbury / Reduced-Rank Ridge ソルバ、Equal-Drift NNQP 深さ別予算配分、Velocity Drift Ray Line Search。
  - `src/timestep_sampler.rs`: `RayFlow` / `logit_normal` 分散低減タイムステップサンプリングとカウンタベース `SplitMix64`。
  - `src/vram.rs`: RAII GPU バッファ（`GpuBuf`）と 256B アライン静的 `VramArena`。

</details>

<details>
<summary>カスタム CUDA カーネルと最適化実装 (kernels/tsuki_cuda.cu)</summary>

- **手書き SM 8.0+ Tensor Core FlashAttention-2**: Forward（`b64` / `b128`、`TSUKI_FA2_FWD_MODE=auto`）と Backward（2-barrier `cp.async` パイプライン含む）を実装し、形状ごとの CUDA Event オートチューン（`TSUKI_FA2_BWD_MODE=auto`）により真 5-GEMM レジスタ融合 1-kernel（`1k_b64q32` / `1k_b128q32` / `1k_b64q64`）と決定的 2-kernel（`b64` / `b128` / `b32q64`）を実測で自動選択します。
- **バケット切替時の VRAM 再利用**: `LoraHCache` と空き VRAM 予算連動の `MlpH1Cache` はワークスペース最大容量（`cap_l`, `cap_ctx_len`）基準で確保されるため、アスペクト比バケットが切り替わっても `cudaFree` / `cudaMalloc` なしでそのまま再利用されます。
- **融合＆バッチ化 GPU カーネル**:
  - ベース SA QKV 融合 GEMM（`TSUKI_BASE_QKV_FUSED=1`）、LoRA down 行列パック（`TSUKI_LORA_PACKED=1`）、ブロック境界 LayerNorm/AdaLN + GatedElem 融合（`GatedElem 29 -> 2 calls/pass`, `3.07 -> 0.14 ms/pass`）。
  - 1 パス融合 LoRA 逆伝播 `dB = dy^T @ h` + `dH = dy @ B`（2-way CA K/V・3-way SA Q/K/V の 1-launch グループカーネル `k_lora_bwd_grad_up_and_dh_bf16_r32_group{,_splitn}` と `split-N` 2D グリッド＋形状別 CUDA Event オートチューン、`TSUKI_LORA_FUSED_BWD=auto`、`TSUKI_FA2_BWD_MODE=det` 時は自動無効化）。
  - GPU 直接 Rectified Flow ノイズ・ターゲット生成（`k_rf_noisy_splitmix64_bf16_f32`）。
  - マルチテンソルバッチ化カーネル（`k_zero_f32_batch`, `k_sum_sq_f32_batch`, `k_adamw_step_fused_batch_f32`, `k_copy_bf16_batch`）。
- **L4 GPU プロファイル内訳（`--profile`）**: GPU 使用率 `96.5%`（`69.7 W / 72 W` TDP）到達時の Phase A GPU 時間（`930.34 ms/pass`）は `BaseGemm`（`44.0%`）と `Fa2Bwd`（`29.3%`）が中心で、次いで `Fa2Fwd`（`9.9%`）、`LoraGemm`（`6.2%`、Phase B は `11.8%`）となっています。

</details>

<details>
<summary>サブコマンド一覧と環境変数リファレンス</summary>

**サブコマンド一覧：**
- `probe` — CUDA デバイス、SM 数、BF16/FP8 対応、VRAM 容量を確認。
- `selftest` — CUDA カーネル、cuBLAS/cuBLASLt GEMM、BF16 キャスト、Safetensors、NaN 保持などの自己診断を実行。
- `inspect` — `.safetensors` 内のテンソル名・dtype・shape を表示。
- `precompute` — 学習画像・キャプション（＋任意で Canary）をエンコードして `.safetensors` キャッシュを生成。
- `train` — Anima DiT LoRA を学習（`--mode style|character`）し ComfyUI 互換 `.safetensors` を出力。
- `encode-text` / `encode-image` / `dit-forward` / `dit-gradcheck` / `m32-parity` — 単体検証・パリティ確認用サブコマンド。

全フラグは `tsuki-anima-rs train --help` / `tsuki-anima-rs precompute --help` で確認できます。

**環境変数：**

| 環境変数 | 既定値 | 説明 |
|---|---|---|
| `TSUKI_CUDA_ARCH` | `sm_80,sm_86,sm_89`（`aarch64` は `sm_121`） | ビルド対象の SM アーキテクチャ（カンマ区切り）。 |
| `TSUKI_BASE_QKV_FUSED` | `1` (`true`) | ベース SA Q/K/V 射影の 1 GEMM 融合を有効化。 |
| `TSUKI_LORA_PACKED` | `1` (`true`) | SA QKV / CA KV LoRA down 射影のパック化を有効化。 |
| `TSUKI_LORA_H_CACHE` | `1` (`true`) | LoRA 中間活性 `h` を forward/backward 間でキャッシュ。 |
| `TSUKI_MLP_H1_CACHE` | `1` (`true`) | 空き VRAM 予算内で Phase B の `gelu(z1)` (`h1`) をキャッシュ。 |
| `TSUKI_FULL_CACHE_SLIM` | `0` (`false`) | `--grad-ckpt auto` で `FullFat` (`0`) とスリム版 (`1`) を切替。 |
| `TSUKI_FA2_FWD_MODE` | `auto` | FA2 forward モード：`auto`, `b64`, `b128`。 |
| `TSUKI_FA2_BWD_MODE` | `auto` | FA2 backward モード：`auto`, `1kernel` / `1k_b64q32` / `1k_b128q32`, `2kernel` / `det` / `b64`, `b128`, `b32q64`, `b64_b128`, `b128_b64`, `b32q64_b128`。 |
| `TSUKI_LORA_FUSED_BWD` | `auto` | LoRA 逆伝播 `dB + dH` 1 パス融合：`auto`, `off`/`cublas`, `split1`..`split16`（`TSUKI_FA2_BWD_MODE=det` 時は自動無効）。 |
| `TSUKI_GEMM_BACKEND` | `cublas` | GEMM バックエンド（`cublas`, `lt` / `lt_autotune`, `lt_heuristic`）。 |
| `TSUKI_PROFILE` | `0` | CUDA Event プロファイラ有効化（`1`/`true`、`--profile` でも有効）。 |
| `TSUKI_CUDA_SYNC` | `0` | 全 CUDA 呼び出し後に同期してデバッグ（`1`/`true`）。 |

</details>

<details>
<summary>単体テストと compute-sanitizer 検証</summary>

```bash
# リリース版単体テスト全実行（sm_89 実機確認: 97 passed, 0 failed, 3 ignored）
TSUKI_CUDA_ARCH=sm_89 cargo test --release

# lib 側テストバイナリに対する compute-sanitizer memcheck（bin 側バイナリではない点に注意）
compute-sanitizer --tool memcheck target/release/deps/tsuki_anima_rs-<lib_hash>.exe \
  dit::tests::test_h_caches_reuse_vram_across_bucket_reconfigure --exact --nocapture
```
> `Cargo.toml` には `[lib] tsuki_anima_rs` と `[[bin]] tsuki-anima-rs` の両方があるため、`compute-sanitizer` には `cargo test` 出力の `Running unittests src/lib.rs (...)` 側のバイナリを指定してください（`src/main.rs` 側はテスト 0 件です）。

</details>

---

## 謝辞・参考リポジトリ

本プロジェクトの設計とアルゴリズムは、[raspy135](https://github.com/raspy135) 氏による以下の 2 つのリポジトリを大いに参考にしています：

- **[raspy135/Tsuki](https://github.com/raspy135/Tsuki)** — Anima DiT 向け LoRA 学習に応用した $O(1)$-VRAM 継続学習の考え方（Canary Null-Space `U0` 射影、閉形式 Woodbury / Reduced-Rank Ridge 解法、深さ別予算配分、Velocity-Drift ラインサーチ等）の参考元。
- **[raspy135/Yunagi](https://github.com/raspy135/Yunagi)**（MIT）— `YunagiNorMuon` オプティマイザの設計（Damped Spectral Orthogonalization・NorMuon・Cautious Weight Decay）およびコンシューマ GPU 向け省メモリ純 Rust/CUDA 学習アーキテクチャの参考元。

なお、`tsuki-anima-rs` は Anima 2B DiT と ComfyUI LoRA ワークフロー向けに一から独立実装したクリーンルーム Rust + CUDA コードです（`raspy135/Tsuki` からのソースコード流用はありません）。

---

## ライセンスと権利表記

- **プロジェクトライセンス**: **MIT License**（[LICENSE](LICENSE)）。
- **依存クレート**: `Cargo.lock` 内の全 `22` クレート（直接依存 `image 0.25`＋純 Rust 推移的依存）はすべてパーミッシブライセンス（`MIT`, `Apache-2.0`, `BSD-3-Clause`, `Zlib`, `0BSD`, `Unlicense`）で、コピーレフト系依存は含みません。
- **NVIDIA CUDA Toolkit**: 独自の CUDA C++ カーネル（`kernels/tsuki_cuda.cu`）を含み、ビルド時にユーザー環境の `cudart` / `cublas` / `cublasLt` へ動的リンクします。NVIDIA のバイナリやヘッダは再配布していないため、NVIDIA CUDA Toolkit EULA に従ってご利用ください。
- **モデル重み・トークナイザ**: 同梱していません。各配布元のライセンスに従って各自ご用意ください。
- **互換性**: ComfyUI の Anima LoRA Safetensors 形式と互換性を持つ独立したクリーンルーム Rust/CUDA 実装です。
