[English](README.md) | [日本語](README.ja.md)

# Tsuki Anima LoRA Factory (`tsuki-anima-rs`) — `v0.2.1`

A standalone, fast, **pure Rust + CUDA** LoRA trainer for **Anima 2B DiT** that runs **without Python, PyTorch, or virtual environments**, and **without quantization**.

Give it your images, captions, and base Anima models—it handles image resizing, text encoding, training, and exports a standard **ComfyUI-compatible `.safetensors` LoRA** from a single compiled binary.

- **Zero Python / PyTorch setup**: Only one direct Rust dependency (`image`), plus your local NVIDIA CUDA Toolkit.
- **No quantization**: Full BF16 base weights/activations with FP32 LoRA weights/optimizers and FP64 linear algebra—built for zero quality loss.
- **Adapts to your GPU**: Automatic activation checkpointing (`--grad-ckpt auto`) fits smoothly on 8 GB GPUs (e.g. RTX 4060) as well as 22+ GB GPUs (e.g. NVIDIA L4).
- **Base-model preservation**: Uses Canary null-space (`U0`) protection and velocity-drift line search so the LoRA learns your subject or style without wrecking general generation quality.

---

## Training Modes at a Glance

| Mode | Best For | How It Works (In Plain Terms) |
|---|---|---|
| `--mode character` | Characters, outfits, specific subjects | Trains Attention layers with backpropagation while preserving base behaviors via `U0` null-space projection, then refines MLP layers on low-noise timesteps. |
| `--mode style` | Art styles, lighting, color palettes, aesthetics | Uses a fast closed-form Woodbury / Reduced-Rank Ridge solver across depth groups + velocity-drift line search (with optional refinement). |

---

## Requirements & What You Need

### System Requirements
- **GPU**: NVIDIA GPU with compute capability **>= SM 8.0** (RTX 30xx / 40xx / 50xx, L4, A100, H100 — required for FlashAttention-2 Tensor Core kernels).
- **CUDA Toolkit**: `nvcc`, `cudart`, `cublas`, and `cublasLt` (tested with CUDA 13.0 on Linux and CUDA Toolkit on Windows).
- **Rust**: Stable Rust toolchain (2021 edition).
- **Windows only**: Visual Studio / MSVC Build Tools (`cl.exe`, `lib.exe`, and Windows 10 SDK; auto-detected by `build.rs`).

### Model & Tokenizer Files (Bring Your Own)
No model weights are bundled in this repository. Prepare the following files locally:
1. **Anima 2B DiT** (`.safetensors`)
2. **Wan2.1 / Qwen-Image VAE** (`.safetensors`)
3. **Qwen3-0.6B text encoder** (`.safetensors`)
4. **Qwen tokenizer directory** containing `vocab.json` and `merges.txt`
5. **T5 tokenizer file** (`tokenizer.json`, HuggingFace Tokenizers format)

---

## Quick Start

### Step 1: Clone & Build

```bash
git clone https://github.com/nyanmi-1828/Tsuki_anima_lora_factory_rs.git
cd Tsuki_anima_lora_factory_rs
```

Pick the `TSUKI_CUDA_ARCH` matching your GPU (if omitted, `build.rs` builds `sm_80,sm_86,sm_89` on `x86_64`, or `sm_121` on `aarch64`):

| GPU | `TSUKI_CUDA_ARCH` |
|---|---|
| A100 | `sm_80` |
| RTX 3060 / 3080 / 3090 | `sm_86` |
| RTX 4060 / 4070 / 4090 / NVIDIA L4 | `sm_89` |

```bash
TSUKI_CUDA_ARCH=sm_89 cargo build --release
```

Sanity-check your GPU and CUDA kernels:

```bash
./target/release/tsuki-anima-rs probe
./target/release/tsuki-anima-rs selftest
```

### Step 2: Prepare Your Dataset Folder

Put your training images (`.png`, `.jpg`, `.jpeg`, `.webp`) and matching `.txt` caption files in one folder with identical filenames:

```text
dataset_raw/
├── sample_01.png
├── sample_01.txt
├── sample_02.jpg
├── sample_02.txt
└── ...
```

### Step 3: Precompute Dataset & Canary Caches

This step encodes your images (VAE) and captions (Qwen3 + LLMAdapter) once into fast `.safetensors` caches, and also builds the Canary set used to guard against base-model drift:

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

### Step 4: Train Your LoRA

**Character training example:**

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

**Style training example:**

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

### Step 5: Use in ComfyUI

Copy `./out/my_character_lora.safetensors` (`280` LoRA pairs / `840` BF16 tensors) into your ComfyUI `models/loras/` folder and load it with a standard LoRA loader node.

---

## VRAM Control & `v0.2.1` Measured Performance

### Fitting Different GPU Sizes
- `--grad-ckpt auto` (recommended) queries live free VRAM via `cudaMemGetInfo` minus `--vram-reserve-mb` (default `1536` MiB) and allocates activation caches up to what safely fits.
- You can also set `--grad-ckpt full` (minimum VRAM), `mlp` (MLP-only cache), or `none` (cache all 28 blocks), and cap cached blocks with `--grad-ckpt-keep-blocks <N>`.

### `v0.2.1` Benchmark (NVIDIA L4, `sm_89`, 22 GiB, 72W TDP)
Measured on `--mode character` (`rank=32`, `alpha=32`, `260` Phase A steps × `grad_accum=2`, `45` Phase B refine steps, `14` cached training samples, `32` canaries, `--grad-ckpt auto`):

| Metric | `v0.1.0` Result | `v0.2.0` Result | `v0.2.1` Measured Result |
|---|---:|---:|---:|
| **Total wall-clock time** | `689.886 s` (~11.5 min) | `660.690 s` (~11.0 min) | **`653.309 s`** (~10.9 min, **-36.6 s vs v0.1.0 / -7.4 s vs v0.2.0**) |
| **Peak VRAM** | `16,028 MiB` | `16,030 MiB` | `16,030 MiB` |
| **Final canary drift** | `0.018604` | `0.019182` | `0.019112` |
| **Average GPU utilization** | `98.2%` | `96.8%` | `96.5%` |
| **Average power / SM clock** | `71.5 W` / `1156.7 MHz` | `70.4 W` / `1223.4 MHz` | `69.7 W` (72W TDP cap) / `1228.3 MHz` |

---

## Technical Details (For Developers)

<details>
<summary>Architecture & Training Algorithms</summary>

- **Target Model**: Anima 2B DiT (`28` blocks, `DIT_DIM=2048`, `DIT_MLP_DIM=8192`, `16` heads, `DIT_CTX_DIM=1024`), exporting `280` LoRA pairs (`28 × 10` linear targets: Self Q/K/V/Out, Cross Q/K/V/Out, MLP FC1/FC2) = `840` ComfyUI BF16 Safetensors tensors.
- **Module Layout (`src/`)**:
  - `src/safetensors.rs`: Zero-copy-friendly streaming Safetensors reader and atomic writer.
  - `src/vae.rs`: Wan2.1 / Qwen-Image 3D causal conv VAE encoder (`T = 1` still-image fast path).
  - `src/tokenizer_qwen.rs` & `src/tokenizer_t5.rs`: Pure-Rust Qwen2.5/Qwen3 byte-level BPE (`vocab.json` + `merges.txt`) and T5 SentencePiece Unigram (`tokenizer.json`) tokenizers.
  - `src/qwen3.rs` & `src/llm_adapter.rs`: Pure Rust + CUDA Qwen3-0.6B and 6-layer LLMAdapter.
  - `src/dit/` (`mod.rs`, `lora_ops.rs`, `workspace.rs`, `tests.rs`): 28-block Anima DiT forward & checkpointed backward engine.
  - `src/canary.rs`: 3-bucket Canary Null-Space (`U0`) subspace extraction and combination in FP64.
  - `src/phase_a.rs` & `src/phase_b.rs`: Attention-only checkpointed training (`AdamW` / `YunagiNorMuon` with `U0` row-space projection) and low-noise MLP refinement.
  - `src/woodbury.rs`, `src/depth_budget.rs`, `src/line_search.rs`: $O(1)$-VRAM Woodbury / Reduced-Rank Ridge solver, Equal-Drift NNQP depth-block budget allocator, and Velocity Drift Ray Line Search.
  - `src/timestep_sampler.rs`: `RayFlow` / `logit_normal` variance-reduced timestep sampling and deterministic counter-based `SplitMix64`.
  - `src/vram.rs`: RAII GPU buffers (`GpuBuf`) and 256-byte aligned static `VramArena`.

</details>

<details>
<summary>Custom CUDA Kernels & Memory/Speed Engineering (kernels/tsuki_cuda.cu)</summary>

- **SM 8.0+ Tensor Core FlashAttention-2**: Hand-written forward (`b64` / `b128` via `TSUKI_FA2_FWD_MODE=auto`) & backward kernels (including 2-barrier `cp.async` pipelining) with per-shape CUDA-Event autotuning (`TSUKI_FA2_BWD_MODE=auto`), selecting among true 5-GEMM register-fused 1-kernel (`1k_b64q32`, `1k_b128q32`, `1k_b64q64`) and deterministic 2-kernel (`b64`, `b128`, `b32q64`) variants.
- **Bucket-Reuse Activation & LoRA Caches**: `LoraHCache` and VRAM-budgeted `MlpH1Cache` allocate at workspace capacity (`cap_l`, `cap_ctx_len`) so aspect-ratio bucket switches reuse VRAM without `cudaFree`/`cudaMalloc` thrashing.
- **Fused & Batched GPU Kernels**:
  - Fused base self-attention QKV GEMM (`TSUKI_BASE_QKV_FUSED=1`), packed LoRA down-projections (`TSUKI_LORA_PACKED=1`), and cross-block LayerNorm/AdaLN + gated-residual fusion (`GatedElem 29 -> 2 calls/pass`, `3.07 -> 0.14 ms/pass`).
  - 1-pass fused LoRA backward `dB = dy^T @ h` & `dH = dy @ B` including grouped 2-way (CA K/V) & 3-way (SA Q/K/V) 1-launch kernels (`k_lora_bwd_grad_up_and_dh_bf16_r32_group{,_splitn}`) with `split-N` 2D grid + per-shape CUDA-Event autotune (`TSUKI_LORA_FUSED_BWD=auto`, automatically disabled under `TSUKI_FA2_BWD_MODE=det`).
  - Counter-based GPU Rectified Flow noise/target generator (`k_rf_noisy_splitmix64_bf16_f32`).
  - Multi-tensor batched optimizer & repack kernels (`k_zero_f32_batch`, `k_sum_sq_f32_batch`, `k_adamw_step_fused_batch_f32`, `k_copy_bf16_batch`).
- **L4 Compute Profile (`--profile`)**: At `96.5%` GPU utilization (`69.7 W / 72 W` TDP), Phase A GPU time (`930.34 ms/pass`) is `BaseGemm` (`44.0%`) and `Fa2Bwd` (`29.3%`), followed by `Fa2Fwd` (`9.9%`) and `LoraGemm` (`6.2%`, Phase B `11.8%`).

</details>

<details>
<summary>CLI Subcommands & Environment Variables</summary>

**Subcommands:**
- `probe` — Inspect CUDA device, SM count, BF16/FP8 support, and VRAM.
- `selftest` — Run built-in CUDA kernel, cuBLAS/cuBLASLt GEMM, BF16 cast, Safetensors, and NaN checks.
- `inspect` — Inspect tensor names, dtypes, and shapes in a `.safetensors` file.
- `precompute` — Encode dataset images and captions (plus optional canary set) into `.safetensors` caches.
- `train` — Train an Anima DiT LoRA (`--mode style|character`) and export ComfyUI `.safetensors`.
- `encode-text` / `encode-image` / `dit-forward` / `dit-gradcheck` / `m32-parity` — Standalone diagnostic & parity subcommands.

Run `tsuki-anima-rs train --help` or `tsuki-anima-rs precompute --help` for full options.

**Environment Variables:**

| Variable | Default | Description |
|---|---|---|
| `TSUKI_CUDA_ARCH` | `sm_80,sm_86,sm_89` (`sm_121` on `aarch64`) | Comma-separated target SM architectures at build time. |
| `TSUKI_BASE_QKV_FUSED` | `1` (`true`) | Fuse base self-attention Q/K/V projections into one GEMM. |
| `TSUKI_LORA_PACKED` | `1` (`true`) | Pack SA QKV and CA KV LoRA down-projections. |
| `TSUKI_LORA_H_CACHE` | `1` (`true`) | Cache LoRA intermediate activations `h` across fwd/bwd. |
| `TSUKI_MLP_H1_CACHE` | `1` (`true`) | Cache `gelu(z1)` (`h1`) in Phase B within free VRAM budget. |
| `TSUKI_FULL_CACHE_SLIM` | `0` (`false`) | Keep `FullFat` caches (`0`) vs slim caches (`1`) under `--grad-ckpt auto`. |
| `TSUKI_FA2_FWD_MODE` | `auto` | FA2 forward dispatch: `auto`, `b64`, `b128`. |
| `TSUKI_FA2_BWD_MODE` | `auto` | FA2 backward dispatch: `auto`, `1kernel` / `1k_b64q32` / `1k_b128q32`, `2kernel` / `det` / `b64`, `b128`, `b32q64`, `b64_b128`, `b128_b64`, `b32q64_b128`. |
| `TSUKI_LORA_FUSED_BWD` | `auto` | 1-pass LoRA backward `dB + dH`: `auto`, `off`/`cublas`, `split1`..`split16` (auto-disabled under `TSUKI_FA2_BWD_MODE=det`). |
| `TSUKI_GEMM_BACKEND` | `cublas` | GEMM backend (`cublas`, `lt` / `lt_autotune`, `lt_heuristic`). |
| `TSUKI_PROFILE` | `0` | Enable CUDA Event profiler (`1`/`true`, also enabled by `--profile`). |
| `TSUKI_CUDA_SYNC` | `0` | Synchronize after every CUDA call for debugging (`1`/`true`). |

</details>

<details>
<summary>Running Unit Tests & compute-sanitizer</summary>

```bash
# Run full release unit test suite (verified on sm_89: 97 passed, 0 failed, 3 ignored)
TSUKI_CUDA_ARCH=sm_89 cargo test --release

# Run compute-sanitizer memcheck against the lib unittest binary (NOT the bin executable)
compute-sanitizer --tool memcheck target/release/deps/tsuki_anima_rs-<lib_hash>.exe \
  dit::tests::test_h_caches_reuse_vram_across_bucket_reconfigure --exact --nocapture
```
> `Cargo.toml` builds both `[lib] tsuki_anima_rs` and `[[bin]] tsuki-anima-rs`. Always pass the `Running unittests src/lib.rs (...)` binary path printed by `cargo test` to `compute-sanitizer`, not the `src/main.rs` binary (which has 0 tests).

</details>

---

## Acknowledgements & References

This project was heavily inspired by the following repositories by [raspy135](https://github.com/raspy135):

- **[raspy135/Tsuki](https://github.com/raspy135/Tsuki)** — Inspiration for the $O(1)$-VRAM continual learning concepts adapted here for Anima DiT LoRA training (Canary Null-Space `U0` projection, closed-form Woodbury / Reduced-Rank Ridge solving, depth-block budget allocation, and velocity-drift line search).
- **[raspy135/Yunagi](https://github.com/raspy135/Yunagi)** (MIT) — Inspiration for the `YunagiNorMuon` optimizer design (Damped Spectral Orthogonalization, NorMuon, Cautious Weight Decay) and consumer-GPU memory-efficient pure-Rust/CUDA training architecture.

`tsuki-anima-rs` is an independent clean-room Rust + CUDA implementation tailored specifically for Anima 2B DiT and ComfyUI LoRA workflows (no source code is copied from `raspy135/Tsuki`).

---

## License & Third-Party Notices

- **Project License**: Licensed under the **MIT License** ([LICENSE](LICENSE)).
- **Rust Dependencies**: All `22` crates in `Cargo.lock` (direct dependency `image 0.25` and its pure-Rust transitive dependencies) use permissive licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `Zlib`, `0BSD`, `Unlicense`). Zero copyleft dependencies.
- **NVIDIA CUDA Toolkit**: Uses original CUDA C++ kernel source (`kernels/tsuki_cuda.cu`) and dynamically links against `cudart`, `cublas`, and `cublasLt` on the user's system. No NVIDIA binaries or headers are redistributed; users must comply with the NVIDIA CUDA Toolkit EULA.
- **Model Weights & Tokenizers**: Not included. Users supply their own weights and tokenizers under their respective upstream licenses.
- **Compatibility**: Clean-room Rust/CUDA implementation compatible with ComfyUI Anima LoRA Safetensors conventions.
