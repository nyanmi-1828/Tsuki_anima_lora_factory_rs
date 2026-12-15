[English](README.md) | [日本語](README.ja.md)

# tsuki-anima-rs

**`tsuki-anima-rs`** is a pure Rust + custom CUDA C++ LoRA training engine for **Anima 2B DiT** (`28 blocks`, `dim=2048`, `mlp_dim=8192`, `16 heads`, `ctx_dim=1024`), built with **zero Python, PyTorch, or C runtime dependencies** and **zero quantization**.

It handles the entire pipeline in a single static binary — streaming Safetensors I/O, image preprocessing, pure-Rust tokenizers, Wan2.1 / Qwen-Image 3D causal VAE encoding, Qwen3-0.6B + 6-layer LLMAdapter text encoding, Canary null-space (`U0`) protection, checkpointed DiT backpropagation, closed-form Woodbury / Reduced-Rank Ridge solving, and ComfyUI-compatible BF16 Safetensors LoRA export (`280` pairs / `840` tensors).

---

## Key Features & Architecture

### 1. Zero Runtime Overhead & Pure-Rust Stack
- **Single binary + CUDA Toolkit**: Only direct Rust dependency is `image = "0.25"` (pure-Rust PNG/JPEG/WebP decoding and Lanczos3 resizing; `22` transitive crates total, all permissive licenses). No Python, PyTorch, libtorch, sentencepiece C++, or HuggingFace `tokenizers` native library required.
- **Zero-copy streaming I/O** (`src/safetensors.rs`): Custom streaming Safetensors reader & atomic writer without full-file `mmap`/RAM spikes.
- **Built-in Encoders & Tokenizers**:
  - `src/vae.rs`: Wan2.1 / Qwen-Image 3D causal conv VAE encoder (`T = 1` still-image fast path).
  - `src/tokenizer_qwen.rs` & `src/tokenizer_t5.rs`: Pure-Rust Qwen2.5/Qwen3 byte-level BPE and T5 SentencePiece Unigram tokenizers.
  - `src/qwen3.rs` & `src/llm_adapter.rs`: Pure Rust + CUDA Qwen3-0.6B and 6-layer LLMAdapter.

### 2. Zero-Quantization Training Pipeline
All speedups preserve **bit-exact** or **CPU-`f64`-equivalent** numerical precision (BF16 base weights & activations, FP32 LoRA weights/gradients/optimizer states, FP64 linear algebra):
- **Character Mode (`--mode character`)**:
  - **Phase A (`src/phase_a.rs`)**: Attention-only checkpointed backpropagation (`AdamW`, FFN strictly frozen) with 3-bucket Canary Null-Space (`U0`) row-space projection (`src/canary.rs`) and velocity anchoring.
  - **Phase B (`src/phase_b.rs`)**: Low-noise MLP refinement (`YunagiNorMuon` or `AdamW`), optionally warm-started from Woodbury, followed by Velocity Drift Ray Line Search (`src/line_search.rs`).
- **Style Mode (`--mode style`)**:
  - Closed-form $O(1)$-VRAM Woodbury / Reduced-Rank Ridge (RRR) solver (`src/woodbury.rs`) + Equal-Drift NNQP depth-block budget allocation (`src/depth_budget.rs`) + Velocity Drift Ray Line Search + optional refinement.
- **Variance-Reduced Sampling (`src/timestep_sampler.rs`)**: `RayFlow` / `logit_normal` importance sampling and GPU counter-based `SplitMix64` Rectified Flow noise/target generation.

### 3. Custom CUDA Kernels & Memory Engineering (`kernels/tsuki_cuda.cu`)
- **Hand-written SM 8.0+ Tensor Core FlashAttention-2**: Forward and backward kernels with per-shape CUDA-Event autotuning (`TSUKI_FA2_BWD_MODE=auto`, comparing 2-kernel `b64`/`b128`/`b32q64` vs 1-kernel).
- **Hardware-Adaptive VRAM Management (`src/dit/workspace.rs`, `src/vram.rs`)**:
  - `--grad-ckpt <full|mlp|none|auto>` queries live free VRAM via `cudaMemGetInfo` (`dev.mem_info()`) minus `--vram-reserve-mb` (default `1536` MiB) so the same binary adapts cleanly across 8 GB (`RTX 4060`) and 22+ GB (`L4`) GPUs.
  - 256-byte aligned static `VramArena` scratch allocator, capacity-reused `LoraHCache`, and VRAM-budgeted `MlpH1Cache` reuse allocations across aspect-ratio bucket switches (`cap_l`, `cap_ctx_len`) without `cudaFree`/`cudaMalloc` thrashing.
- **Fused & Batched GPU Ops**:
  - Fused base self-attention QKV GEMM (`TSUKI_BASE_QKV_FUSED=1`) and packed LoRA down-projections (`TSUKI_LORA_PACKED=1`).
  - GPU `k_rf_noisy_splitmix64_bf16_f32` noise/target generation and multi-tensor batched kernels (`k_zero_f32_batch`, `k_sum_sq_f32_batch`, `k_adamw_step_fused_batch_f32`, `k_copy_bf16_batch`).

---

## Benchmarks (NVIDIA L4, `sm_89`, 22 GiB, 72W TDP)

Measured on Google Colab L4 (`--mode character --rank 32 --alpha 32 --phase-a-steps 260 --phase-a-grad-accum 2 --phase-b-refine-steps 45 --seed 2026 --grad-ckpt auto --profile`, 14 cached training samples, 32 canaries):

| Version | Total Time | Peak VRAM | Final Canary Drift | Avg GPU Util | Avg SM Clock / Power | Notes |
|---|---:|---:|---:|---:|---:|---|
| **v6** | `752.825 s` | `11,492 MiB` | `0.018786` | — | — | Baseline selective ckpt |
| **v8** | `686.618 s` | `14,236 MiB` | `0.018604` | `95.7%` | `1183.5 MHz` / `70.6 W` | FullFat ckpt, fused base SA QKV, packed LoRA, `LoraHCache`, FA2 autotune |
| **v9** | `689.886 s` | `16,028 MiB` | `0.018604` | **`98.2%`** | `1156.7 MHz` / **`71.5 W`** | + `MlpH1Cache` (Phase B `Gelu`: `84 → 56 calls/pass`, `-28.4%`), GPU `SplitMix64` RF, batched optimizer/repack, bucket cache reuse (`-7.38 s` host gap) |

> [!NOTE]
> In **v9**, reducing host/launch gaps drove GPU utilization from `95.7%` to **`98.2%`**, pushing average power draw up to `71.5 W` against the L4's **72 W TDP cap** and lowering average SM clock by `2.26%` (`1183.5 → 1156.7 MHz`), while preserving `final_canary_drift = 0.018604` identically. At `98.2%` utilization on L4, the remaining compute bottlenecks are **`BaseGemm` (~43.5%)** and **`Fa2Bwd` (~31.0%)**.

---

## Requirements & Build

### Prerequisites
- **NVIDIA GPU**: Compute capability **>= SM 8.0** (Ampere / Ada / Hopper / Blackwell — required by FlashAttention-2 `mma.sync` / `cp.async`).
- **CUDA Toolkit**: `nvcc`, `cudart`, `cublas`, `cublasLt` (tested with CUDA 13.0 on Linux and CUDA Toolkit on Windows).
- **Rust Toolchain**: Stable Rust (2021 edition).
- **Windows Host Compiler**: MSVC Build Tools (VS 2022 / VS 18 `cl.exe` + `lib.exe` + Windows 10 SDK; auto-detected by `build.rs`).

### Build
```bash
# Target a specific GPU architecture (e.g., sm_89 for RTX 4060 / L4, sm_86 for RTX 3090, sm_80 for A100)
TSUKI_CUDA_ARCH=sm_89 cargo build --release
```
- If `TSUKI_CUDA_ARCH` is unset, `build.rs` defaults to `sm_80,sm_86,sm_89` on `x86_64` and `sm_121` on `aarch64`.

Verify GPU detection and kernels:
```bash
./target/release/tsuki-anima-rs probe
./target/release/tsuki-anima-rs selftest
```

---

## CLI Usage

### Subcommands
- `probe` — Inspect CUDA device, SM count, BF16/FP8 support, and VRAM.
- `selftest` — Run built-in CUDA kernel, cuBLAS/cuBLASLt GEMM, BF16 cast, Safetensors, and NaN checks.
- `inspect` — Inspect tensor names, dtypes, and shapes in a `.safetensors` file.
- `precompute` — Encode dataset images (VAE) and captions (Qwen3 + LLMAdapter) into cached `.safetensors` shards (plus optional canary set).
- `train` — Train an Anima DiT LoRA (`--mode style|character`) and export ComfyUI-compatible `.safetensors`.
- `encode-text` / `encode-image` / `dit-forward` / `dit-gradcheck` / `m32-parity` — Standalone diagnostic & parity subcommands.

### Example Workflow
```bash
# 1. Precompute dataset & canary latents/embeddings
./target/release/tsuki-anima-rs precompute \
  --images-dir ./dataset_raw \
  --out-dir ./dataset_cache \
  --canary-out-dir ./canary_cache \
  --vae ./models/vae.safetensors \
  --qwen3 ./models/qwen3.safetensors \
  --dit ./models/anima_dit.safetensors \
  --qwen-tok-dir ./tokenizers/qwen \
  --t5-tok ./tokenizers/t5/spiece.model

# 2. Train character LoRA with adaptive activation checkpointing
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
Run `tsuki-anima-rs train --help` or `tsuki-anima-rs precompute --help` for full flag details.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `TSUKI_CUDA_ARCH` | `sm_80,sm_86,sm_89` (`sm_121` on `aarch64`) | Comma-separated target SM architectures at build time. |
| `TSUKI_BASE_QKV_FUSED` | `1` (`true`) | Fuse base self-attention Q/K/V projections into one GEMM. |
| `TSUKI_LORA_PACKED` | `1` (`true`) | Pack SA QKV and CA KV LoRA down-projections. |
| `TSUKI_LORA_H_CACHE` | `1` (`true`) | Cache LoRA intermediate activations `h` across fwd/bwd. |
| `TSUKI_MLP_H1_CACHE` | `1` (`true`) | Cache `gelu(z1)` (`h1`) in Phase B within free VRAM budget. |
| `TSUKI_FULL_CACHE_SLIM` | `0` (`false`) | Keep `FullFat` caches (`0`) vs slim caches (`1`) under `--grad-ckpt auto`. |
| `TSUKI_FA2_BWD_MODE` | `auto` | FA2 backward dispatch: `auto`, `1kernel`, `2kernel` / `b64`, `b128`, `b32q64`, `b64_b128`, `b128_b64`, `b32q64_b128`. |
| `TSUKI_GEMM_BACKEND` | `cublas` | GEMM backend (`cublas`, `lt` / `lt_autotune`, `lt_heuristic`). |
| `TSUKI_PROFILE` | `0` | Enable CUDA Event profiler (`1`/`true`, also enabled by `--profile`). |
| `TSUKI_CUDA_SYNC` | `0` | Synchronize after every CUDA call for kernel debugging (`1`/`true`). |

---

## Testing & Memory Safety

```bash
# Run release unit test suite (tested on sm_89: 87 passed, 0 failed, 2 ignored)
TSUKI_CUDA_ARCH=sm_89 cargo test --release

# Run compute-sanitizer memcheck against the lib unit-test binary (NOT the bin executable)
compute-sanitizer --tool memcheck target/release/deps/tsuki_anima_rs-<lib_hash>.exe \
  dit::tests::test_h_caches_reuse_vram_across_bucket_reconfigure --exact --nocapture
```
> [!TIP]
> `Cargo.toml` defines both `[lib] tsuki_anima_rs` and `[[bin]] tsuki-anima-rs`. When running `compute-sanitizer`, pass the `Running unittests src/lib.rs (...)` binary path printed by `cargo test`, not the `src/main.rs` binary (which contains 0 tests).

---

## License & Third-Party Notices

- **Project License**: Licensed under the **MIT License** — see [LICENSE](LICENSE).
- **Rust Crates**: All 22 crates in `Cargo.lock` (direct dependency `image 0.25` and its pure-Rust transitive dependencies) use permissive licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `Zlib`, `0BSD`, `Unlicense`). Zero copyleft dependencies.
- **NVIDIA CUDA Toolkit**: This repository contains original CUDA C++ kernel source (`kernels/tsuki_cuda.cu`) and dynamically links against `cudart`, `cublas`, and `cublasLt` provided by the user's local NVIDIA CUDA Toolkit installation. No NVIDIA SDK binaries or headers are redistributed; users are responsible for complying with the NVIDIA CUDA Toolkit EULA.
- **Model Weights & Tokenizers**: No model weights or tokenizer files are included in this repository. Users must supply their own Anima DiT, Qwen3, Wan2.1 VAE, and tokenizer files in accordance with their respective upstream licenses.
- **Compatibility**: Independent clean-room Rust/CUDA implementation compatible with ComfyUI Anima LoRA Safetensors conventions.
