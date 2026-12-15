//! CLI entrypoint for `tsuki-anima-rs` (Milestone 0: probe, inspect, selftest).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use tsuki_anima_rs::bf16::Bf16;
use tsuki_anima_rs::canary::{
    layer_name, parse_layer_name, CanaryGpuScratch, CanaryNullSpaceCache, IncrementalSubspaceSketch,
    U0Tensor, VelocityTensor, BUCKET_REP_SIGMA,
};
use tsuki_anima_rs::cuda_ffi::{CudaDevice, DeviceInfo};
use tsuki_anima_rs::dataset::{precompute_dataset, PrecomputeConfig};
use tsuki_anima_rs::depth_budget::{
    apply_depth_budget_to_deltas, solve_nnqp, DepthBudgetAllocator,
};
use tsuki_anima_rs::dit::{
    AnimaDiT, DiTTrainWorkspace, DiTWorkspace, GradCkptMode, DIT_CTX_DIM, DIT_IN_CHANNELS,
};
use tsuki_anima_rs::image_io::{load_and_preprocess_image, pick_bucket_reso, probe_image_dimensions};
use tsuki_anima_rs::line_search::{LineSearchConfig, VelocityDriftLineSearch};
use tsuki_anima_rs::llm_adapter::{
    normalize_qwen_ids, normalize_t5_ids, pad_or_truncate_context_bf16, LlmAdapter, ADAPTER_DIM,
    ANIMA_CONTEXT_LEN,
};
use tsuki_anima_rs::lora::{LoraDelta, LoraEvalSpec, LoraOverlay, LoraSet, LoraTargetKind};
use tsuki_anima_rs::optim::{MuonParamState, YunagiNorMuon, YunagiNorMuonConfig};
use tsuki_anima_rs::qwen3::{Qwen3Encoder, QWEN3_HIDDEN};
use tsuki_anima_rs::safetensors::{
    write_safetensors, write_safetensors_atomic, DType, SafetensorsFile, WriteTensor,
};
use tsuki_anima_rs::timestep_sampler::{
    build_rf_noisy_sample, stable_name_seed, RayFlowTimestepSampler, TimestepPrior,
};
use tsuki_anima_rs::tokenizer_qwen::QwenTokenizer;
use tsuki_anima_rs::tokenizer_t5::T5Tokenizer;
use tsuki_anima_rs::trainer::{format_train_report_json, run_train_pipeline, TrainConfig};
use tsuki_anima_rs::vae::{WanVaeEncoder, VAE_Z_CHANNELS};
use tsuki_anima_rs::vram::{GpuBuf, VramArena, VRAM_ALIGN_BYTES};
use tsuki_anima_rs::woodbury::{
    merge_multipass_loras, solve_and_compress_host, WoodburySolveConfig, WoodburyTargetStats,
};

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  tsuki-anima-rs probe [--device N]");
    eprintln!("  tsuki-anima-rs inspect <path.safetensors> [--sample-tensor <name>]");
    eprintln!("  tsuki-anima-rs selftest [--device N]");
    eprintln!("  tsuki-anima-rs encode-text --qwen3 <path> --dit <path> --qwen-tok-dir <dir> --t5-tok <path> (--prompt <text> | --prompt-file <path>) [--max-len N] [--pad-context N] [--out <out.safetensors>] [--device N]");
    eprintln!("  tsuki-anima-rs encode-image --vae <path> (--image <img_path> [--width W --height H] | --input-tensor <in.safetensors>) [--out <out.safetensors>] [--device N]");
    eprintln!("  tsuki-anima-rs dit-forward --dit <path> --latent <in.safetensors> --context <ctx.safetensors> --timestep <f32> [--out <out.safetensors>] [--device N]");
    eprintln!("  tsuki-anima-rs dit-gradcheck --dit <path> --latent <in.safetensors> --context <ctx.safetensors> --target <t.safetensors> --timestep <f32> --lora-in <l.safetensors> --rank R --alpha A --grads-out <g.safetensors> [--step-out <s.safetensors> ...]");
    eprintln!("  tsuki-anima-rs m32-parity --dit <path> --input <in.safetensors> --output <out.safetensors> --canary-cache <cache.safetensors> [--device N]");
    eprintln!("  tsuki-anima-rs precompute --images-dir <dir> --out-dir <dir> --vae <path> --qwen3 <path> --dit <path> --qwen-tok-dir <dir> --t5-tok <path> [--canary-out-dir <dir>] [options]");
    eprintln!("  tsuki-anima-rs train --dit <path> (--cache-dir <dir> --canary-dir <dir> | --allow-synthetic) --out <lora.safetensors> [--mode style|character] [options]");
}

fn format_gib(bytes: u64) -> f64 {
    (bytes as f64) / ((1024u64 * 1024 * 1024) as f64)
}

fn cmd_probe(args: &[String]) -> Result<(), String> {
    let mut device_id = 0i32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --device")?;
                device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            other => return Err(format!("Unknown probe argument: {other}")),
        }
        i += 1;
    }

    let dev = CudaDevice::init(device_id)?;
    let info: &DeviceInfo = dev.info();
    println!("=== tsuki-anima-rs CUDA Probe ===");
    println!("Device [{}]     : {}", info.device_id, info.name);
    println!("Compute Cap    : SM {}.{}", info.sm_major, info.sm_minor);
    println!("SM Count       : {}", info.multi_processor_count);
    println!("BF16 Support   : {}", info.has_bf16);
    println!("FP8 TensorCore : {}", info.has_fp8_tc);
    println!(
        "VRAM           : {:.3} GiB free / {:.3} GiB total",
        format_gib(info.free_vram_bytes),
        format_gib(info.total_vram_bytes)
    );
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("inspect requires <path.safetensors>".to_string());
    }
    let path = PathBuf::from(&args[0]);
    let mut sample_tensor: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--sample-tensor" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --sample-tensor")?;
                sample_tensor = Some(v.clone());
            }
            other => return Err(format!("Unknown inspect argument: {other}")),
        }
        i += 1;
    }

    let t0 = Instant::now();
    let st = SafetensorsFile::open(&path)?;
    let header_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut dtype_counts: BTreeMap<DType, usize> = BTreeMap::new();
    let mut dtype_params: BTreeMap<DType, u128> = BTreeMap::new();
    let mut dtype_bytes: BTreeMap<DType, u128> = BTreeMap::new();
    let mut total_params: u128 = 0;
    let mut total_data_bytes: u128 = 0;

    for meta in st.tensors().values() {
        let elems = meta.num_elems() as u128;
        let bytes = meta.byte_len() as u128;
        total_params += elems;
        total_data_bytes += bytes;
        *dtype_counts.entry(meta.dtype).or_default() += 1;
        *dtype_params.entry(meta.dtype).or_default() += elems;
        *dtype_bytes.entry(meta.dtype).or_default() += bytes;
    }

    println!("=== Safetensors Inspect ===");
    println!("File            : {}", st.path().display());
    println!(
        "File Size       : {} bytes ({:.3} GiB)",
        st.file_len(),
        format_gib(st.file_len())
    );
    println!("Header Parse    : {:.2} ms (data_start={})", header_ms, st.data_start());
    println!("Tensors         : {}", st.tensors().len());
    println!("Total Params    : {} ({:.3} M)", total_params, (total_params as f64) / 1e6);
    println!(
        "Total Data      : {} bytes ({:.3} GiB)",
        total_data_bytes,
        (total_data_bytes as f64) / ((1024u64 * 1024 * 1024) as f64)
    );
    println!("Metadata Keys   : {:?}", st.metadata().keys().collect::<Vec<_>>());
    println!("DType Breakdown :");
    for (dt, cnt) in &dtype_counts {
        let p = dtype_params[dt];
        let b = dtype_bytes[dt];
        println!(
            "  {:<8} count={:<5} params={:<14} bytes={} ({:.3} MiB)",
            dt.as_str(),
            cnt,
            p,
            b,
            (b as f64) / (1024.0 * 1024.0)
        );
    }

    println!("First 10 Tensors:");
    for meta in st.tensors().values().take(10) {
        println!(
            "  {:<64} dtype={:<8} shape={:?} bytes={}",
            meta.name,
            meta.dtype.as_str(),
            meta.shape,
            meta.byte_len()
        );
    }

    let target_name = if let Some(req) = sample_tensor {
        if st.tensor(&req).is_none() {
            return Err(format!("Requested sample tensor {req:?} not found"));
        }
        Some(req)
    } else {
        st.tensors()
            .values()
            .find(|m| m.dtype.is_floating() && m.num_elems() > 0)
            .map(|m| m.name.clone())
    };

    if let Some(name) = target_name {
        let ts = Instant::now();
        let vals = st.read_as_f32(&name)?;
        let read_ms = ts.elapsed().as_secs_f64() * 1000.0;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut sq = 0.0f64;
        for &v in &vals {
            let fv = v as f64;
            if fv.is_finite() {
                if fv < mn {
                    mn = fv;
                }
                if fv > mx {
                    mx = fv;
                }
                sq += fv * fv;
            }
        }
        let l2 = sq.sqrt();
        let meta = st.tensor(&name).unwrap();
        println!(
            "Stream Sample   : {} (dtype={}, shape={:?}, read={:.2} ms) -> min={:.6}, max={:.6}, l2={:.6}",
            name,
            meta.dtype.as_str(),
            meta.shape,
            read_ms,
            mn,
            mx,
            l2
        );
    }
    Ok(())
}

fn fill_deterministic_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push(u * 2.0 - 1.0);
    }
    out
}

fn cpu_gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    trans_a: bool,
    b: &[f32],
    trans_b: bool,
    c: &[f32],
    alpha: f32,
    beta: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for p in 0..k {
                let va = if trans_a { a[p * m + i] } else { a[i * k + p] };
                let vb = if trans_b { b[j * k + p] } else { b[p * n + j] };
                acc += (va as f64) * (vb as f64);
            }
            let prev = if beta != 0.0 { c[i * n + j] as f64 } else { 0.0 };
            out[i * n + j] = ((alpha as f64) * acc + (beta as f64) * prev) as f32;
        }
    }
    out
}

fn rel_l2_err(actual: &[f32], expected: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let da = (a as f64) - (e as f64);
        num += da * da;
        den += (e as f64) * (e as f64);
    }
    num.sqrt() / den.sqrt().max(1e-12)
}

fn cmd_selftest(args: &[String]) -> Result<(), String> {
    let mut device_id = 0i32;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing value for --device")?;
                device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            other => return Err(format!("Unknown selftest argument: {other}")),
        }
        i += 1;
    }

    println!("=== tsuki-anima-rs Milestone 0 Selftest ===");
    let dev = CudaDevice::init(device_id)?;
    let info = dev.info();
    println!(
        "[1/5] GPU Init  : {} (SM {}.{}, SMs={}, BF16={}, FP8_TC={}, free={:.3}/{:.3} GiB)",
        info.name,
        info.sm_major,
        info.sm_minor,
        info.multi_processor_count,
        info.has_bf16,
        info.has_fp8_tc,
        format_gib(info.free_vram_bytes),
        format_gib(info.total_vram_bytes)
    );

    // 1. VramArena & ArenaScope test
    let mut arena = VramArena::new(4096)?;
    {
        let scope = arena.scope();
        let s1 = scope.alloc_bytes(100)?;
        let s2 = scope.alloc_bf16(300)?;
        assert_eq!(s1.offset() % VRAM_ALIGN_BYTES, 0);
        assert_eq!(s2.offset() % VRAM_ALIGN_BYTES, 0);
        assert!(s2.offset() >= 256);
        assert!(scope.alloc_bytes(8192).is_err(), "expected OOM on oversized alloc");
    }
    assert_eq!(arena.used_bytes(), 0);
    let peak = arena.peak_bytes();
    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    assert_eq!(arena.peak_bytes(), peak);
    println!(
        "[1/6] VramArena : OK (cap={}, peak={}, align={}B)",
        arena.capacity_bytes(),
        peak,
        VRAM_ALIGN_BYTES
    );

    // 2. cublasGemmEx BF16 across NN, NT, TN, TT and (alpha, beta) variants
    let m = 37usize;
    let n = 53usize;
    let k = 64usize;
    let a_host: Vec<Bf16> = fill_deterministic_f32(m * k, 101)
        .into_iter()
        .map(Bf16::from_f32)
        .collect();
    let b_host: Vec<Bf16> = fill_deterministic_f32(k * n, 202)
        .into_iter()
        .map(Bf16::from_f32)
        .collect();
    let c_init_host: Vec<Bf16> = fill_deterministic_f32(m * n, 303)
        .into_iter()
        .map(Bf16::from_f32)
        .collect();

    let a_f32: Vec<f32> = a_host.iter().map(|v| v.to_f32()).collect();
    let b_f32: Vec<f32> = b_host.iter().map(|v| v.to_f32()).collect();
    let c_init_f32: Vec<f32> = c_init_host.iter().map(|v| v.to_f32()).collect();

    let mut d_a = GpuBuf::alloc_bf16(m * k)?;
    let mut d_b = GpuBuf::alloc_bf16(k * n)?;
    let mut d_c = GpuBuf::alloc_bf16(m * n)?;
    d_a.copy_from_bf16(&a_host)?;
    d_b.copy_from_bf16(&b_host)?;

    let configs = [
        ("NN", false, false, 1.0f32, 0.0f32),
        ("NT", false, true, 1.0f32, 0.0f32),
        ("TN", true, false, 1.0f32, 0.0f32),
        ("TT", true, true, 0.5f32, 0.25f32),
    ];
    for (label, ta, tb, alpha, beta) in configs {
        d_c.copy_from_bf16(&c_init_host)?;
        unsafe {
            dev.gemm_bf16_raw(
                m as i32,
                n as i32,
                k as i32,
                d_a.as_bf16_ptr(),
                ta,
                d_b.as_bf16_ptr(),
                tb,
                d_c.as_bf16_mut_ptr(),
                alpha,
                beta,
            )?;
        }
        dev.sync()?;
        let gpu_c: Vec<f32> = d_c
            .copy_to_bf16(m * n)?
            .into_iter()
            .map(|v| v.to_f32())
            .collect();
        let cpu_c = cpu_gemm_f32(m, n, k, &a_f32, ta, &b_f32, tb, &c_init_f32, alpha, beta);
        let err = rel_l2_err(&gpu_c, &cpu_c);
        if err >= 1e-2 {
            return Err(format!("GEMM {label} rel_l2_err={err:.6e} >= 1e-2"));
        }
        println!(
            "[2/5] GEMM {label}   : PASS (m={m}, n={n}, k={k}, alpha={alpha}, beta={beta}, rel_l2_err={err:.3e})"
        );
    }

    // 3. Large Anima DiT MLP-shaped BF16 GEMM benchmark
    let bm = 1280usize;
    let bn = 8192usize;
    let bk = 2048usize;
    let mut big_a = GpuBuf::alloc_bf16(bm * bk)?;
    let mut big_b = GpuBuf::alloc_bf16(bk * bn)?;
    let mut big_c = GpuBuf::alloc_bf16(bm * bn)?;
    big_a.zero()?;
    big_b.zero()?;
    big_c.zero()?;

    for _ in 0..3 {
        unsafe {
            dev.gemm_bf16_raw(
                bm as i32,
                bn as i32,
                bk as i32,
                big_a.as_bf16_ptr(),
                false,
                big_b.as_bf16_ptr(),
                false,
                big_c.as_bf16_mut_ptr(),
                1.0,
                0.0,
            )?;
        }
    }
    dev.sync()?;

    let iters = 10;
    let tb0 = Instant::now();
    for _ in 0..iters {
        unsafe {
            dev.gemm_bf16_raw(
                bm as i32,
                bn as i32,
                bk as i32,
                big_a.as_bf16_ptr(),
                false,
                big_b.as_bf16_ptr(),
                false,
                big_c.as_bf16_mut_ptr(),
                1.0,
                0.0,
            )?;
        }
    }
    dev.sync()?;
    let total_sec = tb0.elapsed().as_secs_f64();
    let avg_ms = (total_sec * 1000.0) / (iters as f64);
    let flops = 2.0 * (bm as f64) * (bn as f64) * (bk as f64);
    let tflops = (flops / (total_sec / (iters as f64))) / 1e12;
    println!(
        "[3/5] Anima GEMM: PASS (m={bm}, n={bn}, k={bk}, avg={avg_ms:.3} ms, throughput={tflops:.2} TFLOP/s BF16)"
    );

    // 4. GPU f32 <-> bf16 kernel roundtrip
    let n_cast = 16384usize;
    let exact_f32: Vec<f32> = fill_deterministic_f32(n_cast, 404)
        .into_iter()
        .map(|v| Bf16::from_f32(v).to_f32())
        .collect();
    let mut cast_f32_in = GpuBuf::alloc_f32(n_cast)?;
    let mut cast_bf16 = GpuBuf::alloc_bf16(n_cast)?;
    let mut cast_f32_out = GpuBuf::alloc_f32(n_cast)?;
    cast_f32_in.copy_from_f32(&exact_f32)?;
    unsafe {
        dev.f32_to_bf16_raw(cast_f32_in.as_f32_ptr(), cast_bf16.as_bf16_mut_ptr(), n_cast)?;
        dev.bf16_to_f32_raw(cast_bf16.as_bf16_ptr(), cast_f32_out.as_f32_mut_ptr(), n_cast)?;
    }
    dev.sync()?;
    let roundtrip = cast_f32_out.copy_to_f32(n_cast)?;
    let max_abs = exact_f32
        .iter()
        .zip(roundtrip.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    if max_abs > 0.0 {
        return Err(format!("GPU f32<->bf16 cast roundtrip max_abs={max_abs} > 0"));
    }
    println!("[4/5] BF16 Cast : PASS (n={n_cast}, max_abs_err={max_abs:.1e})");

    // 5. Safetensors write/read roundtrip
    let mut tmp = std::env::temp_dir();
    tmp.push(format!("tsuki_selftest_{}.safetensors", std::process::id()));
    let mut meta = BTreeMap::new();
    meta.insert("engine".to_string(), "tsuki-anima-rs".to_string());
    let mut bytes = Vec::with_capacity(a_host.len() * 2);
    for v in &a_host {
        bytes.extend_from_slice(&v.0.to_le_bytes());
    }
    write_safetensors(
        &tmp,
        &meta,
        &[WriteTensor {
            name: "test.weight",
            dtype: DType::BF16,
            shape: &[m, k],
            data: &bytes,
        }],
    )?;
    let st = SafetensorsFile::open(&tmp)?;
    let back = st.read_as_bf16("test.weight")?;
    let _ = std::fs::remove_file(&tmp);
    if back != a_host {
        return Err("Safetensors BF16 roundtrip mismatch".to_string());
    }
    println!("[5/6] Safetensors: PASS ({} elems verified)", back.len());

    // 6. Softmax NaN propagation check (under --use_fast_math)
    let nan_row = [
        Bf16::from_f32(1.0),
        Bf16::from_f32(f32::NAN),
        Bf16::from_f32(0.5),
        Bf16::from_f32(-1.0),
    ];
    let mut d_nan = GpuBuf::alloc_bf16(4)?;
    d_nan.copy_from_bf16(&nan_row)?;
    unsafe {
        dev.softmax_rows_bf16_raw(d_nan.as_bf16_mut_ptr(), 1, 4)?;
    }
    dev.sync()?;
    let nan_out = d_nan.copy_to_bf16(4)?;
    if !nan_out.iter().all(|v| v.to_f32().is_nan()) {
        return Err(format!(
            "Softmax NaN propagation failed: got {:?}",
            nan_out.iter().map(|v| v.to_f32()).collect::<Vec<_>>()
        ));
    }
    println!("[6/6] SoftmaxNaN: PASS (NaN preserved across row)");
    println!("SELFTEST OK");
    Ok(())
}

fn cmd_encode_text(args: &[String]) -> Result<(), String> {
    let mut qwen3_path: Option<PathBuf> = None;
    let mut dit_path: Option<PathBuf> = None;
    let mut qwen_tok_dir: Option<PathBuf> = None;
    let mut t5_tok_path: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut max_len: usize = ANIMA_CONTEXT_LEN;
    let mut pad_context: usize = ANIMA_CONTEXT_LEN;
    let mut device_id = 0i32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--qwen3" => {
                i += 1;
                qwen3_path = Some(PathBuf::from(args.get(i).ok_or("Missing --qwen3 value")?));
            }
            "--dit" => {
                i += 1;
                dit_path = Some(PathBuf::from(args.get(i).ok_or("Missing --dit value")?));
            }
            "--qwen-tok-dir" => {
                i += 1;
                qwen_tok_dir = Some(PathBuf::from(args.get(i).ok_or("Missing --qwen-tok-dir value")?));
            }
            "--t5-tok" => {
                i += 1;
                t5_tok_path = Some(PathBuf::from(args.get(i).ok_or("Missing --t5-tok value")?));
            }
            "--prompt" => {
                i += 1;
                prompt = Some(args.get(i).ok_or("Missing --prompt value")?.clone());
            }
            "--prompt-file" => {
                i += 1;
                let p = args.get(i).ok_or("Missing --prompt-file value")?;
                let txt = std::fs::read_to_string(p)
                    .map_err(|e| format!("Failed reading prompt file {p:?}: {e}"))?;
                prompt = Some(txt.trim().to_string());
            }
            "--max-len" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --max-len value")?;
                max_len = v.parse().map_err(|_| format!("Invalid --max-len {v:?}"))?;
            }
            "--pad-context" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --pad-context value")?;
                pad_context = v.parse().map_err(|_| format!("Invalid --pad-context {v:?}"))?;
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("Missing --out value")?));
            }
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --device value")?;
                device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            other => return Err(format!("Unknown encode-text argument: {other}")),
        }
        i += 1;
    }

    let qwen3_p = qwen3_path.ok_or("--qwen3 is required")?;
    let dit_p = dit_path.ok_or("--dit is required")?;
    let qwen_dir = qwen_tok_dir.ok_or("--qwen-tok-dir is required")?;
    let t5_file = t5_tok_path.ok_or("--t5-tok is required")?;
    let prompt_str = prompt.ok_or("--prompt or --prompt-file is required")?;

    let t_tok0 = Instant::now();
    let q_tok = QwenTokenizer::from_dir(&qwen_dir)?;
    let t_tok = T5Tokenizer::from_json_file(&t5_file)?;
    let qwen_ids = normalize_qwen_ids(&q_tok.encode(&prompt_str), max_len);
    let t5_ids = normalize_t5_ids(&t_tok.encode(&prompt_str), max_len, t_tok.eos_id());
    let tok_ms = t_tok0.elapsed().as_secs_f64() * 1000.0;

    let t_load0 = Instant::now();
    let dev = CudaDevice::init(device_id)?;
    let qwen_enc = Qwen3Encoder::load(&dev, &qwen3_p)?;
    let adapter = LlmAdapter::load(&dev, &dit_p)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let t_q0 = Instant::now();
    let qwen_hidden = qwen_enc.encode(&dev, &qwen_ids)?;
    let qwen_ms = t_q0.elapsed().as_secs_f64() * 1000.0;

    let t_a0 = Instant::now();
    let raw_adapter_out = adapter.forward(
        &dev,
        &qwen_hidden,
        qwen_ids.len(),
        &t5_ids,
        None,
        None,
    )?;
    let (adapter_out, out_ctx_len) = if pad_context > 0 {
        (
            pad_or_truncate_context_bf16(&raw_adapter_out, t5_ids.len(), pad_context)?,
            pad_context,
        )
    } else {
        (raw_adapter_out, t5_ids.len())
    };
    let adapter_ms = t_a0.elapsed().as_secs_f64() * 1000.0;

    println!("=== tsuki-anima-rs encode-text ===");
    println!(
        "Tokenize   : {:.2} ms (qwen_len={}, t5_len={}, ctx_len={})",
        tok_ms,
        qwen_ids.len(),
        t5_ids.len(),
        out_ctx_len
    );
    println!("Model Load : {:.2} ms", load_ms);
    println!("Qwen3-0.6B : {:.2} ms", qwen_ms);
    println!("LLMAdapter : {:.2} ms", adapter_ms);
    println!("qwen_ids   : {:?}", qwen_ids);
    println!("t5_ids     : {:?}", t5_ids);

    if let Some(out_p) = out_path {
        let mut q_bytes = Vec::with_capacity(qwen_ids.len() * 4);
        for &v in &qwen_ids {
            q_bytes.extend_from_slice(&(v as i32).to_le_bytes());
        }
        let mut t_bytes = Vec::with_capacity(t5_ids.len() * 4);
        for &v in &t5_ids {
            t_bytes.extend_from_slice(&(v as i32).to_le_bytes());
        }
        let mut qh_bytes = Vec::with_capacity(qwen_hidden.len() * 2);
        for v in &qwen_hidden {
            qh_bytes.extend_from_slice(&v.0.to_le_bytes());
        }
        let mut ad_bytes = Vec::with_capacity(adapter_out.len() * 2);
        for v in &adapter_out {
            ad_bytes.extend_from_slice(&v.0.to_le_bytes());
        }

        let meta = BTreeMap::new();
        write_safetensors(
            &out_p,
            &meta,
            &[
                WriteTensor {
                    name: "qwen_ids",
                    dtype: DType::I32,
                    shape: &[qwen_ids.len()],
                    data: &q_bytes,
                },
                WriteTensor {
                    name: "t5_ids",
                    dtype: DType::I32,
                    shape: &[t5_ids.len()],
                    data: &t_bytes,
                },
                WriteTensor {
                    name: "qwen_hidden",
                    dtype: DType::BF16,
                    shape: &[qwen_ids.len(), QWEN3_HIDDEN],
                    data: &qh_bytes,
                },
                WriteTensor {
                    name: "adapter_out",
                    dtype: DType::BF16,
                    shape: &[out_ctx_len, ADAPTER_DIM],
                    data: &ad_bytes,
                },
            ],
        )?;
        println!("Saved      : {}", out_p.display());
    }
    Ok(())
}

fn cmd_encode_image(args: &[String]) -> Result<(), String> {
    let mut vae_path: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut input_tensor_path: Option<PathBuf> = None;
    let mut width_opt: Option<u32> = None;
    let mut height_opt: Option<u32> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut device_id = 0i32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vae" => {
                i += 1;
                vae_path = Some(PathBuf::from(args.get(i).ok_or("Missing --vae value")?));
            }
            "--image" => {
                i += 1;
                image_path = Some(PathBuf::from(args.get(i).ok_or("Missing --image value")?));
            }
            "--input-tensor" => {
                i += 1;
                input_tensor_path = Some(PathBuf::from(args.get(i).ok_or("Missing --input-tensor value")?));
            }
            "--width" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --width value")?;
                width_opt = Some(v.parse().map_err(|_| format!("Invalid --width {v:?}"))?);
            }
            "--height" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --height value")?;
                height_opt = Some(v.parse().map_err(|_| format!("Invalid --height {v:?}"))?);
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("Missing --out value")?));
            }
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --device value")?;
                device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            other => return Err(format!("Unknown encode-image argument: {other}")),
        }
        i += 1;
    }

    let vae_p = vae_path.ok_or("--vae is required")?;
    let t_prep0 = Instant::now();
    let (pixels_nhwc, h, w): (Vec<Bf16>, usize, usize) = if let Some(in_p) = input_tensor_path {
        let st = SafetensorsFile::open(&in_p)?;
        let meta = st
            .tensor("pixels")
            .ok_or_else(|| format!("Input tensor file {:?} missing 'pixels' tensor", in_p))?;
        let vals = st.read_as_bf16("pixels")?;
        match meta.shape.as_slice() {
            [hh, ww, 3] => (vals, *hh, *ww),
            [1, 3, hh, ww] | [1, 3, 1, hh, ww] => {
                let (h_px, w_px) = (*hh, *ww);
                let hw = h_px * w_px;
                let mut nhwc = vec![Bf16::ZERO; hw * 3];
                for y in 0..h_px {
                    for x in 0..w_px {
                        let p = y * w_px + x;
                        nhwc[p * 3] = vals[p];
                        nhwc[p * 3 + 1] = vals[hw + p];
                        nhwc[p * 3 + 2] = vals[2 * hw + p];
                    }
                }
                (nhwc, h_px, w_px)
            }
            other => {
                return Err(format!(
                    "Unsupported 'pixels' shape {other:?}; expected [H,W,3] or [1,3,H,W]"
                ));
            }
        }
    } else if let Some(img_p) = image_path {
        let (bw, bh) = match (width_opt, height_opt) {
            (Some(ww), Some(hh)) => (ww, hh),
            _ => {
                let (ow, oh) = probe_image_dimensions(&img_p)?;
                let target_area = (width_opt.unwrap_or(896) as u64) * (height_opt.unwrap_or(1152) as u64);
                pick_bucket_reso(ow, oh, target_area, 512, 1536, 64)
            }
        };
        let (buf, _ow, _oh) = load_and_preprocess_image(&img_p, bw, bh)?;
        (buf, bh as usize, bw as usize)
    } else {
        return Err("Either --image or --input-tensor is required".to_string());
    };
    let prep_ms = t_prep0.elapsed().as_secs_f64() * 1000.0;

    let t_load0 = Instant::now();
    let dev = CudaDevice::init(device_id)?;
    let vae = WanVaeEncoder::load(&dev, &vae_p)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let t_enc0 = Instant::now();
    let latent = vae.encode_nhwc(&dev, &pixels_nhwc, h, w)?;
    let enc_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;
    let h_lat = h / 8;
    let w_lat = w / 8;

    let (mut mn, mut mx, mut sq) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
    for v in &latent {
        let fv = v.to_f32() as f64;
        if fv < mn {
            mn = fv;
        }
        if fv > mx {
            mx = fv;
        }
        sq += fv * fv;
    }

    println!("=== tsuki-anima-rs encode-image ===");
    println!("Preprocess : {:.2} ms ({w}x{h} -> latent [1, 16, 1, {h_lat}, {w_lat}])", prep_ms);
    println!("VAE Load   : {:.2} ms", load_ms);
    println!("VAE Encode : {:.2} ms", enc_ms);
    println!("Latent Stat: min={:.6}, max={:.6}, l2={:.6}", mn, mx, sq.sqrt());

    if let Some(out_p) = out_path {
        let mut lat_bytes = Vec::with_capacity(latent.len() * 2);
        for v in &latent {
            lat_bytes.extend_from_slice(&v.0.to_le_bytes());
        }
        let mut px_bytes = Vec::with_capacity(pixels_nhwc.len() * 2);
        for v in &pixels_nhwc {
            px_bytes.extend_from_slice(&v.0.to_le_bytes());
        }
        let meta = BTreeMap::new();
        write_safetensors(
            &out_p,
            &meta,
            &[
                WriteTensor {
                    name: "latent",
                    dtype: DType::BF16,
                    shape: &[1, VAE_Z_CHANNELS, 1, h_lat, w_lat],
                    data: &lat_bytes,
                },
                WriteTensor {
                    name: "pixels_nhwc",
                    dtype: DType::BF16,
                    shape: &[h, w, 3],
                    data: &px_bytes,
                },
            ],
        )?;
        println!("Saved      : {}", out_p.display());
    }
    Ok(())
}

fn cmd_dit_forward(args: &[String]) -> Result<(), String> {
    let mut dit_path: Option<PathBuf> = None;
    let mut latent_path: Option<PathBuf> = None;
    let mut context_path: Option<PathBuf> = None;
    let mut timestep: Option<f32> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut device_id = 0i32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dit" => {
                i += 1;
                dit_path = Some(PathBuf::from(args.get(i).ok_or("Missing --dit value")?));
            }
            "--latent" => {
                i += 1;
                latent_path = Some(PathBuf::from(args.get(i).ok_or("Missing --latent value")?));
            }
            "--context" => {
                i += 1;
                context_path = Some(PathBuf::from(args.get(i).ok_or("Missing --context value")?));
            }
            "--timestep" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --timestep value")?;
                timestep = Some(v.parse().map_err(|_| format!("Invalid --timestep {v:?}"))?);
            }
            "--out" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("Missing --out value")?));
            }
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --device value")?;
                device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            other => return Err(format!("Unknown dit-forward argument: {other}")),
        }
        i += 1;
    }

    let dit_p = dit_path.ok_or("--dit is required")?;
    let lat_p = latent_path.ok_or("--latent is required")?;
    let ctx_p = context_path.ok_or("--context is required")?;
    let ts_val = timestep.ok_or("--timestep is required")?;

    let lat_st = SafetensorsFile::open(&lat_p)?;
    let lat_meta = lat_st
        .tensor("latent")
        .ok_or_else(|| format!("Missing 'latent' tensor in {:?}", lat_p))?;
    let (t_frames, h, w) = match lat_meta.shape.as_slice() {
        [1, c, t, h, w] | [c, t, h, w] if *c == DIT_IN_CHANNELS => (*t, *h, *w),
        [c, h, w] if *c == DIT_IN_CHANNELS => (1usize, *h, *w),
        other => {
            return Err(format!(
                "Unexpected latent shape {:?} (expected [1, {DIT_IN_CHANNELS}, T, H, W], [{DIT_IN_CHANNELS}, T, H, W], or [{DIT_IN_CHANNELS}, H, W])",
                other
            ));
        }
    };
    let latent = lat_st.read_as_bf16("latent")?;

    let ctx_st = SafetensorsFile::open(&ctx_p)?;
    let ctx_key = if ctx_st.tensor("adapter_out").is_some() {
        "adapter_out"
    } else if ctx_st.tensor("context").is_some() {
        "context"
    } else {
        return Err(format!("Missing 'adapter_out' or 'context' tensor in {:?}", ctx_p));
    };
    let ctx_meta = ctx_st.tensor(ctx_key).unwrap();
    let ctx_len = match ctx_meta.shape.as_slice() {
        [l, d] | [1, l, d] if *d == DIT_CTX_DIM => *l,
        other => {
            return Err(format!(
                "Unexpected context shape {:?} for {ctx_key:?} (expected [L, {DIT_CTX_DIM}] or [1, L, {DIT_CTX_DIM}])",
                other
            ));
        }
    };
    let context = ctx_st.read_as_bf16(ctx_key)?;
    if ctx_len < ANIMA_CONTEXT_LEN {
        eprintln!(
            "[WARN] context length {ctx_len} < {ANIMA_CONTEXT_LEN} (Anima/ComfyUI expects {ANIMA_CONTEXT_LEN} zero-padded context)"
        );
    }

    let t_load0 = Instant::now();
    let dev = CudaDevice::init(device_id)?;
    let dit = AnimaDiT::load(&dev, &dit_p)?;
    let load_ms = t_load0.elapsed().as_secs_f64() * 1000.0;

    let timesteps = vec![ts_val; t_frames];
    let t_fwd0 = Instant::now();
    let (pred, peak_bytes) = dit.forward(&dev, &latent, t_frames, h, w, &timesteps, &context, ctx_len)?;
    let fwd_ms = t_fwd0.elapsed().as_secs_f64() * 1000.0;

    let (mut mn, mut mx, mut sq) = (f64::INFINITY, f64::NEG_INFINITY, 0.0f64);
    for v in &pred {
        let fv = v.to_f32() as f64;
        if fv < mn {
            mn = fv;
        }
        if fv > mx {
            mx = fv;
        }
        sq += fv * fv;
    }

    println!("=== tsuki-anima-rs dit-forward ===");
    println!("Load       : {:.2} ms", load_ms);
    println!(
        "Forward    : {:.2} ms ([1, 16, {t_frames}, {h}, {w}], ctx_len={ctx_len}, t={ts_val})",
        fwd_ms
    );
    println!("Peak Arena : {:.2} MiB", (peak_bytes as f64) / (1024.0 * 1024.0));
    println!("Pred Stat  : min={:.6}, max={:.6}, l2={:.6}", mn, mx, sq.sqrt());

    if let Some(out_p) = out_path {
        let mut pred_bytes = Vec::with_capacity(pred.len() * 2);
        for v in &pred {
            pred_bytes.extend_from_slice(&v.0.to_le_bytes());
        }
        let meta = BTreeMap::new();
        write_safetensors(
            &out_p,
            &meta,
            &[WriteTensor {
                name: "pred",
                dtype: DType::BF16,
                shape: &[1, DIT_IN_CHANNELS, t_frames, h, w],
                data: &pred_bytes,
            }],
        )?;
        println!("Saved      : {}", out_p.display());
    }
    Ok(())
}

fn load_dit_latent_and_context(
    lat_p: &PathBuf,
    ctx_p: &PathBuf,
) -> Result<(Vec<Bf16>, usize, usize, usize, Vec<Bf16>, usize), String> {
    let lat_st = SafetensorsFile::open(lat_p)?;
    let lat_meta = lat_st
        .tensor("latent")
        .ok_or_else(|| format!("Missing 'latent' tensor in {:?}", lat_p))?;
    let (t_frames, h, w) = match lat_meta.shape.as_slice() {
        [1, c, t, h, w] | [c, t, h, w] if *c == DIT_IN_CHANNELS => (*t, *h, *w),
        [c, h, w] if *c == DIT_IN_CHANNELS => (1usize, *h, *w),
        other => {
            return Err(format!(
                "Unexpected latent shape {:?} (expected [1, {DIT_IN_CHANNELS}, T, H, W])",
                other
            ));
        }
    };
    let latent = lat_st.read_as_bf16("latent")?;

    let ctx_st = SafetensorsFile::open(ctx_p)?;
    let ctx_key = if ctx_st.tensor("adapter_out").is_some() {
        "adapter_out"
    } else if ctx_st.tensor("context").is_some() {
        "context"
    } else {
        return Err(format!("Missing 'adapter_out' or 'context' tensor in {:?}", ctx_p));
    };
    let ctx_meta = ctx_st.tensor(ctx_key).unwrap();
    let ctx_len = match ctx_meta.shape.as_slice() {
        [l, d] | [1, l, d] if *d == DIT_CTX_DIM => *l,
        other => {
            return Err(format!("Unexpected context shape {:?} for {ctx_key:?}", other));
        }
    };
    let context = ctx_st.read_as_bf16(ctx_key)?;
    Ok((latent, t_frames, h, w, context, ctx_len))
}

fn cmd_dit_gradcheck(args: &[String]) -> Result<(), String> {
    let mut dit_path: Option<PathBuf> = None;
    let mut latent_path: Option<PathBuf> = None;
    let mut context_path: Option<PathBuf> = None;
    let mut target_path: Option<PathBuf> = None;
    let mut lora_in_path: Option<PathBuf> = None;
    let mut grads_out_path: Option<PathBuf> = None;
    let mut step_out_path: Option<PathBuf> = None;
    let mut timestep: Option<f32> = None;
    let mut rank: Option<usize> = None;
    let mut alpha: Option<f32> = None;
    let mut mu_cfg = YunagiNorMuonConfig::default();
    let mut device_id = 0i32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dit" => { i += 1; dit_path = Some(PathBuf::from(args.get(i).ok_or("Missing --dit")?)); }
            "--latent" => { i += 1; latent_path = Some(PathBuf::from(args.get(i).ok_or("Missing --latent")?)); }
            "--context" => { i += 1; context_path = Some(PathBuf::from(args.get(i).ok_or("Missing --context")?)); }
            "--target" => { i += 1; target_path = Some(PathBuf::from(args.get(i).ok_or("Missing --target")?)); }
            "--lora-in" => { i += 1; lora_in_path = Some(PathBuf::from(args.get(i).ok_or("Missing --lora-in")?)); }
            "--grads-out" => { i += 1; grads_out_path = Some(PathBuf::from(args.get(i).ok_or("Missing --grads-out")?)); }
            "--step-out" => { i += 1; step_out_path = Some(PathBuf::from(args.get(i).ok_or("Missing --step-out")?)); }
            "--timestep" => { i += 1; timestep = Some(args.get(i).ok_or("Missing --timestep")?.parse().map_err(|e| format!("Invalid --timestep: {e}"))?); }
            "--rank" => { i += 1; rank = Some(args.get(i).ok_or("Missing --rank")?.parse().map_err(|e| format!("Invalid --rank: {e}"))?); }
            "--alpha" => { i += 1; alpha = Some(args.get(i).ok_or("Missing --alpha")?.parse().map_err(|e| format!("Invalid --alpha: {e}"))?); }
            "--lr" => { i += 1; mu_cfg.lr = args.get(i).ok_or("Missing --lr")?.parse().map_err(|e| format!("Invalid --lr: {e}"))?; }
            "--tau" => { i += 1; let v: f64 = args.get(i).ok_or("Missing --tau")?.parse().map_err(|e| format!("Invalid --tau: {e}"))?; mu_cfg.tau_start = v; mu_cfg.tau_end = None; }
            "--momentum" => { i += 1; mu_cfg.momentum = args.get(i).ok_or("Missing --momentum")?.parse().map_err(|e| format!("Invalid --momentum: {e}"))?; }
            "--beta2" => { i += 1; mu_cfg.beta2 = args.get(i).ok_or("Missing --beta2")?.parse().map_err(|e| format!("Invalid --beta2: {e}"))?; }
            "--wd" => { i += 1; mu_cfg.weight_decay = args.get(i).ok_or("Missing --wd")?.parse().map_err(|e| format!("Invalid --wd: {e}"))?; }
            "--rms-scale" => { i += 1; mu_cfg.rms_scale = args.get(i).ok_or("Missing --rms-scale")?.parse().map_err(|e| format!("Invalid --rms-scale: {e}"))?; }
            "--device" => { i += 1; device_id = args.get(i).ok_or("Missing --device")?.parse().map_err(|e| format!("Invalid --device: {e}"))?; }
            other => return Err(format!("Unknown dit-gradcheck argument: {other}")),
        }
        i += 1;
    }

    let dit_p = dit_path.ok_or("--dit is required")?;
    let lat_p = latent_path.ok_or("--latent is required")?;
    let ctx_p = context_path.ok_or("--context is required")?;
    let tgt_p = target_path.ok_or("--target is required")?;
    let lora_p = lora_in_path.ok_or("--lora-in is required")?;
    let grads_p = grads_out_path.ok_or("--grads-out is required")?;
    let ts_val = timestep.ok_or("--timestep is required")?;
    let rank_val = rank.ok_or("--rank is required")?;
    let alpha_val = alpha.ok_or("--alpha is required")?;

    let (latent, t_frames, h, w, context, ctx_len) = load_dit_latent_and_context(&lat_p, &ctx_p)?;
    let tgt_st = SafetensorsFile::open(&tgt_p)?;
    let target = tgt_st.read_as_f32("target")?;
    if target.len() != latent.len() {
        return Err(format!("target len {} != latent len {}", target.len(), latent.len()));
    }

    let dev = CudaDevice::init(device_id)?;
    let dit = AnimaDiT::load(&dev, &dit_p)?;
    let mut ws = DiTTrainWorkspace::new_with_max_rank(t_frames, h, w, ctx_len, rank_val.max(32))?;
    let mut lora = LoraSet::new_default_2b(rank_val, alpha_val, 0, 0.0)?;
    lora.load_comfyui_safetensors(&lora_p)?;

    let t0 = Instant::now();
    let timesteps = vec![ts_val; t_frames];
    let loss = dit.forward_train_and_backward(
        &dev,
        &mut ws,
        &mut lora,
        &latent,
        &timesteps,
        &context,
        &target,
    )?;
    let step_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== tsuki-anima-rs dit-gradcheck ===");
    println!(
        "Fwd+Bwd    : {:.2} ms ([1, 16, {t_frames}, {h}, {w}], ctx_len={ctx_len}, r={rank_val})",
        step_ms
    );
    println!("MSE Loss   : {:.8}", loss);
    println!(
        "Peak Arena : {:.2} MiB (Train WS {:.2} MiB)",
        (ws.scratch_peak_bytes() as f64) / (1024.0 * 1024.0),
        (ws.total_vram_bytes() as f64) / (1024.0 * 1024.0)
    );

    struct GradBuf {
        name: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }
    let mut out_entries = Vec::with_capacity(lora.pairs.len() * 2 + 1);
    out_entries.push(GradBuf {
        name: "loss".to_string(),
        shape: vec![1],
        bytes: loss.to_le_bytes().to_vec(),
    });

    for p in &lora.pairs {
        let prefix = p.prefix();
        let g_down = p.grad_down.copy_to_f32(p.rank * p.in_dim)?;
        let mut down_bytes = Vec::with_capacity(g_down.len() * 4);
        for &v in &g_down {
            down_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let g_up = p.grad_up.copy_to_f32(p.out_dim * p.rank)?;
        let mut up_bytes = Vec::with_capacity(g_up.len() * 4);
        for &v in &g_up {
            up_bytes.extend_from_slice(&v.to_le_bytes());
        }
        out_entries.push(GradBuf {
            name: format!("{prefix}.lora_down.grad"),
            shape: vec![p.rank, p.in_dim],
            bytes: down_bytes,
        });
        out_entries.push(GradBuf {
            name: format!("{prefix}.lora_up.grad"),
            shape: vec![p.out_dim, p.rank],
            bytes: up_bytes,
        });
    }

    let write_tensors: Vec<WriteTensor<'_>> = out_entries
        .iter()
        .map(|e| WriteTensor {
            name: &e.name,
            dtype: DType::F32,
            shape: &e.shape,
            data: &e.bytes,
        })
        .collect();
    write_safetensors_atomic(&grads_p, &BTreeMap::new(), &write_tensors)?;
    println!("Grads Out  : {}", grads_p.display());

    if let Some(step_p) = step_out_path {
        mu_cfg.validate()?;
        let opt = YunagiNorMuon::try_new(mu_cfg)?;
        for p in &mut lora.pairs {
            let mut w_down = p.down.copy_to_f32(p.rank * p.in_dim)?;
            let g_down = p.grad_down.copy_to_f32(p.rank * p.in_dim)?;
            let mut st_down = MuonParamState::new(p.rank, p.in_dim);
            opt.step_matrix(&mut w_down, &g_down, p.rank, p.in_dim, &mut st_down, None, 1.0)?;
            p.down.copy_from_f32(&w_down)?;

            let mut w_up = p.up.copy_to_f32(p.out_dim * p.rank)?;
            let g_up = p.grad_up.copy_to_f32(p.out_dim * p.rank)?;
            let mut st_up = MuonParamState::new(p.out_dim, p.rank);
            opt.step_matrix(&mut w_up, &g_up, p.out_dim, p.rank, &mut st_up, None, 1.0)?;
            p.up.copy_from_f32(&w_up)?;
        }
        lora.export_comfyui_safetensors(&step_p, "gradcheck")?;
        println!("Step Out   : {}", step_p.display());
    }
    Ok(())
}

fn cmd_m32_parity(args: &[String]) -> Result<(), String> {
    let mut dit_path: Option<PathBuf> = None;
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut canary_cache_path: Option<PathBuf> = None;
    let mut device_id = 0i32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dit" => {
                i += 1;
                dit_path = Some(PathBuf::from(args.get(i).ok_or("Missing --dit")?));
            }
            "--input" => {
                i += 1;
                input_path = Some(PathBuf::from(args.get(i).ok_or("Missing --input")?));
            }
            "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(args.get(i).ok_or("Missing --output")?));
            }
            "--canary-cache" => {
                i += 1;
                canary_cache_path = Some(PathBuf::from(args.get(i).ok_or("Missing --canary-cache")?));
            }
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --device")?;
                device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            other => return Err(format!("Unknown m32-parity argument: {other}")),
        }
        i += 1;
    }

    let dit_p = dit_path.ok_or("m32-parity requires --dit")?;
    let in_p = input_path.ok_or("m32-parity requires --input")?;
    let out_p = output_path.ok_or("m32-parity requires --output")?;
    let cc_p = canary_cache_path.ok_or("m32-parity requires --canary-cache")?;

    let in_st = SafetensorsFile::open(&in_p)?;
    let x0_meta = in_st.tensor("x0").ok_or("Missing 'x0'")?;
    let (t_frames, h, w) = match x0_meta.shape.as_slice() {
        [1, c, t, h, w] if *c == DIT_IN_CHANNELS => (*t, *h, *w),
        other => return Err(format!("Expected x0 [1, 16, T, H, W], got {other:?}")),
    };
    let ctx_meta = in_st.tensor("context").ok_or("Missing 'context'")?;
    let ctx_len = match ctx_meta.shape.as_slice() {
        [l, d] | [1, l, d] if *d == DIT_CTX_DIM => *l,
        other => return Err(format!("Unexpected context shape {other:?}")),
    };

    let read_scalar_f32 = |name: &str| -> Result<f32, String> {
        let vals = in_st.read_as_f32(name)?;
        if vals.len() != 1 {
            return Err(format!("Expected 1-element scalar tensor {name:?}, got len {}", vals.len()));
        }
        Ok(vals[0])
    };
    let read_2d_shape = |name: &str| -> Result<(usize, usize), String> {
        let meta = in_st.tensor(name).ok_or_else(|| format!("Missing tensor {name:?}"))?;
        match meta.shape.as_slice() {
            [a, b] => Ok((*a, *b)),
            other => Err(format!("Expected 2D tensor {name:?}, got {other:?}")),
        }
    };

    let x0_f32 = in_st.read_as_f32("x0")?;
    let eps_canary_f32 = in_st.read_as_f32("eps_canary")?;
    let context_bf16 = in_st.read_as_bf16("context")?;
    let wb_xt_bf16 = in_st.read_as_bf16("wb_xt")?;
    let wb_target_f32 = in_st.read_as_f32("wb_target")?;
    let wb_t = read_scalar_f32("wb_t")?;
    let cal_xt_bf16 = in_st.read_as_bf16("cal_xt")?;
    let cal_target_f32 = in_st.read_as_f32("cal_target")?;
    let cal_t = read_scalar_f32("cal_t")?;
    let probe_xt_bf16 = in_st.read_as_bf16("probe_xt")?;
    let probe_t = read_scalar_f32("probe_t")?;

    let mse_vec = |a: &[f32], b: &[f32]| -> f64 {
        let mut s = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            s += d * d;
        }
        s / (a.len().max(1) as f64)
    };

    // --- Sub-check B (CPU): Isolated Woodbury + Merge ---
    let (iso_d_in, iso_k) = read_2d_shape("iso_q")?;
    let (g_r, g_c) = read_2d_shape("iso_g")?;
    let (iso_d_out, r_c) = read_2d_shape("iso_r")?;
    let (u0_d, iso_u0_r) = read_2d_shape("iso_u0")?;
    if g_r != iso_k || g_c != iso_k || r_c != iso_k || u0_d != iso_d_in {
        return Err("m32-parity: iso_* tensor dimension mismatch".to_string());
    }
    let (iso_rank1, a1_in) = read_2d_shape("iso_a1")?;
    let (b1_out, b1_r) = read_2d_shape("iso_b1")?;
    let (iso_rank2, a2_in) = read_2d_shape("iso_a2")?;
    let (b2_out, b2_r) = read_2d_shape("iso_b2")?;
    if a1_in != iso_d_in || b1_out != iso_d_out || b1_r != iso_rank1 || a2_in != iso_d_in || b2_out != iso_d_out || b2_r != iso_rank2 {
        return Err("m32-parity: iso_a*/iso_b* dimension mismatch".to_string());
    }
    let iso_rank = iso_rank1.max(iso_rank2).max(1);
    let iso_q = in_st.read_as_f32("iso_q")?;
    let iso_g = in_st.read_as_f32("iso_g")?;
    let iso_r = in_st.read_as_f32("iso_r")?;
    let iso_u0_f32 = in_st.read_as_f32("iso_u0")?;
    let iso_u0 = U0Tensor {
        data: iso_u0_f32,
        d_in: iso_d_in,
        r: iso_u0_r,
    };
    let cfg_rrr = WoodburySolveConfig {
        ridge_lambda: 1e-2,
        rank: iso_rank,
        rel_ridge: 0.25,
        spectral_ridge: 0.0,
        use_rrr: true,
        balance_factors: true,
    };
    let (iso_rrr_delta, iso_rrr_diag) = solve_and_compress_host(
        &iso_q, &iso_g, &iso_r, iso_d_in, iso_d_out, iso_k, 100.0, 100, &cfg_rrr, Some(&iso_u0),
    )?;
    let cfg_ridge = WoodburySolveConfig {
        use_rrr: false,
        ..cfg_rrr.clone()
    };
    let (iso_ridge_delta, _) = solve_and_compress_host(
        &iso_q, &iso_g, &iso_r, iso_d_in, iso_d_out, iso_k, 100.0, 100, &cfg_ridge, Some(&iso_u0),
    )?;

    let iso_a1 = in_st.read_as_f32("iso_a1")?;
    let iso_b1 = in_st.read_as_f32("iso_b1")?;
    let iso_a2 = in_st.read_as_f32("iso_a2")?;
    let iso_b2 = in_st.read_as_f32("iso_b2")?;
    let mut p1_map = BTreeMap::new();
    p1_map.insert(
        "blocks.0.mlp.layer1".to_string(),
        LoraDelta {
            down: iso_a1,
            up: iso_b1,
            rank: iso_rank1,
            in_dim: iso_d_in,
            out_dim: iso_d_out,
        },
    );
    let mut p2_map = BTreeMap::new();
    p2_map.insert(
        "blocks.0.mlp.layer1".to_string(),
        LoraDelta {
            down: iso_a2,
            up: iso_b2,
            rank: iso_rank2,
            in_dim: iso_d_in,
            out_dim: iso_d_out,
        },
    );
    let mut u0_iso_map = BTreeMap::new();
    u0_iso_map.insert("blocks.0.mlp.layer1".to_string(), iso_u0);
    let merged_iso = merge_multipass_loras(&p1_map, &p2_map, 0.5, iso_rank, Some(&u0_iso_map))?;
    let iso_merge_delta = &merged_iso["blocks.0.mlp.layer1"];

    // --- NNQP & TimestepSampler CPU checks ---
    let (nnqp_m, nnqp_cols) = read_2d_shape("nnqp_h")?;
    if nnqp_m != nnqp_cols {
        return Err(format!("m32-parity: nnqp_h must be square, got {nnqp_m}x{nnqp_cols}"));
    }
    let nnqp_h: Vec<f64> = in_st.read_as_f32("nnqp_h")?.into_iter().map(|v| v as f64).collect();
    let nnqp_rhs: Vec<f64> = in_st.read_as_f32("nnqp_rhs")?.into_iter().map(|v| v as f64).collect();
    let nnqp_sol_f32: Vec<f32> = solve_nnqp(&nnqp_h, &nnqp_rhs, nnqp_m, 250)?
        .into_iter()
        .map(|v| v as f32)
        .collect();

    let mut ts_style =
        RayFlowTimestepSampler::new(0.03, 0.95, 8, TimestepPrior::Style, 0.5, 0.25, 0.85, (0.25, 4.0))?;
    let ts_logit =
        RayFlowTimestepSampler::new(0.03, 0.95, 8, TimestepPrior::LogitNormal, 0.5, 0.25, 0.85, (0.25, 4.0))?;
    let style_p_f32: Vec<f32> = ts_style.p.iter().map(|&v| v as f32).collect();
    let logit_p_f32: Vec<f32> = ts_logit.p.iter().map(|&v| v as f32).collect();
    ts_style.update(&[0.10, 0.45, 0.85], &[2.5, 1.0, 0.4]);
    let ts_q_after_f32: Vec<f32> = ts_style.sampling_probs().iter().map(|&v| v as f32).collect();

    let dev = CudaDevice::init(device_id)?;
    let dit = AnimaDiT::load(&dev, &dit_p)?;
    let num_blocks = dit.num_blocks();
    let target_kinds = [
        LoraTargetKind::SelfOut,
        LoraTargetKind::CrossOut,
        LoraTargetKind::MlpLayer1,
        LoraTargetKind::MlpLayer2,
    ];
    let rank_out = 8usize;

    let mut u0_by_bucket = BTreeMap::new();
    let mut s0_by_bucket = BTreeMap::new();
    let mut base_velocities = BTreeMap::new();
    let mut canary_comb_u0 = BTreeMap::new();

    {
        let mut ws = DiTWorkspace::new_with_max_lora_rank(t_frames, h, w, ctx_len, rank_out)?;
        let mut canary_scratch = CanaryGpuScratch::new();

        // --- Sub-check A (GPU): 3-bucket Canary U0 extraction + save ---
        for &(b_name, sigma) in &BUCKET_REP_SIGMA {
            let (xt_b, _) = build_rf_noisy_sample(&x0_f32, &eps_canary_f32, sigma)?;
            let mut sketches: BTreeMap<String, IncrementalSubspaceSketch> = BTreeMap::new();
            for blk_idx in 0..num_blocks {
                for &k in &target_kinds {
                    let lname = layer_name(blk_idx, k);
                    let (d_in, _) = k.dims(
                        tsuki_anima_rs::dit::DIT_DIM,
                        tsuki_anima_rs::dit::DIT_MLP_DIM,
                        DIT_CTX_DIM,
                    );
                    let r0_eff = rank_out.min((d_in / 2).max(1));
                    let seed = 2026u64.wrapping_add(stable_name_seed(&format!("{b_name}:{lname}")));
                    sketches.insert(
                        lname,
                        IncrementalSubspaceSketch::new(d_in, r0_eff, 16, 2048, seed),
                    );
                }
            }

            let v_pred_bf16 = dit.forward_capture_layer_inputs_gpu(
                &dev,
                &mut ws,
                &xt_b,
                &vec![sigma; t_frames],
                &context_bf16,
                LoraEvalSpec::default(),
                &target_kinds,
                |blk_idx, kind, d_ptr, n_tok, _d_in| {
                    let lname = layer_name(blk_idx, kind);
                    if let Some(sk) = sketches.get_mut(&lname) {
                        unsafe { sk.update_gpu_bf16(&dev, &mut canary_scratch, d_ptr, n_tok)? };
                    }
                    Ok(())
                },
            )?;

            let mut u0_blk = BTreeMap::new();
            let mut s0_blk = BTreeMap::new();
            for (lname, sk) in &mut sketches {
                let (u0_d, s0_d, r_act) = sk.finalize_with_singular_values_gpu(&dev, &mut canary_scratch)?;
                u0_blk.insert(
                    lname.clone(),
                    U0Tensor {
                        data: u0_d,
                        d_in: sk.d_in,
                        r: r_act,
                    },
                );
                s0_blk.insert(lname.clone(), s0_d);
            }
            u0_by_bucket.insert(b_name.to_string(), u0_blk);
            s0_by_bucket.insert(b_name.to_string(), s0_blk);
            base_velocities.insert(
                b_name.to_string(),
                VelocityTensor {
                    data: v_pred_bf16.into_iter().map(|v| v.to_f32()).collect(),
                    shape: vec![1, DIT_IN_CHANNELS, t_frames, h, w],
                },
            );
        }
    }

    let canary_cache = CanaryNullSpaceCache {
        algo_version: tsuki_anima_rs::canary::CANARY_CACHE_ALGO_VERSION.to_string(),
        r0: 8,
        model_fingerprint: "m32_parity".to_string(),
        canary_hash: "m32_parity".to_string(),
        extract_seed: 2026,
        u0_max_tokens: 2048,
        u0_by_bucket,
        s0_by_bucket,
        base_velocities,
    };
    canary_cache.save(&cc_p)?;
    let reloaded_canary = CanaryNullSpaceCache::load(&cc_p)?;
    let vel_shape = [1, DIT_IN_CHANNELS, t_frames, h, w];
    let expected_layer_names: Vec<String> = (0..num_blocks)
        .flat_map(|b| target_kinds.iter().map(move |&k| layer_name(b, k)))
        .collect();
    if !reloaded_canary.validate_match(
        8,
        "m32_parity",
        "m32_parity",
        2026,
        2048,
        &expected_layer_names,
        Some(&vel_shape),
    ) {
        return Err("CanaryNullSpaceCache save/load validate_match failed".to_string());
    }

    let mut style_bw = BTreeMap::new();
    style_bw.insert("high".to_string(), 0.5);
    style_bw.insert("mid".to_string(), 1.0);
    style_bw.insert("low".to_string(), 1.5);
    for blk_idx in 0..num_blocks {
        for &k in &target_kinds {
            let lname = layer_name(blk_idx, k);
            if let Some(u) = canary_cache.get_combined_u0(&lname, Some(&style_bw), Some(8))? {
                canary_comb_u0.insert(lname, u);
            }
        }
    }

    // --- Sub-check C (GPU): End-to-End Exact-Backward Woodbury ---
    let mut wb_accs: BTreeMap<(usize, LoraTargetKind), WoodburyTargetStats> = BTreeMap::new();
    for blk_idx in 0..num_blocks {
        for &k in &target_kinds {
            let lname = layer_name(blk_idx, k);
            let q_key = format!("wb_q.{lname}");
            if let Some(q_meta) = in_st.tensor(&q_key) {
                let q_host = in_st.read_as_f32(&q_key)?;
                let (d_in, d_out) = k.dims(
                    tsuki_anima_rs::dit::DIT_DIM,
                    tsuki_anima_rs::dit::DIT_MLP_DIM,
                    DIT_CTX_DIM,
                );
                let (q_d_in, sketch_k) = match q_meta.shape.as_slice() {
                    [a, b] if *a == d_in && *b > 0 => (*a, *b),
                    other => {
                        return Err(format!(
                            "Unexpected shape {:?} for {q_key:?} (expected [{d_in}, K])",
                            other
                        ));
                    }
                };
                wb_accs.insert(
                    (blk_idx, k),
                    WoodburyTargetStats::new(blk_idx, k, q_host, q_d_in, d_out, sketch_k)?,
                );
            }
        }
    }

    let wb_mse = {
        let mut train_ws = DiTTrainWorkspace::new(t_frames, h, w, ctx_len)?;
        dit.forward_woodbury_exact_backward(
            &dev,
            &mut train_ws,
            LoraEvalSpec::default(),
            &wb_xt_bf16,
            &vec![wb_t; t_frames],
            &context_bf16,
            &wb_target_f32,
            1.0,
            &mut wb_accs,
        )?
    }; // Drop train_ws to free checkpoint VRAM before Sub-check D

    let solve_cfg = WoodburySolveConfig {
        ridge_lambda: 1e-2,
        rank: rank_out,
        rel_ridge: 0.25,
        spectral_ridge: 0.0,
        use_rrr: true,
        balance_factors: true,
    };
    let mut wb_deltas: BTreeMap<String, LoraDelta> = BTreeMap::new();
    let mut wb_g_down: BTreeMap<String, (Vec<f32>, usize)> = BTreeMap::new();
    let mut wb_r_down: BTreeMap<String, (Vec<f32>, usize, usize)> = BTreeMap::new();

    for acc in wb_accs.values() {
        let (g_h, r_h) = acc.download_g_r()?;
        wb_g_down.insert(acc.name.clone(), (g_h, acc.k));
        wb_r_down.insert(acc.name.clone(), (r_h, acc.d_out, acc.k));
        let override_u0 = if let Some(u_meta) = in_st.tensor(&format!("wb_u0.{}", acc.name)) {
            Some(U0Tensor {
                data: in_st.read_as_f32(&format!("wb_u0.{}", acc.name))?,
                d_in: u_meta.shape[0],
                r: u_meta.shape[1],
            })
        } else {
            None
        };
        let u0_ref = override_u0.as_ref().or_else(|| canary_comb_u0.get(&acc.name));
        let (delta, diag) = acc.solve_and_compress(&solve_cfg, u0_ref)?;
        if diag.orthogonality_err > 1e-5 {
            return Err(format!(
                "Woodbury orthogonality error {} > 1e-5 on {}",
                diag.orthogonality_err, acc.name
            ));
        }
        wb_deltas.insert(acc.name.clone(), delta);
    }

    // --- Sub-check D (GPU): DepthBudget (Prefix Cache) + LineSearch ---
    let mut ws_eval = DiTWorkspace::new_with_max_lora_rank(t_frames, h, w, ctx_len, rank_out)?;
    let mut overlay_pairs = BTreeMap::new();
    for (lname, delta) in &wb_deltas {
        if let Some((blk_idx, kind)) = parse_layer_name(lname) {
            overlay_pairs.insert((blk_idx, kind), delta.clone());
        }
    }
    let probe_overlay = LoraOverlay::from_pairs(&overlay_pairs)?;
    let mut allocator = DepthBudgetAllocator::new(num_blocks, "style");
    let start_indices: Vec<usize> = allocator
        .groups
        .iter()
        .filter_map(|g| g.layers.first().copied())
        .collect();
    let prefix_cache = dit.forward_capture_block_inputs(
        &dev,
        &mut ws_eval,
        &probe_xt_bf16,
        &vec![probe_t; t_frames],
        &context_bf16,
        None,
        Some(&start_indices),
    )?;
    let base_probe_f32: Vec<f32> = prefix_cache
        .base_velocity_bf16
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let base_probe_norm = base_probe_f32
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
        .max(1e-8);

    let min_drift_share = if in_st.tensor("budget_min_drift_share").is_some() {
        read_scalar_f32("budget_min_drift_share")? as f64
    } else {
        0.02
    };
    let (block_scales, _) = allocator.allocate_with_probe(
        Some(|layers: &[usize], probe_scale: f32| -> Result<Option<f64>, String> {
            let has_active_layers = probe_overlay
                .pairs
                .keys()
                .any(|&(b, _)| layers.contains(&b));
            if !has_active_layers {
                return Ok(None);
            }
            let mut blk_scales_vec = vec![0.0f32; num_blocks];
            for &b in layers {
                if b < blk_scales_vec.len() {
                    blk_scales_vec[b] = 1.0;
                }
            }
            let start_blk = layers.iter().copied().min().unwrap_or(0);
            let spec = LoraEvalSpec {
                outer: None,
                overlay: Some((&probe_overlay, probe_scale)),
                overlay_block_scales: Some(&blk_scales_vec),
                ..Default::default()
            };
            let v_p = dit.forward_from_block(&dev, &mut ws_eval, &prefix_cache, start_blk, spec)?;
            let mut diff_sq = 0.0f64;
            for (vp, &vb) in v_p.iter().zip(base_probe_f32.iter()) {
                let d = (vp.to_f32() as f64) - (vb as f64);
                diff_sq += d * d;
            }
            Ok(Some(diff_sq.sqrt() / base_probe_norm))
        }),
        min_drift_share,
    )?;

    let mut budgeted_deltas = wb_deltas.clone();
    apply_depth_budget_to_deltas(&mut budgeted_deltas, &block_scales);
    let mut budgeted_pairs = BTreeMap::new();
    for (lname, delta) in &budgeted_deltas {
        if let Some((blk_idx, kind)) = parse_layer_name(lname) {
            budgeted_pairs.insert((blk_idx, kind), delta.clone());
        }
    }
    let budgeted_overlay = LoraOverlay::from_pairs(&budgeted_pairs)?;

    // Build fixed canary xt per bucket for LineSearch
    let mut canary_xts: BTreeMap<String, (Vec<Bf16>, f32)> = BTreeMap::new();
    for &(b_name, sigma) in &BUCKET_REP_SIGMA {
        let (xt_b, _) = build_rf_noisy_sample(&x0_f32, &eps_canary_f32, sigma)?;
        canary_xts.insert(b_name.to_string(), (xt_b, sigma));
    }

    let max_vel_drift = if in_st.tensor("ls_max_vel_drift").is_some() {
        read_scalar_f32("ls_max_vel_drift")? as f64
    } else {
        0.08
    };
    let ls_cfg = LineSearchConfig {
        max_vel_drift,
        grid: vec![0.05, 0.15, 0.35, 0.65, 1.00],
        bisect_steps: 3,
        fast_shortcut: true,
        max_alpha: 2.0,
        min_rel_improve: 5e-4,
        eval_base_canary: false,
        target_buckets: BUCKET_REP_SIGMA.iter().map(|(b, _)| (*b).to_string()).collect(),
    };
    let ws_eval_cell = std::cell::RefCell::new(ws_eval);
    let ls_res = VelocityDriftLineSearch::search(
        &ls_cfg,
        |alpha| -> Result<f64, String> {
            let spec = LoraEvalSpec {
                outer: None,
                overlay: Some((&budgeted_overlay, alpha as f32)),
                overlay_block_scales: None,
                ..Default::default()
            };
            let mut ws_ref = ws_eval_cell.borrow_mut();
            let pred = dit.forward_with_lora(
                &dev,
                &mut ws_ref,
                &cal_xt_bf16,
                &vec![cal_t; t_frames],
                &context_bf16,
                spec,
            )?;
            let pred_f32: Vec<f32> = pred.into_iter().map(|v| v.to_f32()).collect();
            Ok(mse_vec(&pred_f32, &cal_target_f32))
        },
        |alpha, max_limit_opt| -> Result<(f64, BTreeMap<String, f64>), String> {
            let spec = LoraEvalSpec {
                outer: None,
                overlay: Some((&budgeted_overlay, alpha as f32)),
                overlay_block_scales: None,
                ..Default::default()
            };
            let mut b_drifts = BTreeMap::new();
            let mut ws_ref = ws_eval_cell.borrow_mut();
            for &(b_name, _) in &BUCKET_REP_SIGMA {
                let Some(base_vel) = canary_cache.base_velocities.get(b_name) else {
                    continue;
                };
                let (ref xt_b, sigma) = canary_xts[b_name];
                let base_norm = base_vel
                    .data
                    .iter()
                    .map(|&v| (v as f64) * (v as f64))
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-8);
                let pred = dit.forward_with_lora(
                    &dev,
                    &mut ws_ref,
                    xt_b,
                    &vec![sigma; t_frames],
                    &context_bf16,
                    spec,
                )?;
                let mut err_sq = 0.0f64;
                for (vp, &vb) in pred.iter().zip(base_vel.data.iter()) {
                    let d = (vp.to_f32() as f64) - (vb as f64);
                    err_sq += d * d;
                }
                let drift = err_sq.sqrt() / base_norm;
                b_drifts.insert(b_name.to_string(), drift);
                if let Some(lim) = max_limit_opt {
                    if drift > lim {
                        return Ok((drift, b_drifts));
                    }
                }
            }
            let max_d = b_drifts.values().copied().fold(0.0f64, f64::max);
            Ok((max_d, b_drifts))
        },
    )?;

    // --- Pack & save output Safetensors ---
    struct OwnedOut {
        name: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }
    let f32_bytes = |v: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    };
    let mut entries = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, data: &[f32]| {
        entries.push(OwnedOut {
            name,
            shape,
            bytes: f32_bytes(data),
        });
    };

    push("iso.rrr.a".to_string(), vec![iso_rrr_delta.rank, iso_rrr_delta.in_dim], &iso_rrr_delta.down);
    push("iso.rrr.b".to_string(), vec![iso_rrr_delta.out_dim, iso_rrr_delta.rank], &iso_rrr_delta.up);
    push("iso.ridge.a".to_string(), vec![iso_ridge_delta.rank, iso_ridge_delta.in_dim], &iso_ridge_delta.down);
    push("iso.ridge.b".to_string(), vec![iso_ridge_delta.out_dim, iso_ridge_delta.rank], &iso_ridge_delta.up);
    push("iso.merge.a".to_string(), vec![iso_merge_delta.rank, iso_merge_delta.in_dim], &iso_merge_delta.down);
    push("iso.merge.b".to_string(), vec![iso_merge_delta.out_dim, iso_merge_delta.rank], &iso_merge_delta.up);
    push(
        "iso.rrr.orth_err".to_string(),
        vec![1],
        &[iso_rrr_diag.orthogonality_err as f32],
    );
    push("nnqp.sol".to_string(), vec![nnqp_m], &nnqp_sol_f32);
    push("ts.style_p".to_string(), vec![8], &style_p_f32);
    push("ts.logit_p".to_string(), vec![8], &logit_p_f32);
    push("ts.q_after".to_string(), vec![8], &ts_q_after_f32);

    for (b_name, vel) in &canary_cache.base_velocities {
        push(format!("canary.vel.{b_name}"), vel.shape.clone(), &vel.data);
    }
    for (lname, u) in &canary_comb_u0 {
        push(format!("canary.comb_u0.{lname}"), vec![u.d_in, u.r], &u.data);
    }
    push("wb.mse".to_string(), vec![1], &[wb_mse]);
    for (lname, (g, k)) in &wb_g_down {
        push(format!("wb.g.{lname}"), vec![*k, *k], g);
    }
    for (lname, (r, d_out, k)) in &wb_r_down {
        push(format!("wb.r.{lname}"), vec![*d_out, *k], r);
    }
    for (lname, d) in &wb_deltas {
        push(format!("wb.a.{lname}"), vec![d.rank, d.in_dim], &d.down);
        push(format!("wb.b.{lname}"), vec![d.out_dim, d.rank], &d.up);
    }

    let scales_vec: Vec<f32> = (0..num_blocks)
        .map(|b| *block_scales.get(&b).unwrap_or(&1.0) as f32)
        .collect();
    push("budget.block_scales".to_string(), vec![num_blocks], &scales_vec);
    push(
        "ls.summary".to_string(),
        vec![5],
        &[
            ls_res.best_alpha as f32,
            ls_res.base_cal_loss as f32,
            ls_res.best_cal_loss as f32,
            ls_res.canary_drift as f32,
            if ls_res.accepted { 1.0 } else { 0.0 },
        ],
    );

    let tensors: Vec<WriteTensor<'_>> = entries
        .iter()
        .map(|e| WriteTensor {
            name: &e.name,
            dtype: DType::F32,
            shape: &e.shape,
            data: &e.bytes,
        })
        .collect();
    write_safetensors_atomic(&out_p, &BTreeMap::new(), &tensors)?;
    println!(
        "=== m32-parity OK === (wb_mse={wb_mse:.6}, best_alpha={:.3}, cal_base={:.6} -> {:.6}, drift={:.5}, accepted={})",
        ls_res.best_alpha,
        ls_res.base_cal_loss,
        ls_res.best_cal_loss,
        ls_res.canary_drift,
        ls_res.accepted
    );
    Ok(())
}

fn cmd_precompute(args: &[String]) -> Result<(), String> {
    let mut images_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut vae_path: Option<PathBuf> = None;
    let mut qwen3_path: Option<PathBuf> = None;
    let mut dit_path: Option<PathBuf> = None;
    let mut qwen_tok_dir: Option<PathBuf> = None;
    let mut t5_tok_path: Option<PathBuf> = None;
    let mut canary_out_dir: Option<PathBuf> = None;
    let mut canary_prompts_path: Option<PathBuf> = None;
    let mut width = 896u32;
    let mut height = 1152u32;
    let mut min_reso = 512u32;
    let mut max_reso = 1536u32;
    let mut reso_step = 64u32;
    let mut use_bucketing = true;
    let mut max_len = 512usize;
    let mut pad_context = ANIMA_CONTEXT_LEN;
    let mut device_id = 0i32;
    let mut overwrite = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("Usage: tsuki-anima-rs precompute --images-dir <dir> --out-dir <dir> --vae <path> --qwen3 <path> --dit <path> --qwen-tok-dir <dir> --t5-tok <path> [--canary-out-dir <dir>] [--canary-prompts <path>] [--width 896] [--height 1152] [--no-bucketing] [--max-len 512] [--pad-context 512] [--overwrite] [--device 0]");
                return Ok(());
            }
            "--images-dir" => {
                i += 1;
                images_dir = Some(PathBuf::from(args.get(i).ok_or("Missing --images-dir")?));
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(PathBuf::from(args.get(i).ok_or("Missing --out-dir")?));
            }
            "--vae" => {
                i += 1;
                vae_path = Some(PathBuf::from(args.get(i).ok_or("Missing --vae")?));
            }
            "--qwen3" => {
                i += 1;
                qwen3_path = Some(PathBuf::from(args.get(i).ok_or("Missing --qwen3")?));
            }
            "--dit" => {
                i += 1;
                dit_path = Some(PathBuf::from(args.get(i).ok_or("Missing --dit")?));
            }
            "--qwen-tok-dir" => {
                i += 1;
                qwen_tok_dir = Some(PathBuf::from(args.get(i).ok_or("Missing --qwen-tok-dir")?));
            }
            "--t5-tok" => {
                i += 1;
                t5_tok_path = Some(PathBuf::from(args.get(i).ok_or("Missing --t5-tok")?));
            }
            "--canary-out-dir" => {
                i += 1;
                canary_out_dir = Some(PathBuf::from(args.get(i).ok_or("Missing --canary-out-dir")?));
            }
            "--canary-prompts" => {
                i += 1;
                canary_prompts_path = Some(PathBuf::from(args.get(i).ok_or("Missing --canary-prompts")?));
            }
            "--width" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --width")?;
                width = v.parse().map_err(|_| format!("Invalid --width {v:?}"))?;
            }
            "--height" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --height")?;
                height = v.parse().map_err(|_| format!("Invalid --height {v:?}"))?;
            }
            "--min-reso" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --min-reso")?;
                min_reso = v.parse().map_err(|_| format!("Invalid --min-reso {v:?}"))?;
            }
            "--max-reso" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --max-reso")?;
                max_reso = v.parse().map_err(|_| format!("Invalid --max-reso {v:?}"))?;
            }
            "--reso-step" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --reso-step")?;
                reso_step = v.parse().map_err(|_| format!("Invalid --reso-step {v:?}"))?;
            }
            "--no-bucketing" => use_bucketing = false,
            "--max-len" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --max-len")?;
                max_len = v.parse().map_err(|_| format!("Invalid --max-len {v:?}"))?;
            }
            "--pad-context" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --pad-context")?;
                pad_context = v.parse().map_err(|_| format!("Invalid --pad-context {v:?}"))?;
            }
            "--overwrite" => overwrite = true,
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --device")?;
                device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            other => return Err(format!("Unknown precompute argument: {other}")),
        }
        i += 1;
    }

    let cfg = PrecomputeConfig {
        images_dir: images_dir.ok_or("--images-dir is required")?,
        out_dir: out_dir.ok_or("--out-dir is required")?,
        vae_path: vae_path.ok_or("--vae is required")?,
        qwen3_path: qwen3_path.ok_or("--qwen3 is required")?,
        dit_path: dit_path.ok_or("--dit is required")?,
        qwen_tok_dir: qwen_tok_dir.ok_or("--qwen-tok-dir is required")?,
        t5_tok_path: t5_tok_path.ok_or("--t5-tok is required")?,
        canary_out_dir,
        canary_prompts_path,
        width,
        height,
        min_reso,
        max_reso,
        reso_step,
        use_bucketing,
        max_len,
        pad_context,
        device_id,
        overwrite,
    };
    let rep = precompute_dataset(&cfg)?;
    println!(
        "{{\n  \"status\": \"ok\",\n  \"num_dataset_samples\": {},\n  \"num_canaries\": {},\n  \"vae_sec\": {:.3},\n  \"te_sec\": {:.3},\n  \"total_sec\": {:.3}\n}}",
        rep.num_dataset_samples, rep.num_canaries, rep.vae_sec, rep.te_sec, rep.total_sec
    );
    Ok(())
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut cfg = TrainConfig::default();
    let mut has_dit = false;
    let mut has_out = false;
    let mut explicit_pa_no_normuon = false;
    let mut explicit_pb_no_normuon = false;
    let mut explicit_both_no_normuon = false;
    let mut explicit_grad_ckpt_keep = false;
    let mut explicit_vram_reserve = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("Usage: tsuki-anima-rs train --dit <path> (--cache-dir <dir> --canary-dir <dir> | --allow-synthetic) --out <lora.safetensors> [options]");
                println!("  --grad-ckpt <full|mlp|none|auto>   Selective activation checkpointing (default: full)");
                println!("  --grad-ckpt-keep-blocks <N>        Cap number of cached blocks for mlp|none|auto");
                println!("  --vram-reserve-mb <MB>             VRAM safety margin for --grad-ckpt auto (default: 1536)");
                return Ok(());
            }
            "--dit" => {
                i += 1;
                cfg.dit_path = PathBuf::from(args.get(i).ok_or("Missing --dit")?);
                has_dit = true;
            }
            "--cache-dir" => {
                i += 1;
                cfg.cache_dir = Some(PathBuf::from(args.get(i).ok_or("Missing --cache-dir")?));
            }
            "--canary-dir" => {
                i += 1;
                cfg.canary_dir = Some(PathBuf::from(args.get(i).ok_or("Missing --canary-dir")?));
            }
            "--out" | "--output" => {
                i += 1;
                cfg.output_path = PathBuf::from(args.get(i).ok_or("Missing --out")?);
                has_out = true;
            }
            "--canary-cache" => {
                i += 1;
                cfg.canary_cache_path = Some(PathBuf::from(args.get(i).ok_or("Missing --canary-cache")?));
            }
            "--report-json" => {
                i += 1;
                cfg.report_json_path = Some(PathBuf::from(args.get(i).ok_or("Missing --report-json")?));
            }
            "--mode" => {
                i += 1;
                cfg.mode = args.get(i).ok_or("Missing --mode")?.clone();
            }
            "--device" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --device")?;
                cfg.device_id = v.parse().map_err(|_| format!("Invalid --device {v:?}"))?;
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --seed")?;
                cfg.seed = v.parse().map_err(|_| format!("Invalid --seed {v:?}"))?;
            }
            "--alpha" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --alpha")?;
                cfg.alpha = Some(v.parse().map_err(|_| format!("Invalid --alpha {v:?}"))?);
            }
            "--title" => {
                i += 1;
                cfg.title = Some(args.get(i).ok_or("Missing --title")?.clone());
            }
            "--allow-synthetic" => cfg.allow_synthetic = true,
            "--synthetic-samples" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --synthetic-samples")?;
                cfg.synthetic_samples = v.parse().map_err(|_| format!("Invalid --synthetic-samples {v:?}"))?;
            }
            "--synthetic-canaries" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --synthetic-canaries")?;
                cfg.synthetic_canaries = v.parse().map_err(|_| format!("Invalid --synthetic-canaries {v:?}"))?;
            }
            "--synthetic-h-lat" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --synthetic-h-lat")?;
                cfg.synthetic_h_lat = v.parse().map_err(|_| format!("Invalid --synthetic-h-lat {v:?}"))?;
            }
            "--synthetic-w-lat" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --synthetic-w-lat")?;
                cfg.synthetic_w_lat = v.parse().map_err(|_| format!("Invalid --synthetic-w-lat {v:?}"))?;
            }
            "--synthetic-ctx-len" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --synthetic-ctx-len")?;
                cfg.synthetic_ctx_len = v.parse().map_err(|_| format!("Invalid --synthetic-ctx-len {v:?}"))?;
            }
            "--canary-r0" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --canary-r0")?;
                cfg.canary_r0 = v.parse().map_err(|_| format!("Invalid --canary-r0 {v:?}"))?;
            }
            "--canary-seed" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --canary-seed")?;
                cfg.canary_seed = v.parse().map_err(|_| format!("Invalid --canary-seed {v:?}"))?;
            }
            "--u0-max-tokens" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --u0-max-tokens")?;
                cfg.u0_max_tokens = v.parse().map_err(|_| format!("Invalid --u0-max-tokens {v:?}"))?;
            }
            "--recompute-canary" => cfg.recompute_canary = true,
            "--rank" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --rank")?;
                cfg.rank = v.parse().map_err(|_| format!("Invalid --rank {v:?}"))?;
            }
            "--sketch-dim" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --sketch-dim")?;
                cfg.sketch_dim = v.parse().map_err(|_| format!("Invalid --sketch-dim {v:?}"))?;
            }
            "--ridge-lambda" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --ridge-lambda")?;
                cfg.ridge_lambda = v.parse().map_err(|_| format!("Invalid --ridge-lambda {v:?}"))?;
            }
            "--rel-ridge" | "--woodbury-rel-ridge" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --rel-ridge")?;
                cfg.rel_ridge = v.parse().map_err(|_| format!("Invalid --rel-ridge {v:?}"))?;
            }
            "--passes" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --passes")?;
                cfg.passes = v.parse().map_err(|_| format!("Invalid --passes {v:?}"))?;
            }
            "--no-attn-out" => cfg.include_attn_out = false,
            "--include-attn-out" => cfg.include_attn_out = true,
            "--no-woodbury-rrr" => cfg.use_rrr = false,
            "--no-data-driven-sketch" => cfg.use_data_driven_sketch = false,
            "--max-sketch-batches" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --max-sketch-batches")?;
                cfg.max_sketch_batches = v.parse().map_err(|_| format!("Invalid --max-sketch-batches {v:?}"))?;
            }
            "--woodbury-draws" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --woodbury-draws")?;
                cfg.woodbury_draws = v.parse().map_err(|_| format!("Invalid --woodbury-draws {v:?}"))?;
            }
            "--woodbury-timestep-sampling" => {
                i += 1;
                cfg.woodbury_timestep_sampling = args.get(i).ok_or("Missing --woodbury-timestep-sampling")?.clone();
            }
            "--no-woodbury-antithetic" => cfg.woodbury_antithetic = false,
            "--no-depth-budget" => cfg.use_depth_budget = false,
            "--budget-mode" => {
                i += 1;
                cfg.budget_mode = Some(args.get(i).ok_or("Missing --budget-mode")?.clone());
            }
            "--budget-min-drift-share" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --budget-min-drift-share")?;
                cfg.budget_min_drift_share = v.parse().map_err(|_| format!("Invalid --budget-min-drift-share {v:?}"))?;
            }
            "--sigma-min" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --sigma-min")?;
                cfg.sigma_min = v.parse().map_err(|_| format!("Invalid --sigma-min {v:?}"))?;
            }
            "--sigma-max" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --sigma-max")?;
                cfg.sigma_max = Some(v.parse().map_err(|_| format!("Invalid --sigma-max {v:?}"))?);
            }
            "--canary-eval-limit" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --canary-eval-limit")?;
                cfg.canary_eval_limit = v.parse().map_err(|_| format!("Invalid --canary-eval-limit {v:?}"))?;
            }
            "--max-vel-drift" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --max-vel-drift")?;
                cfg.max_vel_drift = Some(v.parse().map_err(|_| format!("Invalid --max-vel-drift {v:?}"))?);
            }
            "--max-alpha" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --max-alpha")?;
                cfg.max_alpha = v.parse().map_err(|_| format!("Invalid --max-alpha {v:?}"))?;
            }
            "--phase-a-steps" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-steps")?;
                cfg.phase_a_steps = v.parse().map_err(|_| format!("Invalid --phase-a-steps {v:?}"))?;
            }
            "--phase-a-lr" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-lr")?;
                cfg.phase_a_lr = v.parse().map_err(|_| format!("Invalid --phase-a-lr {v:?}"))?;
            }
            "--phase-a-self-attn-lr-scale" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-self-attn-lr-scale")?;
                cfg.phase_a_self_attn_lr_scale = v.parse().map_err(|_| format!("Invalid --phase-a-self-attn-lr-scale {v:?}"))?;
            }
            "--phase-a-sigma-min" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-sigma-min")?;
                cfg.phase_a_sigma_min = v.parse().map_err(|_| format!("Invalid --phase-a-sigma-min {v:?}"))?;
            }
            "--phase-a-sigma-max" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-sigma-max")?;
                cfg.phase_a_sigma_max = v.parse().map_err(|_| format!("Invalid --phase-a-sigma-max {v:?}"))?;
            }
            "--phase-a-timestep-sampling" => {
                i += 1;
                cfg.phase_a_timestep_sampling = args.get(i).ok_or("Missing --phase-a-timestep-sampling")?.clone();
            }
            "--phase-a-grad-accum" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-grad-accum")?;
                cfg.phase_a_grad_accum = v.parse().map_err(|_| format!("Invalid --phase-a-grad-accum {v:?}"))?;
            }
            "--phase-a-anchor-every" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-anchor-every")?;
                cfg.phase_a_anchor_every = v.parse().map_err(|_| format!("Invalid --phase-a-anchor-every {v:?}"))?;
            }
            "--phase-a-anchor-weight" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-anchor-weight")?;
                cfg.phase_a_anchor_weight = v.parse().map_err(|_| format!("Invalid --phase-a-anchor-weight {v:?}"))?;
            }
            "--phase-a-anchor-batch-size" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-anchor-batch-size")?;
                cfg.phase_a_anchor_max_batch = v.parse().map_err(|_| format!("Invalid --phase-a-anchor-batch-size {v:?}"))?;
            }
            "--phase-a-u0-targets" => {
                i += 1;
                cfg.phase_a_u0_targets = args.get(i).ok_or("Missing --phase-a-u0-targets")?.clone();
            }
            "--phase-a-optimizer" => {
                i += 1;
                cfg.phase_a_optimizer = args.get(i).ok_or("Missing --phase-a-optimizer")?.clone();
            }
            "--phase-a-muon-tau" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-muon-tau")?;
                cfg.phase_a_muon_tau = v.parse().map_err(|_| format!("Invalid --phase-a-muon-tau {v:?}"))?;
            }
            "--phase-a-muon-tau-end" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-a-muon-tau-end")?;
                cfg.phase_a_muon_tau_end = Some(v.parse().map_err(|_| format!("Invalid --phase-a-muon-tau-end {v:?}"))?);
            }
            "--phase-a-muon-tau-schedule" => {
                i += 1;
                cfg.phase_a_muon_tau_schedule = args.get(i).ok_or("Missing --phase-a-muon-tau-schedule")?.clone();
            }
            "--phase-b-refine-steps" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-steps")?;
                cfg.phase_b_refine_steps = Some(v.parse().map_err(|_| format!("Invalid --phase-b-refine-steps {v:?}"))?);
            }
            "--phase-b-refine-lr" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-lr")?;
                cfg.phase_b_refine_lr = v.parse().map_err(|_| format!("Invalid --phase-b-refine-lr {v:?}"))?;
            }
            "--phase-b-refine-up-lr-scale" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-up-lr-scale")?;
                cfg.phase_b_refine_up_lr_scale = v.parse().map_err(|_| format!("Invalid --phase-b-refine-up-lr-scale {v:?}"))?;
            }
            "--phase-b-refine-sigma-min" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-sigma-min")?;
                cfg.phase_b_refine_sigma_min = v.parse().map_err(|_| format!("Invalid --phase-b-refine-sigma-min {v:?}"))?;
            }
            "--phase-b-refine-sigma-max" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-sigma-max")?;
                cfg.phase_b_refine_sigma_max = v.parse().map_err(|_| format!("Invalid --phase-b-refine-sigma-max {v:?}"))?;
            }
            "--phase-b-refine-timestep-sampling" => {
                i += 1;
                cfg.phase_b_refine_timestep_sampling = args.get(i).ok_or("Missing --phase-b-refine-timestep-sampling")?.clone();
            }
            "--phase-b-refine-grad-accum" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-grad-accum")?;
                cfg.phase_b_refine_grad_accum = v.parse().map_err(|_| format!("Invalid --phase-b-refine-grad-accum {v:?}"))?;
            }
            "--phase-b-refine-anchor-every" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-anchor-every")?;
                cfg.phase_b_refine_anchor_every = v.parse().map_err(|_| format!("Invalid --phase-b-refine-anchor-every {v:?}"))?;
            }
            "--phase-b-refine-anchor-weight" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-anchor-weight")?;
                cfg.phase_b_refine_anchor_weight = v.parse().map_err(|_| format!("Invalid --phase-b-refine-anchor-weight {v:?}"))?;
            }
            "--phase-b-refine-anchor-batch-size" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-anchor-batch-size")?;
                cfg.phase_b_refine_anchor_max_batch = v.parse().map_err(|_| format!("Invalid --phase-b-refine-anchor-batch-size {v:?}"))?;
            }
            "--phase-b-refine-optimizer" => {
                i += 1;
                cfg.phase_b_refine_optimizer = args.get(i).ok_or("Missing --phase-b-refine-optimizer")?.clone();
            }
            "--phase-b-refine-muon-tau" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-muon-tau")?;
                cfg.phase_b_refine_muon_tau = v.parse().map_err(|_| format!("Invalid --phase-b-refine-muon-tau {v:?}"))?;
            }
            "--phase-b-refine-muon-tau-end" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --phase-b-refine-muon-tau-end")?;
                cfg.phase_b_refine_muon_tau_end = Some(v.parse().map_err(|_| format!("Invalid --phase-b-refine-muon-tau-end {v:?}"))?);
            }
            "--phase-b-refine-muon-tau-schedule" => {
                i += 1;
                cfg.phase_b_refine_muon_tau_schedule = args.get(i).ok_or("Missing --phase-b-refine-muon-tau-schedule")?.clone();
            }
            "--phase-a-no-normuon" => {
                cfg.phase_a_muon_use_normuon = false;
                explicit_pa_no_normuon = true;
            }
            "--phase-b-refine-no-normuon" => {
                cfg.phase_b_refine_muon_use_normuon = false;
                explicit_pb_no_normuon = true;
            }
            "--no-normuon" => {
                cfg.phase_a_muon_use_normuon = false;
                cfg.phase_b_refine_muon_use_normuon = false;
                explicit_both_no_normuon = true;
            }
            "--phase-b-woodbury-warmstart" => cfg.phase_b_woodbury_warmstart = true,
            "--grad-ckpt" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --grad-ckpt")?;
                cfg.grad_ckpt.mode = GradCkptMode::parse(v)?;
            }
            "--grad-ckpt-keep-blocks" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --grad-ckpt-keep-blocks")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("Invalid --grad-ckpt-keep-blocks {v:?}"))?;
                cfg.grad_ckpt.keep_blocks = Some(n);
                explicit_grad_ckpt_keep = true;
            }
            "--vram-reserve-mb" => {
                i += 1;
                let v = args.get(i).ok_or("Missing --vram-reserve-mb")?;
                cfg.grad_ckpt.vram_reserve_mb = v
                    .parse()
                    .map_err(|_| format!("Invalid --vram-reserve-mb {v:?}"))?;
                explicit_vram_reserve = true;
            }
            "--profile" => cfg.profile = true,
            "--merge-frozen-lora" => cfg.merge_frozen_lora = true,
            "--no-merge-frozen-lora" => cfg.merge_frozen_lora = false,
            other => return Err(format!("Unknown train argument: {other}")),
        }
        i += 1;
    }

    if !has_dit {
        return Err("--dit is required".to_string());
    }
    if !has_out {
        return Err("--out is required".to_string());
    }
    let pa_is_muon = cfg.phase_a_optimizer.trim().eq_ignore_ascii_case("yunagi_muon");
    let pb_is_muon = cfg.phase_b_refine_optimizer.trim().eq_ignore_ascii_case("yunagi_muon");
    if explicit_pa_no_normuon && !pa_is_muon {
        eprintln!(
            "[warn] --phase-a-no-normuon has no effect when --phase-a-optimizer is {:?} (only applies to yunagi_muon)",
            cfg.phase_a_optimizer
        );
    }
    if explicit_pb_no_normuon && !pb_is_muon {
        eprintln!(
            "[warn] --phase-b-refine-no-normuon has no effect when --phase-b-refine-optimizer is {:?} (only applies to yunagi_muon)",
            cfg.phase_b_refine_optimizer
        );
    }
    if explicit_both_no_normuon && !pa_is_muon && !pb_is_muon {
        eprintln!(
            "[warn] --no-normuon has no effect because neither optimizer is yunagi_muon (phase_a={:?}, phase_b_refine={:?})",
            cfg.phase_a_optimizer, cfg.phase_b_refine_optimizer
        );
    }
    if explicit_grad_ckpt_keep && cfg.grad_ckpt.mode == GradCkptMode::Full {
        eprintln!(
            "[warn] --grad-ckpt-keep-blocks has no effect when --grad-ckpt is \"full\" (only applies to mlp|none|auto)"
        );
    }
    if explicit_vram_reserve && cfg.grad_ckpt.mode != GradCkptMode::Auto {
        eprintln!(
            "[warn] --vram-reserve-mb has no effect when --grad-ckpt is {:?} (only applies to auto)",
            cfg.grad_ckpt.mode.as_str()
        );
    }
    let rep = run_train_pipeline(&cfg)?;
    println!("{}", format_train_report_json(&rep));
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        std::process::exit(2);
    }

    let res = match args[0].as_str() {
        "probe" => cmd_probe(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "selftest" => cmd_selftest(&args[1..]),
        "encode-text" => cmd_encode_text(&args[1..]),
        "encode-image" => cmd_encode_image(&args[1..]),
        "dit-forward" => cmd_dit_forward(&args[1..]),
        "dit-gradcheck" => cmd_dit_gradcheck(&args[1..]),
        "m32-parity" => cmd_m32_parity(&args[1..]),
        "precompute" => cmd_precompute(&args[1..]),
        "train" => cmd_train(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("Unknown subcommand {other:?}")),
    };

    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
