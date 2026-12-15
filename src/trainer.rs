//! High-level training pipeline orchestrator (`--mode style` & `--mode character`)
//! matching `tsuki_anima/train.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::canary::{
    batch_compress_sketches_gpu, layer_name, CanaryGpuScratch, CanaryNullSpaceCache,
    IncrementalSubspaceSketch, U0Tensor, VelocityTensor, BUCKET_REP_SIGMA,
    CANARY_CACHE_ALGO_VERSION,
};
use crate::cuda_ffi::CudaDevice;
use crate::dataset::{
    compute_canary_content_hash, load_cached_samples_dir, make_synthetic_samples, select_strided,
    CachedSample, WorkspaceCache,
};
use crate::dit::{
    compute_model_fingerprint, AnimaDiT, GradCkptConfig, DIT_CTX_DIM, DIT_DIM, DIT_IN_CHANNELS,
    DIT_MLP_DIM,
};
use crate::line_search::{LineSearchConfig, LineSearchResult, VelocityDriftLineSearch};
use crate::lora::{
    deltas_to_overlay, export_comfyui_deltas, merge_lora_deltas, scale_lora_deltas,
    validate_comfyui_lora_file, ComfyExportReport, LoraDelta, LoraEvalSpec, LoraTargetKind,
    LoraValidationReport,
};
use crate::phase_a::{
    make_deterministic_canary_noise, parse_u0_target_mask, select_anchor_pair,
    train_phase_a_attention, PhaseAConfig, PhaseAReport,
};
use crate::phase_b::{
    compute_canary_velocities_subset, default_u0_bucket_weights, eval_calibration_loss,
    eval_canary_drift_from_velocities, eval_canary_drift_indexed, refine_mlp_low_noise_u0,
    run_woodbury_stage, target_kinds_from_mask, target_mask_for_woodbury, PhaseBRefineConfig,
    PhaseBRefineReport, WoodburyStageConfig, WoodburyStageReport, DEFAULT_CAL_SIGMAS,
};
use crate::timestep_sampler::{build_rf_noisy_sample, stable_name_seed};

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub dit_path: PathBuf,
    pub cache_dir: Option<PathBuf>,
    pub canary_dir: Option<PathBuf>,
    pub output_path: PathBuf,
    pub canary_cache_path: Option<PathBuf>,
    pub report_json_path: Option<PathBuf>,
    pub mode: String, // "style" | "character"
    pub device_id: i32,
    pub seed: u64,
    pub alpha: Option<f32>,
    pub title: Option<String>,

    // Synthetic smoke-test dataset fallback (`--allow-synthetic`)
    pub allow_synthetic: bool,
    pub synthetic_samples: usize,
    pub synthetic_canaries: usize,
    pub synthetic_h_lat: usize,
    pub synthetic_w_lat: usize,
    pub synthetic_ctx_len: usize,

    // Canary extraction
    pub canary_r0: usize,
    pub canary_seed: u64,
    pub u0_max_tokens: usize,
    pub recompute_canary: bool,

    // Woodbury / Stage B general
    pub rank: usize,
    pub sketch_dim: usize,
    pub ridge_lambda: f64,
    pub rel_ridge: f64,
    pub passes: usize,
    pub include_attn_out: bool,
    pub use_rrr: bool,
    pub use_data_driven_sketch: bool,
    pub max_sketch_batches: usize,
    pub woodbury_draws: usize,
    pub woodbury_timestep_sampling: String,
    pub woodbury_antithetic: bool,
    pub sigma_min: f32,
    pub sigma_max: Option<f32>,
    pub use_depth_budget: bool,
    pub budget_mode: Option<String>,
    pub budget_min_drift_share: f64,
    pub max_vel_drift: Option<f64>,
    pub max_alpha: f64,
    pub canary_eval_limit: usize,

    // Phase A (character mode)
    pub phase_a_steps: usize,
    pub phase_a_lr: f64,
    pub phase_a_self_attn_lr_scale: f64,
    pub phase_a_sigma_min: f32,
    pub phase_a_sigma_max: f32,
    pub phase_a_timestep_sampling: String,
    pub phase_a_grad_accum: usize,
    pub phase_a_anchor_every: usize,
    pub phase_a_anchor_weight: f32,
    pub phase_a_anchor_max_batch: usize,
    pub phase_a_u0_targets: String,
    pub phase_a_optimizer: String,
    pub phase_a_muon_tau: f64,
    pub phase_a_muon_tau_end: Option<f64>,
    pub phase_a_muon_tau_schedule: String,
    pub phase_a_muon_use_normuon: bool,

    // Phase B-Refine
    pub phase_b_refine_steps: Option<usize>,
    pub phase_b_refine_lr: f64,
    pub phase_b_refine_up_lr_scale: f64,
    pub phase_b_refine_sigma_min: f32,
    pub phase_b_refine_sigma_max: f32,
    pub phase_b_refine_timestep_sampling: String,
    pub phase_b_refine_grad_accum: usize,
    pub phase_b_refine_anchor_every: usize,
    pub phase_b_refine_anchor_weight: f32,
    pub phase_b_refine_anchor_max_batch: usize,
    pub phase_b_refine_optimizer: String,
    pub phase_b_refine_muon_tau: f64,
    pub phase_b_refine_muon_tau_end: Option<f64>,
    pub phase_b_refine_muon_tau_schedule: String,
    pub phase_b_refine_muon_use_normuon: bool,
    pub phase_b_woodbury_warmstart: bool,

    // Selective activation checkpointing (default: Full)
    pub grad_ckpt: GradCkptConfig,

    // CUDA Event profiler & opt-in temporary BF16 base-weight merge for frozen Phase A LoRA
    pub profile: bool,
    pub merge_frozen_lora: bool,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            dit_path: PathBuf::new(),
            cache_dir: None,
            canary_dir: None,
            output_path: PathBuf::from("output_lora.safetensors"),
            canary_cache_path: None,
            report_json_path: None,
            mode: "style".to_string(),
            device_id: 0,
            seed: 42,
            alpha: None,
            title: None,
            allow_synthetic: false,
            synthetic_samples: 4,
            synthetic_canaries: 2,
            synthetic_h_lat: 32,
            synthetic_w_lat: 32,
            synthetic_ctx_len: 16,
            canary_r0: 64,
            canary_seed: 2026,
            u0_max_tokens: 2048,
            recompute_canary: false,
            rank: 32,
            sketch_dim: 64,
            ridge_lambda: 1e-2,
            rel_ridge: 0.25,
            passes: 1,
            include_attn_out: true,
            use_rrr: true,
            use_data_driven_sketch: true,
            max_sketch_batches: 16,
            woodbury_draws: 4,
            woodbury_timestep_sampling: "importance".to_string(),
            woodbury_antithetic: true,
            sigma_min: 0.03,
            sigma_max: None,
            use_depth_budget: true,
            budget_mode: None,
            budget_min_drift_share: 0.02,
            max_vel_drift: None,
            max_alpha: 4.0,
            canary_eval_limit: 6,
            phase_a_steps: 180,
            phase_a_lr: 1.4e-4,
            phase_a_self_attn_lr_scale: 0.85,
            phase_a_sigma_min: 0.05,
            phase_a_sigma_max: 0.98,
            phase_a_timestep_sampling: "logit_normal".to_string(),
            phase_a_grad_accum: 1,
            phase_a_anchor_every: 8,
            phase_a_anchor_weight: 0.30,
            phase_a_anchor_max_batch: 1,
            phase_a_u0_targets: "cross_kv".to_string(),
            phase_a_optimizer: "adamw".to_string(),
            phase_a_muon_tau: 0.2,
            phase_a_muon_tau_end: None,
            phase_a_muon_tau_schedule: "cosine".to_string(),
            phase_a_muon_use_normuon: true,
            phase_b_refine_steps: None,
            phase_b_refine_lr: 1.5e-4,
            phase_b_refine_up_lr_scale: 2.0,
            phase_b_refine_sigma_min: 0.03,
            phase_b_refine_sigma_max: 0.35,
            phase_b_refine_timestep_sampling: "importance".to_string(),
            phase_b_refine_grad_accum: 1,
            phase_b_refine_anchor_every: 4,
            phase_b_refine_anchor_weight: 0.35,
            phase_b_refine_anchor_max_batch: 1,
            phase_b_refine_optimizer: "adamw".to_string(),
            phase_b_refine_muon_tau: 0.2,
            phase_b_refine_muon_tau_end: None,
            phase_b_refine_muon_tau_schedule: "cosine".to_string(),
            phase_b_refine_muon_use_normuon: true,
            phase_b_woodbury_warmstart: false,
            grad_ckpt: GradCkptConfig::default(),
            profile: false,
            merge_frozen_lora: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrainReport {
    pub mode: String,
    pub num_train_samples: usize,
    pub num_canaries: usize,
    pub canary_cache_hit: bool,
    pub phase_a: Option<PhaseAReport>,
    pub phase_a_base_drift: Option<f64>,
    pub woodbury: Option<WoodburyStageReport>,
    pub phase_b_refine: Option<PhaseBRefineReport>,
    pub combined_phase_b_scale: Option<f64>,
    pub final_safe_alpha: f64,
    pub final_canary_drift: f64,
    pub final_line_search_accepted: bool,
    pub export: ComfyExportReport,
    pub validation: LoraValidationReport,
    pub all_zero_warning: bool,
    pub total_sec: f64,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

pub fn format_train_report_json(rep: &TrainReport) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(&mut s, "{{");
    let _ = writeln!(&mut s, "  \"status\": \"ok\",");
    let _ = writeln!(&mut s, "  \"mode\": {},", json_escape(&rep.mode));
    let _ = writeln!(&mut s, "  \"num_train_samples\": {},", rep.num_train_samples);
    let _ = writeln!(&mut s, "  \"num_canaries\": {},", rep.num_canaries);
    let _ = writeln!(&mut s, "  \"canary_cache_hit\": {},", rep.canary_cache_hit);
    let _ = writeln!(&mut s, "  \"final_safe_alpha\": {:.6},", rep.final_safe_alpha);
    let _ = writeln!(&mut s, "  \"final_canary_drift\": {:.6},", rep.final_canary_drift);
    let _ = writeln!(
        &mut s,
        "  \"final_line_search_accepted\": {},",
        rep.final_line_search_accepted
    );
    if let Some(d) = rep.phase_a_base_drift {
        let _ = writeln!(&mut s, "  \"phase_a_base_drift\": {:.6},", d);
    }
    if let Some(sc) = rep.combined_phase_b_scale {
        let _ = writeln!(&mut s, "  \"combined_phase_b_scale\": {:.6},", sc);
    }
    if let Some(ref pa) = rep.phase_a {
        let _ = writeln!(&mut s, "  \"phase_a\": {{");
        let _ = writeln!(&mut s, "    \"steps\": {},", pa.steps);
        let _ = writeln!(&mut s, "    \"rank\": {},", pa.rank);
        let _ = writeln!(&mut s, "    \"optimizer\": {},", json_escape(&pa.optimizer));
        let _ = writeln!(&mut s, "    \"u0_targets\": {},", json_escape(&pa.u0_targets));
        let _ = writeln!(&mut s, "    \"num_modules\": {},", pa.num_modules);
        let _ = writeln!(&mut s, "    \"initial_loss\": {:.6},", pa.initial_loss);
        let _ = writeln!(&mut s, "    \"final_loss\": {:.6},", pa.final_loss);
        let _ = writeln!(&mut s, "    \"max_u0_orth_err\": {:.6e},", pa.max_u0_orth_err);
        if let Some(al) = pa.mean_anchor_loss {
            let _ = writeln!(&mut s, "    \"mean_anchor_loss\": {:.6},", al);
        }
        let _ = writeln!(&mut s, "    \"mean_cross_fro\": {:.6},", pa.mean_cross_fro);
        let _ = writeln!(&mut s, "    \"mean_self_fro\": {:.6},", pa.mean_self_fro);
        let _ = writeln!(&mut s, "    \"elapsed_sec\": {:.3}", pa.elapsed_sec);
        let _ = writeln!(&mut s, "  }},");
    }
    if let Some(ref wb) = rep.woodbury {
        let _ = writeln!(&mut s, "  \"woodbury\": {{");
        let _ = writeln!(&mut s, "    \"passes\": {},", wb.passes);
        let _ = writeln!(&mut s, "    \"num_modules\": {},", wb.num_modules);
        let _ = writeln!(&mut s, "    \"sketch_dim\": {},", wb.sketch_dim);
        let _ = writeln!(&mut s, "    \"rank\": {},", wb.rank);
        let _ = writeln!(&mut s, "    \"include_attn_out\": {},", wb.include_attn_out);
        let _ = writeln!(&mut s, "    \"data_driven_sketch\": {},", wb.data_driven_sketch);
        let _ = writeln!(&mut s, "    \"depth_budget_applied\": {},", wb.depth_budget_applied);
        let _ = writeln!(&mut s, "    \"best_alpha\": {:.6},", wb.best_alpha);
        let _ = writeln!(&mut s, "    \"base_cal_loss\": {:.6},", wb.base_cal_loss);
        let _ = writeln!(&mut s, "    \"best_cal_loss\": {:.6},", wb.best_cal_loss);
        let _ = writeln!(&mut s, "    \"canary_drift\": {:.6},", wb.canary_drift);
        let _ = writeln!(&mut s, "    \"accepted\": {},", wb.accepted);
        let _ = writeln!(&mut s, "    \"max_u0_orth_err\": {:.6e},", wb.max_u0_orth_err);
        let _ = writeln!(&mut s, "    \"elapsed_sec\": {:.3}", wb.elapsed_sec);
        let _ = writeln!(&mut s, "  }},");
    }
    if let Some(ref pb) = rep.phase_b_refine {
        let _ = writeln!(&mut s, "  \"phase_b_refine\": {{");
        let _ = writeln!(&mut s, "    \"steps\": {},", pb.steps);
        let _ = writeln!(&mut s, "    \"rank\": {},", pb.rank);
        let _ = writeln!(&mut s, "    \"optimizer\": {},", json_escape(&pb.optimizer));
        let _ = writeln!(&mut s, "    \"num_modules\": {},", pb.num_modules);
        let _ = writeln!(&mut s, "    \"warm_started_count\": {},", pb.warm_started_count);
        let _ = writeln!(&mut s, "    \"warm_started_matched\": {},", pb.warm_started_matched);
        if let Some(al) = pb.mean_anchor_loss {
            let _ = writeln!(&mut s, "    \"mean_anchor_loss\": {:.6},", al);
        }
        let _ = writeln!(&mut s, "    \"initial_loss\": {:.6},", pb.initial_loss);
        let _ = writeln!(&mut s, "    \"final_loss\": {:.6},", pb.final_loss);
        let _ = writeln!(&mut s, "    \"max_u0_orth_err\": {:.6e},", pb.max_u0_orth_err);
        let _ = writeln!(&mut s, "    \"mean_mlp_l1_fro\": {:.6},", pb.mean_mlp_l1_fro);
        let _ = writeln!(&mut s, "    \"mean_mlp_l2_fro\": {:.6},", pb.mean_mlp_l2_fro);
        let _ = writeln!(&mut s, "    \"elapsed_sec\": {:.3}", pb.elapsed_sec);
        let _ = writeln!(&mut s, "  }},");
    }
    let _ = writeln!(&mut s, "  \"export\": {{");
    let _ = writeln!(&mut s, "    \"path\": {},", json_escape(&rep.export.path));
    let _ = writeln!(&mut s, "    \"num_modules\": {},", rep.export.num_modules);
    let _ = writeln!(&mut s, "    \"num_tensors\": {}", rep.export.num_tensors);
    let _ = writeln!(&mut s, "  }},");
    let _ = writeln!(&mut s, "  \"validation\": {{");
    let _ = writeln!(&mut s, "    \"ok\": {},", rep.validation.ok);
    let _ = writeln!(&mut s, "    \"num_modules\": {},", rep.validation.num_modules);
    let _ = writeln!(
        &mut s,
        "    \"num_nonzero_modules\": {}",
        rep.validation.num_nonzero_modules
    );
    let _ = writeln!(&mut s, "  }},");
    let _ = writeln!(&mut s, "  \"all_zero_warning\": {},", rep.all_zero_warning);
    let _ = writeln!(&mut s, "  \"total_sec\": {:.3}", rep.total_sec);
    let _ = write!(&mut s, "}}");
    s
}

/// Extracts or loads 3-bucket `CanaryNullSpaceCache` via GPU-accelerated activation sketching,
/// simultaneously capturing exact baseline DiT velocities (`base_velocities`).
#[allow(clippy::too_many_arguments)]
pub fn extract_or_load_canary_cache(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    canary_samples: &[CachedSample],
    target_mask: u16,
    cache_path: Option<&Path>,
    model_fingerprint: &str,
    r0: usize,
    extract_seed: u64,
    u0_max_tokens: usize,
    recompute: bool,
) -> Result<(CanaryNullSpaceCache, bool), String> {
    if canary_samples.is_empty() {
        return Err("extract_or_load_canary_cache: canary_samples cannot be empty".to_string());
    }
    let h0 = canary_samples[0].h_lat;
    let w0 = canary_samples[0].w_lat;
    for s in canary_samples {
        if s.h_lat != h0 || s.w_lat != w0 {
            return Err(format!(
                "extract_or_load_canary_cache: mixed canary latent dims {}x{} != {}x{}",
                s.h_lat, s.w_lat, h0, w0
            ));
        }
    }

    let num_blocks = dit.num_blocks();
    let target_kinds = target_kinds_from_mask(target_mask);
    let mut expected_layers = Vec::with_capacity(num_blocks * target_kinds.len());
    for b in 0..num_blocks {
        for &k in &target_kinds {
            expected_layers.push(layer_name(b, k));
        }
    }
    let canary_hash = compute_canary_content_hash(canary_samples, None);
    let expected_vel_shape = [canary_samples.len(), DIT_IN_CHANNELS, 1, h0, w0];

    if !recompute {
        if let Some(cp) = cache_path {
            if cp.is_file() {
                if let Ok(loaded) = CanaryNullSpaceCache::load(cp) {
                    if loaded.validate_match(
                        r0,
                        model_fingerprint,
                        &canary_hash,
                        extract_seed,
                        u0_max_tokens,
                        &expected_layers,
                        Some(&expected_vel_shape),
                    ) {
                        return Ok((loaded, true));
                    }
                }
            }
        }
    }

    let mut gpu_scratch = CanaryGpuScratch::new();
    let mut u0_by_bucket = BTreeMap::new();
    let mut s0_by_bucket = BTreeMap::new();
    let mut base_velocities = BTreeMap::new();

    // M2 deduplication: SelfQ/SelfK/SelfV share block `d_norm`, CrossK/CrossV share immutable `d_ctx`.
    let canon_self_qkv = target_kinds
        .iter()
        .copied()
        .find(|k| matches!(k, LoraTargetKind::SelfQ | LoraTargetKind::SelfK | LoraTargetKind::SelfV));
    let canon_cross_kv = target_kinds
        .iter()
        .copied()
        .find(|k| matches!(k, LoraTargetKind::CrossK | LoraTargetKind::CrossV));
    let mut shared_cross_kv: Option<(U0Tensor, Vec<f32>)> = None;

    for (bucket_idx, &(bucket, rep_sigma)) in BUCKET_REP_SIGMA.iter().enumerate() {
        let mut hook_kinds = Vec::with_capacity(target_kinds.len());
        for &k in &target_kinds {
            let is_sqkv = matches!(k, LoraTargetKind::SelfQ | LoraTargetKind::SelfK | LoraTargetKind::SelfV);
            let is_ckv = matches!(k, LoraTargetKind::CrossK | LoraTargetKind::CrossV);
            if is_sqkv && Some(k) != canon_self_qkv {
                continue;
            }
            if is_ckv && (bucket_idx > 0 || Some(k) != canon_cross_kv) {
                continue;
            }
            hook_kinds.push(k);
        }

        let mut sketches: BTreeMap<String, IncrementalSubspaceSketch> = BTreeMap::new();
        for b in 0..num_blocks {
            for &kind in &hook_kinds {
                if Some(kind) == canon_cross_kv && b > 0 {
                    continue;
                }
                let (d_in, _) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
                let name = layer_name(b, kind);
                let max_r0 = (d_in / 2).max(1);
                let eff_r0 = r0.min(max_r0).max(1);
                sketches.insert(
                    name.clone(),
                    IncrementalSubspaceSketch::new(
                        d_in,
                        eff_r0,
                        16,
                        u0_max_tokens,
                        extract_seed.wrapping_add(stable_name_seed(&format!("{bucket}:{name}"))),
                    ),
                );
            }
        }

        let elem0 = canary_samples[0].latent_f32.len();
        let mut vel_concat = Vec::with_capacity(canary_samples.len() * elem0);
        for (c_idx, sample) in canary_samples.iter().enumerate() {
            let eps = make_deterministic_canary_noise(
                sample.h_lat,
                sample.w_lat,
                bucket,
                c_idx,
                extract_seed,
            );
            let (xt_bf16, _) = build_rf_noisy_sample(&sample.latent_f32, &eps, rep_sigma)?;
            let ws = ws_cache.get_eval(sample.h_lat, sample.w_lat, sample.ctx_len, 0)?;

            let mut hook_err: Option<String> = None;
            let pred = dit.forward_capture_layer_inputs_gpu(
                dev,
                ws,
                &xt_bf16,
                &[rep_sigma],
                &sample.context_bf16,
                LoraEvalSpec::default(),
                &hook_kinds,
                |blk_idx, kind, x_ptr, rows, _cols| {
                    if Some(kind) == canon_cross_kv && blk_idx > 0 {
                        return Ok(());
                    }
                    let name = layer_name(blk_idx, kind);
                    let Some(sk) = sketches.get_mut(&name) else {
                        return Ok(());
                    };
                    if let Err(e) = unsafe { sk.update_gpu_bf16_deferred(dev, &mut gpu_scratch, x_ptr, rows) } {
                        hook_err = Some(e.clone());
                        return Err(e);
                    }
                    Ok(())
                },
            )?;
            if let Some(e) = hook_err {
                return Err(e);
            }
            vel_concat.extend(pred.into_iter().map(|v| v.to_f32()));

            let mut sk_refs: Vec<&mut IncrementalSubspaceSketch> = sketches.values_mut().collect();
            batch_compress_sketches_gpu(dev, &mut gpu_scratch, &mut sk_refs, false)?;
        }

        {
            let mut sk_refs: Vec<&mut IncrementalSubspaceSketch> = sketches.values_mut().collect();
            batch_compress_sketches_gpu(dev, &mut gpu_scratch, &mut sk_refs, true)?;
        }

        struct PreparedSketch {
            name: String,
            d_in: usize,
            sk_data: Vec<f32>,
            sigmas_f32: Vec<f32>,
            sk_cols: usize,
            r_actual: usize,
        }

        let mut bucket_u0 = BTreeMap::new();
        let mut bucket_s0 = BTreeMap::new();
        let mut pending: Vec<PreparedSketch> = Vec::with_capacity(sketches.len());
        for (name, mut sk) in sketches {
            let d_in = sk.d_in;
            match sk.prepare_finalize_gpu(dev, &mut gpu_scratch)? {
                Some((sk_data, sigmas_f32, sk_cols, r_actual)) => {
                    pending.push(PreparedSketch {
                        name,
                        d_in,
                        sk_data,
                        sigmas_f32,
                        sk_cols,
                        r_actual,
                    });
                }
                None => {
                    bucket_u0.insert(
                        name.clone(),
                        U0Tensor {
                            data: Vec::new(),
                            d_in,
                            r: 0,
                        },
                    );
                    bucket_s0.insert(name, Vec::new());
                }
            }
        }

        if !pending.is_empty() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Mutex;
            let n_items = pending.len();
            let results: Vec<Mutex<Option<Result<Vec<f32>, String>>>> =
                (0..n_items).map(|_| Mutex::new(None)).collect();
            let next_idx = AtomicUsize::new(0);
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8)
                .min(n_items);

            std::thread::scope(|s| {
                let pending_ref = &pending;
                let res_ref = &results;
                let counter = &next_idx;
                for _ in 0..n_threads {
                    s.spawn(move || loop {
                        let idx = counter.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_items {
                            break;
                        }
                        let item = &pending_ref[idx];
                        let qr_res = IncrementalSubspaceSketch::finalize_u0_qr_cpu(
                            item.d_in,
                            &item.sk_data,
                            &item.sigmas_f32,
                            item.sk_cols,
                            item.r_actual,
                        );
                        *res_ref[idx].lock().expect("mutex poisoned") = Some(qr_res);
                    });
                }
            });

            for (item, slot) in pending.into_iter().zip(results.into_iter()) {
                let u_data = slot
                    .into_inner()
                    .expect("mutex poisoned")
                    .expect("parallel QR slot populated")?;
                bucket_u0.insert(
                    item.name.clone(),
                    U0Tensor {
                        data: u_data,
                        d_in: item.d_in,
                        r: item.r_actual,
                    },
                );
                bucket_s0.insert(item.name, item.sigmas_f32);
            }
        }
        if let Some(ckv) = canon_cross_kv {
            if bucket_idx == 0 {
                let src_name = layer_name(0, ckv);
                let u = bucket_u0
                    .get(&src_name)
                    .ok_or_else(|| format!("Missing canonical CrossKV U0 {src_name}"))?
                    .clone();
                let s = bucket_s0
                    .get(&src_name)
                    .ok_or_else(|| format!("Missing canonical CrossKV S0 {src_name}"))?
                    .clone();
                shared_cross_kv = Some((u, s));
            }
            if let Some((ref u_shared, ref s_shared)) = shared_cross_kv {
                for b in 0..num_blocks {
                    for &k in &target_kinds {
                        if matches!(k, LoraTargetKind::CrossK | LoraTargetKind::CrossV) {
                            let dst_name = layer_name(b, k);
                            bucket_u0.entry(dst_name.clone()).or_insert_with(|| u_shared.clone());
                            bucket_s0.entry(dst_name).or_insert_with(|| s_shared.clone());
                        }
                    }
                }
            }
        }
        if let Some(sqkv) = canon_self_qkv {
            for b in 0..num_blocks {
                let src_name = layer_name(b, sqkv);
                let u_shared = bucket_u0
                    .get(&src_name)
                    .ok_or_else(|| format!("Missing canonical SelfQKV U0 {src_name}"))?
                    .clone();
                let s_shared = bucket_s0
                    .get(&src_name)
                    .ok_or_else(|| format!("Missing canonical SelfQKV S0 {src_name}"))?
                    .clone();
                for &k in &target_kinds {
                    if matches!(k, LoraTargetKind::SelfQ | LoraTargetKind::SelfK | LoraTargetKind::SelfV) && k != sqkv {
                        let dst_name = layer_name(b, k);
                        bucket_u0.insert(dst_name.clone(), u_shared.clone());
                        bucket_s0.insert(dst_name, s_shared.clone());
                    }
                }
            }
        }
        u0_by_bucket.insert(bucket.to_string(), bucket_u0);
        s0_by_bucket.insert(bucket.to_string(), bucket_s0);
        base_velocities.insert(
            bucket.to_string(),
            VelocityTensor {
                data: vel_concat,
                shape: expected_vel_shape.to_vec(),
            },
        );
    }

    let cache = CanaryNullSpaceCache {
        algo_version: CANARY_CACHE_ALGO_VERSION.to_string(),
        r0,
        model_fingerprint: model_fingerprint.to_string(),
        canary_hash,
        extract_seed,
        u0_max_tokens,
        u0_by_bucket,
        s0_by_bucket,
        base_velocities,
    };
    if let Some(cp) = cache_path {
        cache.save(cp)?;
    }
    Ok((cache, false))
}

fn collect_combined_u0_for_mask(
    dev: &CudaDevice,
    cache: &CanaryNullSpaceCache,
    num_blocks: usize,
    mask: u16,
    weights: &BTreeMap<String, f64>,
    r0: Option<usize>,
) -> Result<BTreeMap<String, U0Tensor>, String> {
    let kinds = target_kinds_from_mask(mask);
    let mut names = Vec::with_capacity(num_blocks * kinds.len());
    for b in 0..num_blocks {
        for &kind in &kinds {
            names.push(layer_name(b, kind));
        }
    }
    if names.is_empty() {
        return Ok(BTreeMap::new());
    }
    cache.combine_u0_batch_gpu(dev, &names, Some(weights), r0)
}

fn pick_safe_alpha_from_ls(ls: &LineSearchResult, max_vel_drift: f64) -> (f64, f64) {
    if ls.accepted {
        return (ls.best_alpha, ls.canary_drift);
    }
    let best_safe = ls
        .evaluated_points
        .iter()
        .filter(|pt| !pt.drift_skipped && pt.alpha > 0.0 && pt.max_drift <= max_vel_drift)
        .max_by(|a, b| {
            a.alpha
                .partial_cmp(&b.alpha)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    if let Some(pt) = best_safe {
        (pt.alpha, pt.max_drift)
    } else {
        (0.0, 0.0)
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_deltas_line_search(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    deltas: &BTreeMap<String, LoraDelta>,
    canary_samples: &[CachedSample],
    base_velocities: &BTreeMap<String, VelocityTensor>,
    cal_samples: &[CachedSample],
    ls_cfg: &LineSearchConfig,
    canary_seed: u64,
    cal_seed: u64,
    canary_indices: Option<&[usize]>,
) -> Result<LineSearchResult, String> {
    let ov = deltas_to_overlay(deltas)?;
    let ws_cell = std::cell::RefCell::new(ws_cache);
    let cal_sigmas = DEFAULT_CAL_SIGMAS;
    VelocityDriftLineSearch::search(
        ls_cfg,
        |alpha| {
            let mut ws_ref = ws_cell.borrow_mut();
            let spec = LoraEvalSpec {
                outer: None,
                outer_mask: 0,
                overlay: Some((&ov, alpha as f32)),
                overlay_block_scales: None,
            };
            eval_calibration_loss(dit, dev, *ws_ref, cal_samples, spec, &cal_sigmas, cal_seed)
        },
        |alpha, limit_opt| {
            let mut ws_ref = ws_cell.borrow_mut();
            let spec = LoraEvalSpec {
                outer: None,
                outer_mask: 0,
                overlay: Some((&ov, alpha as f32)),
                overlay_block_scales: None,
            };
            eval_canary_drift_indexed(
                dit,
                dev,
                *ws_ref,
                canary_samples,
                base_velocities,
                spec,
                &["high", "mid", "low"],
                canary_seed,
                limit_opt,
                canary_indices,
            )
        },
    )
}

pub fn run_train_pipeline(cfg: &TrainConfig) -> Result<TrainReport, String> {
    let t0 = Instant::now();
    let mode = cfg.mode.trim().to_ascii_lowercase();
    if !matches!(mode.as_str(), "style" | "character") {
        return Err(format!(
            "Unsupported --mode {:?}; expected 'style' or 'character'",
            cfg.mode
        ));
    }
    if cfg.rank == 0 || cfg.sketch_dim == 0 {
        return Err(format!(
            "run_train_pipeline: --rank ({}) and --sketch-dim ({}) must be > 0",
            cfg.rank, cfg.sketch_dim
        ));
    }

    let dev = CudaDevice::init(cfg.device_id)?;
    if cfg.profile {
        dev.profile_set_enabled(true)?;
    }
    let mut dit = AnimaDiT::load(&dev, &cfg.dit_path)?;
    let num_blocks = dit.num_blocks();

    let train_samples = match &cfg.cache_dir {
        Some(dir) => load_cached_samples_dir(dir, None)?,
        None if cfg.allow_synthetic => make_synthetic_samples(
            cfg.synthetic_samples.max(1),
            cfg.synthetic_h_lat,
            cfg.synthetic_w_lat,
            cfg.synthetic_ctx_len,
            cfg.seed,
            "train",
        ),
        None => return Err("--cache-dir is required unless --allow-synthetic is set".to_string()),
    };

    let canary_samples = match &cfg.canary_dir {
        Some(dir) => load_cached_samples_dir(dir, None)?,
        None if cfg.allow_synthetic => make_synthetic_samples(
            cfg.synthetic_canaries.max(1),
            cfg.synthetic_h_lat,
            cfg.synthetic_w_lat,
            cfg.synthetic_ctx_len,
            cfg.canary_seed,
            "canary",
        ),
        None => return Err("--canary-dir is required unless --allow-synthetic is set".to_string()),
    };

    let mut ws_cache = WorkspaceCache::new();
    ws_cache.set_grad_ckpt(cfg.grad_ckpt);
    let canary_target_mask = if mode == "character" {
        LoraTargetKind::MASK_ALL
    } else {
        target_mask_for_woodbury(cfg.include_attn_out)
    };
    let fp = compute_model_fingerprint(Some(&cfg.dit_path), num_blocks)?;
    let (canary_cache, cache_hit) = extract_or_load_canary_cache(
        &dit,
        &dev,
        &mut ws_cache,
        &canary_samples,
        canary_target_mask,
        cfg.canary_cache_path.as_deref(),
        &fp,
        cfg.canary_r0,
        cfg.canary_seed,
        cfg.u0_max_tokens,
        cfg.recompute_canary,
    )?;

    let eff_max_vel_drift = cfg
        .max_vel_drift
        .unwrap_or_else(|| if mode == "style" { 0.08 } else { 0.045 });
    let eff_sigma_max = cfg
        .sigma_max
        .unwrap_or_else(|| if mode == "style" { 0.95 } else { 0.78 });
    let eff_refine_steps = cfg
        .phase_b_refine_steps
        .unwrap_or(if mode == "character" { 60 } else { 0 });

    let cal_indices = select_strided(train_samples.len(), 4);
    let cal_samples: Vec<CachedSample> = cal_indices.iter().map(|&i| train_samples[i].clone()).collect();
    let ls_canary_indices: Option<Vec<usize>> = if cfg.canary_eval_limit > 0
        && canary_samples.len() > cfg.canary_eval_limit
    {
        Some(select_strided(canary_samples.len(), cfg.canary_eval_limit))
    } else {
        None
    };

    let mut phase_a_rep: Option<PhaseAReport> = None;
    let mut phase_a_base_drift: Option<f64> = None;
    let mut woodbury_rep: Option<WoodburyStageReport> = None;
    let mut refine_rep: Option<PhaseBRefineReport> = None;
    let mut combined_pb_scale: Option<f64> = None;
    let final_safe_alpha: f64;
    let final_canary_drift: f64;
    let final_accepted: bool;

    let final_deltas: BTreeMap<String, LoraDelta> = if mode == "style" {
        let style_mask = target_mask_for_woodbury(cfg.include_attn_out);
        let style_bw = default_u0_bucket_weights("style");
        let u0_map = collect_combined_u0_for_mask(&dev, &canary_cache, num_blocks, style_mask, &style_bw, None)?;

        let wb_cfg = WoodburyStageConfig {
            passes: cfg.passes,
            sketch_dim: cfg.sketch_dim,
            rank: cfg.rank,
            ridge_lambda: cfg.ridge_lambda,
            rel_ridge: cfg.rel_ridge,
            use_rrr: cfg.use_rrr,
            woodbury_draws: cfg.woodbury_draws,
            woodbury_timestep_sampling: cfg.woodbury_timestep_sampling.clone(),
            woodbury_antithetic: cfg.woodbury_antithetic,
            sigma_min: cfg.sigma_min,
            sigma_max: eff_sigma_max,
            include_attn_out: cfg.include_attn_out,
            use_data_driven_sketch: cfg.use_data_driven_sketch,
            max_sketch_batches: cfg.max_sketch_batches,
            u0_max_tokens: cfg.u0_max_tokens,
            use_depth_budget: cfg.use_depth_budget,
            budget_mode: cfg.budget_mode.clone(),
            budget_min_drift_share: cfg.budget_min_drift_share,
            max_vel_drift: eff_max_vel_drift,
            max_alpha: cfg.max_alpha,
            canary_eval_limit: cfg.canary_eval_limit,
            skip_line_search: false,
            fixed_alpha: 1.0,
            mode: "style".to_string(),
            seed: cfg.seed,
            canary_seed: canary_cache.extract_seed,
            ..Default::default()
        };
        let (mut loras, wb_r) = run_woodbury_stage(
            &dit,
            &dev,
            &mut ws_cache,
            &train_samples,
            &canary_samples,
            &u0_map,
            &canary_cache.base_velocities,
            None,
            &wb_cfg,
        )?;
        let mut s_alpha = wb_r.best_alpha;
        let mut s_drift = wb_r.canary_drift;
        let mut s_acc = wb_r.accepted;
        woodbury_rep = Some(wb_r);

        if eff_refine_steps > 0 {
            let refine_cfg = PhaseBRefineConfig {
                steps: eff_refine_steps,
                lr: cfg.phase_b_refine_lr,
                up_lr_scale: cfg.phase_b_refine_up_lr_scale,
                rank: cfg.rank,
                sigma_min: cfg.phase_b_refine_sigma_min,
                sigma_max: cfg.phase_b_refine_sigma_max,
                timestep_sampling: cfg.phase_b_refine_timestep_sampling.clone(),
                grad_accum: cfg.phase_b_refine_grad_accum,
                anchor_every: cfg.phase_b_refine_anchor_every,
                anchor_weight: cfg.phase_b_refine_anchor_weight,
                anchor_max_batch: cfg.phase_b_refine_anchor_max_batch,
                optimizer: cfg.phase_b_refine_optimizer.clone(),
                muon_tau: cfg.phase_b_refine_muon_tau,
                muon_tau_end: cfg.phase_b_refine_muon_tau_end,
                muon_tau_schedule: cfg.phase_b_refine_muon_tau_schedule.clone(),
                muon_use_normuon: cfg.phase_b_refine_muon_use_normuon,
                canary_seed: canary_cache.extract_seed,
                seed: cfg.seed.wrapping_add(1100),
                ..Default::default()
            };
            if dev.profile_is_enabled() {
                dev.profile_reset();
            }
            let (refined, r_rep) = refine_mlp_low_noise_u0(
                &dit,
                &dev,
                &mut ws_cache,
                &train_samples,
                Some(&loras),
                None,
                &refine_cfg,
                &u0_map,
                Some(&canary_samples),
                Some(&canary_cache.base_velocities),
                cfg.include_attn_out,
            )?;
            if dev.profile_is_enabled() {
                eprint!("{}", dev.profile_stats()?.format_summary("phase_b_refine"));
            }
            refine_rep = Some(r_rep);
            ws_cache.release_train();

            let ls_cfg = LineSearchConfig {
                max_vel_drift: eff_max_vel_drift,
                grid: vec![0.05, 0.15, 0.35, 0.65, 1.00],
                bisect_steps: 3,
                fast_shortcut: true,
                max_alpha: cfg.max_alpha,
                min_rel_improve: 5e-4,
                eval_base_canary: false,
                target_buckets: BUCKET_REP_SIGMA.iter().map(|(b, _)| (*b).to_string()).collect(),
            };
            let ls_ref = eval_deltas_line_search(
                &dit,
                &dev,
                &mut ws_cache,
                &refined,
                &canary_samples,
                &canary_cache.base_velocities,
                &cal_samples,
                &ls_cfg,
                canary_cache.extract_seed,
                canary_cache.extract_seed,
                ls_canary_indices.as_deref(),
            )?;
            let (ra, rd) = pick_safe_alpha_from_ls(&ls_ref, eff_max_vel_drift);
            s_alpha = ra;
            s_drift = rd;
            s_acc = ls_ref.accepted;
            loras = if (ra - 1.0).abs() < 1e-6 {
                refined
            } else {
                scale_lora_deltas(&refined, ra as f32)
            };
        }

        final_safe_alpha = s_alpha;
        final_canary_drift = s_drift;
        final_accepted = s_acc;
        loras
    } else {
        // --mode character: Phase A (Attn) -> Phase B (MLP Woodbury/Refine) -> Decoupled Merge
        let pa_u0_mask = parse_u0_target_mask(&cfg.phase_a_u0_targets)?;
        let u0_map_attn = if pa_u0_mask != 0 {
            let mut attn_bw = BTreeMap::new();
            attn_bw.insert("high".to_string(), 1.2);
            attn_bw.insert("mid".to_string(), 1.0);
            attn_bw.insert("low".to_string(), 0.4);
            collect_combined_u0_for_mask(&dev, &canary_cache, num_blocks, pa_u0_mask, &attn_bw, None)?
        } else {
            BTreeMap::new()
        };

        let pa_cfg = PhaseAConfig {
            steps: cfg.phase_a_steps,
            lr: cfg.phase_a_lr,
            self_attn_lr_scale: cfg.phase_a_self_attn_lr_scale,
            rank: cfg.rank,
            sigma_min: cfg.phase_a_sigma_min,
            sigma_max: cfg.phase_a_sigma_max,
            timestep_sampling: cfg.phase_a_timestep_sampling.clone(),
            grad_accum: cfg.phase_a_grad_accum,
            use_u0_projection: pa_u0_mask != 0,
            u0_targets: cfg.phase_a_u0_targets.clone(),
            anchor_every: cfg.phase_a_anchor_every,
            anchor_weight: cfg.phase_a_anchor_weight,
            anchor_max_batch: cfg.phase_a_anchor_max_batch,
            optimizer: cfg.phase_a_optimizer.clone(),
            muon_tau: cfg.phase_a_muon_tau,
            muon_tau_end: cfg.phase_a_muon_tau_end,
            muon_tau_schedule: cfg.phase_a_muon_tau_schedule.clone(),
            muon_use_normuon: cfg.phase_a_muon_use_normuon,
            canary_seed: canary_cache.extract_seed,
            seed: cfg.seed,
            ..Default::default()
        };

        if dev.profile_is_enabled() {
            dev.profile_reset();
        }
        let (phase_a_loras, pa_r) = train_phase_a_attention(
            &dit,
            &dev,
            &mut ws_cache,
            &train_samples,
            &pa_cfg,
            &u0_map_attn,
            Some(&canary_samples),
            Some(&canary_cache.base_velocities),
        )?;
        if dev.profile_is_enabled() {
            eprint!("{}", dev.profile_stats()?.format_summary("phase_a"));
        }
        phase_a_rep = Some(pa_r);
        ws_cache.release_train();

        let run_wb = (eff_refine_steps == 0) || cfg.phase_b_woodbury_warmstart;
        let need_refine_anchor = eff_refine_steps > 0
            && cfg.phase_b_refine_anchor_every > 0
            && cfg.phase_b_refine_anchor_weight > 0.0
            && !canary_samples.is_empty();
        let phase_a_vels = if run_wb || need_refine_anchor {
            let required_subset: Option<BTreeSet<(String, usize)>> = if !run_wb {
                let mut req = BTreeSet::new();
                for &b in &["high", "mid", "low"] {
                    match &ls_canary_indices {
                        Some(idxs) => {
                            for &i in idxs {
                                if i < canary_samples.len() {
                                    req.insert((b.to_string(), i));
                                }
                            }
                        }
                        None => {
                            for i in 0..canary_samples.len() {
                                req.insert((b.to_string(), i));
                            }
                        }
                    }
                }
                if need_refine_anchor {
                    let default_refine_buckets = PhaseBRefineConfig::default().anchor_buckets;
                    let anchor_buckets: Vec<&str> = default_refine_buckets
                        .iter()
                        .filter(|b| BUCKET_REP_SIGMA.iter().any(|(kb, _)| *kb == b.as_str()))
                        .map(|b| b.as_str())
                        .collect();
                    if !anchor_buckets.is_empty() {
                        let n_avail = canary_samples.len().max(1);
                        let n_anc = cfg.phase_b_refine_anchor_max_batch.clamp(1, n_avail);
                        let max_anchors = eff_refine_steps / cfg.phase_b_refine_anchor_every.max(1);
                        for counter in 0..max_anchors {
                            let (b_idx, start_c) =
                                select_anchor_pair(counter, anchor_buckets.len(), n_avail);
                            let bucket = anchor_buckets[b_idx];
                            for k in 0..n_anc {
                                req.insert((bucket.to_string(), (start_c + k) % n_avail));
                            }
                        }
                    }
                }
                Some(req)
            } else {
                None
            };
            Some(compute_canary_velocities_subset(
                &dit,
                &dev,
                &mut ws_cache,
                &canary_samples,
                Some(&phase_a_loras),
                canary_cache.extract_seed,
                required_subset.as_ref(),
            )?)
        } else {
            None
        };
        let phase_a_ov = deltas_to_overlay(&phase_a_loras)?;
        let (pa_drift, _) = if let Some(ref pav) = phase_a_vels {
            eval_canary_drift_from_velocities(
                pav,
                &canary_cache.base_velocities,
                &canary_samples,
                &["high", "mid", "low"],
                ls_canary_indices.as_deref(),
            )?
        } else {
            eval_canary_drift_indexed(
                &dit,
                &dev,
                &mut ws_cache,
                &canary_samples,
                &canary_cache.base_velocities,
                LoraEvalSpec {
                    outer: None,
                    outer_mask: 0,
                    overlay: Some((&phase_a_ov, 1.0)),
                    overlay_block_scales: None,
                },
                &["high", "mid", "low"],
                canary_cache.extract_seed,
                None,
                ls_canary_indices.as_deref(),
            )?
        };
        phase_a_base_drift = Some(pa_drift);

        let char_bw = default_u0_bucket_weights("character");
        let u0_map_mlp = collect_combined_u0_for_mask(
            &dev,
            &canary_cache,
            num_blocks,
            LoraTargetKind::MASK_MLP,
            &char_bw,
            None,
        )?;

        let mut phase_b_loras: Option<BTreeMap<String, LoraDelta>> = None;
        if run_wb {
            let wb_cfg = WoodburyStageConfig {
                passes: cfg.passes,
                sketch_dim: cfg.sketch_dim,
                rank: cfg.rank,
                ridge_lambda: cfg.ridge_lambda,
                rel_ridge: cfg.rel_ridge,
                use_rrr: cfg.use_rrr,
                woodbury_draws: cfg.woodbury_draws,
                woodbury_timestep_sampling: cfg.woodbury_timestep_sampling.clone(),
                woodbury_antithetic: cfg.woodbury_antithetic,
                sigma_min: cfg.sigma_min,
                sigma_max: eff_sigma_max,
                include_attn_out: false,
                use_data_driven_sketch: cfg.use_data_driven_sketch,
                max_sketch_batches: cfg.max_sketch_batches,
                u0_max_tokens: cfg.u0_max_tokens,
                use_depth_budget: cfg.use_depth_budget,
                budget_mode: cfg.budget_mode.clone(),
                budget_min_drift_share: cfg.budget_min_drift_share,
                max_vel_drift: eff_max_vel_drift,
                max_alpha: cfg.max_alpha,
                canary_eval_limit: cfg.canary_eval_limit,
                skip_line_search: eff_refine_steps > 0,
                fixed_alpha: 0.35,
                mode: "character".to_string(),
                seed: cfg.seed,
                canary_seed: canary_cache.extract_seed,
                ..Default::default()
            };
            let (pb_wb, wb_r) = run_woodbury_stage(
                &dit,
                &dev,
                &mut ws_cache,
                &train_samples,
                &canary_samples,
                &u0_map_mlp,
                phase_a_vels.as_ref().expect("phase_a_vels computed when run_wb"),
                Some(&phase_a_loras),
                &wb_cfg,
            )?;
            woodbury_rep = Some(wb_r);
            phase_b_loras = Some(pb_wb);
        }

        if eff_refine_steps > 0 {
            let refine_cfg = PhaseBRefineConfig {
                steps: eff_refine_steps,
                lr: cfg.phase_b_refine_lr,
                up_lr_scale: cfg.phase_b_refine_up_lr_scale,
                rank: cfg.rank,
                sigma_min: cfg.phase_b_refine_sigma_min,
                sigma_max: cfg.phase_b_refine_sigma_max,
                timestep_sampling: cfg.phase_b_refine_timestep_sampling.clone(),
                grad_accum: cfg.phase_b_refine_grad_accum,
                anchor_every: cfg.phase_b_refine_anchor_every,
                anchor_weight: cfg.phase_b_refine_anchor_weight,
                anchor_max_batch: cfg.phase_b_refine_anchor_max_batch,
                optimizer: cfg.phase_b_refine_optimizer.clone(),
                muon_tau: cfg.phase_b_refine_muon_tau,
                muon_tau_end: cfg.phase_b_refine_muon_tau_end,
                muon_tau_schedule: cfg.phase_b_refine_muon_tau_schedule.clone(),
                muon_use_normuon: cfg.phase_b_refine_muon_use_normuon,
                canary_seed: canary_cache.extract_seed,
                seed: cfg.seed.wrapping_add(1100),
                ..Default::default()
            };
            if dev.profile_is_enabled() {
                dev.profile_reset();
            }
            let (pb_ref, r_rep) = if cfg.merge_frozen_lora {
                dit.with_merged_overlay(&dev, &phase_a_ov, 1.0, |dit_m| {
                    refine_mlp_low_noise_u0(
                        dit_m,
                        &dev,
                        &mut ws_cache,
                        &train_samples,
                        phase_b_loras.as_ref(),
                        None,
                        &refine_cfg,
                        &u0_map_mlp,
                        Some(&canary_samples),
                        phase_a_vels.as_ref(),
                        false,
                    )
                })?
            } else {
                refine_mlp_low_noise_u0(
                    &dit,
                    &dev,
                    &mut ws_cache,
                    &train_samples,
                    phase_b_loras.as_ref(),
                    Some(&phase_a_ov),
                    &refine_cfg,
                    &u0_map_mlp,
                    Some(&canary_samples),
                    phase_a_vels.as_ref(),
                    false,
                )?
            };
            if dev.profile_is_enabled() {
                eprint!("{}", dev.profile_stats()?.format_summary("phase_b_refine"));
            }
            refine_rep = Some(r_rep);
            phase_b_loras = Some(pb_ref);
            ws_cache.release_train();
        }

        let pb_final = phase_b_loras.unwrap_or_default();
        let ls_single = LineSearchConfig {
            max_vel_drift: eff_max_vel_drift,
            grid: vec![1.0],
            bisect_steps: 0,
            fast_shortcut: false,
            max_alpha: 1.0,
            min_rel_improve: 5e-4,
            eval_base_canary: false,
            target_buckets: BUCKET_REP_SIGMA.iter().map(|(b, _)| (*b).to_string()).collect(),
        };
        let combined_1 = merge_lora_deltas(&phase_a_loras, &pb_final, 1.0)?;
        let mut ls_comb = eval_deltas_line_search(
            &dit,
            &dev,
            &mut ws_cache,
            &combined_1,
            &canary_samples,
            &canary_cache.base_velocities,
            &cal_samples,
            &ls_single,
            canary_cache.extract_seed,
            canary_cache.extract_seed,
            ls_canary_indices.as_deref(),
        )?;
        let mut best_comb = combined_1;
        let mut chosen_pb_s = 1.0f64;

        let pa_ok = pa_drift <= eff_max_vel_drift;
        if pa_ok && (!ls_comb.accepted || ls_comb.best_alpha < 1.0 - 1e-6) {
            for &pb_s in &[0.75f64, 0.5f64, 0.25f64] {
                let cand = merge_lora_deltas(&phase_a_loras, &pb_final, pb_s as f32)?;
                let ls_cand = eval_deltas_line_search(
                    &dit,
                    &dev,
                    &mut ws_cache,
                    &cand,
                    &canary_samples,
                    &canary_cache.base_velocities,
                    &cal_samples,
                    &ls_single,
                    canary_cache.extract_seed,
                    canary_cache.extract_seed,
                    ls_canary_indices.as_deref(),
                )?;
                if ls_cand.accepted && ls_cand.best_alpha >= 1.0 - 1e-6 {
                    ls_comb = ls_cand;
                    best_comb = cand;
                    chosen_pb_s = pb_s;
                    break;
                }
            }
        }

        if !ls_comb.accepted {
            let ls_full_cfg = LineSearchConfig {
                max_vel_drift: eff_max_vel_drift,
                grid: vec![0.05, 0.15, 0.35, 0.65, 1.0],
                bisect_steps: 3,
                fast_shortcut: true,
                max_alpha: 1.0,
                min_rel_improve: 5e-4,
                eval_base_canary: false,
                target_buckets: BUCKET_REP_SIGMA.iter().map(|(b, _)| (*b).to_string()).collect(),
            };
            best_comb = merge_lora_deltas(&phase_a_loras, &pb_final, 1.0)?;
            chosen_pb_s = 1.0;
            ls_comb = eval_deltas_line_search(
                &dit,
                &dev,
                &mut ws_cache,
                &best_comb,
                &canary_samples,
                &canary_cache.base_velocities,
                &cal_samples,
                &ls_full_cfg,
                canary_cache.extract_seed,
                canary_cache.extract_seed,
                ls_canary_indices.as_deref(),
            )?;
        }

        let (comb_alpha, comb_drift) = pick_safe_alpha_from_ls(&ls_comb, eff_max_vel_drift);
        combined_pb_scale = Some(chosen_pb_s);
        final_safe_alpha = comb_alpha;
        final_canary_drift = comb_drift;
        final_accepted = ls_comb.accepted;

        if (comb_alpha - 1.0).abs() < 1e-6 {
            best_comb
        } else {
            scale_lora_deltas(&best_comb, comb_alpha as f32)
        }
    };

    let mut extra_meta = BTreeMap::new();
    extra_meta.insert("tsuki_mode".to_string(), mode.clone());
    extra_meta.insert("tsuki_sketch_dim".to_string(), cfg.sketch_dim.to_string());
    extra_meta.insert("tsuki_ridge_lambda".to_string(), format!("{}", cfg.ridge_lambda));
    extra_meta.insert("tsuki_safe_alpha".to_string(), format!("{:.6}", final_safe_alpha));
    extra_meta.insert("tsuki_canary_drift".to_string(), format!("{:.6}", final_canary_drift));
    extra_meta.insert("tsuki_u0_cache_hit".to_string(), cache_hit.to_string());

    let export = export_comfyui_deltas(
        &final_deltas,
        &cfg.output_path,
        cfg.alpha,
        cfg.title.as_deref(),
        &extra_meta,
    )?;
    let validation = validate_comfyui_lora_file(&cfg.output_path, Some(num_blocks))?;
    if !validation.ok {
        return Err(format!(
            "Exported LoRA failed ComfyUI validation: {:?}",
            validation.errors
        ));
    }
    let all_zero_warning = validation.num_nonzero_modules == 0;
    if all_zero_warning {
        eprintln!(
            "[WARN] Exported LoRA has all-zero weights (num_nonzero_modules={}); check dataset, --max-vel-drift, or line search.",
            validation.num_nonzero_modules
        );
    }

    let rep = TrainReport {
        mode,
        num_train_samples: train_samples.len(),
        num_canaries: canary_samples.len(),
        canary_cache_hit: cache_hit,
        phase_a: phase_a_rep,
        phase_a_base_drift,
        woodbury: woodbury_rep,
        phase_b_refine: refine_rep,
        combined_phase_b_scale: combined_pb_scale,
        final_safe_alpha,
        final_canary_drift,
        final_line_search_accepted: final_accepted,
        export,
        validation,
        all_zero_warning,
        total_sec: t0.elapsed().as_secs_f64(),
    };

    if let Some(ref jp) = cfg.report_json_path {
        if let Some(parent) = jp.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating report parent dir {}: {e}", parent.display()))?;
            }
        }
        std::fs::write(jp, format_train_report_json(&rep))
            .map_err(|e| format!("Failed writing report JSON {}: {e}", jp.display()))?;
    }

    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pick_safe_alpha_and_report_json() {
        let ls_fail = LineSearchResult {
            best_alpha: 0.0,
            best_cal_loss: 1.0,
            base_cal_loss: 1.0,
            canary_drift: 0.0,
            base_drift_at_zero: 0.0,
            bucket_drifts: BTreeMap::new(),
            evaluated_points: vec![
                crate::line_search::LineSearchPoint {
                    alpha: 0.15,
                    cal_loss: 0.9999,
                    max_drift: 0.03,
                    drift_skipped: false,
                },
                crate::line_search::LineSearchPoint {
                    alpha: 0.35,
                    cal_loss: 0.9998,
                    max_drift: 0.04,
                    drift_skipped: true,
                },
                crate::line_search::LineSearchPoint {
                    alpha: 0.65,
                    cal_loss: 0.9997,
                    max_drift: 0.12,
                    drift_skipped: false,
                },
            ],
            accepted: false,
        };
        let (a, d) = pick_safe_alpha_from_ls(&ls_fail, 0.08);
        assert!((a - 0.15).abs() < 1e-9);
        assert!((d - 0.03).abs() < 1e-9);

        let dummy_rep = TrainReport {
            mode: "character".to_string(),
            num_train_samples: 4,
            num_canaries: 2,
            canary_cache_hit: false,
            phase_a: None,
            phase_a_base_drift: Some(0.012),
            woodbury: None,
            phase_b_refine: None,
            combined_phase_b_scale: Some(0.75),
            final_safe_alpha: 1.0,
            final_canary_drift: 0.02,
            final_line_search_accepted: true,
            export: ComfyExportReport {
                path: "out\\test.safetensors".to_string(),
                num_modules: 10,
                num_tensors: 30,
                ranks: vec![8],
                alpha: Some(8.0),
            },
            validation: LoraValidationReport {
                ok: true,
                num_modules: 10,
                num_tensors: 30,
                num_nonzero_modules: 0,
                architecture: "anima-preview/lora".to_string(),
                errors: Vec::new(),
            },
            all_zero_warning: true,
            total_sec: 1.25,
        };
        let js = format_train_report_json(&dummy_rep);
        assert!(crate::json::parse_json(&js).is_ok(), "invalid JSON:\n{js}");
        assert!(js.contains("\"all_zero_warning\": true"), "missing all_zero_warning:\n{js}");
    }
}
