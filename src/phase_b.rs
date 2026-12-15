//! Pure-Rust Phase B trainers:
//! - GPU data-driven null-space sketch extraction (`extract_data_driven_nullspace_sketches_gpu`)
//! - Exact-backward multi-pass Woodbury + DepthBudget + VelocityDriftLineSearch (`run_woodbury_stage`)
//! - Low-noise U0-projected MLP refinement with optional Woodbury gauge-preserving warm-start (`refine_mlp_low_noise_u0`)
//! - Shared Canary velocity evaluation helpers (`compute_canary_velocities`, `eval_canary_drift`, `eval_calibration_loss`)

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::canary::{
    layer_name, parse_layer_name, CanaryGpuScratch, IncrementalSubspaceSketch, U0Tensor,
    VelocityTensor, BUCKET_REP_SIGMA,
};
use crate::cuda_ffi::CudaDevice;
use crate::dataset::{select_strided, CachedSample, WorkspaceCache};
use crate::depth_budget::{apply_depth_budget_to_deltas, DepthBudgetAllocator};
use crate::dit::{AnimaDiT, DIT_CTX_DIM, DIT_DIM, DIT_MLP_DIM};
use crate::line_search::{LineSearchConfig, LineSearchResult, VelocityDriftLineSearch};
use crate::lora::{
    deltas_to_overlay, merge_lora_deltas, scale_lora_deltas, LoraDelta, LoraEvalSpec, LoraOverlay,
    LoraSet, LoraTargetKind,
};
use crate::optim::project_rows_out_of_u0_f32;
use crate::phase_a::{
    compute_lr_multiplier, create_optimizer_backend, low_rank_fro_norm,
    make_deterministic_canary_noise, run_masked_anchor_step, sample_sigma, select_anchor_pair,
    validate_sigma_range, validate_timestep_sampling, GpuLoraOptim,
};
use crate::timestep_sampler::{
    build_rf_noisy_sample, make_antithetic_noise, stable_name_seed, RayFlowTimestepSampler,
    SplitMix64, TimestepPrior,
};
use crate::woodbury::{
    build_nullspace_sketch, compute_nullspace_orthogonality_error, default_noise_weight,
    merge_multipass_loras, reorthogonalize_qr_against_u0_f64, WoodburySolveConfig,
    WoodburyTargetStats,
};

pub const DEFAULT_CAL_SIGMAS: [f32; 2] = [0.20f32, 0.50f32];

#[inline]
pub fn target_mask_for_woodbury(include_attn_out: bool) -> u16 {
    if include_attn_out {
        LoraTargetKind::MASK_WOODBURY_STYLE
    } else {
        LoraTargetKind::MASK_MLP
    }
}

pub fn target_kinds_from_mask(mask: u16) -> Vec<LoraTargetKind> {
    LoraTargetKind::ALL
        .iter()
        .copied()
        .filter(|k| (mask & k.bit()) != 0)
        .collect()
}

pub fn default_u0_bucket_weights(mode: &str) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    if mode.trim().eq_ignore_ascii_case("style") {
        m.insert("high".to_string(), 0.25);
        m.insert("mid".to_string(), 1.00);
        m.insert("low".to_string(), 1.35);
    } else {
        m.insert("high".to_string(), 0.45);
        m.insert("mid".to_string(), 1.05);
        m.insert("low".to_string(), 1.15);
    }
    m
}

// ============================================================================
// Shared Canary Velocity & Calibration Evaluation Helpers
// ============================================================================

pub fn compute_canary_velocities(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    canary_samples: &[CachedSample],
    deltas_opt: Option<&BTreeMap<String, LoraDelta>>,
    canary_seed: u64,
) -> Result<BTreeMap<String, VelocityTensor>, String> {
    compute_canary_velocities_subset(dit, dev, ws_cache, canary_samples, deltas_opt, canary_seed, None)
}

pub fn compute_canary_velocities_subset(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    canary_samples: &[CachedSample],
    deltas_opt: Option<&BTreeMap<String, LoraDelta>>,
    canary_seed: u64,
    required: Option<&BTreeSet<(String, usize)>>,
) -> Result<BTreeMap<String, VelocityTensor>, String> {
    if canary_samples.is_empty() {
        return Err("compute_canary_velocities: canary_samples cannot be empty".to_string());
    }
    let h0 = canary_samples[0].h_lat;
    let w0 = canary_samples[0].w_lat;
    let lat_elems0 = canary_samples[0].latent_f32.len();
    for sample in canary_samples {
        if sample.h_lat != h0 || sample.w_lat != w0 {
            return Err(format!(
                "compute_canary_velocities: mixed canary resolution {}x{} != {}x{}",
                sample.h_lat, sample.w_lat, h0, w0
            ));
        }
    }

    let ov_opt = match deltas_opt {
        Some(d) if !d.is_empty() => Some(deltas_to_overlay(d)?),
        _ => None,
    };
    let active_rank = ov_opt.as_ref().map(|o| o.max_rank).unwrap_or(0);
    let eval_spec = LoraEvalSpec {
        outer: None,
        outer_mask: 0,
        overlay: ov_opt.as_ref().map(|o| (o, 1.0)),
        overlay_block_scales: None,
    };

    let mut out = BTreeMap::new();
    for &(bucket, rep_sigma) in &BUCKET_REP_SIGMA {
        if let Some(req) = required {
            let any_needed = (0..canary_samples.len())
                .any(|c_idx| req.contains(&(bucket.to_string(), c_idx)));
            if !any_needed {
                continue;
            }
        }
        let mut concat_f32 = vec![0.0f32; canary_samples.len() * lat_elems0];
        for (c_idx, sample) in canary_samples.iter().enumerate() {
            if let Some(req) = required {
                if !req.contains(&(bucket.to_string(), c_idx)) {
                    continue;
                }
            }
            let eps = make_deterministic_canary_noise(
                sample.h_lat,
                sample.w_lat,
                bucket,
                c_idx,
                canary_seed,
            );
            let (xt_bf16, _) = build_rf_noisy_sample(&sample.latent_f32, &eps, rep_sigma)?;
            let ws = ws_cache.get_eval(sample.h_lat, sample.w_lat, sample.ctx_len, active_rank)?;
            let pred = dit.forward_with_lora(
                dev,
                ws,
                &xt_bf16,
                &[rep_sigma],
                &sample.context_bf16,
                eval_spec,
            )?;
            let off = c_idx * lat_elems0;
            for (dst, v) in concat_f32[off..off + pred.len()].iter_mut().zip(pred.into_iter()) {
                *dst = v.to_f32();
            }
        }
        out.insert(
            bucket.to_string(),
            VelocityTensor {
                data: concat_f32,
                shape: vec![canary_samples.len(), crate::dit::DIT_IN_CHANNELS, 1, h0, w0],
            },
        );
    }
    Ok(out)
}

pub fn eval_canary_drift(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    canary_samples: &[CachedSample],
    base_velocities: &BTreeMap<String, VelocityTensor>,
    eval_spec: LoraEvalSpec<'_>,
    target_buckets: &[&str],
    canary_seed: u64,
    early_exit_limit: Option<f64>,
) -> Result<(f64, BTreeMap<String, f64>), String> {
    eval_canary_drift_indexed(
        dit,
        dev,
        ws_cache,
        canary_samples,
        base_velocities,
        eval_spec,
        target_buckets,
        canary_seed,
        early_exit_limit,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_canary_drift_indexed(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    canary_samples: &[CachedSample],
    base_velocities: &BTreeMap<String, VelocityTensor>,
    eval_spec: LoraEvalSpec<'_>,
    target_buckets: &[&str],
    canary_seed: u64,
    early_exit_limit: Option<f64>,
    canary_indices: Option<&[usize]>,
) -> Result<(f64, BTreeMap<String, f64>), String> {
    if canary_samples.is_empty() {
        return Ok((0.0, BTreeMap::new()));
    }
    let h0 = canary_samples[0].h_lat;
    let w0 = canary_samples[0].w_lat;
    for s in canary_samples {
        if s.h_lat != h0 || s.w_lat != w0 {
            return Err(format!(
                "eval_canary_drift: mixed canary latent dims {}x{} != {}x{}",
                s.h_lat, s.w_lat, h0, w0
            ));
        }
    }
    let active_rank = eval_spec.max_active_rank();
    let mut bucket_drifts = BTreeMap::new();
    let mut max_drift = 0.0f64;

    for &bucket in target_buckets {
        let Some(base_vel) = base_velocities.get(bucket) else {
            continue;
        };
        let Some(&(_, rep_sigma)) = BUCKET_REP_SIGMA.iter().find(|(b, _)| *b == bucket) else {
            continue;
        };
        let elem0 = canary_samples[0].latent_f32.len();
        let n_stored = if elem0 > 0 { base_vel.data.len() / elem0 } else { 0 };
        let n_eval = canary_samples.len().min(n_stored);
        if n_eval == 0 {
            continue;
        }
        let indices: Vec<usize> = match canary_indices {
            Some(idxs) => idxs.iter().copied().filter(|&i| i < n_eval).collect(),
            None => (0..n_eval).collect(),
        };
        if indices.is_empty() {
            continue;
        }

        let mut diff_sq = 0.0f64;
        let mut base_sq = 0.0f64;
        for &c_idx in &indices {
            let sample = &canary_samples[c_idx];
            let elem_n = sample.latent_f32.len();
            let off = c_idx * elem_n;
            if off + elem_n > base_vel.data.len() {
                return Err(format!(
                    "eval_canary_drift: base_velocities[{bucket}] slice out of bounds ({} > {})",
                    off + elem_n,
                    base_vel.data.len()
                ));
            }
            let base_slice = &base_vel.data[off..off + elem_n];
            let eps = make_deterministic_canary_noise(
                sample.h_lat,
                sample.w_lat,
                bucket,
                c_idx,
                canary_seed,
            );
            let (xt_bf16, _) = build_rf_noisy_sample(&sample.latent_f32, &eps, rep_sigma)?;
            let ws = ws_cache.get_eval(sample.h_lat, sample.w_lat, sample.ctx_len, active_rank)?;
            let pred = dit.forward_with_lora(
                dev,
                ws,
                &xt_bf16,
                &[rep_sigma],
                &sample.context_bf16,
                eval_spec,
            )?;
            for (p, &b) in pred.into_iter().zip(base_slice.iter()) {
                let pf = p.to_f32() as f64;
                let bf = b as f64;
                let d = pf - bf;
                diff_sq += d * d;
                base_sq += bf * bf;
            }
        }
        let drift = diff_sq.sqrt() / base_sq.sqrt().max(1e-8);
        bucket_drifts.insert(bucket.to_string(), drift);
        max_drift = max_drift.max(drift);

        if let Some(lim) = early_exit_limit {
            if drift > lim {
                return Ok((max_drift, bucket_drifts));
            }
        }
    }
    Ok((max_drift, bucket_drifts))
}

/// Evaluates L2 relative velocity drift directly from already-computed `VelocityTensor` predictions
/// without running any redundant DiT forward passes.
pub fn eval_canary_drift_from_velocities(
    pred_velocities: &BTreeMap<String, VelocityTensor>,
    base_velocities: &BTreeMap<String, VelocityTensor>,
    canary_samples: &[CachedSample],
    target_buckets: &[&str],
    canary_indices: Option<&[usize]>,
) -> Result<(f64, BTreeMap<String, f64>), String> {
    if canary_samples.is_empty() {
        return Ok((0.0, BTreeMap::new()));
    }
    let elem0 = canary_samples[0].latent_f32.len();
    let mut bucket_drifts = BTreeMap::new();
    let mut max_drift = 0.0f64;

    for &bucket in target_buckets {
        let Some(pred_vel) = pred_velocities.get(bucket) else {
            continue;
        };
        let Some(base_vel) = base_velocities.get(bucket) else {
            continue;
        };
        let n_stored = if elem0 > 0 {
            (base_vel.data.len() / elem0).min(pred_vel.data.len() / elem0)
        } else {
            0
        };
        let n_eval = canary_samples.len().min(n_stored);
        if n_eval == 0 {
            continue;
        }
        let indices: Vec<usize> = match canary_indices {
            Some(idxs) => idxs.iter().copied().filter(|&i| i < n_eval).collect(),
            None => (0..n_eval).collect(),
        };
        if indices.is_empty() {
            continue;
        }

        let mut diff_sq = 0.0f64;
        let mut base_sq = 0.0f64;
        for &c_idx in &indices {
            let elem_n = canary_samples[c_idx].latent_f32.len();
            let off = c_idx * elem_n;
            if off + elem_n > base_vel.data.len() || off + elem_n > pred_vel.data.len() {
                return Err(format!(
                    "eval_canary_drift_from_velocities: bucket {bucket} slice out of bounds ({} > {} / {})",
                    off + elem_n,
                    pred_vel.data.len(),
                    base_vel.data.len()
                ));
            }
            for (&p, &b) in pred_vel.data[off..off + elem_n]
                .iter()
                .zip(base_vel.data[off..off + elem_n].iter())
            {
                let d = (p as f64) - (b as f64);
                let bf = b as f64;
                diff_sq += d * d;
                base_sq += bf * bf;
            }
        }
        let drift = diff_sq.sqrt() / base_sq.sqrt().max(1e-8);
        bucket_drifts.insert(bucket.to_string(), drift);
        max_drift = max_drift.max(drift);
    }
    Ok((max_drift, bucket_drifts))
}

pub fn eval_calibration_loss(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    samples: &[CachedSample],
    eval_spec: LoraEvalSpec<'_>,
    cal_sigmas: &[f32],
    seed: u64,
) -> Result<f64, String> {
    if samples.is_empty() || cal_sigmas.is_empty() {
        return Err("eval_calibration_loss: empty samples or cal_sigmas".to_string());
    }
    let active_rank = eval_spec.max_active_rank();
    let mut total_mse = 0.0f64;
    let mut count = 0usize;

    for (s_idx, sample) in samples.iter().enumerate() {
        let mut rng = SplitMix64::new(
            seed ^ ((s_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let eps: Vec<f32> = (0..sample.latent_f32.len())
            .map(|_| rng.next_normal_f32())
            .collect();
        for &sigma in cal_sigmas {
            let (xt_bf16, target_f32) = build_rf_noisy_sample(&sample.latent_f32, &eps, sigma)?;
            let ws = ws_cache.get_eval(sample.h_lat, sample.w_lat, sample.ctx_len, active_rank)?;
            let pred = dit.forward_with_lora(
                dev,
                ws,
                &xt_bf16,
                &[sigma],
                &sample.context_bf16,
                eval_spec,
            )?;
            let mut sq = 0.0f64;
            for (p, &t) in pred.iter().zip(target_f32.iter()) {
                let d = (p.to_f32() as f64) - (t as f64);
                sq += d * d;
            }
            total_mse += sq / (target_f32.len().max(1) as f64);
            count += 1;
        }
    }
    Ok(total_mse / (count.max(1) as f64))
}

// ============================================================================
// GPU Data-Driven Null-Space Sketches
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn extract_data_driven_nullspace_sketches_gpu(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    samples: &[CachedSample],
    target_mask: u16,
    u0_map: &BTreeMap<String, U0Tensor>,
    outer_overlay: Option<&LoraOverlay>,
    k: usize,
    max_batches: usize,
    max_tokens: usize,
    sigma_min: f32,
    sigma_max: f32,
    seed: u64,
) -> Result<(BTreeMap<String, (Vec<f32>, usize)>, Vec<(f32, f32)>), String> {
    let target_kinds = target_kinds_from_mask(target_mask);
    let num_blocks = dit.num_blocks();

    let mut k_targets: BTreeMap<String, usize> = BTreeMap::new();
    let mut sketches: BTreeMap<String, IncrementalSubspaceSketch> = BTreeMap::new();
    for b in 0..num_blocks {
        for &kind in &target_kinds {
            let (d_in, _) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
            let name = layer_name(b, kind);
            let r0 = u0_map.get(&name).map(|u| u.r).unwrap_or(0);
            let avail = if d_in > r0 { d_in - r0 } else { d_in };
            let k_eff = k.min(avail).max(1);
            k_targets.insert(name.clone(), k_eff);
            sketches.insert(
                name.clone(),
                IncrementalSubspaceSketch::new(
                    d_in,
                    k_eff,
                    16,
                    max_tokens.max(1),
                    seed.wrapping_add(stable_name_seed(&name)),
                ),
            );
        }
    }

    if samples.is_empty() {
        let mut q_map = BTreeMap::new();
        for b in 0..num_blocks {
            for &kind in &target_kinds {
                let (d_in, _) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
                let name = layer_name(b, kind);
                let k_eff = k_targets[&name];
                let q = build_nullspace_sketch(
                    d_in,
                    u0_map.get(&name),
                    k_eff,
                    None,
                    seed.wrapping_add(stable_name_seed(&name)),
                )?;
                q_map.insert(name, q);
            }
        }
        return Ok((q_map, Vec::new()));
    }

    let sel_indices = select_strided(samples.len(), max_batches.max(1));
    let mut rng = SplitMix64::new(seed);
    let mut gpu_scratch = CanaryGpuScratch::new();
    let mut loss_profile = Vec::with_capacity(sel_indices.len());
    let eval_spec = LoraEvalSpec {
        outer: None,
        outer_mask: 0,
        overlay: outer_overlay.map(|o| (o, 1.0)),
        overlay_block_scales: None,
    };
    let active_rank = eval_spec.max_active_rank();

    for s_idx in sel_indices {
        let sample = &samples[s_idx];
        let sigma = sigma_min + (sigma_max - sigma_min) * (rng.next_f64_01() as f32);
        let eps: Vec<f32> = (0..sample.latent_f32.len())
            .map(|_| rng.next_normal_f32())
            .collect();
        let (xt_bf16, target_f32) = build_rf_noisy_sample(&sample.latent_f32, &eps, sigma)?;
        let ws = ws_cache.get_eval(sample.h_lat, sample.w_lat, sample.ctx_len, active_rank)?;

        let mut hook_err: Option<String> = None;
        let pred = dit.forward_capture_layer_inputs_gpu(
            dev,
            ws,
            &xt_bf16,
            &[sigma],
            &sample.context_bf16,
            eval_spec,
            &target_kinds,
            |blk_idx, kind, x_ptr, rows, _cols| {
                let name = layer_name(blk_idx, kind);
                let Some(sk) = sketches.get_mut(&name) else {
                    return Ok(());
                };
                let u0_opt = u0_map.get(&name);
                if let Err(e) = unsafe {
                    sk.update_gpu_bf16_projected(dev, &mut gpu_scratch, x_ptr, rows, u0_opt)
                } {
                    hook_err = Some(e.clone());
                    return Err(e);
                }
                Ok(())
            },
        )?;
        if let Some(e) = hook_err {
            return Err(e);
        }

        let mut sq = 0.0f64;
        for (p, &t) in pred.iter().zip(target_f32.iter()) {
            let d = (p.to_f32() as f64) - (t as f64);
            sq += d * d;
        }
        let mse = (sq / (target_f32.len().max(1) as f64)) as f32;
        loss_profile.push((sigma, mse));
    }

    let mut q_map = BTreeMap::new();
    for (name, mut sk) in sketches {
        let k_eff = k_targets[&name];
        let d_in = sk.d_in;
        let (q_raw_f32, _s, r_act) = sk.finalize_with_singular_values_gpu(dev, &mut gpu_scratch)?;

        let mut col_rng = SplitMix64::new(seed.wrapping_add(stable_name_seed(&name)) ^ 0xBEEF);
        let gauss: Vec<f64> = (0..d_in * k_eff)
            .map(|_| col_rng.next_normal_f64())
            .collect();
        let mut cand = vec![0.0f64; d_in * k_eff];
        let take = r_act.min(k_eff);
        for d in 0..d_in {
            for c in 0..take {
                cand[d * k_eff + c] = q_raw_f32[d * r_act + c] as f64;
            }
            for c in take..k_eff {
                cand[d * k_eff + c] = gauss[d * k_eff + c];
            }
        }

        let u0_f64: Option<Vec<f64>> = u0_map
            .get(&name)
            .filter(|u| u.r > 0 && !u.data.is_empty())
            .map(|u| u.data.iter().map(|&v| v as f64).collect());
        let u0_ref = match (&u0_f64, u0_map.get(&name)) {
            (Some(v), Some(u)) => Some((v.as_slice(), u.r)),
            _ => None,
        };
        let q_f64 = reorthogonalize_qr_against_u0_f64(&cand, d_in, k_eff, u0_ref, &gauss)?;
        let q_f32: Vec<f32> = q_f64.into_iter().map(|v| v as f32).collect();
        q_map.insert(name, (q_f32, k_eff));
    }

    Ok((q_map, loss_profile))
}

// ============================================================================
// Closed-Form Multi-Pass Woodbury + DepthBudget + LineSearch Stage
// ============================================================================

#[derive(Debug, Clone)]
pub struct WoodburyStageConfig {
    pub passes: usize,
    pub sketch_dim: usize,
    pub rank: usize,
    pub ridge_lambda: f64,
    pub rel_ridge: f64,
    pub use_rrr: bool,
    pub woodbury_draws: usize,
    pub woodbury_timestep_sampling: String, // "importance" | "uniform"
    pub woodbury_antithetic: bool,
    pub sigma_min: f32,
    pub sigma_max: f32,
    pub include_attn_out: bool,
    pub use_data_driven_sketch: bool,
    pub max_sketch_batches: usize,
    pub u0_max_tokens: usize,
    pub use_depth_budget: bool,
    pub budget_mode: Option<String>,
    pub budget_min_drift_share: f64,
    pub max_vel_drift: f64,
    pub max_alpha: f64,
    pub canary_eval_limit: usize,
    pub line_search_grid: Vec<f64>,
    pub skip_line_search: bool,
    pub fixed_alpha: f32,
    pub mode: String,
    pub seed: u64,
    pub canary_seed: u64,
}

impl Default for WoodburyStageConfig {
    fn default() -> Self {
        Self {
            passes: 1,
            sketch_dim: 64,
            rank: 32,
            ridge_lambda: 1e-2,
            rel_ridge: 0.25,
            use_rrr: true,
            woodbury_draws: 4,
            woodbury_timestep_sampling: "importance".to_string(),
            woodbury_antithetic: true,
            sigma_min: 0.03,
            sigma_max: 0.95,
            include_attn_out: true,
            use_data_driven_sketch: true,
            max_sketch_batches: 16,
            u0_max_tokens: 2048,
            use_depth_budget: true,
            budget_mode: None,
            budget_min_drift_share: 0.02,
            max_vel_drift: 0.08,
            max_alpha: 4.0,
            canary_eval_limit: 6,
            line_search_grid: vec![0.05, 0.15, 0.35, 0.65, 1.00],
            skip_line_search: false,
            fixed_alpha: 1.0,
            mode: "style".to_string(),
            seed: 42,
            canary_seed: 2026,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WoodburyStageReport {
    pub passes: usize,
    pub num_modules: usize,
    pub sketch_dim: usize,
    pub rank: usize,
    pub include_attn_out: bool,
    pub data_driven_sketch: bool,
    pub depth_budget_applied: bool,
    pub best_alpha: f64,
    pub base_cal_loss: f64,
    pub best_cal_loss: f64,
    pub canary_drift: f64,
    pub accepted: bool,
    pub max_u0_orth_err: f64,
    pub elapsed_sec: f64,
}

pub(crate) fn apply_raw_fallback_decision<F>(
    depth_budget_applied: bool,
    budgeted_res: LineSearchResult,
    eval_raw: F,
) -> Result<(bool, LineSearchResult, bool), String>
where
    F: FnOnce() -> Result<LineSearchResult, String>,
{
    if depth_budget_applied && !budgeted_res.accepted {
        let raw_res = eval_raw()?;
        if raw_res.accepted {
            return Ok((true, raw_res, false));
        }
    }
    Ok((false, budgeted_res, depth_budget_applied))
}

#[allow(clippy::too_many_arguments)]
fn eval_woodbury_candidate_ls(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    cand: &BTreeMap<String, LoraDelta>,
    outer_deltas: Option<&BTreeMap<String, LoraDelta>>,
    cal_samples: &[CachedSample],
    canary_samples: &[CachedSample],
    reference_velocities: &BTreeMap<String, VelocityTensor>,
    ls_cfg: &LineSearchConfig,
    cal_seed: u64,
    canary_seed: u64,
    canary_indices: Option<&[usize]>,
) -> Result<LineSearchResult, String> {
    let cal_sigmas = DEFAULT_CAL_SIGMAS;
    let cand_ov_only = if outer_deltas.is_none() {
        Some(deltas_to_overlay(cand)?)
    } else {
        None
    };
    let merged_ov_cache: std::cell::RefCell<Option<(u64, LoraOverlay)>> = std::cell::RefCell::new(None);
    let ws_cell = std::cell::RefCell::new(ws_cache);
    VelocityDriftLineSearch::search(
        ls_cfg,
        |alpha| {
            let mut ws_ref = ws_cell.borrow_mut();
            if let Some(ref ov) = cand_ov_only {
                let spec = LoraEvalSpec {
                    outer: None,
                    outer_mask: 0,
                    overlay: Some((ov, alpha as f32)),
                    overlay_block_scales: None,
                };
                eval_calibration_loss(dit, dev, *ws_ref, cal_samples, spec, &cal_sigmas, cal_seed)
            } else {
                let oa = outer_deltas.expect("outer_deltas present");
                let bits = alpha.to_bits();
                let mut ov_cache = merged_ov_cache.borrow_mut();
                if !ov_cache.as_ref().map(|(b, _)| *b == bits).unwrap_or(false) {
                    let merged = merge_lora_deltas(oa, cand, alpha as f32)?;
                    *ov_cache = Some((bits, deltas_to_overlay(&merged)?));
                }
                let ov = &ov_cache.as_ref().expect("overlay cached").1;
                let spec = LoraEvalSpec {
                    outer: None,
                    outer_mask: 0,
                    overlay: Some((ov, 1.0)),
                    overlay_block_scales: None,
                };
                eval_calibration_loss(dit, dev, *ws_ref, cal_samples, spec, &cal_sigmas, cal_seed)
            }
        },
        |alpha, limit_opt| {
            let mut ws_ref = ws_cell.borrow_mut();
            let buckets = ["high", "mid", "low"];
            if let Some(ref ov) = cand_ov_only {
                let spec = LoraEvalSpec {
                    outer: None,
                    outer_mask: 0,
                    overlay: Some((ov, alpha as f32)),
                    overlay_block_scales: None,
                };
                eval_canary_drift_indexed(
                    dit,
                    dev,
                    *ws_ref,
                    canary_samples,
                    reference_velocities,
                    spec,
                    &buckets,
                    canary_seed,
                    limit_opt,
                    canary_indices,
                )
            } else {
                let oa = outer_deltas.expect("outer_deltas present");
                let bits = alpha.to_bits();
                let mut ov_cache = merged_ov_cache.borrow_mut();
                if !ov_cache.as_ref().map(|(b, _)| *b == bits).unwrap_or(false) {
                    let merged = merge_lora_deltas(oa, cand, alpha as f32)?;
                    *ov_cache = Some((bits, deltas_to_overlay(&merged)?));
                }
                let ov = &ov_cache.as_ref().expect("overlay cached").1;
                let spec = LoraEvalSpec {
                    outer: None,
                    outer_mask: 0,
                    overlay: Some((ov, 1.0)),
                    overlay_block_scales: None,
                };
                eval_canary_drift_indexed(
                    dit,
                    dev,
                    *ws_ref,
                    canary_samples,
                    reference_velocities,
                    spec,
                    &buckets,
                    canary_seed,
                    limit_opt,
                    canary_indices,
                )
            }
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_woodbury_stage(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    train_samples: &[CachedSample],
    canary_samples: &[CachedSample],
    u0_map: &BTreeMap<String, U0Tensor>,
    reference_velocities: &BTreeMap<String, VelocityTensor>,
    outer_deltas: Option<&BTreeMap<String, LoraDelta>>,
    cfg: &WoodburyStageConfig,
) -> Result<(BTreeMap<String, LoraDelta>, WoodburyStageReport), String> {
    if train_samples.is_empty() {
        return Err("run_woodbury_stage: train_samples cannot be empty".to_string());
    }
    validate_timestep_sampling(
        &cfg.woodbury_timestep_sampling,
        &["uniform", "importance"],
        "run_woodbury_stage",
    )?;
    validate_sigma_range(cfg.sigma_min, cfg.sigma_max, "run_woodbury_stage")?;
    let t0 = Instant::now();
    let num_blocks = dit.num_blocks();
    let target_mask = target_mask_for_woodbury(cfg.include_attn_out);
    let target_kinds = target_kinds_from_mask(target_mask);

    let outer_overlay = match outer_deltas {
        Some(d) if !d.is_empty() => Some(deltas_to_overlay(d)?),
        _ => None,
    };

    let n_draws = cfg.woodbury_draws.max(1);
    let mut wb_sampler = if cfg
        .woodbury_timestep_sampling
        .trim()
        .eq_ignore_ascii_case("importance")
    {
        let prior = if cfg.mode.trim().eq_ignore_ascii_case("style") {
            TimestepPrior::Style
        } else {
            TimestepPrior::Uniform
        };
        Some(RayFlowTimestepSampler::new(
            cfg.sigma_min as f64,
            cfg.sigma_max as f64,
            8,
            prior,
            0.5,
            0.15,
            0.25,
            (0.25, 4.0),
        )?)
    } else {
        None
    };

    let cal_indices = select_strided(train_samples.len(), 4);
    let cal_samples: Vec<CachedSample> = cal_indices.iter().map(|&i| train_samples[i].clone()).collect();
    let ls_canary_indices: Option<Vec<usize>> = if cfg.canary_eval_limit > 0
        && canary_samples.len() > cfg.canary_eval_limit
    {
        Some(select_strided(canary_samples.len(), cfg.canary_eval_limit))
    } else {
        None
    };
    let pass_canary_indices: Vec<usize> = (0..canary_samples.len().min(2)).collect();
    let req_sketch_k = cfg.sketch_dim.max(256);

    let mut current_deltas: Option<BTreeMap<String, LoraDelta>> = None;
    let passes = cfg.passes.max(1);
    let mut rng = SplitMix64::new(cfg.seed);

    for pass_idx in 0..passes {
        let pass_seed = cfg.seed.wrapping_add((pass_idx as u64).wrapping_mul(10_000));

        // Combine outer Phase A (attention) + previous pass Woodbury deltas (MLP/Out) for residual accumulation
        let pass_eval_deltas: Option<BTreeMap<String, LoraDelta>> = match (outer_deltas, &current_deltas) {
            (Some(oa), Some(wb)) => Some(merge_lora_deltas(oa, wb, 1.0)?),
            (Some(oa), None) => Some(oa.clone()),
            (None, Some(wb)) => Some(wb.clone()),
            (None, None) => None,
        };
        let pass_overlay = match &pass_eval_deltas {
            Some(d) if !d.is_empty() => Some(deltas_to_overlay(d)?),
            _ => None,
        };

        let q_map = if cfg.use_data_driven_sketch {
            let (qm, loss_prof) = extract_data_driven_nullspace_sketches_gpu(
                dit,
                dev,
                ws_cache,
                train_samples,
                target_mask,
                u0_map,
                pass_overlay.as_ref(),
                cfg.sketch_dim,
                cfg.max_sketch_batches,
                cfg.u0_max_tokens,
                cfg.sigma_min,
                cfg.sigma_max,
                pass_seed.wrapping_add(1000),
            )?;
            if let Some(smp) = &mut wb_sampler {
                if !loss_prof.is_empty() {
                    let sigs: Vec<f32> = loss_prof.iter().map(|&(s, _)| s).collect();
                    let mses: Vec<f32> = loss_prof.iter().map(|&(_, l)| l).collect();
                    smp.update(&sigs, &mses);
                }
            }
            qm
        } else {
            let mut qm = BTreeMap::new();
            for b in 0..num_blocks {
                for &kind in &target_kinds {
                    let (d_in, _) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
                    let name = layer_name(b, kind);
                    let q = build_nullspace_sketch(
                        d_in,
                        u0_map.get(&name),
                        cfg.sketch_dim,
                        None,
                        pass_seed.wrapping_add(stable_name_seed(&name)),
                    )?;
                    qm.insert(name, q);
                }
            }
            qm
        };

        let mut accumulators: BTreeMap<(usize, LoraTargetKind), WoodburyTargetStats> = BTreeMap::new();
        for b in 0..num_blocks {
            for &kind in &target_kinds {
                let (d_in, d_out) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
                let name = layer_name(b, kind);
                let (ref q_host, k_eff) = q_map[&name];
                accumulators.insert(
                    (b, kind),
                    WoodburyTargetStats::new(b, kind, q_host.clone(), d_in, d_out, k_eff)?,
                );
            }
        }

        let eval_spec = LoraEvalSpec {
            outer: None,
            outer_mask: 0,
            overlay: pass_overlay.as_ref().map(|o| (o, 1.0)),
            overlay_block_scales: None,
        };
        let active_rank = eval_spec.max_active_rank();

        for sample in train_samples {
            let mut pair_cache = BTreeMap::new();
            for draw_idx in 0..n_draws {
                let eps = if cfg.woodbury_antithetic {
                    make_antithetic_noise(
                        sample.latent_f32.len(),
                        &mut rng,
                        draw_idx,
                        n_draws,
                        &mut pair_cache,
                    )
                } else {
                    (0..sample.latent_f32.len())
                        .map(|_| rng.next_normal_f32())
                        .collect()
                };

                let (sigma, is_w) = if let Some(smp) = &wb_sampler {
                    let (sv, wv, _) = smp.sample(1, &mut rng, draw_idx, n_draws);
                    (sv[0], wv[0])
                } else {
                    let u = rng.next_f64_01();
                    let s = (cfg.sigma_min as f64) + ((cfg.sigma_max - cfg.sigma_min) as f64) * u;
                    (s as f32, 1.0)
                };

                let noise_w = default_noise_weight(sigma as f64, &cfg.mode) as f32;
                let sample_weight = is_w * noise_w;
                let (xt_bf16, v_target) = build_rf_noisy_sample(&sample.latent_f32, &eps, sigma)?;
                let ws = ws_cache.get_train_with_sketch(
                    sample.h_lat,
                    sample.w_lat,
                    sample.ctx_len,
                    active_rank,
                    req_sketch_k,
                )?;
                let loss = dit.forward_woodbury_exact_backward(
                    dev,
                    ws,
                    eval_spec,
                    &xt_bf16,
                    &[sigma],
                    &sample.context_bf16,
                    &v_target,
                    sample_weight,
                    &mut accumulators,
                )?;
                if let Some(smp) = &mut wb_sampler {
                    smp.update(&[sigma], &[loss]);
                }
            }
        }
        // Release train workspace at the end of EVERY pass before eval sketch / line search.
        ws_cache.release_train();

        let solve_cfg = WoodburySolveConfig {
            ridge_lambda: cfg.ridge_lambda,
            rank: cfg.rank,
            rel_ridge: cfg.rel_ridge,
            spectral_ridge: 0.0,
            use_rrr: cfg.use_rrr,
            balance_factors: true,
        };
        let mut pass_deltas = BTreeMap::new();
        for acc in accumulators.values() {
            let (delta, _diag) = acc.solve_and_compress(&solve_cfg, u0_map.get(&acc.name))?;
            pass_deltas.insert(acc.name.clone(), delta);
        }

        let do_pass_ls = passes > 1 && !canary_samples.is_empty() && !reference_velocities.is_empty();
        current_deltas = match current_deltas {
            None => {
                if do_pass_ls {
                    let pass_ls_cfg = LineSearchConfig {
                        max_vel_drift: cfg.max_vel_drift,
                        grid: vec![0.05, 0.15, 0.40, 1.00],
                        bisect_steps: 2,
                        fast_shortcut: true,
                        max_alpha: cfg.max_alpha.min(8.0),
                        min_rel_improve: 5e-4,
                        eval_base_canary: false,
                        target_buckets: vec!["mid".to_string()],
                    };
                    let step_cal_sigmas = DEFAULT_CAL_SIGMAS;
                    let pass_ov_only = if outer_deltas.is_none() {
                        Some(deltas_to_overlay(&pass_deltas)?)
                    } else {
                        None
                    };
                    let merged_ov_cache: std::cell::RefCell<Option<(u64, LoraOverlay)>> =
                        std::cell::RefCell::new(None);
                    let ws_cell = std::cell::RefCell::new(&mut *ws_cache);
                    let step_ls = VelocityDriftLineSearch::search(
                        &pass_ls_cfg,
                        |alpha| {
                            let mut ws_ref = ws_cell.borrow_mut();
                            if let Some(ref ov) = pass_ov_only {
                                let spec = LoraEvalSpec {
                                    outer: None,
                                    outer_mask: 0,
                                    overlay: Some((ov, alpha as f32)),
                                    overlay_block_scales: None,
                                };
                                eval_calibration_loss(
                                    dit,
                                    dev,
                                    *ws_ref,
                                    &cal_samples,
                                    spec,
                                    &step_cal_sigmas,
                                    cfg.canary_seed,
                                )
                            } else {
                                let oa = outer_deltas.expect("outer_deltas present");
                                let bits = alpha.to_bits();
                                let mut ov_cache = merged_ov_cache.borrow_mut();
                                if !ov_cache.as_ref().map(|(b, _)| *b == bits).unwrap_or(false) {
                                    let full = merge_lora_deltas(oa, &pass_deltas, alpha as f32)?;
                                    *ov_cache = Some((bits, deltas_to_overlay(&full)?));
                                }
                                let ov = &ov_cache.as_ref().expect("overlay cached").1;
                                let spec = LoraEvalSpec {
                                    outer: None,
                                    outer_mask: 0,
                                    overlay: Some((ov, 1.0)),
                                    overlay_block_scales: None,
                                };
                                eval_calibration_loss(
                                    dit,
                                    dev,
                                    *ws_ref,
                                    &cal_samples,
                                    spec,
                                    &step_cal_sigmas,
                                    cfg.canary_seed,
                                )
                            }
                        },
                        |alpha, limit_opt| {
                            let mut ws_ref = ws_cell.borrow_mut();
                            if let Some(ref ov) = pass_ov_only {
                                let spec = LoraEvalSpec {
                                    outer: None,
                                    outer_mask: 0,
                                    overlay: Some((ov, alpha as f32)),
                                    overlay_block_scales: None,
                                };
                                eval_canary_drift_indexed(
                                    dit,
                                    dev,
                                    *ws_ref,
                                    canary_samples,
                                    reference_velocities,
                                    spec,
                                    &["mid"],
                                    cfg.canary_seed,
                                    limit_opt,
                                    Some(&pass_canary_indices),
                                )
                            } else {
                                let oa = outer_deltas.expect("outer_deltas present");
                                let bits = alpha.to_bits();
                                let mut ov_cache = merged_ov_cache.borrow_mut();
                                if !ov_cache.as_ref().map(|(b, _)| *b == bits).unwrap_or(false) {
                                    let full = merge_lora_deltas(oa, &pass_deltas, alpha as f32)?;
                                    *ov_cache = Some((bits, deltas_to_overlay(&full)?));
                                }
                                let ov = &ov_cache.as_ref().expect("overlay cached").1;
                                let spec = LoraEvalSpec {
                                    outer: None,
                                    outer_mask: 0,
                                    overlay: Some((ov, 1.0)),
                                    overlay_block_scales: None,
                                };
                                eval_canary_drift_indexed(
                                    dit,
                                    dev,
                                    *ws_ref,
                                    canary_samples,
                                    reference_velocities,
                                    spec,
                                    &["mid"],
                                    cfg.canary_seed,
                                    limit_opt,
                                    Some(&pass_canary_indices),
                                )
                            }
                        },
                    )?;
                    if step_ls.accepted && step_ls.best_alpha > 0.0 {
                        Some(scale_lora_deltas(&pass_deltas, step_ls.best_alpha as f32))
                    } else {
                        Some(scale_lora_deltas(&pass_deltas, 0.0))
                    }
                } else {
                    Some(pass_deltas)
                }
            }
            Some(prev) => {
                if do_pass_ls {
                    let pass_ls_cfg = LineSearchConfig {
                        max_vel_drift: cfg.max_vel_drift,
                        grid: vec![0.05, 0.15, 0.40, 1.00],
                        bisect_steps: 2,
                        fast_shortcut: true,
                        max_alpha: cfg.max_alpha.min(8.0),
                        min_rel_improve: 5e-4,
                        eval_base_canary: true,
                        target_buckets: vec!["mid".to_string()],
                    };
                    let step_cal_sigmas = DEFAULT_CAL_SIGMAS;
                    let merged_ov_cache: std::cell::RefCell<Option<(u64, LoraOverlay)>> =
                        std::cell::RefCell::new(None);
                    let ws_cell = std::cell::RefCell::new(&mut *ws_cache);
                    let eval_at_alpha_cached = |alpha: f64| -> Result<(), String> {
                        let bits = alpha.to_bits();
                        let mut ov_cache = merged_ov_cache.borrow_mut();
                        if !ov_cache.as_ref().map(|(b, _)| *b == bits).unwrap_or(false) {
                            let m = merge_multipass_loras(
                                &prev,
                                &pass_deltas,
                                alpha,
                                cfg.rank,
                                Some(u0_map),
                            )?;
                            let full = match outer_deltas {
                                Some(oa) => merge_lora_deltas(oa, &m, 1.0)?,
                                None => m,
                            };
                            *ov_cache = Some((bits, deltas_to_overlay(&full)?));
                        }
                        Ok(())
                    };
                    let step_ls = VelocityDriftLineSearch::search(
                        &pass_ls_cfg,
                        |alpha| {
                            eval_at_alpha_cached(alpha)?;
                            let ov_cache = merged_ov_cache.borrow();
                            let ov = &ov_cache.as_ref().expect("overlay cached").1;
                            let mut ws_ref = ws_cell.borrow_mut();
                            let spec = LoraEvalSpec {
                                outer: None,
                                outer_mask: 0,
                                overlay: Some((ov, 1.0)),
                                overlay_block_scales: None,
                            };
                            eval_calibration_loss(
                                dit,
                                dev,
                                *ws_ref,
                                &cal_samples,
                                spec,
                                &step_cal_sigmas,
                                cfg.canary_seed,
                            )
                        },
                        |alpha, limit_opt| {
                            eval_at_alpha_cached(alpha)?;
                            let ov_cache = merged_ov_cache.borrow();
                            let ov = &ov_cache.as_ref().expect("overlay cached").1;
                            let mut ws_ref = ws_cell.borrow_mut();
                            let spec = LoraEvalSpec {
                                outer: None,
                                outer_mask: 0,
                                overlay: Some((ov, 1.0)),
                                overlay_block_scales: None,
                            };
                            eval_canary_drift_indexed(
                                dit,
                                dev,
                                *ws_ref,
                                canary_samples,
                                reference_velocities,
                                spec,
                                &["mid"],
                                cfg.canary_seed,
                                limit_opt,
                                Some(&pass_canary_indices),
                            )
                        },
                    )?;
                    if step_ls.accepted && step_ls.best_alpha > 0.0 {
                        Some(merge_multipass_loras(
                            &prev,
                            &pass_deltas,
                            step_ls.best_alpha,
                            cfg.rank,
                            Some(u0_map),
                        )?)
                    } else {
                        Some(prev)
                    }
                } else {
                    Some(merge_multipass_loras(
                        &prev,
                        &pass_deltas,
                        1.0 / ((pass_idx + 1) as f64),
                        cfg.rank,
                        Some(u0_map),
                    )?)
                }
            }
        };
    }

    let raw_deltas = current_deltas.unwrap_or_default();

    // Optional Depth Budget allocation
    let mut budgeted_deltas = raw_deltas.clone();
    let mut depth_budget_applied = false;
    if cfg.use_depth_budget && !raw_deltas.is_empty() && !canary_samples.is_empty() {
        let eff_budget_mode = cfg.budget_mode.as_deref().unwrap_or(&cfg.mode);
        let mut allocator = DepthBudgetAllocator::new(num_blocks, eff_budget_mode);
        let c0 = &canary_samples[0];
        let rep_sigma = 0.50f32;
        let eps0 = make_deterministic_canary_noise(c0.h_lat, c0.w_lat, "mid", 0, cfg.canary_seed);
        let (xt0, _) = build_rf_noisy_sample(&c0.latent_f32, &eps0, rep_sigma)?;

        let active_blocks_set: std::collections::BTreeSet<usize> = raw_deltas
            .keys()
            .filter_map(|k| parse_layer_name(k).map(|(b, _)| b))
            .collect();

        let probe_overlay = deltas_to_overlay(&raw_deltas)?;
        let combined_base_eval = LoraEvalSpec {
            outer: None,
            outer_mask: 0,
            overlay: outer_overlay.as_ref().map(|o| (o, 1.0)),
            overlay_block_scales: None,
        };
        let base_ws = ws_cache.get_eval(
            c0.h_lat,
            c0.w_lat,
            c0.ctx_len,
            combined_base_eval.max_active_rank().max(probe_overlay.max_rank),
        )?;
        let base_v = dit.forward_with_lora(
            dev,
            base_ws,
            &xt0,
            &[rep_sigma],
            &c0.context_bf16,
            combined_base_eval,
        )?;
        let base_f32: Vec<f32> = base_v.into_iter().map(|v| v.to_f32()).collect();
        let base_norm = base_f32
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt()
            .max(1e-8);

        let prefix_cache = if outer_overlay.is_none() {
            let group_starts: Vec<usize> = allocator
                .groups
                .iter()
                .filter_map(|g| g.layers.iter().copied().min())
                .collect();
            let ws_cap = ws_cache.get_eval(c0.h_lat, c0.w_lat, c0.ctx_len, probe_overlay.max_rank)?;
            Some(dit.forward_capture_block_inputs(
                dev,
                ws_cap,
                &xt0,
                &[rep_sigma],
                &c0.context_bf16,
                None,
                Some(&group_starts),
            )?)
        } else {
            None
        };

        let (blk_scales, _) = allocator.allocate_with_probe(
            Some(|layers: &[usize], probe_scale: f32| -> Result<Option<f64>, String> {
                if !layers.iter().any(|b| active_blocks_set.contains(b)) {
                    return Ok(None);
                }
                let pred = if let Some(ref pcache) = prefix_cache {
                    let mut sc_vec = vec![0.0f32; num_blocks];
                    for &b in layers {
                        if b < num_blocks {
                            sc_vec[b] = 1.0;
                        }
                    }
                    let start_blk = layers.iter().copied().min().unwrap_or(0);
                    let spec = LoraEvalSpec {
                        outer: None,
                        outer_mask: 0,
                        overlay: Some((&probe_overlay, probe_scale)),
                        overlay_block_scales: Some(&sc_vec),
                    };
                    let ws = ws_cache.get_eval(c0.h_lat, c0.w_lat, c0.ctx_len, spec.max_active_rank())?;
                    dit.forward_from_block(dev, ws, pcache, start_blk, spec)?
                } else {
                    // Has outer Phase A overlay: merge outer (1.0) + masked group deltas (probe_scale)
                    let grp_set: std::collections::BTreeSet<usize> = layers.iter().copied().collect();
                    let grp_deltas: BTreeMap<String, LoraDelta> = raw_deltas
                        .iter()
                        .filter(|(k, _)| {
                            parse_layer_name(k)
                                .map(|(b, _)| grp_set.contains(&b))
                                .unwrap_or(false)
                        })
                        .map(|(k, d)| (k.clone(), d.clone()))
                        .collect();
                    let oa = outer_deltas.expect("outer_deltas present when prefix_cache None");
                    let merged = merge_lora_deltas(oa, &grp_deltas, probe_scale)?;
                    let merged_ov = deltas_to_overlay(&merged)?;
                    let spec = LoraEvalSpec {
                        outer: None,
                        outer_mask: 0,
                        overlay: Some((&merged_ov, 1.0)),
                        overlay_block_scales: None,
                    };
                    let ws = ws_cache.get_eval(c0.h_lat, c0.w_lat, c0.ctx_len, spec.max_active_rank())?;
                    dit.forward_with_lora(dev, ws, &xt0, &[rep_sigma], &c0.context_bf16, spec)?
                };
                let mut diff_sq = 0.0f64;
                for (vp, &vb) in pred.iter().zip(base_f32.iter()) {
                    let d = (vp.to_f32() as f64) - (vb as f64);
                    diff_sq += d * d;
                }
                Ok(Some(diff_sq.sqrt() / base_norm))
            }),
            cfg.budget_min_drift_share,
        )?;

        apply_depth_budget_to_deltas(&mut budgeted_deltas, &blk_scales);
        depth_budget_applied = true;
    }

    if cfg.skip_line_search || canary_samples.is_empty() || reference_velocities.is_empty() {
        let final_deltas = scale_lora_deltas(&budgeted_deltas, cfg.fixed_alpha);
        let max_orth = compute_max_u0_orth_err(&final_deltas, u0_map);
        let rep = WoodburyStageReport {
            passes,
            num_modules: final_deltas.len(),
            sketch_dim: cfg.sketch_dim,
            rank: cfg.rank,
            include_attn_out: cfg.include_attn_out,
            data_driven_sketch: cfg.use_data_driven_sketch,
            depth_budget_applied,
            best_alpha: cfg.fixed_alpha as f64,
            base_cal_loss: 0.0,
            best_cal_loss: 0.0,
            canary_drift: 0.0,
            accepted: true,
            max_u0_orth_err: max_orth,
            elapsed_sec: t0.elapsed().as_secs_f64(),
        };
        return Ok((final_deltas, rep));
    }

    // VelocityDriftLineSearch (comparing budgeted vs unbudgeted if depth budget applied)
    let ls_cfg = LineSearchConfig {
        max_vel_drift: cfg.max_vel_drift,
        grid: cfg.line_search_grid.clone(),
        bisect_steps: 3,
        fast_shortcut: true,
        max_alpha: cfg.max_alpha,
        min_rel_improve: 5e-4,
        eval_base_canary: false,
        target_buckets: BUCKET_REP_SIGMA.iter().map(|(b, _)| (*b).to_string()).collect(),
    };

    let mut chosen_deltas = budgeted_deltas.clone();
    let budgeted_res = eval_woodbury_candidate_ls(
        dit,
        dev,
        ws_cache,
        &budgeted_deltas,
        outer_deltas,
        &cal_samples,
        canary_samples,
        reference_velocities,
        &ls_cfg,
        cfg.canary_seed,
        cfg.canary_seed,
        ls_canary_indices.as_deref(),
    )?;
    let (take_raw, best_res, new_depth_budget_applied) =
        apply_raw_fallback_decision(depth_budget_applied, budgeted_res, || {
            eval_woodbury_candidate_ls(
                dit,
                dev,
                ws_cache,
                &raw_deltas,
                outer_deltas,
                &cal_samples,
                canary_samples,
                reference_velocities,
                &ls_cfg,
                cfg.canary_seed,
                cfg.canary_seed,
                ls_canary_indices.as_deref(),
            )
        })?;
    depth_budget_applied = new_depth_budget_applied;
    if take_raw {
        chosen_deltas = raw_deltas;
    }

    let final_deltas = scale_lora_deltas(&chosen_deltas, best_res.best_alpha as f32);
    let max_orth = compute_max_u0_orth_err(&final_deltas, u0_map);
    let rep = WoodburyStageReport {
        passes,
        num_modules: final_deltas.len(),
        sketch_dim: cfg.sketch_dim,
        rank: cfg.rank,
        include_attn_out: cfg.include_attn_out,
        data_driven_sketch: cfg.use_data_driven_sketch,
        depth_budget_applied,
        best_alpha: best_res.best_alpha,
        base_cal_loss: best_res.base_cal_loss,
        best_cal_loss: best_res.best_cal_loss,
        canary_drift: best_res.canary_drift,
        accepted: best_res.accepted,
        max_u0_orth_err: max_orth,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    };
    Ok((final_deltas, rep))
}

// ============================================================================
// Phase B-Refine: Low-Noise U0-Projected MLP Refinement
// ============================================================================

#[derive(Debug, Clone)]
pub struct PhaseBRefineConfig {
    pub steps: usize,
    pub lr: f64,
    pub up_lr_scale: f64,
    pub weight_decay: f64,
    pub rank: usize,
    pub sigma_min: f32,
    pub sigma_max: f32,
    pub timestep_sampling: String, // "uniform" | "importance"
    pub grad_clip: f64,
    pub warmup_steps: usize,
    pub lr_schedule: String, // "cosine" | "constant"
    pub min_lr_ratio: f64,
    pub grad_accum: usize,
    pub use_u0_projection: bool,
    pub anchor_every: usize,
    pub anchor_weight: f32,
    pub anchor_max_batch: usize,
    pub anchor_buckets: Vec<String>,
    pub optimizer: String, // "adamw" | "yunagi_muon"
    pub muon_beta1: f64,
    pub muon_beta2: f64,
    pub muon_tau: f64,
    pub muon_rms_scale: f64,
    pub muon_use_normuon: bool,
    pub muon_cautious_wd: bool,
    pub muon_tau_end: Option<f64>,
    pub muon_tau_schedule: String,
    pub canary_seed: u64,
    pub seed: u64,
}

impl Default for PhaseBRefineConfig {
    fn default() -> Self {
        Self {
            steps: 60,
            lr: 1.5e-4,
            up_lr_scale: 2.0,
            weight_decay: 0.01,
            rank: 32,
            sigma_min: 0.03,
            sigma_max: 0.35,
            timestep_sampling: "importance".to_string(),
            grad_clip: 1.0,
            warmup_steps: 6,
            lr_schedule: "cosine".to_string(),
            min_lr_ratio: 0.20,
            grad_accum: 1,
            use_u0_projection: true,
            anchor_every: 4,
            anchor_weight: 0.35,
            anchor_max_batch: 1,
            anchor_buckets: vec!["low".to_string(), "mid".to_string()],
            optimizer: "adamw".to_string(),
            muon_beta1: 0.90,
            muon_beta2: 0.95,
            muon_tau: 0.2,
            muon_rms_scale: 0.2,
            muon_use_normuon: true,
            muon_cautious_wd: true,
            muon_tau_end: None,
            muon_tau_schedule: "cosine".to_string(),
            canary_seed: 2026,
            seed: 142,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PhaseBRefineReport {
    pub steps: usize,
    pub rank: usize,
    pub optimizer: String,
    pub num_modules: usize,
    pub warm_started_count: usize,
    pub warm_started_matched: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub mean_anchor_loss: Option<f64>,
    pub max_u0_orth_err: f64,
    pub mean_mlp_l1_fro: f64,
    pub mean_mlp_l2_fro: f64,
    pub elapsed_sec: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn refine_mlp_low_noise_u0(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    samples: &[CachedSample],
    init_mlp_loras: Option<&BTreeMap<String, LoraDelta>>,
    frozen_phase_a_overlay: Option<&LoraOverlay>,
    cfg: &PhaseBRefineConfig,
    u0_map: &BTreeMap<String, U0Tensor>,
    canary_samples: Option<&[CachedSample]>,
    reference_velocities: Option<&BTreeMap<String, VelocityTensor>>,
    include_attn_out: bool,
) -> Result<(BTreeMap<String, LoraDelta>, PhaseBRefineReport), String> {
    if samples.is_empty() {
        return Err("refine_mlp_low_noise_u0: samples cannot be empty".to_string());
    }
    if cfg.rank == 0 {
        return Err(format!(
            "refine_mlp_low_noise_u0: rank ({}) must be > 0",
            cfg.rank
        ));
    }
    validate_timestep_sampling(
        &cfg.timestep_sampling,
        &["uniform", "importance"],
        "refine_mlp_low_noise_u0",
    )?;
    validate_sigma_range(cfg.sigma_min, cfg.sigma_max, "refine_mlp_low_noise_u0")?;
    let t0 = Instant::now();
    let trainable_mask = target_mask_for_woodbury(include_attn_out);
    if cfg.steps == 0 {
        let deltas = init_mlp_loras.cloned().unwrap_or_default();
        let max_orth = if cfg.use_u0_projection {
            compute_max_u0_orth_err(&deltas, u0_map)
        } else {
            0.0
        };
        let mut l1_fros = Vec::new();
        let mut l2_fros = Vec::new();
        for (name, d) in &deltas {
            let fro = low_rank_fro_norm(&d.down, &d.up, d.rank, d.in_dim, d.out_dim);
            if name.ends_with(".mlp.layer1") {
                l1_fros.push(fro);
            } else if name.ends_with(".mlp.layer2") {
                l2_fros.push(fro);
            }
        }
        let mean_l1 = if l1_fros.is_empty() {
            0.0
        } else {
            l1_fros.iter().sum::<f64>() / (l1_fros.len() as f64)
        };
        let mean_l2 = if l2_fros.is_empty() {
            0.0
        } else {
            l2_fros.iter().sum::<f64>() / (l2_fros.len() as f64)
        };
        let rep = PhaseBRefineReport {
            steps: 0,
            rank: cfg.rank,
            optimizer: cfg.optimizer.clone(),
            num_modules: deltas.len(),
            warm_started_count: 0,
            warm_started_matched: 0,
            initial_loss: 0.0,
            final_loss: 0.0,
            mean_anchor_loss: None,
            max_u0_orth_err: max_orth,
            mean_mlp_l1_fro: mean_l1,
            mean_mlp_l2_fro: mean_l2,
            elapsed_sec: t0.elapsed().as_secs_f64(),
        };
        return Ok((deltas, rep));
    }
    let u0_mask = if cfg.use_u0_projection { trainable_mask } else { 0 };

    let mut lora = LoraSet::new_default_2b(cfg.rank, cfg.rank as f32, cfg.seed, 0.0)?;
    let empty_u0 = BTreeMap::new();
    let eff_u0_map = if u0_mask != 0 { u0_map } else { &empty_u0 };
    let (warm_started_count, warm_started_matched) = if let Some(init_d) = init_mlp_loras {
        lora.warm_start_from_deltas_masked(init_d, eff_u0_map, trainable_mask)?
    } else {
        (0, 0)
    };
    // Ensure ALL trainable layers (including any missing/zero-rank warm-start entries) start U0-orthogonal.
    if u0_mask != 0 {
        for p in &mut lora.pairs {
            if (trainable_mask & p.kind.bit()) != 0 {
                let lname = layer_name(p.block_idx, p.kind);
                if let Some(u0) = eff_u0_map.get(&lname) {
                    if u0.r > 0 {
                        let mut down = p.down.copy_to_f32(p.rank * p.in_dim)?;
                        project_rows_out_of_u0_f32(&mut down, p.rank, p.in_dim, &u0.data, u0.r)?;
                        p.down.copy_from_f32(&down)?;
                    }
                }
            }
        }
    }
    lora.sync_bf16_cache(dev, trainable_mask)?;

    let up_scale = cfg.up_lr_scale.max(0.0);
    let backend = create_optimizer_backend(
        &cfg.optimizer,
        cfg.lr,
        cfg.weight_decay,
        cfg.steps,
        cfg.warmup_steps,
        cfg.muon_beta1,
        cfg.muon_beta2,
        cfg.muon_tau,
        cfg.muon_rms_scale,
        cfg.muon_use_normuon,
        cfg.muon_cautious_wd,
        cfg.muon_tau_end,
        &cfg.muon_tau_schedule,
    )?;
    let mut gpu_opt = GpuLoraOptim::new(
        &lora,
        trainable_mask,
        u0_map,
        u0_mask,
        backend,
        |_kind| (1.0, up_scale),
    )?;

    let mut sampler = if cfg.timestep_sampling.trim().eq_ignore_ascii_case("importance") {
        Some(RayFlowTimestepSampler::new(
            cfg.sigma_min as f64,
            cfg.sigma_max as f64,
            8,
            TimestepPrior::Uniform,
            0.5,
            0.15,
            0.25,
            (0.25, 4.0),
        )?)
    } else {
        None
    };

    let active_rank = cfg.rank.max(frozen_phase_a_overlay.map(|o| o.max_rank).unwrap_or(0));
    let frozen_opt = frozen_phase_a_overlay.map(|o| (o, 1.0f32));
    let accum = cfg.grad_accum.max(1);
    let mut rng = SplitMix64::new(cfg.seed ^ 0xB3_1EF1_2026);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut micro_idx = 0usize;

    let anchor_buckets: Vec<String> = cfg
        .anchor_buckets
        .iter()
        .filter(|b| reference_velocities.and_then(|m| m.get(b.as_str())).is_some())
        .cloned()
        .collect();
    let use_anchor = cfg.anchor_every > 0
        && cfg.anchor_weight > 0.0
        && canary_samples.map(|c| !c.is_empty()).unwrap_or(false)
        && !anchor_buckets.is_empty();
    let mut anchor_step_counter = 0usize;

    let mut losses = Vec::with_capacity(cfg.steps);
    let mut anchor_losses = Vec::new();
    let mut consecutive_nan = 0usize;

    ws_cache.release_eval();
    ws_cache.preallocate_train_for_samples(
        samples,
        if use_anchor { canary_samples.unwrap_or(&[]) } else { &[] },
        active_rank,
    )?;

    for step in 0..cfg.steps {
        let lr_mult = compute_lr_multiplier(
            step,
            cfg.steps,
            cfg.warmup_steps,
            &cfg.lr_schedule,
            cfg.min_lr_ratio,
        );
        gpu_opt.zero_grads(dev, &mut lora)?;
        let mut step_loss = 0.0f64;
        let mut step_bad = false;

        for _ in 0..accum {
            let pos = micro_idx % samples.len();
            if pos == 0 {
                for idx in (1..order.len()).rev() {
                    let j = (rng.next_u64() as usize) % (idx + 1);
                    order.swap(idx, j);
                }
            }
            let sample = &samples[order[pos]];
            micro_idx += 1;

            let rng_state0 = rng.state();
            rng.advance((2 * sample.latent_f32.len()) as u64);
            let (sigma, is_w) = sample_sigma(
                &cfg.timestep_sampling,
                cfg.sigma_min,
                cfg.sigma_max,
                sampler.as_ref(),
                &mut rng,
            );
            let grad_scale = is_w / (accum as f32);

            let ws = ws_cache.get_train(sample.h_lat, sample.w_lat, sample.ctx_len, active_rank)?;
            match dit.forward_train_and_backward_masked_rf_gpu(
                dev,
                ws,
                &mut lora,
                trainable_mask,
                frozen_opt,
                grad_scale,
                &sample.latent_f32,
                rng_state0,
                sigma,
                &sample.context_bf16,
            ) {
                Ok(loss) if loss.is_finite() => {
                    if let Some(smp) = &mut sampler {
                        smp.update(&[sigma], &[loss]);
                    }
                    step_loss += (loss as f64) * (is_w as f64) / (accum as f64);
                }
                Ok(bad) => {
                    let _ = gpu_opt.zero_grads(dev, &mut lora);
                    step_bad = true;
                    consecutive_nan += 1;
                    if consecutive_nan >= 5 {
                        return Err(format!("Phase B-Refine aborted after 5 consecutive non-finite losses (last={bad})"));
                    }
                    break;
                }
                Err(e) => {
                    let _ = gpu_opt.zero_grads(dev, &mut lora);
                    if e.contains("non-finite") {
                        step_bad = true;
                        consecutive_nan += 1;
                        if consecutive_nan >= 5 {
                            return Err(format!("Phase B-Refine aborted after 5 consecutive non-finite steps: {e}"));
                        }
                        break;
                    }
                    return Err(e);
                }
            }
        }
        if step_bad {
            continue;
        }
        consecutive_nan = 0;

        if use_anchor && ((step + 1) % cfg.anchor_every == 0) {
            let c_samps = canary_samples.expect("canary_samples present");
            let r_vels = reference_velocities.expect("reference_velocities present");
            let n_avail = c_samps.len().max(1);
            let (b_idx, start_c) = select_anchor_pair(anchor_step_counter, anchor_buckets.len(), n_avail);
            let bucket = &anchor_buckets[b_idx];
            anchor_step_counter += 1;
            let anc = run_masked_anchor_step(
                dit,
                dev,
                ws_cache,
                &mut lora,
                trainable_mask,
                frozen_opt,
                c_samps,
                r_vels,
                bucket,
                start_c,
                cfg.anchor_max_batch,
                cfg.anchor_weight,
                cfg.canary_seed,
                active_rank,
            )?;
            anchor_losses.push(anc);
        }

        gpu_opt.step(dev, &mut lora, cfg.grad_clip, lr_mult)?;
        losses.push(step_loss);
    }

    let deltas = lora.extract_deltas(trainable_mask)?;
    let max_orth = if cfg.use_u0_projection {
        compute_max_u0_orth_err(&deltas, u0_map)
    } else {
        0.0
    };
    let mut l1_fros = Vec::new();
    let mut l2_fros = Vec::new();
    for (name, d) in &deltas {
        let fro = low_rank_fro_norm(&d.down, &d.up, d.rank, d.in_dim, d.out_dim);
        if name.ends_with(".mlp.layer1") {
            l1_fros.push(fro);
        } else if name.ends_with(".mlp.layer2") {
            l2_fros.push(fro);
        }
    }
    let mean_l1 = if l1_fros.is_empty() {
        0.0
    } else {
        l1_fros.iter().sum::<f64>() / (l1_fros.len() as f64)
    };
    let mean_l2 = if l2_fros.is_empty() {
        0.0
    } else {
        l2_fros.iter().sum::<f64>() / (l2_fros.len() as f64)
    };
    let mean_anchor = if anchor_losses.is_empty() {
        None
    } else {
        Some(anchor_losses.iter().sum::<f64>() / (anchor_losses.len() as f64))
    };

    let rep = PhaseBRefineReport {
        steps: cfg.steps,
        rank: cfg.rank,
        optimizer: cfg.optimizer.clone(),
        num_modules: deltas.len(),
        warm_started_count,
        warm_started_matched,
        initial_loss: losses.first().copied().unwrap_or(0.0),
        final_loss: losses.last().copied().unwrap_or(0.0),
        mean_anchor_loss: mean_anchor,
        max_u0_orth_err: max_orth,
        mean_mlp_l1_fro: mean_l1,
        mean_mlp_l2_fro: mean_l2,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    };
    Ok((deltas, rep))
}

pub fn compute_max_u0_orth_err(
    deltas: &BTreeMap<String, LoraDelta>,
    u0_map: &BTreeMap<String, U0Tensor>,
) -> f64 {
    let mut max_err = 0.0f64;
    for (name, d) in deltas {
        if let Some(u0) = u0_map.get(name) {
            if u0.r > 0 {
                let a_f64: Vec<f64> = d.down.iter().map(|&v| v as f64).collect();
                let u_f64: Vec<f64> = u0.data.iter().map(|&v| v as f64).collect();
                let err = compute_nullspace_orthogonality_error(
                    &a_f64,
                    d.rank,
                    d.in_dim,
                    Some((&u_f64, u0.r)),
                );
                max_err = max_err.max(err);
            }
        }
    }
    max_err
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::linalg::qr_reduced_f64;
    use crate::vram::GpuBuf;

    #[test]
    fn test_gpu_projected_sketch_orthogonal_to_u0() {
        let dev = CudaDevice::init(0).expect("cuda init");
        let d_in = 64usize;
        let r0 = 8usize;
        let k = 12usize;
        let n_tok = 96usize;

        let mut rng = SplitMix64::new(314159);
        let u0_raw: Vec<f64> = (0..d_in * r0).map(|_| rng.next_normal_f64()).collect();
        let (u0_q, _) = qr_reduced_f64(&u0_raw, d_in, r0).unwrap();
        let u0_f32: Vec<f32> = u0_q.iter().map(|&v| v as f32).collect();
        let u0 = U0Tensor {
            data: u0_f32,
            d_in,
            r: r0,
        };

        // Construct BF16 activations with strong U0 energy + smaller null-space energy
        let mut x_bf16 = Vec::with_capacity(n_tok * d_in);
        for t in 0..n_tok {
            let mut row = vec![0.0f64; d_in];
            for c in 0..r0 {
                let amp = if c == 0 { 20.0 } else { 5.0 } * rng.next_normal_f64();
                for d in 0..d_in {
                    row[d] += amp * u0_q[d * r0 + c];
                }
            }
            for d in 0..d_in {
                row[d] += 0.5 * rng.next_normal_f64() * (((t + 1) as f64).sin());
                x_bf16.push(Bf16::from_f32(row[d] as f32));
            }
        }

        let mut d_x = GpuBuf::alloc_bf16(n_tok * d_in).unwrap();
        d_x.copy_from_bf16(&x_bf16).unwrap();

        let mut scratch = CanaryGpuScratch::new();
        let mut sketch = IncrementalSubspaceSketch::new(d_in, k, 8, 256, 42);
        unsafe {
            sketch
                .update_gpu_bf16_projected(&dev, &mut scratch, d_x.as_bf16_ptr(), n_tok, Some(&u0))
                .unwrap();
        }
        let (q_f32, _, r_act) = sketch
            .finalize_with_singular_values_gpu(&dev, &mut scratch)
            .unwrap();
        assert_eq!(r_act, k);

        // Compute ||U0^T @ Q||_F
        let mut sq = 0.0f64;
        for c0 in 0..r0 {
            for cq in 0..r_act {
                let mut dot = 0.0f64;
                for d in 0..d_in {
                    dot += u0_q[d * r0 + c0] * (q_f32[d * r_act + cq] as f64);
                }
                sq += dot * dot;
            }
        }
        let orth_err = sq.sqrt();
        assert!(orth_err < 1e-4, "projected sketch ||U0^T Q||_F = {orth_err}");
    }

    #[test]
    fn test_bucket_weights_and_drift_bounds() {
        let style_bw = default_u0_bucket_weights("style");
        assert!((style_bw["high"] - 0.25).abs() < 1e-12);
        assert!((style_bw["mid"] - 1.00).abs() < 1e-12);
        assert!((style_bw["low"] - 1.35).abs() < 1e-12);

        let char_bw = default_u0_bucket_weights("character");
        assert!((char_bw["high"] - 0.45).abs() < 1e-12);
    }

    #[test]
    fn test_raw_fallback_decision_and_budget_flag() {
        let rej = LineSearchResult {
            best_alpha: 0.0,
            base_cal_loss: 1.0,
            best_cal_loss: 1.0,
            canary_drift: 0.0,
            base_drift_at_zero: 0.0,
            bucket_drifts: BTreeMap::new(),
            evaluated_points: Vec::new(),
            accepted: false,
        };
        let acc = LineSearchResult {
            best_alpha: 0.5,
            base_cal_loss: 1.0,
            best_cal_loss: 0.9,
            canary_drift: 0.02,
            base_drift_at_zero: 0.0,
            bucket_drifts: BTreeMap::new(),
            evaluated_points: Vec::new(),
            accepted: true,
        };

        // Case 1: Budgeted accepted -> raw evaluator MUST NOT be invoked, depth_budget_applied remains true.
        let mut raw_called = false;
        let (take_raw, res, db_applied) = apply_raw_fallback_decision(true, acc.clone(), || {
            raw_called = true;
            Ok(acc.clone())
        })
        .unwrap();
        assert!(!raw_called);
        assert!(!take_raw);
        assert!(db_applied);
        assert!(res.accepted);

        // Case 2: Budgeted rejected -> raw evaluated; when raw accepted, depth_budget_applied becomes false.
        let mut raw_called2 = false;
        let (take_raw2, res2, db_applied2) = apply_raw_fallback_decision(true, rej, || {
            raw_called2 = true;
            Ok(acc.clone())
        })
        .unwrap();
        assert!(raw_called2);
        assert!(take_raw2);
        assert!(!db_applied2);
        assert!(res2.accepted);
        assert!((res2.best_alpha - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_eval_canary_drift_from_velocities_matches_rel_l2() {
        use crate::bf16::Bf16;
        let sample = CachedSample {
            stem: "s0".to_string(),
            width: 16,
            height: 16,
            h_lat: 2,
            w_lat: 2,
            latent_f32: vec![0.0; 4],
            context_bf16: vec![Bf16::ZERO; 4],
            ctx_len: 1,
            prompt: String::new(),
        };
        let samples = vec![sample.clone(), sample];
        let mut base = BTreeMap::new();
        base.insert(
            "high".to_string(),
            VelocityTensor {
                data: vec![3.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                shape: vec![2, 1, 1, 2, 2],
            },
        );
        let (zero_d, _) = eval_canary_drift_from_velocities(&base, &base, &samples, &["high"], None).unwrap();
        assert_eq!(zero_d, 0.0);

        let mut pred = base.clone();
        pred.get_mut("high").unwrap().data[2] = 0.5;
        pred.get_mut("high").unwrap().data[4] = 2.0;
        let (d0, _) = eval_canary_drift_from_velocities(&pred, &base, &samples, &["high"], Some(&[0])).unwrap();
        assert!((d0 - 0.1).abs() < 1e-12, "d0={d0}");
        let (dall, _) = eval_canary_drift_from_velocities(&pred, &base, &samples, &["high"], None).unwrap();
        let expected_all = (0.25f64 + 1.0f64).sqrt() / 26.0f64.sqrt();
        assert!((dall - expected_all).abs() < 1e-12, "dall={dall}");
    }
}
