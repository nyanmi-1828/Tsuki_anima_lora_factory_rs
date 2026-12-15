//! Pure-Rust Phase A trainer (`--mode character`): Attention-only checkpointed backprop
//! with FFN strictly frozen, U0 row-space projection, Canary velocity anchor, and host-side `AdamW` / `YunagiNorMuon`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use crate::canary::{layer_name, U0Tensor, VelocityTensor, BUCKET_REP_SIGMA};
use crate::cuda_ffi::{CudaDevice, TsukiAdamwDesc, TsukiPtrLen};
use crate::dataset::{CachedSample, WorkspaceCache};
use crate::dit::{AnimaDiT, DIT_IN_CHANNELS};
use crate::linalg::sym_eigh_f64;
use crate::lora::{LoraDelta, LoraOverlay, LoraSet, LoraTargetKind};
#[cfg(test)]
use crate::optim::{clip_grad_norm_f32, frob_norm_f32, project_rows_out_of_u0_f32};
use crate::optim::{
    AdamW, AdamWConfig, TauSchedule, YunagiNorMuon, YunagiNorMuonConfig,
};
#[cfg(test)]
use crate::optim::{AdamWParamState, MuonParamState};
use crate::timestep_sampler::{build_rf_noisy_sample, RayFlowTimestepSampler, SplitMix64, TimestepPrior};
use crate::vram::GpuBuf;
use crate::woodbury::compute_nullspace_orthogonality_error;

#[derive(Debug, Clone)]
pub struct PhaseAConfig {
    pub steps: usize,
    pub lr: f64,
    pub self_attn_lr_scale: f64,
    pub weight_decay: f64,
    pub rank: usize,
    pub sigma_min: f32,
    pub sigma_max: f32,
    pub timestep_sampling: String, // "logit_normal" | "uniform" | "importance"
    pub grad_clip: f64,
    pub warmup_steps: usize,
    pub lr_schedule: String, // "cosine" | "constant"
    pub min_lr_ratio: f64,
    pub grad_accum: usize,
    pub use_u0_projection: bool,
    pub u0_targets: String, // "cross_kv" | "all_attn" | "none"
    pub anchor_every: usize,
    pub anchor_weight: f32,
    pub anchor_max_batch: usize,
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

impl Default for PhaseAConfig {
    fn default() -> Self {
        Self {
            steps: 180,
            lr: 1.4e-4,
            self_attn_lr_scale: 0.85,
            weight_decay: 0.01,
            rank: 32,
            sigma_min: 0.05,
            sigma_max: 0.98,
            timestep_sampling: "logit_normal".to_string(),
            grad_clip: 1.0,
            warmup_steps: 10,
            lr_schedule: "cosine".to_string(),
            min_lr_ratio: 0.25,
            grad_accum: 1,
            use_u0_projection: true,
            u0_targets: "cross_kv".to_string(),
            anchor_every: 8,
            anchor_weight: 0.30,
            anchor_max_batch: 1,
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
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PhaseAReport {
    pub steps: usize,
    pub rank: usize,
    pub optimizer: String,
    pub u0_targets: String,
    pub num_modules: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub mean_anchor_loss: Option<f64>,
    pub max_u0_orth_err: f64,
    pub mean_cross_fro: f64,
    pub mean_self_fro: f64,
    pub elapsed_sec: f64,
}

#[inline]
pub fn compute_lr_multiplier(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    schedule: &str,
    min_lr_ratio: f64,
) -> f64 {
    let min_r = min_lr_ratio.clamp(0.0, 1.0);
    let warmup = warmup_steps.min(total_steps);
    if warmup > 0 && step < warmup {
        return ((step + 1) as f64) / (warmup as f64);
    }
    if schedule.trim().eq_ignore_ascii_case("cosine") && total_steps > warmup {
        let progress = ((step - warmup) as f64) / ((total_steps - warmup).max(1) as f64);
        return min_r + (1.0 - min_r) * 0.5 * (1.0 + (PI * progress.clamp(0.0, 1.0)).cos());
    }
    1.0
}

pub fn parse_u0_target_mask(u0_targets: &str) -> Result<u16, String> {
    match u0_targets.trim().to_ascii_lowercase().as_str() {
        "cross_kv" => Ok(LoraTargetKind::MASK_CROSS_KV),
        "all_attn" => Ok(LoraTargetKind::MASK_ATTN),
        "none" => Ok(0),
        other => Err(format!(
            "Unsupported u0_targets {other:?}; expected cross_kv|all_attn|none"
        )),
    }
}

/// Deterministic Box-Muller Gaussian noise matching the `(canary_seed, bucket, canary_idx)` tuple
/// across base canary extraction, anchor steps, and line search velocity drift evaluation.
pub fn make_deterministic_canary_noise(
    h_lat: usize,
    w_lat: usize,
    bucket: &str,
    canary_idx: usize,
    canary_seed: u64,
) -> Vec<f32> {
    let mut b_hash = 0x517C_C1B7_2722_0A95u64;
    for b in bucket.as_bytes() {
        b_hash = b_hash.wrapping_mul(0x1000_0000_01B3).wrapping_add(*b as u64);
    }
    let seed = canary_seed
        ^ b_hash
        ^ ((canary_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut rng = SplitMix64::new(seed);
    let n = DIT_IN_CHANNELS * h_lat * w_lat;
    (0..n).map(|_| rng.next_normal_f32()).collect()
}

pub(crate) fn low_rank_fro_norm(a_down: &[f32], b_up: &[f32], rank: usize, in_dim: usize, out_dim: usize) -> f64 {
    // ||B @ A||_F^2 = sum((B^T B) * (A A^T)) in [rank, rank] space
    let mut btb = vec![0.0f64; rank * rank];
    for r in 0..out_dim {
        let row = &b_up[r * rank..(r + 1) * rank];
        for i in 0..rank {
            let bi = row[i] as f64;
            for j in i..rank {
                btb[i * rank + j] += bi * (row[j] as f64);
            }
        }
    }
    for i in 0..rank {
        for j in 0..i {
            btb[i * rank + j] = btb[j * rank + i];
        }
    }
    let mut aat = vec![0.0f64; rank * rank];
    for i in 0..rank {
        let ri = &a_down[i * in_dim..(i + 1) * in_dim];
        for j in i..rank {
            let rj = &a_down[j * in_dim..(j + 1) * in_dim];
            let mut dot = 0.0f64;
            for k in 0..in_dim {
                dot += (ri[k] as f64) * (rj[k] as f64);
            }
            aat[i * rank + j] = dot;
            aat[j * rank + i] = dot;
        }
    }
    let mut sum = 0.0f64;
    for idx in 0..(rank * rank) {
        sum += btb[idx] * aat[idx];
    }
    sum.max(0.0).sqrt()
}

#[cfg(test)]
pub(crate) enum HostOptBackend {
    AdamW(AdamW),
    Muon(YunagiNorMuon),
}

#[cfg(test)]
pub(crate) enum HostTensorOptState {
    AdamW(AdamWParamState),
    Muon(MuonParamState),
}

#[cfg(test)]
pub(crate) struct HostTrainablePair {
    pub pair_idx: usize,
    pub name: String,
    pub kind: LoraTargetKind,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub down_w: Vec<f32>,
    pub up_w: Vec<f32>,
    pub down_grad: Vec<f32>,
    pub up_grad: Vec<f32>,
    pub down_state: HostTensorOptState,
    pub up_state: HostTensorOptState,
    pub down_lr_scale: f64,
    pub up_lr_scale: f64,
}

#[cfg(test)]
pub(crate) struct HostLoraOptim {
    pub backend: HostOptBackend,
    pub params: Vec<HostTrainablePair>,
}

#[cfg(test)]
impl HostLoraOptim {
    pub fn new(
        lora: &LoraSet,
        trainable_mask: u16,
        backend: HostOptBackend,
        lr_scale_fn: impl Fn(LoraTargetKind) -> (f64, f64),
    ) -> Result<Self, String> {
        let mut params = Vec::new();
        for (pair_idx, p) in lora.pairs.iter().enumerate() {
            if (trainable_mask & p.kind.bit()) == 0 {
                continue;
            }
            let down_len = p.rank * p.in_dim;
            let up_len = p.out_dim * p.rank;
            let down_w = p.down.copy_to_f32(down_len)?;
            let up_w = p.up.copy_to_f32(up_len)?;
            let (down_state, up_state) = match &backend {
                HostOptBackend::AdamW(_) => (
                    HostTensorOptState::AdamW(AdamWParamState::new(down_len)),
                    HostTensorOptState::AdamW(AdamWParamState::new(up_len)),
                ),
                HostOptBackend::Muon(_) => (
                    HostTensorOptState::Muon(MuonParamState::new(p.rank, p.in_dim)),
                    HostTensorOptState::Muon(MuonParamState::new(p.out_dim, p.rank)),
                ),
            };
            let (down_lr_scale, up_lr_scale) = lr_scale_fn(p.kind);
            params.push(HostTrainablePair {
                pair_idx,
                name: layer_name(p.block_idx, p.kind),
                kind: p.kind,
                in_dim: p.in_dim,
                out_dim: p.out_dim,
                rank: p.rank,
                down_w,
                up_w,
                down_grad: vec![0.0f32; down_len],
                up_grad: vec![0.0f32; up_len],
                down_state,
                up_state,
                down_lr_scale,
                up_lr_scale,
            });
        }
        if params.is_empty() {
            return Err("HostLoraOptim: zero trainable parameters matched trainable_mask".to_string());
        }
        Ok(Self { backend, params })
    }

    pub fn step_and_sync(
        &mut self,
        lora: &mut LoraSet,
        u0_map: &BTreeMap<String, U0Tensor>,
        u0_mask: u16,
        grad_clip: f64,
        lr_mult: f64,
    ) -> Result<f64, String> {
        // 1. Download GPU grads and project down_grad out of U0
        for hp in &mut self.params {
            let p = &lora.pairs[hp.pair_idx];
            hp.down_grad = p.grad_down.copy_to_f32(hp.rank * hp.in_dim)?;
            hp.up_grad = p.grad_up.copy_to_f32(hp.out_dim * hp.rank)?;
            if (u0_mask & hp.kind.bit()) != 0 {
                if let Some(u0) = u0_map.get(&hp.name) {
                    if u0.r > 0 {
                        project_rows_out_of_u0_f32(&mut hp.down_grad, hp.rank, hp.in_dim, &u0.data, u0.r)?;
                    }
                }
            }
        }

        // 2. Global L2 grad norm clip across all trainable tensors
        let mut grad_refs: Vec<&mut [f32]> = Vec::with_capacity(self.params.len() * 2);
        for hp in &mut self.params {
            grad_refs.push(&mut hp.down_grad);
            grad_refs.push(&mut hp.up_grad);
        }
        let total_grad_norm = if grad_clip > 0.0 {
            clip_grad_norm_f32(&mut grad_refs, grad_clip)?
        } else {
            let mut sq = 0.0f64;
            for g in &grad_refs {
                let n = frob_norm_f32(g);
                sq += n * n;
            }
            sq.sqrt()
        };

        // 3. Step optimizer + post-step U0 projection on `down` + upload to GPU
        for hp in &mut self.params {
            let u0_opt = if (u0_mask & hp.kind.bit()) != 0 {
                u0_map.get(&hp.name).filter(|u| u.r > 0)
            } else {
                None
            };
            match &self.backend {
                HostOptBackend::AdamW(opt) => {
                    let (HostTensorOptState::AdamW(ds), HostTensorOptState::AdamW(us)) =
                        (&mut hp.down_state, &mut hp.up_state)
                    else {
                        unreachable!();
                    };
                    if hp.down_lr_scale > 0.0 {
                        opt.step_tensor(&mut hp.down_w, &hp.down_grad, ds, lr_mult * hp.down_lr_scale)?;
                    }
                    if hp.up_lr_scale > 0.0 {
                        opt.step_tensor(&mut hp.up_w, &hp.up_grad, us, lr_mult * hp.up_lr_scale)?;
                    }
                }
                HostOptBackend::Muon(opt) => {
                    let (HostTensorOptState::Muon(ds), HostTensorOptState::Muon(us)) =
                        (&mut hp.down_state, &mut hp.up_state)
                    else {
                        unreachable!();
                    };
                    if hp.down_lr_scale > 0.0 {
                        opt.step_matrix(
                            &mut hp.down_w,
                            &hp.down_grad,
                            hp.rank,
                            hp.in_dim,
                            ds,
                            u0_opt.map(|u| (u.data.as_slice(), u.r)),
                            lr_mult * hp.down_lr_scale,
                        )?;
                    }
                    if hp.up_lr_scale > 0.0 {
                        opt.step_matrix(
                            &mut hp.up_w,
                            &hp.up_grad,
                            hp.out_dim,
                            hp.rank,
                            us,
                            None,
                            lr_mult * hp.up_lr_scale,
                        )?;
                    }
                }
            }

            if let Some(u0) = u0_opt {
                project_rows_out_of_u0_f32(&mut hp.down_w, hp.rank, hp.in_dim, &u0.data, u0.r)?;
            }
            let p = &mut lora.pairs[hp.pair_idx];
            p.down.copy_from_f32(&hp.down_w)?;
            p.up.copy_from_f32(&hp.up_w)?;
        }
        lora.invalidate_bf16_cache();

        match &mut self.backend {
            HostOptBackend::AdamW(opt) => opt.advance_step(),
            HostOptBackend::Muon(opt) => opt.advance_step(),
        }
        Ok(total_grad_norm)
    }
}

pub(crate) enum OptimBackend {
    AdamW(AdamW),
    Muon(YunagiNorMuon),
}

pub(crate) enum GpuTensorOptState {
    AdamW { m: GpuBuf, v: GpuBuf },
    Muon { mom: GpuBuf, d_v: GpuBuf },
}

pub(crate) struct GpuTrainablePair {
    pub pair_idx: usize,
    #[allow(dead_code)]
    pub name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub u0: Option<(GpuBuf, usize)>,
    pub down_state: GpuTensorOptState,
    pub up_state: GpuTensorOptState,
    pub down_lr_scale: f64,
    pub up_lr_scale: f64,
}

pub(crate) struct GpuLoraOptim {
    pub backend: OptimBackend,
    pub params: Vec<GpuTrainablePair>,
    pub trainable_mask: u16,
    d_proj: GpuBuf,
    d_u_batch: GpuBuf,
    d_ortho: GpuBuf,
    d_gram_batch: GpuBuf,
    d_orth_left_batch: GpuBuf,
    d_axis: GpuBuf,
    d_normuon_scales: GpuBuf,
    d_normuon_flag: GpuBuf,
    d_partial: GpuBuf,
    partial_cap: usize,
    d_grad_partials: GpuBuf,
    bound_lora_sig: u64,
    d_grad_descs: GpuBuf,
    d_grad_sq_out: GpuBuf,
    d_adamw_descs: GpuBuf,
    grad_max_elems: usize,
    adamw_max_elems: usize,
    has_zero_lr_scale: bool,
    muon_batch_cap: usize,
    max_elems: usize,
    gram_stride: usize,
}

fn lora_pointer_sig(lora: &LoraSet, params: &[GpuTrainablePair]) -> u64 {
    let mut sig = (lora.pairs.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for gp in params {
        let Some(p) = lora.pairs.get(gp.pair_idx) else {
            return sig ^ 0xDEAD_BEEF_CAFE_BABE;
        };
        let a = p.down.as_ptr() as u64;
        let b = p.up.as_ptr() as u64;
        let c = p.down_bf16.as_ptr() as u64;
        let d = p.up_bf16.as_ptr() as u64;
        let e = p.grad_down.as_ptr() as u64;
        let f = p.grad_up.as_ptr() as u64;
        sig = sig.rotate_left(9)
            ^ a.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ b
            ^ (c.rotate_left(17))
            ^ (d.rotate_left(31))
            ^ (e.wrapping_mul(0x94D0_49BB_1331_11EB))
            ^ f;
    }
    sig
}

const GPU_OPT_PARTIAL_CAP: usize = 1024;
const GRAD_NORM_PARTIALS_PER_TENSOR: usize = 32;

unsafe fn project_rows_out_of_u0_gpu_ptr(
    dev: &CudaDevice,
    d_mat_ptr: *mut f32,
    rows: usize,
    cols: usize,
    d_u0_ptr: *const f32,
    r0: usize,
    d_proj_ptr: *mut f32,
) -> Result<(), String> {
    if r0 == 0 || rows == 0 || cols == 0 {
        return Ok(());
    }
    let rows_i = i32::try_from(rows).map_err(|_| "rows overflow".to_string())?;
    let cols_i = i32::try_from(cols).map_err(|_| "cols overflow".to_string())?;
    let r0_i = i32::try_from(r0).map_err(|_| "r0 overflow".to_string())?;
    for _ in 0..2 {
        dev.gemm_f32_raw(
            d_mat_ptr,
            d_u0_ptr,
            d_proj_ptr,
            rows_i,
            r0_i,
            cols_i,
            false,
            false,
            1.0,
            0.0,
        )?;
        dev.gemm_f32_raw(
            d_proj_ptr,
            d_u0_ptr,
            d_mat_ptr,
            rows_i,
            cols_i,
            r0_i,
            false,
            true,
            -1.0,
            1.0,
        )?;
    }
    Ok(())
}

pub(crate) fn project_rows_out_of_u0_gpu(
    dev: &CudaDevice,
    d_mat: &mut GpuBuf,
    rows: usize,
    cols: usize,
    d_u0: &GpuBuf,
    r0: usize,
    d_proj: &mut GpuBuf,
) -> Result<(), String> {
    unsafe {
        project_rows_out_of_u0_gpu_ptr(
            dev,
            d_mat.as_f32_mut_ptr(),
            rows,
            cols,
            d_u0.as_f32_ptr(),
            r0,
            d_proj.as_f32_mut_ptr(),
        )
    }
}

fn solve_damped_orth_left_cpu_f64(
    gram_f32: &[f32],
    r_s: usize,
    tau: f64,
    frob_snap: bool,
) -> Result<(bool, Vec<f32>), String> {
    let mut gram64 = vec![0.0f64; r_s * r_s];
    for i in 0..r_s {
        gram64[i * r_s + i] = gram_f32[i * r_s + i] as f64;
        for j in (i + 1)..r_s {
            let sym = 0.5 * ((gram_f32[i * r_s + j] as f64) + (gram_f32[j * r_s + i] as f64));
            gram64[i * r_s + j] = sym;
            gram64[j * r_s + i] = sym;
        }
    }

    let (lam, evecs) = sym_eigh_f64(&gram64, r_s)?;
    let lam_max = lam.iter().copied().fold(0.0f64, f64::max);
    if !lam_max.is_finite() || lam_max <= 1e-24 {
        return Ok((false, Vec::new()));
    }

    let mut inv_sqrt = vec![0.0f64; r_s];
    if tau > 0.0 {
        let damping = (tau * tau) * lam_max;
        for (k, &lk) in lam.iter().enumerate() {
            let denom = (lk + damping).max(1e-24);
            inv_sqrt[k] = 1.0 / denom.sqrt();
        }
    } else {
        // FP32 Gram (G^T G) has ~eps_f32*cond roundoff floor, tighter than 1e-6 while respecting FP32 precision vs linalg.rs 1e-12 in FP64.
        let thresh = ((r_s as f64 * 4.0 * f32::EPSILON as f64).max(1e-12) * lam_max).max(1e-24);
        for (k, &lk) in lam.iter().enumerate() {
            inv_sqrt[k] = if lk > thresh { 1.0 / lk.sqrt() } else { 0.0 };
        }
    }

    let snap_scale = if frob_snap {
        let mut out_sq = 0.0f64;
        for k in 0..r_s {
            let lk = lam[k].max(0.0);
            out_sq += lk * inv_sqrt[k] * inv_sqrt[k];
        }
        let norm_out = out_sq.sqrt();
        if norm_out > 1e-12 {
            (r_s as f64).sqrt() / norm_out
        } else {
            1.0
        }
    } else {
        1.0
    };

    let mut orth_left_f32 = vec![0.0f32; r_s * r_s];
    for i in 0..r_s {
        for j in i..r_s {
            let mut acc = 0.0f64;
            for k in 0..r_s {
                acc += evecs[i * r_s + k] * inv_sqrt[k] * evecs[j * r_s + k];
            }
            let val = (acc * snap_scale) as f32;
            orth_left_f32[i * r_s + j] = val;
            orth_left_f32[j * r_s + i] = val;
        }
    }
    Ok((true, orth_left_f32))
}

impl GpuLoraOptim {
    pub fn new(
        lora: &LoraSet,
        trainable_mask: u16,
        u0_map: &BTreeMap<String, U0Tensor>,
        u0_mask: u16,
        backend: OptimBackend,
        lr_scale_fn: impl Fn(LoraTargetKind) -> (f64, f64),
    ) -> Result<Self, String> {
        let mut params = Vec::new();
        let mut grad_descs: Vec<TsukiPtrLen> = Vec::new();
        let mut adamw_descs: Vec<TsukiAdamwDesc> = Vec::new();
        let mut has_zero_lr_scale = false;
        let mut max_proj = 1usize;
        let mut max_elems = 1usize;
        let mut max_rs = 1usize;
        let mut max_axis = 1usize;
        let is_adamw = matches!(backend, OptimBackend::AdamW(_));

        for (pair_idx, p) in lora.pairs.iter().enumerate() {
            if (trainable_mask & p.kind.bit()) == 0 {
                continue;
            }
            let down_len = p.rank * p.in_dim;
            let up_len = p.out_dim * p.rank;
            max_elems = max_elems.max(down_len).max(up_len);
            max_rs = max_rs.max(p.rank.min(p.in_dim)).max(p.out_dim.min(p.rank));
            max_axis = max_axis.max(p.rank.max(p.in_dim)).max(p.out_dim.max(p.rank));

            let lname = layer_name(p.block_idx, p.kind);
            let u0 = if (u0_mask & p.kind.bit()) != 0 {
                if let Some(u) = u0_map.get(&lname) {
                    if u.r > 0 {
                        if u.d_in != p.in_dim || u.data.len() != p.in_dim * u.r {
                            return Err(format!(
                                "GpuLoraOptim: U0 shape mismatch for {lname}: ({}, {}) != in_dim={}",
                                u.d_in, u.r, p.in_dim
                            ));
                        }
                        let mut d_u0 = GpuBuf::alloc_f32(u.data.len())?;
                        d_u0.copy_from_f32(&u.data)?;
                        max_proj = max_proj.max(p.rank * u.r);
                        Some((d_u0, u.r))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let (down_state, up_state) = match &backend {
                OptimBackend::AdamW(_) => {
                    let mut dm = GpuBuf::alloc_f32(down_len)?;
                    let mut dv = GpuBuf::alloc_f32(down_len)?;
                    let mut um = GpuBuf::alloc_f32(up_len)?;
                    let mut uv = GpuBuf::alloc_f32(up_len)?;
                    dm.zero()?;
                    dv.zero()?;
                    um.zero()?;
                    uv.zero()?;
                    (
                        GpuTensorOptState::AdamW { m: dm, v: dv },
                        GpuTensorOptState::AdamW { m: um, v: uv },
                    )
                }
                OptimBackend::Muon(_) => {
                    let mut dm = GpuBuf::alloc_f32(down_len)?;
                    let mut dv = GpuBuf::alloc_f32(p.rank.max(p.in_dim))?;
                    let mut um = GpuBuf::alloc_f32(up_len)?;
                    let mut uv = GpuBuf::alloc_f32(p.out_dim.max(p.rank))?;
                    dm.zero()?;
                    dv.zero()?;
                    um.zero()?;
                    uv.zero()?;
                    (
                        GpuTensorOptState::Muon { mom: dm, d_v: dv },
                        GpuTensorOptState::Muon { mom: um, d_v: uv },
                    )
                }
            };

            let (down_lr_scale, up_lr_scale) = lr_scale_fn(p.kind);
            if down_lr_scale <= 0.0 || up_lr_scale <= 0.0 {
                has_zero_lr_scale = true;
            }
            grad_descs.push(TsukiPtrLen {
                ptr: p.grad_down.as_ptr() as *mut std::ffi::c_void,
                len: down_len as i64,
            });
            grad_descs.push(TsukiPtrLen {
                ptr: p.grad_up.as_ptr() as *mut std::ffi::c_void,
                len: up_len as i64,
            });
            if is_adamw {
                let (
                    GpuTensorOptState::AdamW { m: dm, v: dv },
                    GpuTensorOptState::AdamW { m: um, v: uv },
                ) = (&down_state, &up_state)
                else {
                    unreachable!();
                };
                adamw_descs.push(TsukiAdamwDesc {
                    w: p.down.as_ptr() as *mut f32,
                    w_bf16: if u0.is_some() {
                        std::ptr::null_mut()
                    } else {
                        p.down_bf16.as_ptr() as *mut u16
                    },
                    g: p.grad_down.as_f32_ptr(),
                    m: dm.as_ptr() as *mut f32,
                    v: dv.as_ptr() as *mut f32,
                    n: down_len as i64,
                    lr_scale: down_lr_scale,
                });
                adamw_descs.push(TsukiAdamwDesc {
                    w: p.up.as_ptr() as *mut f32,
                    w_bf16: p.up_bf16.as_ptr() as *mut u16,
                    g: p.grad_up.as_f32_ptr(),
                    m: um.as_ptr() as *mut f32,
                    v: uv.as_ptr() as *mut f32,
                    n: up_len as i64,
                    lr_scale: up_lr_scale,
                });
            }
            params.push(GpuTrainablePair {
                pair_idx,
                name: lname,
                in_dim: p.in_dim,
                out_dim: p.out_dim,
                rank: p.rank,
                u0,
                down_state,
                up_state,
                down_lr_scale,
                up_lr_scale,
            });
        }
        if params.is_empty() {
            return Err("GpuLoraOptim: zero trainable parameters matched trainable_mask".to_string());
        }

        let bound_lora_sig = lora_pointer_sig(lora, &params);
        let mut d_grad_descs = GpuBuf::alloc(std::mem::size_of_val(grad_descs.as_slice()))?;
        unsafe {
            d_grad_descs.copy_from_pod_slice(&grad_descs)?;
        }
        let d_grad_sq_out = GpuBuf::alloc_f64(grad_descs.len())?;
        let d_adamw_descs = if !adamw_descs.is_empty() {
            let mut buf = GpuBuf::alloc(std::mem::size_of_val(adamw_descs.as_slice()))?;
            unsafe {
                buf.copy_from_pod_slice(&adamw_descs)?;
            }
            buf
        } else {
            GpuBuf::alloc(0)?
        };

        let n_grad_partials = (params.len() * 2 * GRAD_NORM_PARTIALS_PER_TENSOR).max(1);
        let gram_stride = (max_rs * max_rs).max(1);
        let is_muon = matches!(backend, OptimBackend::Muon(_));
        let muon_batch_cap = if is_muon {
            ((32 * 1024 * 1024) / (max_elems * 4).max(1)).clamp(1, 64)
        } else {
            1
        };
        Ok(Self {
            backend,
            params,
            trainable_mask,
            d_proj: GpuBuf::alloc_f32(max_proj)?,
            d_u_batch: GpuBuf::alloc_f32(if is_muon { muon_batch_cap * max_elems } else { 1 })?,
            d_ortho: GpuBuf::alloc_f32(if is_muon { max_elems } else { 1 })?,
            d_gram_batch: GpuBuf::alloc_f32(if is_muon { muon_batch_cap * gram_stride } else { 1 })?,
            d_orth_left_batch: GpuBuf::alloc_f32(if is_muon { muon_batch_cap * gram_stride } else { 1 })?,
            d_axis: GpuBuf::alloc_f32(if is_muon { max_axis } else { 1 })?,
            d_normuon_scales: GpuBuf::alloc_f32(if is_muon { max_axis } else { 1 })?,
            d_normuon_flag: GpuBuf::alloc_f32(1)?,
            d_partial: GpuBuf::alloc_f32(GPU_OPT_PARTIAL_CAP)?,
            partial_cap: GPU_OPT_PARTIAL_CAP,
            d_grad_partials: GpuBuf::alloc_f32(n_grad_partials)?,
            bound_lora_sig,
            d_grad_descs,
            d_grad_sq_out,
            d_adamw_descs,
            grad_max_elems: max_elems,
            adamw_max_elems: max_elems,
            has_zero_lr_scale,
            muon_batch_cap,
            max_elems,
            gram_stride,
        })
    }

    pub fn zero_grads(&self, dev: &CudaDevice, lora: &mut LoraSet) -> Result<(), String> {
        if lora_pointer_sig(lora, &self.params) == self.bound_lora_sig {
            unsafe {
                dev.zero_f32_batch_raw(
                    self.d_grad_descs.as_ptr() as *const TsukiPtrLen,
                    (self.params.len() * 2) as i32,
                    self.grad_max_elems as i64,
                )
            }
        } else {
            lora.zero_grads_masked(self.trainable_mask)
        }
    }

    pub fn project_initial_weights(&mut self, dev: &CudaDevice, lora: &mut LoraSet) -> Result<(), String> {
        lora.invalidate_bf16_cache();
        for gp in &self.params {
            if let Some((ref d_u0, r0)) = gp.u0 {
                let p = &mut lora.pairs[gp.pair_idx];
                project_rows_out_of_u0_gpu(dev, &mut p.down, gp.rank, gp.in_dim, d_u0, r0, &mut self.d_proj)?;
            }
        }
        lora.sync_bf16_cache(dev, self.trainable_mask)
    }

    pub fn step(
        &mut self,
        dev: &CudaDevice,
        lora: &mut LoraSet,
        grad_clip: f64,
        lr_mult: f64,
    ) -> Result<f64, String> {
        let use_fused_adamw = matches!(self.backend, OptimBackend::AdamW(_));
        if !use_fused_adamw {
            lora.invalidate_bf16_cache();
        }
        let same_lora = lora_pointer_sig(lora, &self.params) == self.bound_lora_sig;
        let n_tensors = self.params.len() * 2;
        for gp in &self.params {
            let p = &mut lora.pairs[gp.pair_idx];
            if let Some((ref d_u0, r0)) = gp.u0 {
                project_rows_out_of_u0_gpu(
                    dev,
                    &mut p.grad_down,
                    gp.rank,
                    gp.in_dim,
                    d_u0,
                    r0,
                    &mut self.d_proj,
                )?;
            }
        }
        let mut global_sq = 0.0f64;
        if same_lora {
            unsafe {
                dev.sum_sq_f32_batch_raw(
                    self.d_grad_descs.as_ptr() as *const TsukiPtrLen,
                    n_tensors as i32,
                    self.d_grad_sq_out.as_mut_ptr() as *mut f64,
                )?;
            }
            let sqs = self.d_grad_sq_out.copy_to_f64(n_tensors)?;
            for (i, &v) in sqs.iter().enumerate() {
                if !v.is_finite() {
                    return Err(if (i & 1) == 0 {
                        "GpuLoraOptim::grad_down: non-finite values detected on GPU".to_string()
                    } else {
                        "GpuLoraOptim::grad_up: non-finite values detected on GPU".to_string()
                    });
                }
                global_sq += v;
            }
        } else {
            let mut block_counts: Vec<(usize, usize)> = Vec::with_capacity(self.params.len());
            let base_ptr = self.d_grad_partials.as_f32_mut_ptr();
            for (idx, gp) in self.params.iter().enumerate() {
                let p = &lora.pairs[gp.pair_idx];
                let off_d = (idx * 2) * GRAD_NORM_PARTIALS_PER_TENSOR;
                let off_u = (idx * 2 + 1) * GRAD_NORM_PARTIALS_PER_TENSOR;
                let blocks_d = unsafe {
                    dev.sum_sq_f32_partial_raw(
                        p.grad_down.as_f32_ptr(),
                        base_ptr.add(off_d),
                        (gp.rank * gp.in_dim) as i64,
                        GRAD_NORM_PARTIALS_PER_TENSOR as i32,
                    )?
                };
                let blocks_u = unsafe {
                    dev.sum_sq_f32_partial_raw(
                        p.grad_up.as_f32_ptr(),
                        base_ptr.add(off_u),
                        (gp.out_dim * gp.rank) as i64,
                        GRAD_NORM_PARTIALS_PER_TENSOR as i32,
                    )?
                };
                block_counts.push((blocks_d, blocks_u));
            }
            let all_parts = self
                .d_grad_partials
                .copy_to_f32(n_tensors * GRAD_NORM_PARTIALS_PER_TENSOR)?;
            for (idx, &(blocks_d, blocks_u)) in block_counts.iter().enumerate() {
                let off_d = (idx * 2) * GRAD_NORM_PARTIALS_PER_TENSOR;
                let off_u = (idx * 2 + 1) * GRAD_NORM_PARTIALS_PER_TENSOR;
                for &v in &all_parts[off_d..off_d + blocks_d] {
                    if !v.is_finite() {
                        return Err("GpuLoraOptim::grad_down: non-finite values detected on GPU".to_string());
                    }
                    global_sq += v as f64;
                }
                for &v in &all_parts[off_u..off_u + blocks_u] {
                    if !v.is_finite() {
                        return Err("GpuLoraOptim::grad_up: non-finite values detected on GPU".to_string());
                    }
                    global_sq += v as f64;
                }
            }
        }
        if !global_sq.is_finite() {
            return Err("GpuLoraOptim::step: non-finite total gradient norm".to_string());
        }
        let total_grad_norm = global_sq.max(0.0).sqrt();
        let clip_coef = if grad_clip > 0.0 && total_grad_norm > grad_clip {
            (grad_clip / (total_grad_norm + 1e-12)) as f32
        } else {
            1.0f32
        };
        if !use_fused_adamw && grad_clip > 0.0 && total_grad_norm > grad_clip {
            for gp in &self.params {
                let p = &mut lora.pairs[gp.pair_idx];
                unsafe {
                    dev.scale_f32_raw(p.grad_down.as_f32_mut_ptr(), clip_coef, (gp.rank * gp.in_dim) as i64)?;
                    dev.scale_f32_raw(p.grad_up.as_f32_mut_ptr(), clip_coef, (gp.out_dim * gp.rank) as i64)?;
                }
            }
        }

        match &self.backend {
            OptimBackend::AdamW(opt) => {
                opt.cfg.validate()?;
                let t = (opt.step_count + 1) as i32;
                let b1 = opt.cfg.beta1;
                let b2 = opt.cfg.beta2;
                let bc1 = 1.0 - b1.powi(t);
                let bc2 = 1.0 - b2.powi(t);
                if same_lora {
                    unsafe {
                        dev.adamw_step_fused_batch_f32_raw(
                            self.d_adamw_descs.as_ptr() as *const TsukiAdamwDesc,
                            n_tensors as i32,
                            self.adamw_max_elems as i64,
                            opt.cfg.lr * lr_mult,
                            b1,
                            b2,
                            opt.cfg.eps,
                            opt.cfg.weight_decay,
                            bc1,
                            bc2,
                            clip_coef,
                        )?;
                    }
                    if self.has_zero_lr_scale {
                        for gp in &self.params {
                            let p = &mut lora.pairs[gp.pair_idx];
                            if gp.down_lr_scale <= 0.0 {
                                unsafe {
                                    dev.f32_to_bf16_raw(
                                        p.down.as_f32_ptr(),
                                        p.down_bf16.as_bf16_mut_ptr(),
                                        gp.rank * gp.in_dim,
                                    )?;
                                }
                            }
                            if gp.up_lr_scale <= 0.0 {
                                unsafe {
                                    dev.f32_to_bf16_raw(
                                        p.up.as_f32_ptr(),
                                        p.up_bf16.as_bf16_mut_ptr(),
                                        gp.out_dim * gp.rank,
                                    )?;
                                }
                            }
                        }
                    }
                    for gp in &self.params {
                        if let Some((ref d_u0, r0)) = gp.u0 {
                            let p = &mut lora.pairs[gp.pair_idx];
                            project_rows_out_of_u0_gpu(dev, &mut p.down, gp.rank, gp.in_dim, d_u0, r0, &mut self.d_proj)?;
                            unsafe {
                                dev.f32_to_bf16_raw(
                                    p.down.as_f32_ptr(),
                                    p.down_bf16.as_bf16_mut_ptr(),
                                    gp.rank * gp.in_dim,
                                )?;
                            }
                        }
                    }
                } else {
                    for gp in &mut self.params {
                        let p = &mut lora.pairs[gp.pair_idx];
                        let (GpuTensorOptState::AdamW { m: dm, v: dv }, GpuTensorOptState::AdamW { m: um, v: uv }) =
                            (&mut gp.down_state, &mut gp.up_state)
                        else {
                            unreachable!();
                        };
                        if gp.down_lr_scale > 0.0 {
                            let w_bf16_ptr = if gp.u0.is_some() {
                                std::ptr::null_mut()
                            } else {
                                p.down_bf16.as_bf16_mut_ptr()
                            };
                            unsafe {
                                dev.adamw_step_fused_f32_raw(
                                    p.down.as_f32_mut_ptr(),
                                    w_bf16_ptr,
                                    p.grad_down.as_f32_ptr(),
                                    dm.as_f32_mut_ptr(),
                                    dv.as_f32_mut_ptr(),
                                    (gp.rank * gp.in_dim) as i64,
                                    opt.cfg.lr * lr_mult * gp.down_lr_scale,
                                    b1,
                                    b2,
                                    opt.cfg.eps,
                                    opt.cfg.weight_decay,
                                    bc1,
                                    bc2,
                                    clip_coef,
                                )?;
                            }
                        } else {
                            unsafe {
                                dev.f32_to_bf16_raw(
                                    p.down.as_f32_ptr(),
                                    p.down_bf16.as_bf16_mut_ptr(),
                                    gp.rank * gp.in_dim,
                                )?;
                            }
                        }
                        if gp.up_lr_scale > 0.0 {
                            unsafe {
                                dev.adamw_step_fused_f32_raw(
                                    p.up.as_f32_mut_ptr(),
                                    p.up_bf16.as_bf16_mut_ptr(),
                                    p.grad_up.as_f32_ptr(),
                                    um.as_f32_mut_ptr(),
                                    uv.as_f32_mut_ptr(),
                                    (gp.out_dim * gp.rank) as i64,
                                    opt.cfg.lr * lr_mult * gp.up_lr_scale,
                                    b1,
                                    b2,
                                    opt.cfg.eps,
                                    opt.cfg.weight_decay,
                                    bc1,
                                    bc2,
                                    clip_coef,
                                )?;
                            }
                        } else {
                            unsafe {
                                dev.f32_to_bf16_raw(
                                    p.up.as_f32_ptr(),
                                    p.up_bf16.as_bf16_mut_ptr(),
                                    gp.out_dim * gp.rank,
                                )?;
                            }
                        }
                        if let Some((ref d_u0, r0)) = gp.u0 {
                            project_rows_out_of_u0_gpu(dev, &mut p.down, gp.rank, gp.in_dim, d_u0, r0, &mut self.d_proj)?;
                            unsafe {
                                dev.f32_to_bf16_raw(
                                    p.down.as_f32_ptr(),
                                    p.down_bf16.as_bf16_mut_ptr(),
                                    gp.rank * gp.in_dim,
                                )?;
                            }
                        }
                    }
                }
            }
            OptimBackend::Muon(opt) => {
                opt.cfg.validate()?;
                let tau = opt.current_tau()?;
                #[derive(Clone, Copy)]
                struct MuonJob {
                    param_idx: usize,
                    is_down: bool,
                    rows: usize,
                    cols: usize,
                    lr_scale: f64,
                }
                let mut jobs: Vec<MuonJob> = Vec::with_capacity(self.params.len() * 2);
                for (param_idx, gp) in self.params.iter().enumerate() {
                    if gp.down_lr_scale > 0.0 {
                        jobs.push(MuonJob {
                            param_idx,
                            is_down: true,
                            rows: gp.rank,
                            cols: gp.in_dim,
                            lr_scale: lr_mult * gp.down_lr_scale,
                        });
                    }
                    if gp.up_lr_scale > 0.0 {
                        jobs.push(MuonJob {
                            param_idx,
                            is_down: false,
                            rows: gp.out_dim,
                            cols: gp.rank,
                            lr_scale: lr_mult * gp.up_lr_scale,
                        });
                    }
                }

                let u_batch_ptr = self.d_u_batch.as_f32_mut_ptr();
                let gram_batch_ptr = self.d_gram_batch.as_f32_mut_ptr();
                let orth_left_batch_ptr = self.d_orth_left_batch.as_f32_mut_ptr();
                let d_ortho_ptr = self.d_ortho.as_f32_mut_ptr();
                let d_partial_ptr = self.d_partial.as_f32_mut_ptr();
                let d_proj_ptr = self.d_proj.as_f32_mut_ptr();
                let d_axis_ptr = self.d_axis.as_f32_mut_ptr();
                let d_scales_ptr = self.d_normuon_scales.as_f32_mut_ptr();
                let d_flag_ptr = self.d_normuon_flag.as_mut_ptr() as *mut i32;

                for chunk in jobs.chunks(self.muon_batch_cap) {
                    // Stage A (GPU): momentum -> U0 proj -> unit Frob norm -> Gram [r_s, r_s]
                    for (k, job) in chunk.iter().enumerate() {
                        let gp = &mut self.params[job.param_idx];
                        let p = &lora.pairs[gp.pair_idx];
                        let n = job.rows * job.cols;
                        let rows_i = i32::try_from(job.rows).map_err(|_| "rows overflow".to_string())?;
                        let cols_i = i32::try_from(job.cols).map_err(|_| "cols overflow".to_string())?;
                        let transposed = job.rows > job.cols;
                        let (d_grad_ptr, d_mom_ptr) = if job.is_down {
                            let GpuTensorOptState::Muon { mom, .. } = &mut gp.down_state else {
                                unreachable!();
                            };
                            (p.grad_down.as_f32_ptr(), mom.as_f32_mut_ptr())
                        } else {
                            let GpuTensorOptState::Muon { mom, .. } = &mut gp.up_state else {
                                unreachable!();
                            };
                            (p.grad_up.as_f32_ptr(), mom.as_f32_mut_ptr())
                        };
                        let u_slot_ptr = unsafe { u_batch_ptr.add(k * self.max_elems) };
                        let gram_slot_ptr = unsafe { gram_batch_ptr.add(k * self.gram_stride) };
                        unsafe {
                            dev.muon_momentum_f32_raw(
                                d_grad_ptr,
                                d_mom_ptr,
                                u_slot_ptr,
                                n as i64,
                                opt.cfg.momentum,
                                opt.cfg.nesterov,
                            )?;
                            if job.is_down {
                                if let Some((ref d_u0, r0)) = gp.u0 {
                                    project_rows_out_of_u0_gpu_ptr(
                                        dev,
                                        u_slot_ptr,
                                        job.rows,
                                        job.cols,
                                        d_u0.as_f32_ptr(),
                                        r0,
                                        d_proj_ptr,
                                    )?;
                                }
                            }
                            let blocks = dev.sum_sq_f32_partial_raw(
                                u_slot_ptr,
                                d_partial_ptr,
                                n as i64,
                                self.partial_cap as i32,
                            )?;
                            dev.renorm_frob_from_partials_f32_raw(
                                u_slot_ptr,
                                d_partial_ptr,
                                blocks as i32,
                                n as i64,
                                1.0,
                                1e-12,
                                std::ptr::null(),
                            )?;
                            if !transposed {
                                dev.gemm_f32_raw(
                                    u_slot_ptr,
                                    u_slot_ptr,
                                    gram_slot_ptr,
                                    rows_i,
                                    rows_i,
                                    cols_i,
                                    false,
                                    true,
                                    1.0,
                                    0.0,
                                )?;
                            } else {
                                dev.gemm_f32_raw(
                                    u_slot_ptr,
                                    u_slot_ptr,
                                    gram_slot_ptr,
                                    cols_i,
                                    cols_i,
                                    rows_i,
                                    true,
                                    false,
                                    1.0,
                                    0.0,
                                )?;
                            }
                        }
                    }

                    // Single D2H copy for all Grams in this chunk
                    let grams_host = self.d_gram_batch.copy_to_f32(chunk.len() * self.gram_stride)?;

                    // Stage B (parallel CPU `sym_eigh_f64`)
                    use std::sync::atomic::{AtomicUsize, Ordering};
                    use std::sync::Mutex;
                    let n_items = chunk.len();
                    let results: Vec<Mutex<Option<Result<(bool, Vec<f32>), String>>>> =
                        (0..n_items).map(|_| Mutex::new(None)).collect();
                    let next_idx = AtomicUsize::new(0);
                    let n_threads = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                        .clamp(1, 8)
                        .min(n_items);
                    let grams_ref = &grams_host;
                    let res_ref = &results;
                    let counter = &next_idx;
                    let gram_stride = self.gram_stride;
                    let frob_snap = opt.cfg.frob_snap;
                    std::thread::scope(|s| {
                        for _ in 0..n_threads {
                            s.spawn(move || loop {
                                let k = counter.fetch_add(1, Ordering::Relaxed);
                                if k >= n_items {
                                    break;
                                }
                                let job = &chunk[k];
                                let r_s = job.rows.min(job.cols);
                                let off = k * gram_stride;
                                let r = solve_damped_orth_left_cpu_f64(
                                    &grams_ref[off..off + r_s * r_s],
                                    r_s,
                                    tau,
                                    frob_snap,
                                );
                                *res_ref[k].lock().expect("mutex poisoned") = Some(r);
                            });
                        }
                    });

                    let mut ok_flags = vec![false; n_items];
                    let mut orth_left_host = vec![0.0f32; n_items * self.gram_stride];
                    for (k, slot) in results.into_iter().enumerate() {
                        let (ok, mat) = slot
                            .into_inner()
                            .expect("mutex poisoned")
                            .expect("muon eigh slot populated")?;
                        ok_flags[k] = ok;
                        if ok {
                            let off = k * self.gram_stride;
                            orth_left_host[off..off + mat.len()].copy_from_slice(&mat);
                        }
                    }

                    // Single H2D copy for all orthogonalizer left factors in this chunk
                    self.d_orth_left_batch.copy_from_f32(&orth_left_host)?;

                    // Stage C (GPU, 0 syncs): ortho = orth_left @ u -> GPU NorMuon -> U0 proj + renorm -> apply update
                    for (k, job) in chunk.iter().enumerate() {
                        let gp = &mut self.params[job.param_idx];
                        let p = &mut lora.pairs[gp.pair_idx];
                        let n = job.rows * job.cols;
                        let r_s = job.rows.min(job.cols);
                        let rows_i = i32::try_from(job.rows).map_err(|_| "rows overflow".to_string())?;
                        let cols_i = i32::try_from(job.cols).map_err(|_| "cols overflow".to_string())?;
                        let rs_i = i32::try_from(r_s).map_err(|_| "r_s overflow".to_string())?;
                        let transposed = job.rows > job.cols;

                        if !ok_flags[k] {
                            self.d_ortho.zero()?;
                        } else {
                            let u_slot_ptr = unsafe { u_batch_ptr.add(k * self.max_elems) };
                            let ol_slot_ptr = unsafe { orth_left_batch_ptr.add(k * self.gram_stride) };
                            unsafe {
                                if !transposed {
                                    dev.gemm_f32_raw(
                                        ol_slot_ptr,
                                        u_slot_ptr,
                                        d_ortho_ptr,
                                        rows_i,
                                        cols_i,
                                        rs_i,
                                        false,
                                        false,
                                        1.0,
                                        0.0,
                                    )?;
                                } else {
                                    dev.gemm_f32_raw(
                                        u_slot_ptr,
                                        ol_slot_ptr,
                                        d_ortho_ptr,
                                        rows_i,
                                        cols_i,
                                        rs_i,
                                        false,
                                        false,
                                        1.0,
                                        0.0,
                                    )?;
                                }
                            }

                            if opt.cfg.use_normuon && opt.cfg.beta2 > 0.0 {
                                let use_row = job.rows >= job.cols;
                                let expected_v = if use_row { job.rows } else { job.cols };
                                let expected_v_i = i32::try_from(expected_v).map_err(|_| "expected_v overflow".to_string())?;
                                let d_v_ptr = if job.is_down {
                                    let GpuTensorOptState::Muon { d_v, .. } = &mut gp.down_state else {
                                        unreachable!();
                                    };
                                    d_v.as_f32_mut_ptr()
                                } else {
                                    let GpuTensorOptState::Muon { d_v, .. } = &mut gp.up_state else {
                                        unreachable!();
                                    };
                                    d_v.as_f32_mut_ptr()
                                };
                                unsafe {
                                    dev.normuon_mean_sq_f32_raw(
                                        d_ortho_ptr,
                                        d_axis_ptr,
                                        rows_i,
                                        cols_i,
                                        use_row,
                                    )?;
                                    dev.normuon_ema_scale_f32_raw(
                                        d_axis_ptr,
                                        d_v_ptr,
                                        d_scales_ptr,
                                        d_flag_ptr,
                                        expected_v_i,
                                        opt.cfg.beta2,
                                        opt.cfg.eps,
                                    )?;
                                    dev.scale_axis_f32_raw(
                                        d_ortho_ptr,
                                        d_scales_ptr,
                                        rows_i,
                                        cols_i,
                                        use_row,
                                    )?;
                                    if job.is_down && !use_row {
                                        if let Some((ref d_u0, r0)) = gp.u0 {
                                            if r0 > 0 {
                                                project_rows_out_of_u0_gpu_ptr(
                                                    dev,
                                                    d_ortho_ptr,
                                                    job.rows,
                                                    job.cols,
                                                    d_u0.as_f32_ptr(),
                                                    r0,
                                                    d_proj_ptr,
                                                )?;
                                                let blocks = dev.sum_sq_f32_partial_raw(
                                                    d_ortho_ptr,
                                                    d_partial_ptr,
                                                    n as i64,
                                                    self.partial_cap as i32,
                                                )?;
                                                dev.renorm_frob_from_partials_f32_raw(
                                                    d_ortho_ptr,
                                                    d_partial_ptr,
                                                    blocks as i32,
                                                    n as i64,
                                                    (r_s as f64).sqrt(),
                                                    1e-12,
                                                    std::ptr::null(),
                                                )?;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let d_w_ptr = if job.is_down {
                            p.down.as_f32_mut_ptr()
                        } else {
                            p.up.as_f32_mut_ptr()
                        };
                        let eff_lr = opt.cfg.lr * job.lr_scale;
                        let scale = opt.cfg.rms_scale * (job.rows.max(job.cols) as f64).sqrt();
                        unsafe {
                            dev.muon_apply_update_f32_raw(
                                d_w_ptr,
                                d_ortho_ptr,
                                n as i64,
                                eff_lr,
                                scale,
                                opt.cfg.weight_decay,
                                opt.cfg.cautious_wd,
                            )?;
                        }
                    }
                }

                for gp in &self.params {
                    if let Some((ref d_u0, r0)) = gp.u0 {
                        let p = &mut lora.pairs[gp.pair_idx];
                        project_rows_out_of_u0_gpu(dev, &mut p.down, gp.rank, gp.in_dim, d_u0, r0, &mut self.d_proj)?;
                    }
                }
            }
        }

        match &mut self.backend {
            OptimBackend::AdamW(opt) => opt.advance_step(),
            OptimBackend::Muon(opt) => opt.advance_step(),
        }
        if use_fused_adamw {
            lora.mark_trainable_bf16_synced_and_repack(dev, self.trainable_mask)?;
        } else {
            lora.sync_bf16_cache(dev, self.trainable_mask)?;
        }
        Ok(total_grad_norm)
    }
}

pub(crate) fn create_optimizer_backend(
    name: &str,
    lr: f64,
    weight_decay: f64,
    total_steps: usize,
    warmup_steps: usize,
    muon_beta1: f64,
    muon_beta2: f64,
    muon_tau: f64,
    muon_rms_scale: f64,
    muon_use_normuon: bool,
    muon_cautious_wd: bool,
    muon_tau_end: Option<f64>,
    muon_tau_schedule: &str,
) -> Result<OptimBackend, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "adamw" => {
            let opt = AdamW::try_new(AdamWConfig {
                lr,
                weight_decay,
                ..Default::default()
            })?;
            Ok(OptimBackend::AdamW(opt))
        }
        "yunagi_muon" => {
            let sched = TauSchedule::from_str(muon_tau_schedule)?;
            let opt = YunagiNorMuon::try_new(YunagiNorMuonConfig {
                lr,
                momentum: muon_beta1,
                nesterov: true,
                beta2: muon_beta2,
                weight_decay,
                cautious_wd: muon_cautious_wd,
                rms_scale: muon_rms_scale,
                eps: 1e-10,
                tau_start: muon_tau,
                tau_end: muon_tau_end,
                tau_schedule: sched,
                tau_warmup_steps: warmup_steps,
                frob_snap: true,
                use_normuon: muon_use_normuon,
                total_steps,
            })?;
            Ok(OptimBackend::Muon(opt))
        }
        other => Err(format!(
            "Unsupported optimizer {other:?}; expected 'adamw' or 'yunagi_muon'"
        )),
    }
}

#[cfg(test)]
pub(crate) fn create_host_optimizer_backend(
    name: &str,
    lr: f64,
    weight_decay: f64,
    total_steps: usize,
    warmup_steps: usize,
    muon_beta1: f64,
    muon_beta2: f64,
    muon_tau: f64,
    muon_rms_scale: f64,
    muon_use_normuon: bool,
    muon_cautious_wd: bool,
    muon_tau_end: Option<f64>,
    muon_tau_schedule: &str,
) -> Result<HostOptBackend, String> {
    match create_optimizer_backend(
        name,
        lr,
        weight_decay,
        total_steps,
        warmup_steps,
        muon_beta1,
        muon_beta2,
        muon_tau,
        muon_rms_scale,
        muon_use_normuon,
        muon_cautious_wd,
        muon_tau_end,
        muon_tau_schedule,
    )? {
        OptimBackend::AdamW(o) => Ok(HostOptBackend::AdamW(o)),
        OptimBackend::Muon(o) => Ok(HostOptBackend::Muon(o)),
    }
}

pub(crate) fn validate_timestep_sampling(mode: &str, allowed: &[&str], stage: &str) -> Result<(), String> {
    let m = mode.trim().to_ascii_lowercase();
    if allowed.iter().any(|&a| a == m) {
        Ok(())
    } else {
        Err(format!(
            "{stage}: unsupported timestep_sampling {mode:?} (expected one of {allowed:?})"
        ))
    }
}

pub(crate) fn validate_sigma_range(sigma_min: f32, sigma_max: f32, stage: &str) -> Result<(), String> {
    if !sigma_min.is_finite() || !sigma_max.is_finite() || sigma_min <= 0.0 || sigma_max >= 1.0 || sigma_max <= sigma_min {
        return Err(format!(
            "{stage}: invalid sigma range [{sigma_min}, {sigma_max}] (require 0 < sigma_min < sigma_max < 1)"
        ));
    }
    Ok(())
}

#[inline]
pub(crate) fn select_anchor_pair(counter: usize, n_buckets: usize, n_avail: usize) -> (usize, usize) {
    let nb = n_buckets.max(1);
    let na = n_avail.max(1);
    let p = counter % (nb * na);
    (p % nb, (p / nb) % na)
}

pub(crate) fn sample_sigma(
    mode: &str,
    sigma_min: f32,
    sigma_max: f32,
    sampler: Option<&RayFlowTimestepSampler>,
    rng: &mut SplitMix64,
) -> (f32, f32) {
    let m = mode.trim().to_ascii_lowercase();
    if m == "importance" {
        if let Some(smp) = sampler {
            let (s_vec, w_vec, _) = smp.sample(1, rng, 0, 1);
            return (s_vec[0], w_vec[0]);
        }
    }
    if m == "logit_normal" {
        let z = rng.next_normal_f64();
        let u = 1.0 / (1.0 + (-z).exp());
        let s = (sigma_min as f64) + ((sigma_max - sigma_min) as f64) * u;
        return (s as f32, 1.0);
    }
    let u = rng.next_f64_01();
    let s = (sigma_min as f64) + ((sigma_max - sigma_min) as f64) * u;
    (s as f32, 1.0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_masked_anchor_step(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    lora: &mut LoraSet,
    trainable_mask: u16,
    frozen_outer: Option<(&LoraOverlay, f32)>,
    canary_samples: &[CachedSample],
    ref_velocities: &BTreeMap<String, VelocityTensor>,
    bucket: &str,
    start_idx: usize,
    max_anchor: usize,
    anchor_weight: f32,
    canary_seed: u64,
    active_rank: usize,
) -> Result<f64, String> {
    let Some(b_vel) = ref_velocities.get(bucket) else {
        return Ok(0.0);
    };
    let Some(&(_, rep_sigma)) = BUCKET_REP_SIGMA.iter().find(|(b, _)| *b == bucket) else {
        return Ok(0.0);
    };
    if canary_samples.is_empty() {
        return Ok(0.0);
    }
    let sample0_elems = canary_samples[0].latent_f32.len();
    let n_stored = if sample0_elems > 0 {
        b_vel.data.len() / sample0_elems
    } else {
        0
    };
    let n_avail = canary_samples.len().min(n_stored);
    if n_avail == 0 {
        return Ok(0.0);
    }
    let n_anc = max_anchor.clamp(1, n_avail);
    let scale = anchor_weight / (n_anc as f32);
    let mut mean_anc = 0.0f64;

    for k in 0..n_anc {
        let idx = (start_idx + k) % n_avail;
        let sample = &canary_samples[idx];
        let elem_n = sample.latent_f32.len();
        let off = idx * elem_n;
        if off + elem_n > b_vel.data.len() {
            return Err(format!(
                "Anchor reference velocity truncated for bucket {bucket} idx {idx}: need {}, have {}",
                off + elem_n,
                b_vel.data.len()
            ));
        }
        let target_slice = &b_vel.data[off..off + elem_n];
        let eps = make_deterministic_canary_noise(
            sample.h_lat,
            sample.w_lat,
            bucket,
            idx,
            canary_seed,
        );
        let (xt_bf16, _) = build_rf_noisy_sample(&sample.latent_f32, &eps, rep_sigma)?;
        let ws = ws_cache.get_train(sample.h_lat, sample.w_lat, sample.ctx_len, active_rank)?;
        let loss = dit.forward_train_and_backward_masked(
            dev,
            ws,
            lora,
            trainable_mask,
            frozen_outer,
            scale,
            &xt_bf16,
            &[rep_sigma],
            &sample.context_bf16,
            target_slice,
        )?;
        mean_anc += (loss as f64) * (anchor_weight as f64) / (n_anc as f64);
    }
    Ok(mean_anc)
}

#[allow(clippy::too_many_arguments)]
pub fn train_phase_a_attention(
    dit: &AnimaDiT,
    dev: &CudaDevice,
    ws_cache: &mut WorkspaceCache,
    samples: &[CachedSample],
    cfg: &PhaseAConfig,
    u0_map: &BTreeMap<String, U0Tensor>,
    canary_samples: Option<&[CachedSample]>,
    base_velocities: Option<&BTreeMap<String, VelocityTensor>>,
) -> Result<(BTreeMap<String, LoraDelta>, PhaseAReport), String> {
    if samples.is_empty() {
        return Err("train_phase_a_attention: requires at least one training sample".to_string());
    }
    if cfg.steps == 0 || cfg.rank == 0 {
        return Err(format!(
            "train_phase_a_attention: steps ({}) and rank ({}) must be > 0",
            cfg.steps, cfg.rank
        ));
    }
    validate_timestep_sampling(
        &cfg.timestep_sampling,
        &["uniform", "logit_normal", "importance"],
        "train_phase_a_attention",
    )?;
    validate_sigma_range(cfg.sigma_min, cfg.sigma_max, "train_phase_a_attention")?;
    let t0 = Instant::now();
    let u0_mask = if cfg.use_u0_projection {
        parse_u0_target_mask(&cfg.u0_targets)?
    } else {
        0
    };

    let sa_scale = cfg.self_attn_lr_scale.max(0.0);
    let trainable_mask = if sa_scale > 0.0 {
        LoraTargetKind::MASK_ATTN
    } else {
        LoraTargetKind::MASK_CROSS_ATTN
    };
    let u0_mask = u0_mask & trainable_mask;

    let mut lora = LoraSet::new_default_2b(cfg.rank, cfg.rank as f32, cfg.seed, 0.0)?;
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
        |kind| {
            if kind.is_self_attn() {
                (sa_scale, sa_scale)
            } else {
                (1.0, 1.0)
            }
        },
    )?;
    // Project initial Kaiming A matrices out of U0 on GPU for targeted layers.
    gpu_opt.project_initial_weights(dev, &mut lora)?;

    let mut sampler = if cfg.timestep_sampling.trim().eq_ignore_ascii_case("importance") {
        Some(RayFlowTimestepSampler::new(
            cfg.sigma_min as f64,
            cfg.sigma_max as f64,
            8,
            TimestepPrior::LogitNormal,
            0.5,
            0.15,
            0.25,
            (0.25, 4.0),
        )?)
    } else {
        None
    };

    let accum = cfg.grad_accum.max(1);
    let mut rng = SplitMix64::new(cfg.seed ^ 0xA11CE_2026);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut micro_idx = 0usize;

    let anchor_buckets: Vec<&'static str> = ["high", "mid", "low"]
        .iter()
        .copied()
        .filter(|b| base_velocities.and_then(|m| m.get(*b)).is_some())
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
        cfg.rank,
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
                // Fisher-Yates deterministic shuffle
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

            let ws = ws_cache.get_train(sample.h_lat, sample.w_lat, sample.ctx_len, cfg.rank)?;
            match dit.forward_train_and_backward_masked_rf_gpu(
                dev,
                ws,
                &mut lora,
                trainable_mask,
                None,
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
                        return Err(format!("Phase A aborted after 5 consecutive non-finite losses (last={bad})"));
                    }
                    break;
                }
                Err(e) => {
                    let _ = gpu_opt.zero_grads(dev, &mut lora);
                    if e.contains("non-finite") {
                        step_bad = true;
                        consecutive_nan += 1;
                        if consecutive_nan >= 5 {
                            return Err(format!("Phase A aborted after 5 consecutive non-finite steps: {e}"));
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
            let b_vels = base_velocities.expect("base_velocities present");
            let n_avail = c_samps.len().max(1);
            let (b_idx, start_c) = select_anchor_pair(anchor_step_counter, anchor_buckets.len(), n_avail);
            let bucket = anchor_buckets[b_idx];
            anchor_step_counter += 1;
            let anc = run_masked_anchor_step(
                dit,
                dev,
                ws_cache,
                &mut lora,
                trainable_mask,
                None,
                c_samps,
                b_vels,
                bucket,
                start_c,
                cfg.anchor_max_batch,
                cfg.anchor_weight,
                cfg.canary_seed,
                cfg.rank,
            )?;
            anchor_losses.push(anc);
        }

        gpu_opt.step(dev, &mut lora, cfg.grad_clip, lr_mult)?;
        losses.push(step_loss);
    }

    let deltas = lora.extract_deltas(trainable_mask)?;

    let mut max_orth_err = 0.0f64;
    let mut cross_fros = Vec::new();
    let mut self_fros = Vec::new();
    for (name, d) in &deltas {
        let fro = low_rank_fro_norm(&d.down, &d.up, d.rank, d.in_dim, d.out_dim);
        if name.contains(".cross_attn.") {
            cross_fros.push(fro);
        } else if name.contains(".self_attn.") {
            self_fros.push(fro);
        }
        if let Some((_, kind)) = crate::canary::parse_layer_name(name) {
            if (u0_mask & kind.bit()) != 0 {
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
                        max_orth_err = max_orth_err.max(err);
                    }
                }
            }
        }
    }

    let mean_cross = if cross_fros.is_empty() {
        0.0
    } else {
        cross_fros.iter().sum::<f64>() / (cross_fros.len() as f64)
    };
    let mean_self = if self_fros.is_empty() {
        0.0
    } else {
        self_fros.iter().sum::<f64>() / (self_fros.len() as f64)
    };
    let mean_anchor = if anchor_losses.is_empty() {
        None
    } else {
        Some(anchor_losses.iter().sum::<f64>() / (anchor_losses.len() as f64))
    };

    let rep = PhaseAReport {
        steps: cfg.steps,
        rank: cfg.rank,
        optimizer: cfg.optimizer.clone(),
        u0_targets: cfg.u0_targets.clone(),
        num_modules: deltas.len(),
        initial_loss: losses.first().copied().unwrap_or(0.0),
        final_loss: losses.last().copied().unwrap_or(0.0),
        mean_anchor_loss: mean_anchor,
        max_u0_orth_err: max_orth_err,
        mean_cross_fro: mean_cross,
        mean_self_fro: mean_self,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    };
    Ok((deltas, rep))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lr_schedule_and_u0_mask_and_noise() {
        // Warmup linear ramp
        assert!((compute_lr_multiplier(0, 100, 10, "cosine", 0.25) - 0.1).abs() < 1e-9);
        assert!((compute_lr_multiplier(9, 100, 10, "cosine", 0.25) - 1.0).abs() < 1e-9);
        // Cosine start & end
        assert!((compute_lr_multiplier(10, 100, 10, "cosine", 0.25) - 1.0).abs() < 1e-9);
        assert!(compute_lr_multiplier(99, 100, 10, "cosine", 0.25) < 0.26);
        // Constant after warmup
        assert!((compute_lr_multiplier(50, 100, 10, "constant", 0.25) - 1.0).abs() < 1e-9);

        assert_eq!(parse_u0_target_mask("cross_kv").unwrap(), LoraTargetKind::MASK_CROSS_KV);
        assert_eq!(parse_u0_target_mask("all_attn").unwrap(), LoraTargetKind::MASK_ATTN);
        assert_eq!(parse_u0_target_mask("none").unwrap(), 0);
        assert!(parse_u0_target_mask("bogus").is_err());

        let n1 = make_deterministic_canary_noise(8, 8, "high", 0, 2026);
        let n2 = make_deterministic_canary_noise(8, 8, "high", 0, 2026);
        let n3 = make_deterministic_canary_noise(8, 8, "mid", 0, 2026);
        assert_eq!(n1, n2);
        assert_ne!(n1, n3);

        // Anchor rotation covers all (bucket, canary_idx) pairs uniformly
        let mut seen = std::collections::BTreeSet::new();
        for c in 0..12 {
            seen.insert(select_anchor_pair(c, 3, 4));
        }
        assert_eq!(seen.len(), 12);

        assert!(validate_timestep_sampling("logit_normal", &["uniform", "logit_normal", "importance"], "test").is_ok());
        assert!(validate_timestep_sampling("bogus", &["uniform", "logit_normal", "importance"], "test").is_err());
        assert!(validate_sigma_range(0.03, 0.95, "test").is_ok());
        assert!(validate_sigma_range(0.95, 0.03, "test").is_err());
    }

    #[test]
    fn test_gpu_optim_adamw_u0_matches_host() {
        use crate::bf16::Bf16;
        use crate::linalg::qr_reduced_f64;
        let dev = CudaDevice::init(0).expect("cuda init");
        let num_blocks = 1usize;
        let dim = 16usize;
        let mlp_hidden = 32usize;
        let ctx_dim = 8usize;
        let rank = 4usize;

        let mut rng = SplitMix64::new(101);
        let u0_raw: Vec<f64> = (0..dim * 3).map(|_| rng.next_normal_f64()).collect();
        let (u0_q, _) = qr_reduced_f64(&u0_raw, dim, 3).unwrap();
        let u0_f32: Vec<f32> = u0_q.iter().map(|&v| v as f32).collect();
        let mut u0_map = BTreeMap::new();
        u0_map.insert(
            layer_name(0, LoraTargetKind::SelfQ),
            U0Tensor {
                data: u0_f32.clone(),
                d_in: dim,
                r: 3,
            },
        );

        let mask = LoraTargetKind::SelfQ.bit() | LoraTargetKind::SelfV.bit();
        let mut lora_gpu = LoraSet::new_initialized(num_blocks, dim, mlp_hidden, ctx_dim, rank, rank as f32, 77, 0.05).unwrap();
        let mut lora_host = LoraSet::new_initialized(num_blocks, dim, mlp_hidden, ctx_dim, rank, rank as f32, 77, 0.05).unwrap();

        let b_gpu = create_optimizer_backend("adamw", 2e-3, 0.01, 5, 0, 0.9, 0.95, 0.2, 0.2, true, true, None, "cosine").unwrap();
        let b_host = create_host_optimizer_backend("adamw", 2e-3, 0.01, 5, 0, 0.9, 0.95, 0.2, 0.2, true, true, None, "cosine").unwrap();

        let mut opt_gpu = GpuLoraOptim::new(&lora_gpu, mask, &u0_map, mask, b_gpu, |_| (0.85, 0.85)).unwrap();
        opt_gpu.project_initial_weights(&dev, &mut lora_gpu).unwrap();

        for p in &mut lora_host.pairs {
            if (mask & p.kind.bit()) != 0 {
                let lname = layer_name(p.block_idx, p.kind);
                if let Some(u) = u0_map.get(&lname) {
                    if u.r > 0 {
                        let mut d = p.down.copy_to_f32(p.rank * p.in_dim).unwrap();
                        project_rows_out_of_u0_f32(&mut d, p.rank, p.in_dim, &u.data, u.r).unwrap();
                        p.down.copy_from_f32(&d).unwrap();
                    }
                }
            }
        }
        let mut opt_host = HostLoraOptim::new(&lora_host, mask, b_host, |_| (0.85, 0.85)).unwrap();

        for step in 0..3 {
            for k in [LoraTargetKind::SelfQ, LoraTargetKind::SelfV] {
                let pg = lora_gpu.pair_mut(0, k);
                let ph = lora_host.pair_mut(0, k);
                let gd: Vec<f32> = (0..pg.rank * pg.in_dim).map(|_| rng.next_normal_f32() * 0.5).collect();
                let gu: Vec<f32> = (0..pg.out_dim * pg.rank).map(|_| rng.next_normal_f32() * 0.5).collect();
                pg.grad_down.copy_from_f32(&gd).unwrap();
                pg.grad_up.copy_from_f32(&gu).unwrap();
                ph.grad_down.copy_from_f32(&gd).unwrap();
                ph.grad_up.copy_from_f32(&gu).unwrap();
            }
            let ng = opt_gpu.step(&dev, &mut lora_gpu, 0.2, 1.0 - 0.1 * (step as f64)).unwrap();
            let nh = opt_host.step_and_sync(&mut lora_host, &u0_map, mask, 0.2, 1.0 - 0.1 * (step as f64)).unwrap();
            assert!((ng - nh).abs() < 1e-5, "step {step} grad norm mismatch: {ng} vs {nh}");

            for k in [LoraTargetKind::SelfQ, LoraTargetKind::SelfV] {
                let pg = lora_gpu.pair(0, k);
                let ph = lora_host.pair(0, k);
                let gd = pg.down.copy_to_f32(pg.rank * pg.in_dim).unwrap();
                let hd = ph.down.copy_to_f32(ph.rank * pg.in_dim).unwrap();
                let gu = pg.up.copy_to_f32(pg.out_dim * pg.rank).unwrap();
                let hu = ph.up.copy_to_f32(ph.out_dim * pg.rank).unwrap();
                for (a, b) in gd.iter().zip(hd.iter()) {
                    assert!((a - b).abs() < 1e-5, "step {step} {k:?} down mismatch: {a} vs {b}");
                }
                for (a, b) in gu.iter().zip(hu.iter()) {
                    assert!((a - b).abs() < 1e-5, "step {step} {k:?} up mismatch: {a} vs {b}");
                }
                assert!(lora_gpu.bf16_is_synced(k), "step {step} {k:?} bf16 cache not synced");
                let gd_bf16 = pg.down_bf16.copy_to_bf16(pg.rank * pg.in_dim).unwrap();
                let gu_bf16 = pg.up_bf16.copy_to_bf16(pg.out_dim * pg.rank).unwrap();
                for (&v32, &vb) in gd.iter().zip(gd_bf16.iter()) {
                    assert_eq!(Bf16::from_f32(v32).0, vb.0, "step {step} {k:?} down_bf16 mismatch");
                }
                for (&v32, &vb) in gu.iter().zip(gu_bf16.iter()) {
                    assert_eq!(Bf16::from_f32(v32).0, vb.0, "step {step} {k:?} up_bf16 mismatch");
                }
            }
        }
        let sq_down: Vec<f64> = lora_gpu
            .pair(0, LoraTargetKind::SelfQ)
            .down
            .copy_to_f32(rank * dim)
            .unwrap()
            .into_iter()
            .map(|v| v as f64)
            .collect();
        let err = compute_nullspace_orthogonality_error(&sq_down, rank, dim, Some((&u0_q, 3)));
        assert!(err < 1e-6, "AdamW GPU U0 orth err={err}");
    }

    #[test]
    fn test_gpu_optim_muon_u0_matches_host() {
        use crate::linalg::qr_reduced_f64;
        let dev = CudaDevice::init(0).expect("cuda init");
        let num_blocks = 1usize;
        let dim = 16usize;
        let mlp_hidden = 32usize;
        let ctx_dim = 8usize;
        let rank = 4usize;

        let mut rng = SplitMix64::new(202);
        let u0_raw: Vec<f64> = (0..dim * 3).map(|_| rng.next_normal_f64()).collect();
        let (u0_q, _) = qr_reduced_f64(&u0_raw, dim, 3).unwrap();
        let u0_f32: Vec<f32> = u0_q.iter().map(|&v| v as f32).collect();
        let mut u0_map = BTreeMap::new();
        u0_map.insert(
            layer_name(0, LoraTargetKind::MlpLayer1),
            U0Tensor {
                data: u0_f32,
                d_in: dim,
                r: 3,
            },
        );
        let mask = LoraTargetKind::MlpLayer1.bit();

        for use_normuon in [true, false] {
            let mut lora_gpu = LoraSet::new_initialized(num_blocks, dim, mlp_hidden, ctx_dim, rank, rank as f32, 88, 0.05).unwrap();
            let mut lora_host = LoraSet::new_initialized(num_blocks, dim, mlp_hidden, ctx_dim, rank, rank as f32, 88, 0.05).unwrap();

            let b_gpu = create_optimizer_backend("yunagi_muon", 1e-3, 0.01, 5, 1, 0.90, 0.95, 0.25, 0.2, use_normuon, true, Some(0.1), "cosine").unwrap();
            let b_host = create_host_optimizer_backend("yunagi_muon", 1e-3, 0.01, 5, 1, 0.90, 0.95, 0.25, 0.2, use_normuon, true, Some(0.1), "cosine").unwrap();

            let mut opt_gpu = GpuLoraOptim::new(&lora_gpu, mask, &u0_map, mask, b_gpu, |_| (1.0, 2.0)).unwrap();
            opt_gpu.project_initial_weights(&dev, &mut lora_gpu).unwrap();

            {
                let p = lora_host.pair_mut(0, LoraTargetKind::MlpLayer1);
                let mut d = p.down.copy_to_f32(rank * dim).unwrap();
                project_rows_out_of_u0_f32(&mut d, rank, dim, &u0_map[&layer_name(0, LoraTargetKind::MlpLayer1)].data, 3).unwrap();
                p.down.copy_from_f32(&d).unwrap();
            }
            let mut opt_host = HostLoraOptim::new(&lora_host, mask, b_host, |_| (1.0, 2.0)).unwrap();

            for step in 0..3 {
                let gd: Vec<f32> = (0..rank * dim).map(|_| rng.next_normal_f32() * 0.4).collect();
                let gu: Vec<f32> = (0..mlp_hidden * rank).map(|_| rng.next_normal_f32() * 0.4).collect();
                let pg = lora_gpu.pair_mut(0, LoraTargetKind::MlpLayer1);
                pg.grad_down.copy_from_f32(&gd).unwrap();
                pg.grad_up.copy_from_f32(&gu).unwrap();
                let ph = lora_host.pair_mut(0, LoraTargetKind::MlpLayer1);
                ph.grad_down.copy_from_f32(&gd).unwrap();
                ph.grad_up.copy_from_f32(&gu).unwrap();

                opt_gpu.step(&dev, &mut lora_gpu, 1.0, 1.0 - 0.1 * (step as f64)).unwrap();
                opt_host.step_and_sync(&mut lora_host, &u0_map, mask, 1.0, 1.0 - 0.1 * (step as f64)).unwrap();

                let gd_out = lora_gpu.pair(0, LoraTargetKind::MlpLayer1).down.copy_to_f32(rank * dim).unwrap();
                let hd_out = lora_host.pair(0, LoraTargetKind::MlpLayer1).down.copy_to_f32(rank * dim).unwrap();
                let gu_out = lora_gpu.pair(0, LoraTargetKind::MlpLayer1).up.copy_to_f32(mlp_hidden * rank).unwrap();
                let hu_out = lora_host.pair(0, LoraTargetKind::MlpLayer1).up.copy_to_f32(mlp_hidden * rank).unwrap();
                let mut max_err = 0.0f32;
                for (a, b) in gd_out.iter().zip(hd_out.iter()).chain(gu_out.iter().zip(hu_out.iter())) {
                    max_err = max_err.max((a - b).abs());
                }
                assert!(
                    max_err < 1e-4,
                    "use_normuon={use_normuon} step {step} max_err={max_err}"
                );
            }
            let d_f64: Vec<f64> = lora_gpu
                .pair(0, LoraTargetKind::MlpLayer1)
                .down
                .copy_to_f32(rank * dim)
                .unwrap()
                .into_iter()
                .map(|v| v as f64)
                .collect();
            let err = compute_nullspace_orthogonality_error(&d_f64, rank, dim, Some((&u0_q, 3)));
            assert!(err < 1e-6, "Muon use_normuon={use_normuon} U0 orth err={err}");
        }

        // L2: tau=0.0 rank-deficient stability check (must stay finite and U0-orthogonal with FP32 Gram)
        let mut lora_tau0 = LoraSet::new_initialized(1, dim, mlp_hidden, ctx_dim, rank, rank as f32, 313, 0.02).unwrap();
        let b_tau0 = create_optimizer_backend("yunagi_muon", 1e-2, 0.01, 5, 1, 0.90, 0.95, 0.0, 0.2, true, true, Some(0.0), "cosine").unwrap();
        let mut opt_tau0 = GpuLoraOptim::new(&lora_tau0, mask, &u0_map, mask, b_tau0, |_k| (1.0, 1.0)).unwrap();
        opt_tau0.project_initial_weights(&dev, &mut lora_tau0).unwrap();
        let gd_rd: Vec<f32> = (0..rank * dim).map(|i| if i % dim < 4 { ((i % 7) as f32 - 3.0) * 0.2 } else { 0.0 }).collect();
        let gu_rd: Vec<f32> = (0..mlp_hidden * rank).map(|i| if i / rank < 4 { ((i % 5) as f32 - 2.0) * 0.2 } else { 0.0 }).collect();
        let p0 = lora_tau0.pair_mut(0, LoraTargetKind::MlpLayer1);
        p0.grad_down.copy_from_f32(&gd_rd).unwrap();
        p0.grad_up.copy_from_f32(&gu_rd).unwrap();
        opt_tau0.step(&dev, &mut lora_tau0, 1.0, 1.0).unwrap();
        let d_tau0 = lora_tau0.pair(0, LoraTargetKind::MlpLayer1).down.copy_to_f32(rank * dim).unwrap();
        let u_tau0 = lora_tau0.pair(0, LoraTargetKind::MlpLayer1).up.copy_to_f32(mlp_hidden * rank).unwrap();
        assert!(d_tau0.iter().all(|v| v.is_finite()) && u_tau0.iter().all(|v| v.is_finite()));
        let d_tau0_f64: Vec<f64> = d_tau0.into_iter().map(|v| v as f64).collect();
        let err_tau0 = compute_nullspace_orthogonality_error(&d_tau0_f64, rank, dim, Some((&u0_q, 3)));
        assert!(err_tau0 < 1e-6, "tau=0 rank-deficient U0 orth err={err_tau0}");
    }

    #[test]
    fn test_gpu_batched_muon_normuon_u0_matches_cpu() {
        use crate::linalg::qr_reduced_f64;
        let dev = CudaDevice::init(0).expect("cuda init");
        let num_blocks = 2usize;
        let dim = 24usize;
        let mlp_hidden = 48usize;
        let ctx_dim = 12usize;
        let rank = 6usize;

        let mut rng = SplitMix64::new(707);
        let u0_raw: Vec<f64> = (0..dim * 4).map(|_| rng.next_normal_f64()).collect();
        let (u0_q, _) = qr_reduced_f64(&u0_raw, dim, 4).unwrap();
        let u0_f32: Vec<f32> = u0_q.iter().map(|&v| v as f32).collect();
        let mut u0_map = BTreeMap::new();
        for b in 0..num_blocks {
            u0_map.insert(
                layer_name(b, LoraTargetKind::SelfQ),
                U0Tensor {
                    data: u0_f32.clone(),
                    d_in: dim,
                    r: 4,
                },
            );
            u0_map.insert(
                layer_name(b, LoraTargetKind::MlpLayer1),
                U0Tensor {
                    data: u0_f32.clone(),
                    d_in: dim,
                    r: 4,
                },
            );
        }
        let mask = LoraTargetKind::SelfQ.bit()
            | LoraTargetKind::MlpLayer1.bit()
            | LoraTargetKind::MlpLayer2.bit();

        let mut lora_gpu =
            LoraSet::new_initialized(num_blocks, dim, mlp_hidden, ctx_dim, rank, rank as f32, 91, 0.04).unwrap();
        let mut lora_host =
            LoraSet::new_initialized(num_blocks, dim, mlp_hidden, ctx_dim, rank, rank as f32, 91, 0.04).unwrap();

        let b_gpu = create_optimizer_backend(
            "yunagi_muon",
            2e-3,
            0.01,
            8,
            1,
            0.90,
            0.95,
            0.05,
            0.2,
            true,
            true,
            Some(0.02),
            "cosine",
        )
        .unwrap();
        let b_host = create_host_optimizer_backend(
            "yunagi_muon",
            2e-3,
            0.01,
            8,
            1,
            0.90,
            0.95,
            0.05,
            0.2,
            true,
            true,
            Some(0.02),
            "cosine",
        )
        .unwrap();

        let mut opt_gpu = GpuLoraOptim::new(&lora_gpu, mask, &u0_map, mask, b_gpu, |k| {
            if matches!(k, LoraTargetKind::MlpLayer2) {
                (0.7, 0.7)
            } else {
                (1.0, 1.0)
            }
        })
        .unwrap();
        opt_gpu.project_initial_weights(&dev, &mut lora_gpu).unwrap();

        for p in &mut lora_host.pairs {
            if (mask & p.kind.bit()) != 0 {
                if let Some(u) = u0_map.get(&layer_name(p.block_idx, p.kind)) {
                    let mut d = p.down.copy_to_f32(p.rank * p.in_dim).unwrap();
                    project_rows_out_of_u0_f32(&mut d, p.rank, p.in_dim, &u.data, u.r).unwrap();
                    p.down.copy_from_f32(&d).unwrap();
                }
            }
        }
        let mut opt_host = HostLoraOptim::new(&lora_host, mask, b_host, |k| {
            if matches!(k, LoraTargetKind::MlpLayer2) {
                (0.7, 0.7)
            } else {
                (1.0, 1.0)
            }
        })
        .unwrap();

        let kinds = [LoraTargetKind::SelfQ, LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2];
        for step in 0..5 {
            for b in 0..num_blocks {
                for &k in &kinds {
                    let pg = lora_gpu.pair_mut(b, k);
                    let ph = lora_host.pair_mut(b, k);
                    // Exercise zero-grad edge case on block 1 MlpLayer2 step 2
                    let zero_case = b == 1 && matches!(k, LoraTargetKind::MlpLayer2) && step == 2;
                    let gd: Vec<f32> = if zero_case {
                        vec![0.0f32; pg.rank * pg.in_dim]
                    } else {
                        (0..pg.rank * pg.in_dim).map(|_| rng.next_normal_f32() * 0.4).collect()
                    };
                    let gu: Vec<f32> = if zero_case {
                        vec![0.0f32; pg.out_dim * pg.rank]
                    } else {
                        (0..pg.out_dim * pg.rank).map(|_| rng.next_normal_f32() * 0.4).collect()
                    };
                    pg.grad_down.copy_from_f32(&gd).unwrap();
                    pg.grad_up.copy_from_f32(&gu).unwrap();
                    ph.grad_down.copy_from_f32(&gd).unwrap();
                    ph.grad_up.copy_from_f32(&gu).unwrap();
                }
            }

            let lr_mult = 1.0 - 0.1 * (step as f64);
            let ng = opt_gpu.step(&dev, &mut lora_gpu, 0.5, lr_mult).unwrap();
            let nh = opt_host
                .step_and_sync(&mut lora_host, &u0_map, mask, 0.5, lr_mult)
                .unwrap();
            assert!((ng - nh).abs() < 1e-5, "step {step} grad norm mismatch: {ng} vs {nh}");

            for b in 0..num_blocks {
                for &k in &kinds {
                    let pg = lora_gpu.pair(b, k);
                    let ph = lora_host.pair(b, k);
                    let gd_out = pg.down.copy_to_f32(pg.rank * pg.in_dim).unwrap();
                    let hd_out = ph.down.copy_to_f32(ph.rank * ph.in_dim).unwrap();
                    let gu_out = pg.up.copy_to_f32(pg.out_dim * pg.rank).unwrap();
                    let hu_out = ph.up.copy_to_f32(ph.out_dim * pg.rank).unwrap();
                    let mut max_err = 0.0f32;
                    for (a, bb) in gd_out
                        .iter()
                        .zip(hd_out.iter())
                        .chain(gu_out.iter().zip(hu_out.iter()))
                    {
                        max_err = max_err.max((a - bb).abs());
                    }
                    assert!(max_err < 1e-4, "step {step} block {b} {k:?} max_err={max_err}");
                }
            }
        }

        for b in 0..num_blocks {
            for k in [LoraTargetKind::SelfQ, LoraTargetKind::MlpLayer1] {
                let d_f64: Vec<f64> = lora_gpu
                    .pair(b, k)
                    .down
                    .copy_to_f32(rank * dim)
                    .unwrap()
                    .into_iter()
                    .map(|v| v as f64)
                    .collect();
                let err = compute_nullspace_orthogonality_error(&d_f64, rank, dim, Some((&u0_q, 4)));
                assert!(err < 1e-6, "block {b} {k:?} U0 orth err={err}");
            }
        }
    }
}
