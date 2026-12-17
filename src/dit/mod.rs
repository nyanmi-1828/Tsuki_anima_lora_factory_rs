//! Pure Rust + CUDA Anima 2B DiT 28-block forward and checkpointed backward engine.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::Path;

use crate::bf16::Bf16;
use crate::cuda_ffi::{
    check_rc, tsuki_cuda_memcpy_d2d, tsuki_cuda_memcpy_h2d, CudaDevice, ProfileCat, ProfileScope,
};
use crate::lora::{LoraEvalSpec, LoraOverlay, LoraSet, LoraTargetKind};
use crate::safetensors::SafetensorsFile;
use crate::vram::{ArenaScope, ArenaSlice, GpuBuf};
use crate::woodbury::WoodburyTargetStats;

pub type LayerInputHook<'a> =
    &'a mut dyn FnMut(usize, LoraTargetKind, &[f32], usize, usize) -> Result<(), String>;

pub type GpuLayerInputHook<'a> =
    &'a mut dyn FnMut(usize, LoraTargetKind, *const u16, usize, usize) -> Result<(), String>;

#[inline]
pub fn kind_mask(kinds: &[LoraTargetKind]) -> u16 {
    let mut m = 0u16;
    for k in kinds {
        m |= 1u16 << k.index();
    }
    m
}

#[inline]
fn mask_has(mask: u16, kind: LoraTargetKind) -> bool {
    (mask & (1u16 << kind.index())) != 0
}

pub const DIT_NUM_BLOCKS: usize = 28;
pub const DIT_DIM: usize = 2048;
pub const DIT_MLP_DIM: usize = 8192;
pub const DIT_HEADS: usize = 16;
pub const DIT_HEAD_DIM: usize = 128;
pub const DIT_CTX_DIM: usize = 1024;
pub const DIT_ADALN_LORA_DIM: usize = 256;
pub const DIT_IN_CHANNELS: usize = 16;
pub const DIT_PATCH_IN_DIM: usize = 68; // (16 latent + 1 pad mask) * 2 * 2
pub const DIT_PATCH_OUT_DIM: usize = 64; // 16 * 2 * 2
pub const DIT_EPS: f32 = 1e-6;
pub const DIT_ROPE_H_EXTRAP: f64 = 4.0;
pub const DIT_ROPE_W_EXTRAP: f64 = 4.0;
pub const DIT_ROPE_T_EXTRAP: f64 = 1.0;
pub const DIT_MSE_PARTIAL_CAP: usize = 1024;

struct AdaLnLoraWeights {
    fc1: GpuBuf, // [256, 2048] BF16
    fc2: GpuBuf, // [chunks * 2048, 256] BF16
}

enum QkvWeights {
    Fused(GpuBuf), // Contiguous `[3 * DIT_DIM, DIT_DIM]` BF16 stacked `[Q; K; V]`
    Separate {
        q_proj: GpuBuf,
        k_proj: GpuBuf,
        v_proj: GpuBuf,
    },
}

struct DiTAttentionWeights {
    qkv: QkvWeights,
    output_proj: GpuBuf,
    q_norm: GpuBuf,
    k_norm: GpuBuf,
}

impl DiTAttentionWeights {
    #[inline]
    fn q_ptr(&self) -> *const u16 {
        match &self.qkv {
            QkvWeights::Fused(b) => b.as_bf16_ptr(),
            QkvWeights::Separate { q_proj, .. } => q_proj.as_bf16_ptr(),
        }
    }

    #[inline]
    fn k_ptr(&self) -> *const u16 {
        match &self.qkv {
            QkvWeights::Fused(b) => unsafe { b.as_bf16_ptr().add(DIT_DIM * DIT_DIM) },
            QkvWeights::Separate { k_proj, .. } => k_proj.as_bf16_ptr(),
        }
    }

    #[inline]
    fn v_ptr(&self) -> *const u16 {
        match &self.qkv {
            QkvWeights::Fused(b) => unsafe { b.as_bf16_ptr().add(2 * DIT_DIM * DIT_DIM) },
            QkvWeights::Separate { v_proj, .. } => v_proj.as_bf16_ptr(),
        }
    }

    #[inline]
    fn fused_qkv_ptr(&self) -> Option<*const u16> {
        match &self.qkv {
            QkvWeights::Fused(b) => Some(b.as_bf16_ptr()),
            QkvWeights::Separate { .. } => None,
        }
    }

    #[inline]
    fn qkv_slice_mut(&mut self, idx: usize) -> (*mut c_void, usize) {
        match &mut self.qkv {
            QkvWeights::Fused(b) => {
                let slice_bytes = DIT_DIM * DIT_DIM * std::mem::size_of::<Bf16>();
                debug_assert!(idx < 3 && b.len_bytes() == 3 * slice_bytes);
                let ptr = unsafe { b.as_mut_ptr().cast::<u8>().add(idx * slice_bytes).cast::<c_void>() };
                (ptr, slice_bytes)
            }
            QkvWeights::Separate {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let w = match idx {
                    0 => q_proj,
                    1 => k_proj,
                    _ => v_proj,
                };
                (w.as_mut_ptr(), w.len_bytes())
            }
        }
    }

    #[cfg(test)]
    pub(super) fn from_qkv_separate(
        q_proj: GpuBuf,
        k_proj: GpuBuf,
        v_proj: GpuBuf,
        output_proj: GpuBuf,
        q_norm: GpuBuf,
        k_norm: GpuBuf,
    ) -> Self {
        Self {
            qkv: QkvWeights::Separate {
                q_proj,
                k_proj,
                v_proj,
            },
            output_proj,
            q_norm,
            k_norm,
        }
    }

    #[cfg(test)]
    pub(super) fn from_qkv_fused(
        q_proj: GpuBuf,
        k_proj: GpuBuf,
        v_proj: GpuBuf,
        output_proj: GpuBuf,
        q_norm: GpuBuf,
        k_norm: GpuBuf,
    ) -> Self {
        let slice_bytes = DIT_DIM * DIT_DIM * std::mem::size_of::<Bf16>();
        assert_eq!(q_proj.len_bytes(), slice_bytes);
        assert_eq!(k_proj.len_bytes(), slice_bytes);
        assert_eq!(v_proj.len_bytes(), slice_bytes);
        let mut fused = GpuBuf::alloc(3 * slice_bytes).expect("alloc fused test qkv");
        unsafe {
            let dst = fused.as_mut_ptr().cast::<u8>();
            check_rc(
                tsuki_cuda_memcpy_d2d(dst.cast::<c_void>(), q_proj.as_ptr(), slice_bytes),
                "from_qkv_fused q",
            )
            .expect("d2d q");
            check_rc(
                tsuki_cuda_memcpy_d2d(dst.add(slice_bytes).cast::<c_void>(), k_proj.as_ptr(), slice_bytes),
                "from_qkv_fused k",
            )
            .expect("d2d k");
            check_rc(
                tsuki_cuda_memcpy_d2d(
                    dst.add(2 * slice_bytes).cast::<c_void>(),
                    v_proj.as_ptr(),
                    slice_bytes,
                ),
                "from_qkv_fused v",
            )
            .expect("d2d v");
        }
        Self {
            qkv: QkvWeights::Fused(fused),
            output_proj,
            q_norm,
            k_norm,
        }
    }
}

struct DiTBlockWeights {
    adaln_sa: AdaLnLoraWeights,
    self_attn: DiTAttentionWeights,
    adaln_ca: AdaLnLoraWeights,
    cross_attn: DiTAttentionWeights,
    adaln_mlp: AdaLnLoraWeights,
    mlp_fc1: GpuBuf,
    mlp_fc2: GpuBuf,
}

pub struct AnimaDiT {
    x_embed_w: GpuBuf,        // [2048, 68]
    t_embed_fc1: GpuBuf,      // [2048, 2048]
    t_embed_fc2: GpuBuf,      // [6144, 2048]
    t_embed_norm: GpuBuf,     // [2048]
    blocks: Vec<DiTBlockWeights>,
    final_adaln: AdaLnLoraWeights, // fc1: [256, 2048], fc2: [4096, 256]
    final_linear: GpuBuf,          // [64, 2048]
}

/// Sinusoidal timestep embedding matching `Timesteps` (`[cos(t*f), sin(t*f)]` per frame).
pub fn build_timesteps_bf16(timesteps: &[f32], dim: usize) -> Vec<Bf16> {
    let half = dim / 2;
    let denom = half.max(1) as f64;
    let neg_ln_10000 = -(10_000.0f64.ln());
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        freqs.push((neg_ln_10000 * (i as f64) / denom).exp() as f32);
    }

    let mut out = vec![Bf16::ZERO; timesteps.len() * dim];
    for (frame_idx, &t) in timesteps.iter().enumerate() {
        let base = frame_idx * dim;
        for i in 0..half {
            let ang = t * freqs[i];
            out[base + i] = Bf16::from_f32(ang.cos());
            out[base + half + i] = Bf16::from_f32(ang.sin());
        }
    }
    out
}

/// 3D factorized NTK-RoPE angles `(cos, sin)` of shape `[t * hp * wp, head_dim / 2]` in FP32.
pub fn build_rope_3d_cos_sin(t: usize, hp: usize, wp: usize) -> (Vec<f32>, Vec<f32>) {
    let half = DIT_HEAD_DIM / 2; // 64
    let dim_h = ((DIT_HEAD_DIM / 6) * 2).max(2); // 42
    let dim_w = dim_h; // 42
    let dim_t = DIT_HEAD_DIM - dim_h - dim_w; // 44

    let h_ntk = if dim_h > 2 {
        DIT_ROPE_H_EXTRAP.powf((dim_h as f64) / ((dim_h - 2) as f64))
    } else {
        1.0
    };
    let w_ntk = if dim_w > 2 {
        DIT_ROPE_W_EXTRAP.powf((dim_w as f64) / ((dim_w - 2) as f64))
    } else {
        1.0
    };
    let t_ntk = if dim_t > 2 {
        DIT_ROPE_T_EXTRAP.powf((dim_t as f64) / ((dim_t - 2) as f64))
    } else {
        1.0
    };

    fn axis_freqs(d: usize, theta: f64) -> Vec<f32> {
        let h = d / 2;
        (0..h)
            .map(|i| {
                let frac = (2 * i) as f64 / (d.max(2) as f64);
                (1.0 / theta.powf(frac)) as f32
            })
            .collect()
    }

    let ft = axis_freqs(dim_t, 10_000.0 * t_ntk); // len 22
    let fh = axis_freqs(dim_h, 10_000.0 * h_ntk); // len 21
    let fw = axis_freqs(dim_w, 10_000.0 * w_ntk); // len 21
    debug_assert_eq!(ft.len() + fh.len() + fw.len(), half);

    let l = t * hp * wp;
    let mut cos_out = Vec::with_capacity(l * half);
    let mut sin_out = Vec::with_capacity(l * half);

    for tf in 0..t {
        let tf_f = tf as f32;
        for py in 0..hp {
            let py_f = py as f32;
            for px in 0..wp {
                let px_f = px as f32;
                for &f in &ft {
                    let a = tf_f * f;
                    cos_out.push(a.cos());
                    sin_out.push(a.sin());
                }
                for &f in &fh {
                    let a = py_f * f;
                    cos_out.push(a.cos());
                    sin_out.push(a.sin());
                }
                for &f in &fw {
                    let a = px_f * f;
                    cos_out.push(a.cos());
                    sin_out.push(a.sin());
                }
            }
        }
    }
    (cos_out, sin_out)
}

fn upload_checked(
    st: &SafetensorsFile,
    key: &str,
    expected_shape: &[usize],
) -> Result<GpuBuf, String> {
    let meta = st
        .tensor(key)
        .ok_or_else(|| format!("AnimaDiT missing tensor {key:?}"))?;
    if meta.shape.as_slice() != expected_shape {
        return Err(format!(
            "AnimaDiT tensor {key:?} shape mismatch: got {:?}, expected {:?}",
            meta.shape, expected_shape
        ));
    }
    let bytes = st.read_as_bf16_bytes(key, false)?;
    let mut buf = GpuBuf::alloc(bytes.len())?;
    buf.copy_from_slice_u8(&bytes)?;
    Ok(buf)
}

fn load_adaln(
    st: &SafetensorsFile,
    prefix: &str,
    suffix: &str,
    out_chunks: usize,
) -> Result<AdaLnLoraWeights, String> {
    let fc1 = upload_checked(
        st,
        &format!("{prefix}{suffix}.1.weight"),
        &[DIT_ADALN_LORA_DIM, DIT_DIM],
    )?;
    let fc2 = upload_checked(
        st,
        &format!("{prefix}{suffix}.2.weight"),
        &[out_chunks * DIT_DIM, DIT_ADALN_LORA_DIM],
    )?;
    Ok(AdaLnLoraWeights { fc1, fc2 })
}

fn upload_checked_into(
    st: &SafetensorsFile,
    key: &str,
    expected_shape: &[usize],
    dst_ptr: *mut c_void,
    expected_bytes: usize,
) -> Result<(), String> {
    let meta = st
        .tensor(key)
        .ok_or_else(|| format!("AnimaDiT missing tensor {key:?}"))?;
    if meta.shape.as_slice() != expected_shape {
        return Err(format!(
            "AnimaDiT tensor {key:?} shape mismatch: got {:?}, expected {:?}",
            meta.shape, expected_shape
        ));
    }
    let bytes = st.read_as_bf16_bytes(key, false)?;
    if bytes.len() != expected_bytes {
        return Err(format!(
            "AnimaDiT tensor {key:?} byte length mismatch: got {}, expected {expected_bytes}",
            bytes.len()
        ));
    }
    let rc = unsafe { tsuki_cuda_memcpy_h2d(dst_ptr, bytes.as_ptr().cast::<c_void>(), expected_bytes) };
    check_rc(rc, "tsuki_cuda_memcpy_h2d(fused_qkv)")
}

fn load_attn(
    st: &SafetensorsFile,
    prefix: &str,
    blk_prefix: &str,
    ctx_dim: usize,
) -> Result<DiTAttentionWeights, String> {
    let qkv = if ctx_dim == DIT_DIM {
        let slice_bytes = DIT_DIM * DIT_DIM * std::mem::size_of::<Bf16>();
        let mut fused = GpuBuf::alloc(3 * slice_bytes)?;
        let base_ptr = fused.as_mut_ptr().cast::<u8>();
        for (i, suffix) in ["q_proj.weight", "k_proj.weight", "v_proj.weight"].iter().enumerate() {
            let key = format!("{prefix}{blk_prefix}.{suffix}");
            let dst = unsafe { base_ptr.add(i * slice_bytes).cast::<c_void>() };
            upload_checked_into(st, &key, &[DIT_DIM, DIT_DIM], dst, slice_bytes)?;
        }
        QkvWeights::Fused(fused)
    } else {
        QkvWeights::Separate {
            q_proj: upload_checked(
                st,
                &format!("{prefix}{blk_prefix}.q_proj.weight"),
                &[DIT_DIM, DIT_DIM],
            )?,
            k_proj: upload_checked(
                st,
                &format!("{prefix}{blk_prefix}.k_proj.weight"),
                &[DIT_DIM, ctx_dim],
            )?,
            v_proj: upload_checked(
                st,
                &format!("{prefix}{blk_prefix}.v_proj.weight"),
                &[DIT_DIM, ctx_dim],
            )?,
        }
    };
    Ok(DiTAttentionWeights {
        qkv,
        output_proj: upload_checked(
            st,
            &format!("{prefix}{blk_prefix}.output_proj.weight"),
            &[DIT_DIM, DIT_DIM],
        )?,
        q_norm: upload_checked(
            st,
            &format!("{prefix}{blk_prefix}.q_norm.weight"),
            &[DIT_HEAD_DIM],
        )?,
        k_norm: upload_checked(
            st,
            &format!("{prefix}{blk_prefix}.k_norm.weight"),
            &[DIT_HEAD_DIM],
        )?,
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_adaln_mod_ptr(
    dev: &CudaDevice,
    t_frames: usize,
    out_chunks: usize,
    t_emb_silu: &GpuBuf,
    adaln_lora: &GpuBuf,
    w: &AdaLnLoraWeights,
    mod_mid_ptr: *mut u16,
    mod_out_ptr: *mut u16,
) -> Result<(), String> {
    let _prof = ProfileScope::enter(ProfileCat::AdalnMod);
    let t_i = t_frames as i32;
    let lora_dim = DIT_ADALN_LORA_DIM as i32;
    let dim = DIT_DIM as i32;
    let out_dim = out_chunks * DIT_DIM;
    let bf16_b = std::mem::size_of::<Bf16>();
    if t_emb_silu.len_bytes() < t_frames * DIT_DIM * bf16_b {
        return Err("compute_adaln_mod: t_emb_silu buffer too small".to_string());
    }
    if adaln_lora.len_bytes() < t_frames * 3 * DIT_DIM * bf16_b {
        return Err("compute_adaln_mod: adaln_lora buffer too small".to_string());
    }
    unsafe {
        dev.gemm_bf16_raw(
            t_i,
            lora_dim,
            dim,
            t_emb_silu.as_bf16_ptr(),
            false,
            w.fc1.as_bf16_ptr(),
            true,
            mod_mid_ptr,
            1.0,
            0.0,
        )?;
    }
    // Seed mod_out with adaln_lora[:, 0..out_dim] so fc2 GEMM accumulates `fc2(mid) + adaln_lora` directly in FP32.
    let copy_bytes_per_frame = out_dim * bf16_b;
    let full_lora_stride = 3 * DIT_DIM;
    if out_chunks == 3 || t_frames == 1 {
        unsafe {
            let rc = tsuki_cuda_memcpy_d2d(
                mod_out_ptr as *mut std::ffi::c_void,
                adaln_lora.as_ptr(),
                t_frames * copy_bytes_per_frame,
            );
            check_rc(rc, "adaln_lora copy_d2d")?;
        }
    } else {
        for tf in 0..t_frames {
            unsafe {
                let dst = mod_out_ptr.add(tf * out_dim) as *mut std::ffi::c_void;
                let src = adaln_lora.as_bf16_ptr().add(tf * full_lora_stride) as *const std::ffi::c_void;
                let rc = tsuki_cuda_memcpy_d2d(dst, src, copy_bytes_per_frame);
                check_rc(rc, "adaln_lora slice copy_d2d")?;
            }
        }
    }
    unsafe {
        dev.gemm_bf16_raw(
            t_i,
            out_dim as i32,
            lora_dim,
            mod_mid_ptr as *const u16,
            false,
            w.fc2.as_bf16_ptr(),
            true,
            mod_out_ptr,
            1.0,
            1.0,
        )
    }
}

fn compute_adaln_mod(
    dev: &CudaDevice,
    t_frames: usize,
    out_chunks: usize,
    t_emb_silu: &GpuBuf,
    adaln_lora: &GpuBuf,
    w: &AdaLnLoraWeights,
    mod_mid: &ArenaSlice<'_>,
    mod_out: &ArenaSlice<'_>,
) -> Result<(), String> {
    let out_dim = out_chunks * DIT_DIM;
    let bf16_b = std::mem::size_of::<Bf16>();
    mod_mid.check_bytes(t_frames * DIT_ADALN_LORA_DIM * bf16_b, "compute_adaln_mod::mod_mid")?;
    mod_out.check_bytes(t_frames * out_dim * bf16_b, "compute_adaln_mod::mod_out")?;
    compute_adaln_mod_ptr(
        dev,
        t_frames,
        out_chunks,
        t_emb_silu,
        adaln_lora,
        w,
        mod_mid.as_bf16_mut_ptr(),
        mod_out.as_bf16_mut_ptr(),
    )
}

fn dit_sdpa_flash_bf16(
    dev: &CudaDevice,
    q_lhd: &ArenaSlice<'_>,
    k_lhd: &ArenaSlice<'_>,
    v_lhd: &ArenaSlice<'_>,
    out_lhd: &ArenaSlice<'_>,
    lse_opt: Option<&ArenaSlice<'_>>,
    lq: usize,
    lk: usize,
) -> Result<(), String> {
    let bf16_b = std::mem::size_of::<Bf16>();
    let q_req = DIT_HEADS * lq * DIT_HEAD_DIM * bf16_b;
    let kv_req = DIT_HEADS * lk * DIT_HEAD_DIM * bf16_b;
    q_lhd.check_bytes(q_req, "dit_sdpa_flash_bf16::q_lhd")?;
    k_lhd.check_bytes(kv_req, "dit_sdpa_flash_bf16::k_lhd")?;
    v_lhd.check_bytes(kv_req, "dit_sdpa_flash_bf16::v_lhd")?;
    out_lhd.check_bytes(q_req, "dit_sdpa_flash_bf16::out_lhd")?;
    let lse_ptr = match lse_opt {
        Some(lse) => {
            lse.check_bytes(DIT_HEADS * lq * std::mem::size_of::<f32>(), "dit_sdpa_flash_bf16::lse")?;
            lse.as_f32_mut_ptr()
        }
        None => std::ptr::null_mut(),
    };
    unsafe {
        dit_sdpa_flash_bf16_raw(
            dev,
            q_lhd.as_bf16_ptr(),
            k_lhd.as_bf16_ptr(),
            v_lhd.as_bf16_ptr(),
            out_lhd.as_bf16_mut_ptr(),
            lse_ptr,
            lq,
            lk,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fa2FwdMode {
    Auto,
    ForceB64,
    ForceB128,
}

fn fa2_fwd_mode() -> Fa2FwdMode {
    static MODE: std::sync::OnceLock<Fa2FwdMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TSUKI_FA2_FWD_MODE") {
        Ok(val) => match val.trim().to_ascii_lowercase().as_str() {
            "b64" | "64" => Fa2FwdMode::ForceB64,
            "b128" | "128" => Fa2FwdMode::ForceB128,
            _ => Fa2FwdMode::Auto,
        },
        Err(_) => Fa2FwdMode::Auto,
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn dit_sdpa_flash_bf16_strided_raw(
    dev: &CudaDevice,
    q_ptr: *const u16,
    k_ptr: *const u16,
    v_ptr: *const u16,
    out_ptr: *mut u16,
    lse_ptr: *mut f32,
    lq: usize,
    lk: usize,
    q_row_stride: i64,
    k_row_stride: i64,
    v_row_stride: i64,
) -> Result<(), String> {
    let scale = 1.0f32 / (DIT_HEAD_DIM as f32).sqrt();
    let variant: i32 = match fa2_fwd_mode() {
        Fa2FwdMode::ForceB64 => 0,
        Fa2FwdMode::ForceB128 => 1,
        Fa2FwdMode::Auto => {
            if lq < 256 || lk < 64 {
                0
            } else {
                match dev.flash_attn_fwd_autotune_query(DIT_HEADS as i32, lq as i32, lk as i32)? {
                    Some(2) => 1,
                    Some(_) => 0,
                    None => {
                        let verbose = dev.profile_is_enabled()
                            || std::env::var_os("TSUKI_FA2_FWD_VERBOSE").is_some()
                            || std::env::var_os("TSUKI_FA2_BWD_VERBOSE").is_some();
                        let sel = dev.flash_attn_fwd_autotune_select_strided(
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            out_ptr,
                            lse_ptr,
                            DIT_HEADS as i32,
                            lq as i32,
                            lk as i32,
                            scale,
                            q_row_stride,
                            k_row_stride,
                            v_row_stride,
                            verbose,
                        )?;
                        if sel == 2 { 1 } else { 0 }
                    }
                }
            }
        }
    };
    let _prof = ProfileScope::enter(ProfileCat::Fa2Fwd);
    if variant == 0 && q_row_stride == 0 && k_row_stride == 0 && v_row_stride == 0 {
        dev.flash_attn_fwd_bf16_d128_raw(
            q_ptr,
            k_ptr,
            v_ptr,
            out_ptr,
            lse_ptr,
            DIT_HEADS as i32,
            lq as i32,
            lk as i32,
            scale,
        )
    } else {
        dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
            q_ptr,
            k_ptr,
            v_ptr,
            out_ptr,
            lse_ptr,
            DIT_HEADS as i32,
            lq as i32,
            lk as i32,
            scale,
            q_row_stride,
            k_row_stride,
            v_row_stride,
            variant,
        )
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn dit_sdpa_flash_bf16_raw(
    dev: &CudaDevice,
    q_ptr: *const u16,
    k_ptr: *const u16,
    v_ptr: *const u16,
    out_ptr: *mut u16,
    lse_ptr: *mut f32,
    lq: usize,
    lk: usize,
) -> Result<(), String> {
    dit_sdpa_flash_bf16_strided_raw(dev, q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr, lq, lk, 0, 0, 0)
}


mod lora_ops;
mod workspace;

use lora_ops::*;
use workspace::*;
pub use workspace::{
    DiTBlockPrefixCache, DiTTrainWorkspace, DiTWorkspace, GradCkptConfig, GradCkptMode,
    ResolvedGradCkpt,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fa2BwdMode {
    Auto,
    Force1Kernel(i32),        // 0=b64q64, 1=b64q32, 2=b128q32
    Force2Kernel(i32, i32),   // (dkv_variant: 0=b64,1=b128,2=b32q64; dq_variant: 0=b64,1=b128)
}

fn fa2_bwd_mode() -> Fa2BwdMode {
    static MODE: std::sync::OnceLock<Fa2BwdMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TSUKI_FA2_BWD_MODE") {
        Ok(val) => match val.trim().to_ascii_lowercase().as_str() {
            "1kernel" | "1" | "fused" | "1k_b64q64" | "b64q64" => Fa2BwdMode::Force1Kernel(0),
            "1k_b64q32" | "b64q32" => Fa2BwdMode::Force1Kernel(1),
            "1k_b128q32" | "b128q32" => Fa2BwdMode::Force1Kernel(2),
            "2kernel" | "2" | "det" | "deterministic" | "2kernel_b64" | "b64" => {
                Fa2BwdMode::Force2Kernel(0, 0)
            }
            "2kernel_b128" | "b128" => Fa2BwdMode::Force2Kernel(1, 1),
            "2kernel_b32q64" | "b32q64" | "b32" => Fa2BwdMode::Force2Kernel(2, 0),
            "b32q64_b128" => Fa2BwdMode::Force2Kernel(2, 1),
            "b64_b128" => Fa2BwdMode::Force2Kernel(0, 1),
            "b128_b64" => Fa2BwdMode::Force2Kernel(1, 0),
            _ => Fa2BwdMode::Auto,
        },
        Err(_) => Fa2BwdMode::Auto,
    })
}

/// Fused FlashAttention-2 backward (native `[L, H, D]` raw pointers, `d_k`/`d_v` written directly as BF16 with zero atomics).
/// Dispatches per-shape CUDA-Event autotuned 1-kernel vs deterministic 2-kernel `(dKV x dQ)` when `dk != null && dv != null`,
/// or deterministic 2-kernel dQ-only path otherwise.
#[allow(clippy::too_many_arguments)]
unsafe fn dit_sdpa_backward_bf16_strided_raw(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    q_ptr: *const u16,
    k_ptr: *const u16,
    v_ptr: *const u16,
    out_ptr: *const u16,
    d_lse_ptr: *const f32,
    d_out_ptr: *const u16,
    d_q_ptr: *mut u16,
    d_k_ptr: *mut u16,
    d_v_ptr: *mut u16,
    seq_q: usize,
    seq_kv: usize,
    v_row_stride: i64,
    dq_row_stride: i64,
    dk_row_stride: i64,
    dv_row_stride: i64,
) -> Result<(), String> {
    let sub = scope.child()?;
    let d_dot_f32 = sub.alloc_f32(DIT_HEADS * seq_q)?;
    let scale = 1.0f32 / (DIT_HEAD_DIM as f32).sqrt();
    let mode_code: u8 = if d_k_ptr.is_null() || d_v_ptr.is_null() {
        match fa2_bwd_mode() {
            Fa2BwdMode::Force2Kernel(_, 1) => 6,
            Fa2BwdMode::Force2Kernel(_, _) | Fa2BwdMode::Force1Kernel(_) => 2,
            Fa2BwdMode::Auto => {
                if seq_q >= 256 && seq_kv >= 64 {
                    match dev.flash_attn_bwd_autotune_query(
                        DIT_HEADS as i32,
                        seq_q as i32,
                        seq_kv as i32,
                    )? {
                        Some(3 | 5 | 6) => 6,
                        _ => 2,
                    }
                } else {
                    2
                }
            }
        }
    } else {
        match fa2_bwd_mode() {
            Fa2BwdMode::Force1Kernel(v) => match v {
                1 => 8,
                2 => 9,
                _ => 1,
            },
            Fa2BwdMode::Force2Kernel(dkv, dq) => match (dkv, dq) {
                (0, 0) => 2,
                (1, 1) => 3,
                (2, 0) => 4,
                (2, 1) => 5,
                (0, 1) => 6,
                (1, 0) => 7,
                _ => 2,
            },
            Fa2BwdMode::Auto => {
                if seq_q < 256 || seq_kv < 64 {
                    2
                } else {
                    match dev.flash_attn_bwd_autotune_query(
                        DIT_HEADS as i32,
                        seq_q as i32,
                        seq_kv as i32,
                    )? {
                        Some(cached) => cached,
                        None => {
                            let probe_scope = sub.child()?;
                            let dq_accum_probe = probe_scope.alloc_f32(seq_q * DIT_DIM)?;
                            let verbose = dev.profile_is_enabled()
                                || std::env::var_os("TSUKI_FA2_BWD_VERBOSE").is_some();
                            dev.flash_attn_bwd_autotune_select_strided(
                                q_ptr,
                                k_ptr,
                                v_ptr,
                                out_ptr,
                                d_out_ptr,
                                d_lse_ptr,
                                d_dot_f32.as_f32_mut_ptr(),
                                dq_accum_probe.as_f32_mut_ptr(),
                                d_q_ptr,
                                d_k_ptr,
                                d_v_ptr,
                                DIT_HEADS as i32,
                                seq_q as i32,
                                seq_kv as i32,
                                scale,
                                v_row_stride,
                                dq_row_stride,
                                dk_row_stride,
                                dv_row_stride,
                                verbose,
                            )?
                        }
                    }
                }
            }
        }
    };
    let all_contig = v_row_stride == 0 && dq_row_stride == 0 && dk_row_stride == 0 && dv_row_stride == 0;
    match mode_code {
        1 | 8 | 9 => {
            let var = match mode_code {
                8 => 1,
                9 => 2,
                _ => 0,
            };
            let dq_accum_f32 = sub.alloc_f32(seq_q * DIT_DIM)?;
            let _prof = ProfileScope::enter(ProfileCat::Fa2Bwd);
            if var == 0 && all_contig {
                dev.flash_attn_bwd_1kernel_bf16_d128_raw(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    d_out_ptr,
                    d_lse_ptr,
                    d_dot_f32.as_f32_mut_ptr(),
                    dq_accum_f32.as_f32_mut_ptr(),
                    d_q_ptr,
                    d_k_ptr,
                    d_v_ptr,
                    DIT_HEADS as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                )
            } else {
                dev.flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    d_out_ptr,
                    d_lse_ptr,
                    d_dot_f32.as_f32_mut_ptr(),
                    dq_accum_f32.as_f32_mut_ptr(),
                    d_q_ptr,
                    d_k_ptr,
                    d_v_ptr,
                    DIT_HEADS as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                    v_row_stride,
                    dq_row_stride,
                    dk_row_stride,
                    dv_row_stride,
                    var,
                )
            }
        }
        3 => {
            let _prof = ProfileScope::enter(ProfileCat::Fa2Bwd);
            if all_contig {
                dev.flash_attn_bwd_b128_bf16_d128_raw(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    d_out_ptr,
                    d_lse_ptr,
                    d_dot_f32.as_f32_mut_ptr(),
                    d_q_ptr,
                    d_k_ptr,
                    d_v_ptr,
                    DIT_HEADS as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                )
            } else {
                dev.flash_attn_bwd_b128_strided_bf16_d128_raw(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    d_out_ptr,
                    d_lse_ptr,
                    d_dot_f32.as_f32_mut_ptr(),
                    d_q_ptr,
                    d_k_ptr,
                    d_v_ptr,
                    DIT_HEADS as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                    v_row_stride,
                    dq_row_stride,
                    dk_row_stride,
                    dv_row_stride,
                )
            }
        }
        4 | 5 | 6 | 7 => {
            let (dkv_var, dq_var) = match mode_code {
                4 => (2, 0),
                5 => (2, 1),
                6 => (0, 1),
                _ => (1, 0),
            };
            let _prof = ProfileScope::enter(ProfileCat::Fa2Bwd);
            dev.flash_attn_bwd_2kernel_strided_bf16_d128_raw(
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                d_out_ptr,
                d_lse_ptr,
                d_dot_f32.as_f32_mut_ptr(),
                d_q_ptr,
                d_k_ptr,
                d_v_ptr,
                DIT_HEADS as i32,
                seq_q as i32,
                seq_kv as i32,
                scale,
                v_row_stride,
                dq_row_stride,
                dk_row_stride,
                dv_row_stride,
                dkv_var,
                dq_var,
            )
        }
        _ => {
            let _prof = ProfileScope::enter(ProfileCat::Fa2Bwd);
            if all_contig {
                dev.flash_attn_bwd_bf16_d128_raw(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    d_out_ptr,
                    d_lse_ptr,
                    d_dot_f32.as_f32_mut_ptr(),
                    d_q_ptr,
                    d_k_ptr,
                    d_v_ptr,
                    DIT_HEADS as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                )
            } else {
                dev.flash_attn_bwd_strided_bf16_d128_raw(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    d_out_ptr,
                    d_lse_ptr,
                    d_dot_f32.as_f32_mut_ptr(),
                    d_q_ptr,
                    d_k_ptr,
                    d_v_ptr,
                    DIT_HEADS as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                    v_row_stride,
                    dq_row_stride,
                    dk_row_stride,
                    dv_row_stride,
                )
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn dit_sdpa_backward_bf16_raw(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    q_ptr: *const u16,
    k_ptr: *const u16,
    v_ptr: *const u16,
    out_ptr: *const u16,
    d_lse_ptr: *const f32,
    d_out_ptr: *const u16,
    d_q_ptr: *mut u16,
    d_k_ptr: *mut u16,
    d_v_ptr: *mut u16,
    seq_q: usize,
    seq_kv: usize,
) -> Result<(), String> {
    dit_sdpa_backward_bf16_strided_raw(
        dev,
        scope,
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        d_lse_ptr,
        d_out_ptr,
        d_q_ptr,
        d_k_ptr,
        d_v_ptr,
        seq_q,
        seq_kv,
        0,
        0,
        0,
        0,
    )
}

#[derive(Clone, Copy)]
enum InitLatentSrc<'a> {
    HostBf16(&'a [Bf16]),
    GpuDevicePtr(*const u16),
}

enum LatentTargetInput<'a> {
    Host {
        latent: &'a [Bf16],
        target: &'a [f32],
    },
    GpuSplitMixRf {
        x0_f32: &'a [f32],
        rng_state0: u64,
        sigma: f32,
    },
}

impl AnimaDiT {
    pub fn load(_dev: &CudaDevice, path: impl AsRef<Path>) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;
        let prefix = if st.tensor("net.x_embedder.proj.1.weight").is_some() {
            "net."
        } else if st.tensor("x_embedder.proj.1.weight").is_some() {
            ""
        } else {
            return Err("Could not find AnimaDiT weights (net.x_embedder.proj.1.weight or x_embedder.proj.1.weight)".to_string());
        };

        let x_embed_w = upload_checked(
            &st,
            &format!("{prefix}x_embedder.proj.1.weight"),
            &[DIT_DIM, DIT_PATCH_IN_DIM],
        )?;
        let t_embed_fc1 = upload_checked(
            &st,
            &format!("{prefix}t_embedder.1.linear_1.weight"),
            &[DIT_DIM, DIT_DIM],
        )?;
        let t_embed_fc2 = upload_checked(
            &st,
            &format!("{prefix}t_embedder.1.linear_2.weight"),
            &[3 * DIT_DIM, DIT_DIM],
        )?;
        let t_embed_norm = upload_checked(
            &st,
            &format!("{prefix}t_embedding_norm.weight"),
            &[DIT_DIM],
        )?;

        let mut blocks = Vec::with_capacity(DIT_NUM_BLOCKS);
        for i in 0..DIT_NUM_BLOCKS {
            let bp = format!("blocks.{i}");
            blocks.push(DiTBlockWeights {
                adaln_sa: load_adaln(&st, prefix, &format!("{bp}.adaln_modulation_self_attn"), 3)?,
                self_attn: load_attn(&st, prefix, &format!("{bp}.self_attn"), DIT_DIM)?,
                adaln_ca: load_adaln(&st, prefix, &format!("{bp}.adaln_modulation_cross_attn"), 3)?,
                cross_attn: load_attn(&st, prefix, &format!("{bp}.cross_attn"), DIT_CTX_DIM)?,
                adaln_mlp: load_adaln(&st, prefix, &format!("{bp}.adaln_modulation_mlp"), 3)?,
                mlp_fc1: upload_checked(
                    &st,
                    &format!("{prefix}{bp}.mlp.layer1.weight"),
                    &[DIT_MLP_DIM, DIT_DIM],
                )?,
                mlp_fc2: upload_checked(
                    &st,
                    &format!("{prefix}{bp}.mlp.layer2.weight"),
                    &[DIT_DIM, DIT_MLP_DIM],
                )?,
            });
        }

        let final_adaln = load_adaln(&st, prefix, "final_layer.adaln_modulation", 2)?;
        let final_linear = upload_checked(
            &st,
            &format!("{prefix}final_layer.linear.weight"),
            &[DIT_PATCH_OUT_DIM, DIT_DIM],
        )?;

        Ok(Self {
            x_embed_w,
            t_embed_fc1,
            t_embed_fc2,
            t_embed_norm,
            blocks,
            final_adaln,
            final_linear,
        })
    }

    /// Execute one DiT transformer block (`blk_idx`) in-place on `ws.d_x` using scoped scratch slices.
    pub fn forward_block_infer(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        blk_idx: usize,
    ) -> Result<(), String> {
        let scope = ws.scratch.scope();
        self.forward_block_with_lora(
            dev,
            &scope,
            blk_idx,
            ws.t_frames,
            ws.l,
            ws.ctx_len,
            ws.tok_per_frame,
            &mut ws.d_x,
            &ws.d_ctx,
            &ws.d_rope_cos,
            &ws.d_rope_sin,
            &ws.d_t_emb_silu,
            &ws.d_adaln_lora,
            LoraEvalSpec::default(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sublayer_sa_fwd(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk: &DiTBlockWeights,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        tok_per_frame: usize,
        d_x: &mut GpuBuf,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        d_rope_cos: &GpuBuf,
        d_rope_sin: &GpuBuf,
        eval_spec: LoraEvalSpec<'_>,
        mut hook: Option<(u16, GpuLayerInputHook<'_>)>,
    ) -> Result<(), String> {
        let sub = scope.child()?;
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let nh_i = DIT_HEADS as i32;
        let hd_i = DIT_HEAD_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;

        let d_mod_mid = sub.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
        let d_mod = sub.alloc_bf16(t_frames * 3 * DIT_DIM)?;
        compute_adaln_mod(
            dev,
            t_frames,
            3,
            d_t_emb_silu,
            d_adaln_lora,
            &blk.adaln_sa,
            &d_mod_mid,
            &d_mod,
        )?;

        let d_norm = sub.alloc_bf16(l * DIT_DIM)?;
        let d_qkv_lhd = sub.alloc_bf16(l * 3 * DIT_DIM)?;
        let d_attn_lhd = sub.alloc_bf16(l * DIT_DIM)?;

        unsafe {
            dev.layernorm_adaln_bf16_raw(
                d_x.as_bf16_ptr(),
                d_mod.as_bf16_ptr(),
                d_norm.as_bf16_mut_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                DIT_EPS,
            )?;
            if let Some((mask, ref mut cb)) = hook {
                let qkv = [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV];
                for &k in &qkv {
                    if mask_has(mask, k) {
                        cb(blk_idx, k, d_norm.as_bf16_ptr(), l, DIT_DIM)?;
                    }
                }
            }
            if let Some(w_qkv_fused) = blk.self_attn.fused_qkv_ptr().filter(|_| base_qkv_fused_enabled()) {
                let stride3 = (3 * DIT_DIM) as i64;
                let y_qkv_ptr = d_qkv_lhd.as_bf16_mut_ptr();
                linear_eval_forward_sa_qkv_fused(
                    dev,
                    &sub,
                    blk_idx,
                    d_norm.as_bf16_ptr(),
                    w_qkv_fused,
                    eval_spec,
                    y_qkv_ptr,
                    l,
                    DIT_DIM,
                    DIT_DIM,
                    None,
                    [None, None, None],
                )?;
                let q_ptr = y_qkv_ptr;
                let k_ptr = y_qkv_ptr.add(DIT_DIM);
                let v_ptr = y_qkv_ptr.add(2 * DIT_DIM);
                dev.dit_qk_norm_rope3d_qk_lhd_strided_bf16_raw(
                    q_ptr as *const u16,
                    blk.self_attn.q_norm.as_bf16_ptr(),
                    q_ptr,
                    k_ptr as *const u16,
                    blk.self_attn.k_norm.as_bf16_ptr(),
                    k_ptr,
                    d_rope_cos.as_f32_ptr(),
                    d_rope_sin.as_f32_ptr(),
                    l_i,
                    nh_i,
                    hd_i,
                    DIT_EPS,
                    stride3,
                    stride3,
                )?;
                dit_sdpa_flash_bf16_strided_raw(
                    dev,
                    q_ptr as *const u16,
                    k_ptr as *const u16,
                    v_ptr as *const u16,
                    d_attn_lhd.as_bf16_mut_ptr(),
                    std::ptr::null_mut(),
                    l,
                    l,
                    stride3,
                    stride3,
                    stride3,
                )?;
            } else {
                let q_ptr = d_qkv_lhd.as_bf16_mut_ptr();
                let k_ptr = q_ptr.add(l * DIT_DIM);
                let v_ptr = q_ptr.add(2 * l * DIT_DIM);
                linear_eval_forward_packed_group(
                    dev,
                    &sub,
                    blk_idx,
                    [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV],
                    LoraTargetKind::MASK_SA_QKV,
                    eval_spec.outer.and_then(|(ls, _)| ls.sa_qkv_packed_down(blk_idx)),
                    eval_spec.overlay.and_then(|(ov, _)| ov.sa_qkv_packed_down(blk_idx)),
                    d_norm.as_bf16_ptr(),
                    [
                        blk.self_attn.q_ptr(),
                        blk.self_attn.k_ptr(),
                        blk.self_attn.v_ptr(),
                    ],
                    eval_spec,
                    [q_ptr, k_ptr, v_ptr],
                    l,
                    DIT_DIM,
                    DIT_DIM,
                    None,
                    [None, None, None],
                )?;

                dev.dit_qk_norm_rope3d_qk_lhd_bf16_raw(
                    q_ptr as *const u16,
                    blk.self_attn.q_norm.as_bf16_ptr(),
                    q_ptr,
                    k_ptr as *const u16,
                    blk.self_attn.k_norm.as_bf16_ptr(),
                    k_ptr,
                    d_rope_cos.as_f32_ptr(),
                    d_rope_sin.as_f32_ptr(),
                    l_i,
                    nh_i,
                    hd_i,
                    DIT_EPS,
                )?;
                dit_sdpa_flash_bf16_raw(
                    dev,
                    q_ptr as *const u16,
                    k_ptr as *const u16,
                    v_ptr as *const u16,
                    d_attn_lhd.as_bf16_mut_ptr(),
                    std::ptr::null_mut(),
                    l,
                    l,
                )?;
            }
        }
        unsafe {
            if let Some((mask, ref mut cb)) = hook {
                if mask_has(mask, LoraTargetKind::SelfOut) {
                    cb(blk_idx, LoraTargetKind::SelfOut, d_attn_lhd.as_bf16_ptr(), l, DIT_DIM)?;
                }
            }
            linear_eval_forward(
                dev,
                &sub,
                blk_idx,
                LoraTargetKind::SelfOut,
                d_attn_lhd.as_bf16_ptr(),
                blk.self_attn.output_proj.as_bf16_ptr(),
                eval_spec,
                d_norm.as_bf16_mut_ptr(),
                l,
                DIT_DIM,
                DIT_DIM,
                None,
            )?;
            dev.gated_residual_add_bf16_raw(
                d_x.as_bf16_mut_ptr(),
                d_norm.as_bf16_ptr(),
                d_mod.as_bf16_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sublayer_ca_fwd(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk: &DiTBlockWeights,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        ctx_len: usize,
        tok_per_frame: usize,
        d_x: &mut GpuBuf,
        d_ctx: &GpuBuf,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        eval_spec: LoraEvalSpec<'_>,
        mut hook: Option<(u16, GpuLayerInputHook<'_>)>,
    ) -> Result<(), String> {
        let sub = scope.child()?;
        let l_i = l as i32;
        let ctx_i = ctx_len as i32;
        let dim_i = DIT_DIM as i32;
        let nh_i = DIT_HEADS as i32;
        let hd_i = DIT_HEAD_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;

        let d_mod_mid = sub.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
        let d_mod = sub.alloc_bf16(t_frames * 3 * DIT_DIM)?;
        compute_adaln_mod(
            dev,
            t_frames,
            3,
            d_t_emb_silu,
            d_adaln_lora,
            &blk.adaln_ca,
            &d_mod_mid,
            &d_mod,
        )?;

        let d_norm = sub.alloc_bf16(l * DIT_DIM)?;
        let d_q_lhd = sub.alloc_bf16(l * DIT_DIM)?;
        let d_attn_lhd = sub.alloc_bf16(l * DIT_DIM)?;
        let d_k_lhd = sub.alloc_bf16(ctx_len * DIT_DIM)?;
        let d_v_lhd = sub.alloc_bf16(ctx_len * DIT_DIM)?;

        unsafe {
            dev.layernorm_adaln_bf16_raw(
                d_x.as_bf16_ptr(),
                d_mod.as_bf16_ptr(),
                d_norm.as_bf16_mut_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                DIT_EPS,
            )?;
            if let Some((mask, ref mut cb)) = hook {
                if mask_has(mask, LoraTargetKind::CrossQ) {
                    cb(blk_idx, LoraTargetKind::CrossQ, d_norm.as_bf16_ptr(), l, DIT_DIM)?;
                }
                let kv = [LoraTargetKind::CrossK, LoraTargetKind::CrossV];
                for &k in &kv {
                    if mask_has(mask, k) {
                        cb(blk_idx, k, d_ctx.as_bf16_ptr(), ctx_len, DIT_CTX_DIM)?;
                    }
                }
            }
            linear_eval_forward(
                dev,
                &sub,
                blk_idx,
                LoraTargetKind::CrossQ,
                d_norm.as_bf16_ptr(),
                blk.cross_attn.q_ptr(),
                eval_spec,
                d_q_lhd.as_bf16_mut_ptr(),
                l,
                DIT_DIM,
                DIT_DIM,
                None,
            )?;
            linear_eval_forward_packed_group(
                dev,
                &sub,
                blk_idx,
                [LoraTargetKind::CrossK, LoraTargetKind::CrossV],
                LoraTargetKind::MASK_CROSS_KV,
                eval_spec.outer.and_then(|(ls, _)| ls.ca_kv_packed_down(blk_idx)),
                eval_spec.overlay.and_then(|(ov, _)| ov.ca_kv_packed_down(blk_idx)),
                d_ctx.as_bf16_ptr(),
                [
                    blk.cross_attn.k_ptr(),
                    blk.cross_attn.v_ptr(),
                ],
                eval_spec,
                [
                    d_k_lhd.as_bf16_mut_ptr(),
                    d_v_lhd.as_bf16_mut_ptr(),
                ],
                ctx_len,
                DIT_CTX_DIM,
                DIT_DIM,
                None,
                [None, None],
            )?;

            dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                d_q_lhd.as_bf16_ptr(),
                blk.cross_attn.q_norm.as_bf16_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                d_q_lhd.as_bf16_mut_ptr(),
                l_i,
                nh_i,
                hd_i,
                DIT_EPS,
            )?;
            dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                d_k_lhd.as_bf16_ptr(),
                blk.cross_attn.k_norm.as_bf16_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                d_k_lhd.as_bf16_mut_ptr(),
                ctx_i,
                nh_i,
                hd_i,
                DIT_EPS,
            )?;
        }
        dit_sdpa_flash_bf16(dev, &d_q_lhd, &d_k_lhd, &d_v_lhd, &d_attn_lhd, None, l, ctx_len)?;
        unsafe {
            if let Some((mask, ref mut cb)) = hook {
                if mask_has(mask, LoraTargetKind::CrossOut) {
                    cb(blk_idx, LoraTargetKind::CrossOut, d_attn_lhd.as_bf16_ptr(), l, DIT_DIM)?;
                }
            }
            linear_eval_forward(
                dev,
                &sub,
                blk_idx,
                LoraTargetKind::CrossOut,
                d_attn_lhd.as_bf16_ptr(),
                blk.cross_attn.output_proj.as_bf16_ptr(),
                eval_spec,
                d_norm.as_bf16_mut_ptr(),
                l,
                DIT_DIM,
                DIT_DIM,
                None,
            )?;
            dev.gated_residual_add_bf16_raw(
                d_x.as_bf16_mut_ptr(),
                d_norm.as_bf16_ptr(),
                d_mod.as_bf16_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sublayer_mlp_fwd(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk: &DiTBlockWeights,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        tok_per_frame: usize,
        d_x: &mut GpuBuf,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        eval_spec: LoraEvalSpec<'_>,
        mut hook: Option<(u16, GpuLayerInputHook<'_>)>,
    ) -> Result<(), String> {
        let sub = scope.child()?;
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;

        let d_mod_mid = sub.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
        let d_mod = sub.alloc_bf16(t_frames * 3 * DIT_DIM)?;
        compute_adaln_mod(
            dev,
            t_frames,
            3,
            d_t_emb_silu,
            d_adaln_lora,
            &blk.adaln_mlp,
            &d_mod_mid,
            &d_mod,
        )?;

        let d_norm = sub.alloc_bf16(l * DIT_DIM)?;
        let d_hid = sub.alloc_bf16(l * DIT_MLP_DIM)?;
        unsafe {
            dev.layernorm_adaln_bf16_raw(
                d_x.as_bf16_ptr(),
                d_mod.as_bf16_ptr(),
                d_norm.as_bf16_mut_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                DIT_EPS,
            )?;
            if let Some((mask, ref mut cb)) = hook {
                if mask_has(mask, LoraTargetKind::MlpLayer1) {
                    cb(blk_idx, LoraTargetKind::MlpLayer1, d_norm.as_bf16_ptr(), l, DIT_DIM)?;
                }
            }
            linear_eval_forward(
                dev,
                &sub,
                blk_idx,
                LoraTargetKind::MlpLayer1,
                d_norm.as_bf16_ptr(),
                blk.mlp_fc1.as_bf16_ptr(),
                eval_spec,
                d_hid.as_bf16_mut_ptr(),
                l,
                DIT_DIM,
                DIT_MLP_DIM,
                None,
            )?;
            dev.gelu_bf16_raw(d_hid.as_bf16_ptr(), d_hid.as_bf16_mut_ptr(), l * DIT_MLP_DIM)?;
            if let Some((mask, ref mut cb)) = hook {
                if mask_has(mask, LoraTargetKind::MlpLayer2) {
                    cb(blk_idx, LoraTargetKind::MlpLayer2, d_hid.as_bf16_ptr(), l, DIT_MLP_DIM)?;
                }
            }
            linear_eval_forward(
                dev,
                &sub,
                blk_idx,
                LoraTargetKind::MlpLayer2,
                d_hid.as_bf16_ptr(),
                blk.mlp_fc2.as_bf16_ptr(),
                eval_spec,
                d_norm.as_bf16_mut_ptr(),
                l,
                DIT_MLP_DIM,
                DIT_DIM,
                None,
            )?;
            dev.gated_residual_add_bf16_raw(
                d_x.as_bf16_mut_ptr(),
                d_norm.as_bf16_ptr(),
                d_mod.as_bf16_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_block_with_lora(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        ctx_len: usize,
        tok_per_frame: usize,
        d_x: &mut GpuBuf,
        d_ctx: &GpuBuf,
        d_rope_cos: &GpuBuf,
        d_rope_sin: &GpuBuf,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        eval_spec: LoraEvalSpec<'_>,
        mut hook: Option<(u16, GpuLayerInputHook<'_>)>,
    ) -> Result<(), String> {
        let blk = self
            .blocks
            .get(blk_idx)
            .ok_or_else(|| format!("Invalid DiT block index {blk_idx}"))?;
        let hook_sa = match hook {
            Some((mask, ref mut cb)) => Some((mask, *cb as GpuLayerInputHook<'_>)),
            None => None,
        };
        self.run_sublayer_sa_fwd(
            dev,
            scope,
            blk,
            blk_idx,
            t_frames,
            l,
            tok_per_frame,
            d_x,
            d_t_emb_silu,
            d_adaln_lora,
            d_rope_cos,
            d_rope_sin,
            eval_spec,
            hook_sa,
        )?;
        let hook_ca = match hook {
            Some((mask, ref mut cb)) => Some((mask, *cb as GpuLayerInputHook<'_>)),
            None => None,
        };
        self.run_sublayer_ca_fwd(
            dev,
            scope,
            blk,
            blk_idx,
            t_frames,
            l,
            ctx_len,
            tok_per_frame,
            d_x,
            d_ctx,
            d_t_emb_silu,
            d_adaln_lora,
            eval_spec,
            hook_ca,
        )?;
        self.run_sublayer_mlp_fwd(
            dev,
            scope,
            blk,
            blk_idx,
            t_frames,
            l,
            tok_per_frame,
            d_x,
            d_t_emb_silu,
            d_adaln_lora,
            eval_spec,
            hook,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn init_tokens_and_timestep(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        t_frames: usize,
        h: usize,
        w: usize,
        l: usize,
        expected_lat: usize,
        latent_src: InitLatentSrc<'_>,
        timesteps: &[f32],
        d_x: &mut GpuBuf,
        d_t_emb_silu: &mut GpuBuf,
        d_adaln_lora: &mut GpuBuf,
    ) -> Result<(), String> {
        let _prof = ProfileScope::enter(ProfileCat::Other);
        let sub = scope.child()?;
        let t_raw_host = build_timesteps_bf16(timesteps, DIT_DIM);
        let _d_lat_host_buf;
        let d_lat_ptr = match latent_src {
            InitLatentSrc::HostBf16(latent) => {
                let mut d_lat = sub.alloc_bf16(expected_lat)?;
                d_lat.copy_from_bf16(latent)?;
                let ptr = d_lat.as_bf16_ptr();
                _d_lat_host_buf = Some(d_lat);
                ptr
            }
            InitLatentSrc::GpuDevicePtr(ptr) => {
                _d_lat_host_buf = None;
                ptr
            }
        };
        let d_patches = sub.alloc_bf16(l * DIT_PATCH_IN_DIM)?;
        let mut d_t_raw = sub.alloc_bf16(t_frames * DIT_DIM)?;
        let d_t_mid = sub.alloc_bf16(t_frames * DIT_DIM)?;

        d_t_raw.copy_from_bf16(&t_raw_host)?;

        unsafe {
            dev.dit_patchify_bf16_raw(
                d_lat_ptr,
                d_patches.as_bf16_mut_ptr(),
                t_frames as i32,
                h as i32,
                w as i32,
            )?;
            dev.gemm_bf16_raw(
                l as i32,
                DIT_DIM as i32,
                DIT_PATCH_IN_DIM as i32,
                d_patches.as_bf16_ptr(),
                false,
                self.x_embed_w.as_bf16_ptr(),
                true,
                d_x.as_bf16_mut_ptr(),
                1.0,
                0.0,
            )?;
            dev.gemm_bf16_raw(
                t_frames as i32,
                DIT_DIM as i32,
                DIT_DIM as i32,
                d_t_raw.as_bf16_ptr(),
                false,
                self.t_embed_fc1.as_bf16_ptr(),
                true,
                d_t_mid.as_bf16_mut_ptr(),
                1.0,
                0.0,
            )?;
            dev.silu_bf16_raw(d_t_mid.as_bf16_ptr(), d_t_mid.as_bf16_mut_ptr(), t_frames * DIT_DIM)?;
            dev.gemm_bf16_raw(
                t_frames as i32,
                (3 * DIT_DIM) as i32,
                DIT_DIM as i32,
                d_t_mid.as_bf16_ptr(),
                false,
                self.t_embed_fc2.as_bf16_ptr(),
                true,
                d_adaln_lora.as_bf16_mut_ptr(),
                1.0,
                0.0,
            )?;
            dev.rmsnorm_bf16_raw(
                d_t_raw.as_bf16_ptr(),
                self.t_embed_norm.as_bf16_ptr(),
                d_t_emb_silu.as_bf16_mut_ptr(),
                t_frames as i32,
                DIT_DIM as i32,
                DIT_EPS,
            )?;
            dev.silu_bf16_raw(
                d_t_emb_silu.as_bf16_ptr(),
                d_t_emb_silu.as_bf16_mut_ptr(),
                t_frames * DIT_DIM,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_final_layer_fwd(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        t_frames: usize,
        h: usize,
        w: usize,
        l: usize,
        tok_per_frame: usize,
        d_x: &GpuBuf,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        d_out_ncthw: &mut GpuBuf,
    ) -> Result<(), String> {
        let _prof = ProfileScope::enter(ProfileCat::Other);
        let sub = scope.child()?;
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod2_stride = (2 * DIT_DIM) as i32;

        let d_mod_mid = sub.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
        let d_mod = sub.alloc_bf16(t_frames * 2 * DIT_DIM)?;
        compute_adaln_mod(
            dev,
            t_frames,
            2,
            d_t_emb_silu,
            d_adaln_lora,
            &self.final_adaln,
            &d_mod_mid,
            &d_mod,
        )?;

        let d_norm = sub.alloc_bf16(l * DIT_DIM)?;
        let d_tokens = sub.alloc_bf16(l * DIT_PATCH_OUT_DIM)?;
        unsafe {
            dev.layernorm_adaln_bf16_raw(
                d_x.as_bf16_ptr(),
                d_mod.as_bf16_ptr(),
                d_norm.as_bf16_mut_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod2_stride,
                DIT_EPS,
            )?;
            dev.gemm_bf16_raw(
                l_i,
                DIT_PATCH_OUT_DIM as i32,
                dim_i,
                d_norm.as_bf16_ptr(),
                false,
                self.final_linear.as_bf16_ptr(),
                true,
                d_tokens.as_bf16_mut_ptr(),
                1.0,
                0.0,
            )?;
            dev.dit_unpatchify_bf16_raw(
                d_tokens.as_bf16_ptr(),
                d_out_ncthw.as_bf16_mut_ptr(),
                t_frames as i32,
                h as i32,
                w as i32,
            )?;
        }
        Ok(())
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Run single-sample Anima DiT forward pass reusing an existing `DiTWorkspace` (zero `cudaMalloc`, cached 3D RoPE).
    pub fn forward_with_workspace(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
    ) -> Result<Vec<Bf16>, String> {
        self.forward_with_lora(dev, ws, latent, timesteps, context, LoraEvalSpec::default())
    }

    fn forward_infer_core(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        eval_spec: LoraEvalSpec<'_>,
        capture_blocks: Option<&[usize]>,
        mut capture_block_inputs: Option<&mut BTreeMap<usize, Vec<Bf16>>>,
        mut hook: Option<(u16, GpuLayerInputHook<'_>)>,
    ) -> Result<Vec<Bf16>, String> {
        let t_frames = ws.t_frames;
        let h = ws.h;
        let w = ws.w;
        let ctx_len = ws.ctx_len;
        let l = ws.l;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;
        if latent.len() != expected_lat {
            return Err(format!(
                "AnimaDiT::forward_with_lora latent len {} != {expected_lat}",
                latent.len()
            ));
        }
        if timesteps.len() != t_frames {
            return Err(format!(
                "AnimaDiT::forward_with_lora timesteps len {} != T {t_frames}",
                timesteps.len()
            ));
        }
        if context.len() != ctx_len * DIT_CTX_DIM {
            return Err(format!(
                "AnimaDiT::forward_with_lora context len {} != {} * {DIT_CTX_DIM}",
                context.len(),
                ctx_len
            ));
        }
        eval_spec.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;
        let max_req = eval_spec.max_active_rank();
        if max_req > ws.max_lora_rank {
            return Err(format!(
                "LoraEvalSpec active rank {} exceeds DiTWorkspace max_lora_rank {} (use DiTWorkspace::new_with_max_lora_rank)",
                max_req, ws.max_lora_rank
            ));
        }

        ws.scratch.reset();
        ws.d_ctx.copy_from_bf16(context)?;

        {
            let scope = ws.scratch.scope();
            self.init_tokens_and_timestep(
                dev,
                &scope,
                t_frames,
                h,
                w,
                l,
                expected_lat,
                InitLatentSrc::HostBf16(latent),
                timesteps,
                &mut ws.d_x,
                &mut ws.d_t_emb_silu,
                &mut ws.d_adaln_lora,
            )?;

            for blk_idx in 0..self.blocks.len() {
                if let Some(ref mut captured) = capture_block_inputs {
                    if capture_blocks.map_or(true, |bs| bs.contains(&blk_idx)) {
                        dev.sync()?;
                        captured.insert(blk_idx, ws.d_x.copy_to_bf16(l * DIT_DIM)?);
                    }
                }
                let blk_hook = match hook {
                    Some((mask, ref mut cb)) => Some((mask, *cb as GpuLayerInputHook<'_>)),
                    None => None,
                };
                self.forward_block_with_lora(
                    dev,
                    &scope,
                    blk_idx,
                    t_frames,
                    l,
                    ctx_len,
                    ws.tok_per_frame,
                    &mut ws.d_x,
                    &ws.d_ctx,
                    &ws.d_rope_cos,
                    &ws.d_rope_sin,
                    &ws.d_t_emb_silu,
                    &ws.d_adaln_lora,
                    eval_spec,
                    blk_hook,
                )?;
            }

            self.run_final_layer_fwd(
                dev,
                &scope,
                t_frames,
                h,
                w,
                l,
                ws.tok_per_frame,
                &ws.d_x,
                &ws.d_t_emb_silu,
                &ws.d_adaln_lora,
                &mut ws.d_out_ncthw,
            )?;
        }

        dev.sync()?;
        ws.d_out_ncthw.copy_to_bf16(expected_lat)
    }

    pub fn forward_with_lora(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        eval_spec: LoraEvalSpec<'_>,
    ) -> Result<Vec<Bf16>, String> {
        self.forward_infer_core(dev, ws, latent, timesteps, context, eval_spec, None, None, None)
    }

    pub fn forward_capture_layer_inputs_gpu<F>(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        eval_spec: LoraEvalSpec<'_>,
        target_kinds: &[LoraTargetKind],
        mut on_input: F,
    ) -> Result<Vec<Bf16>, String>
    where
        F: FnMut(usize, LoraTargetKind, *const u16, usize, usize) -> Result<(), String>,
    {
        let mask = kind_mask(target_kinds);
        let mut cb = |blk_idx: usize, kind: LoraTargetKind, ptr_bf16: *const u16, rows: usize, cols: usize| {
            on_input(blk_idx, kind, ptr_bf16, rows, cols)
        };
        let hook_opt = if mask == 0 {
            None
        } else {
            Some((mask, &mut cb as GpuLayerInputHook<'_>))
        };
        self.forward_infer_core(dev, ws, latent, timesteps, context, eval_spec, None, None, hook_opt)
    }

    pub fn forward_capture_layer_inputs<F>(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        eval_spec: LoraEvalSpec<'_>,
        target_kinds: &[LoraTargetKind],
        mut on_input: F,
    ) -> Result<Vec<Bf16>, String>
    where
        F: FnMut(usize, LoraTargetKind, &[f32], usize, usize) -> Result<(), String>,
    {
        let mut d_tmp: Option<GpuBuf> = None;
        self.forward_capture_layer_inputs_gpu(
            dev,
            ws,
            latent,
            timesteps,
            context,
            eval_spec,
            target_kinds,
            |blk_idx, kind, ptr_bf16, rows, cols| {
                let elems = rows * cols;
                let need = d_tmp.as_ref().map(|b| b.len_bytes() < elems * 4).unwrap_or(true);
                if need {
                    d_tmp = Some(GpuBuf::alloc_f32(elems.max(1))?);
                }
                let buf = d_tmp.as_mut().expect("allocated scratch");
                unsafe { dev.bf16_to_f32_raw(ptr_bf16, buf.as_f32_mut_ptr(), elems)? };
                let host = buf.copy_to_f32(elems)?;
                on_input(blk_idx, kind, &host, rows, cols)
            },
        )
    }

    pub fn forward_capture_block_inputs(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        outer_lora: Option<&LoraSet>,
        capture_blocks: Option<&[usize]>,
    ) -> Result<DiTBlockPrefixCache, String> {
        if let Some(bs) = capture_blocks {
            for &idx in bs {
                if idx >= self.blocks.len() {
                    return Err(format!(
                        "forward_capture_block_inputs: capture block index {idx} >= {}",
                        self.blocks.len()
                    ));
                }
            }
        }
        let mut block_inputs_bf16 = BTreeMap::new();
        let eval_spec = LoraEvalSpec {
            outer: outer_lora.map(|l| (l, 1.0)),
            ..Default::default()
        };
        let base_velocity_bf16 = self.forward_infer_core(
            dev,
            ws,
            latent,
            timesteps,
            context,
            eval_spec,
            capture_blocks,
            Some(&mut block_inputs_bf16),
            None,
        )?;
        let t_emb_silu_bf16 = ws.d_t_emb_silu.copy_to_bf16(ws.t_frames * DIT_DIM)?;
        let adaln_lora_bf16 = ws.d_adaln_lora.copy_to_bf16(ws.t_frames * 3 * DIT_DIM)?;
        Ok(DiTBlockPrefixCache {
            t_frames: ws.t_frames,
            h: ws.h,
            w: ws.w,
            ctx_len: ws.ctx_len,
            block_inputs_bf16,
            t_emb_silu_bf16,
            adaln_lora_bf16,
            context_bf16: context.to_vec(),
            base_velocity_bf16,
        })
    }

    pub fn forward_from_block(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTWorkspace,
        cache: &DiTBlockPrefixCache,
        start_block: usize,
        eval_spec: LoraEvalSpec<'_>,
    ) -> Result<Vec<Bf16>, String> {
        if cache.t_frames != ws.t_frames
            || cache.h != ws.h
            || cache.w != ws.w
            || cache.ctx_len != ws.ctx_len
        {
            return Err("forward_from_block: cache geometry mismatch with DiTWorkspace".to_string());
        }
        let Some(start_input_bf16) = cache.block_inputs_bf16.get(&start_block) else {
            return Err(format!(
                "forward_from_block: start_block {start_block} was not captured in prefix cache"
            ));
        };
        eval_spec.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;
        let max_req = eval_spec.max_active_rank();
        if max_req > ws.max_lora_rank {
            return Err(format!(
                "LoraEvalSpec active rank {} exceeds DiTWorkspace max_lora_rank {}",
                max_req, ws.max_lora_rank
            ));
        }

        let expected_lat = DIT_IN_CHANNELS * ws.t_frames * ws.h * ws.w;
        ws.scratch.reset();
        ws.d_ctx.copy_from_bf16(&cache.context_bf16)?;
        ws.d_t_emb_silu.copy_from_bf16(&cache.t_emb_silu_bf16)?;
        ws.d_adaln_lora.copy_from_bf16(&cache.adaln_lora_bf16)?;
        ws.d_x.copy_from_bf16(start_input_bf16)?;

        {
            let scope = ws.scratch.scope();
            for blk_idx in start_block..self.blocks.len() {
                self.forward_block_with_lora(
                    dev,
                    &scope,
                    blk_idx,
                    ws.t_frames,
                    ws.l,
                    ws.ctx_len,
                    ws.tok_per_frame,
                    &mut ws.d_x,
                    &ws.d_ctx,
                    &ws.d_rope_cos,
                    &ws.d_rope_sin,
                    &ws.d_t_emb_silu,
                    &ws.d_adaln_lora,
                    eval_spec,
                    None,
                )?;
            }
            self.run_final_layer_fwd(
                dev,
                &scope,
                ws.t_frames,
                ws.h,
                ws.w,
                ws.l,
                ws.tok_per_frame,
                &ws.d_x,
                &ws.d_t_emb_silu,
                &ws.d_adaln_lora,
                &mut ws.d_out_ncthw,
            )?;
        }
        dev.sync()?;
        ws.d_out_ncthw.copy_to_bf16(expected_lat)
    }

    /// Runs checkpointed forward + exact MSE loss + backward pass, accumulating FP32 gradients into `lora`.
    pub fn forward_train_and_backward(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTTrainWorkspace,
        lora: &mut LoraSet,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        target: &[f32],
    ) -> Result<f32, String> {
        self.forward_train_and_backward_masked(
            dev,
            ws,
            lora,
            LoraTargetKind::MASK_ALL,
            None,
            1.0,
            latent,
            timesteps,
            context,
            target,
        )
    }

    /// Masked & scaled checkpointed forward + exact MSE backward pass:
    /// - Accumulates `grad_scale`-scaled FP32 gradients ONLY for layers in `trainable_mask` (zero grad GEMM overhead on frozen layers).
    /// - Optionally applies a disjoint frozen outer `LoraOverlay` (e.g., Phase A Attention LoRA active during Phase B-Refine).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train_and_backward_masked(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTTrainWorkspace,
        lora: &mut LoraSet,
        trainable_mask: u16,
        frozen_outer: Option<(&LoraOverlay, f32)>,
        grad_scale: f32,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        target: &[f32],
    ) -> Result<f32, String> {
        if trainable_mask == 0 {
            return Err("forward_train_and_backward_masked: trainable_mask is zero".to_string());
        }
        if !grad_scale.is_finite() || grad_scale < 0.0 {
            return Err(format!(
                "forward_train_and_backward_masked: invalid grad_scale {grad_scale}"
            ));
        }
        lora.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;
        let mut active_rank = lora.rank;
        if let Some((ov, ov_scale)) = frozen_outer {
            if !ov_scale.is_finite() {
                return Err(format!(
                    "forward_train_and_backward_masked: non-finite frozen_outer scale {ov_scale}"
                ));
            }
            ov.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;
            for &(blk_idx, kind) in ov.pairs.keys() {
                if mask_has(trainable_mask, kind) {
                    return Err(format!(
                        "forward_train_and_backward_masked: frozen_outer pair ({blk_idx}, {kind:?}) overlaps trainable_mask"
                    ));
                }
            }
            if ov_scale != 0.0 {
                active_rank = active_rank.max(ov.max_rank);
            }
        }
        if active_rank > ws.max_rank {
            return Err(format!(
                "Active rank {active_rank} exceeds DiTTrainWorkspace max_rank {}",
                ws.max_rank
            ));
        }
        let mut mode = TrainOrEvalMode::Train {
            trainable: lora,
            trainable_mask,
            frozen_outer,
            grad_scale,
        };
        self.forward_checkpointed_backward_core(
            dev,
            ws,
            &mut mode,
            LatentTargetInput::Host { latent, target },
            timesteps,
            context,
        )
    }

    /// Masked & scaled checkpointed forward + exact MSE backward generating RF `xt` and `v_target` on GPU
    /// directly from clean `x0_f32` via counter-based `SplitMix64`, eliminating host Box-Muller & BF16 alloc/H2D.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_train_and_backward_masked_rf_gpu(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTTrainWorkspace,
        lora: &mut LoraSet,
        trainable_mask: u16,
        frozen_outer: Option<(&LoraOverlay, f32)>,
        grad_scale: f32,
        x0_f32: &[f32],
        rng_state0: u64,
        sigma: f32,
        context: &[Bf16],
    ) -> Result<f32, String> {
        if trainable_mask == 0 {
            return Err("forward_train_and_backward_masked_rf_gpu: trainable_mask is zero".to_string());
        }
        if !grad_scale.is_finite() || grad_scale < 0.0 {
            return Err(format!(
                "forward_train_and_backward_masked_rf_gpu: invalid grad_scale {grad_scale}"
            ));
        }
        if ws.t_frames != 1 {
            return Err(format!(
                "forward_train_and_backward_masked_rf_gpu: requires t_frames == 1, got {}",
                ws.t_frames
            ));
        }
        lora.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;
        let mut active_rank = lora.rank;
        if let Some((ov, ov_scale)) = frozen_outer {
            if !ov_scale.is_finite() {
                return Err(format!(
                    "forward_train_and_backward_masked_rf_gpu: non-finite frozen_outer scale {ov_scale}"
                ));
            }
            ov.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;
            for &(blk_idx, kind) in ov.pairs.keys() {
                if mask_has(trainable_mask, kind) {
                    return Err(format!(
                        "forward_train_and_backward_masked_rf_gpu: frozen_outer pair ({blk_idx}, {kind:?}) overlaps trainable_mask"
                    ));
                }
            }
            if ov_scale != 0.0 {
                active_rank = active_rank.max(ov.max_rank);
            }
        }
        if active_rank > ws.max_rank {
            return Err(format!(
                "Active rank {active_rank} exceeds DiTTrainWorkspace max_rank {}",
                ws.max_rank
            ));
        }
        let mut mode = TrainOrEvalMode::Train {
            trainable: lora,
            trainable_mask,
            frozen_outer,
            grad_scale,
        };
        let timesteps = [sigma];
        self.forward_checkpointed_backward_core(
            dev,
            ws,
            &mut mode,
            LatentTargetInput::GpuSplitMixRf {
                x0_f32,
                rng_state0,
                sigma,
            },
            &timesteps,
            context,
        )
    }

    /// Runs frozen-weight checkpointed forward + exact MSE backward, streaming `(G, R)` into `accumulators`
    /// with block-local Gauss-Newton scalar curvature scaling `s1` on `MlpLayer1`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_woodbury_exact_backward(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTTrainWorkspace,
        eval_spec: LoraEvalSpec<'_>,
        latent: &[Bf16],
        timesteps: &[f32],
        context: &[Bf16],
        target: &[f32],
        sample_weight: f32,
        accumulators: &mut BTreeMap<(usize, LoraTargetKind), WoodburyTargetStats>,
    ) -> Result<f32, String> {
        eval_spec.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;
        let active_rank = eval_spec.max_active_rank();
        if active_rank > ws.max_rank {
            return Err(format!(
                "LoraEvalSpec active rank {active_rank} exceeds DiTTrainWorkspace max_rank {}",
                ws.max_rank
            ));
        }
        if !sample_weight.is_finite() || sample_weight < 0.0 {
            return Err(format!(
                "forward_woodbury_exact_backward: invalid sample_weight {sample_weight}"
            ));
        }
        let max_k = ws.max_sketch_k;
        for (&(key_blk, key_kind), acc) in accumulators.iter() {
            if key_blk != acc.block_idx || key_kind != acc.kind {
                return Err(format!(
                    "Woodbury accumulator map key ({key_blk}, {key_kind:?}) != acc ({}, {:?})",
                    acc.block_idx, acc.kind
                ));
            }
            acc.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, max_k)?;
        }
        let expected_lat = DIT_IN_CHANNELS * ws.t_frames * ws.h * ws.w;
        let mut mode = TrainOrEvalMode::Woodbury {
            eval_spec,
            accumulators,
            sample_weight,
            expected_lat,
        };
        self.forward_checkpointed_backward_core(
            dev,
            ws,
            &mut mode,
            LatentTargetInput::Host { latent, target },
            timesteps,
            context,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sublayer_sa_fwd_to_raw(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        tok_per_frame: usize,
        d_x0_ptr: *const u16,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        d_rope_cos_ptr: *const f32,
        d_rope_sin_ptr: *const f32,
        mode: &mut TrainOrEvalMode<'_>,
        d_tmp_out_ptr: *mut u16,
        d_mod_sa_ptr: *mut u16,
        d_norm_sa_ptr: *mut u16,
        d_sa_qkv_lhd_ptr: *mut u16,
        d_sa_q_norm_ptr: *mut u16,
        d_sa_k_norm_ptr: *mut u16,
        d_sa_attn_lhd_ptr: *mut u16,
        d_sa_lse_ptr: *mut f32,
        d_x1_ptr: *mut u16,
        skip_initial_ln: bool,
        next_ca_ln: Option<(*const u16, *mut u16)>,
        h_cache: BlockHCachePtrs,
    ) -> Result<(), String> {
        let blk = &self.blocks[blk_idx];
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;
        let nh_i = DIT_HEADS as i32;
        let hd_i = DIT_HEAD_DIM as i32;

        let sa_tmp = scope.child()?;
        if !skip_initial_ln {
            let d_mod_mid = sa_tmp.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
            compute_adaln_mod_ptr(
                dev,
                t_frames,
                3,
                d_t_emb_silu,
                d_adaln_lora,
                &blk.adaln_sa,
                d_mod_mid.as_bf16_mut_ptr(),
                d_mod_sa_ptr,
            )?;
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            dev.layernorm_adaln_bf16_raw(
                d_x0_ptr,
                d_mod_sa_ptr as *const u16,
                d_norm_sa_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                DIT_EPS,
            )?;
        }
        if let Some(w_qkv_fused) = blk.self_attn.fused_qkv_ptr().filter(|_| base_qkv_fused_enabled()) {
            let stride3 = (3 * DIT_DIM) as i64;
            fwd_sa_qkv_fused_mode(
                dev,
                &sa_tmp,
                blk_idx,
                d_norm_sa_ptr,
                w_qkv_fused,
                mode,
                d_sa_qkv_lhd_ptr,
                l,
                DIT_DIM,
                DIT_DIM,
                h_cache.sa_qkv,
                [
                    h_cache.single_ptr(LoraTargetKind::SelfQ),
                    h_cache.single_ptr(LoraTargetKind::SelfK),
                    h_cache.single_ptr(LoraTargetKind::SelfV),
                ],
            )?;
            let q_ptr = d_sa_qkv_lhd_ptr as *const u16;
            let k_ptr = d_sa_qkv_lhd_ptr.add(DIT_DIM) as *const u16;
            let v_ptr = d_sa_qkv_lhd_ptr.add(2 * DIT_DIM) as *const u16;
            {
                let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
                dev.dit_qk_norm_rope3d_qk_lhd_strided_bf16_raw(
                    q_ptr,
                    blk.self_attn.q_norm.as_bf16_ptr(),
                    d_sa_q_norm_ptr,
                    k_ptr,
                    blk.self_attn.k_norm.as_bf16_ptr(),
                    d_sa_k_norm_ptr,
                    d_rope_cos_ptr,
                    d_rope_sin_ptr,
                    l_i,
                    nh_i,
                    hd_i,
                    DIT_EPS,
                    stride3,
                    0,
                )?;
            }
            dit_sdpa_flash_bf16_strided_raw(
                dev,
                d_sa_q_norm_ptr,
                d_sa_k_norm_ptr,
                v_ptr,
                d_sa_attn_lhd_ptr,
                d_sa_lse_ptr,
                l,
                l,
                0,
                0,
                stride3,
            )?;
        } else {
            let d_sa_q_lhd_ptr = d_sa_qkv_lhd_ptr;
            let d_sa_k_lhd_ptr = d_sa_qkv_lhd_ptr.add(l * DIT_DIM);
            let d_sa_v_lhd_ptr = d_sa_qkv_lhd_ptr.add(2 * l * DIT_DIM);
            fwd_packed_group_mode(
                dev,
                &sa_tmp,
                blk_idx,
                [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV],
                LoraTargetKind::MASK_SA_QKV,
                true,
                d_norm_sa_ptr,
                [
                    blk.self_attn.q_ptr(),
                    blk.self_attn.k_ptr(),
                    blk.self_attn.v_ptr(),
                ],
                mode,
                [d_sa_q_lhd_ptr, d_sa_k_lhd_ptr, d_sa_v_lhd_ptr],
                l,
                DIT_DIM,
                DIT_DIM,
                h_cache.sa_qkv,
                [
                    h_cache.single_ptr(LoraTargetKind::SelfQ),
                    h_cache.single_ptr(LoraTargetKind::SelfK),
                    h_cache.single_ptr(LoraTargetKind::SelfV),
                ],
            )?;
            {
                let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
                dev.dit_qk_norm_rope3d_qk_lhd_bf16_raw(
                    d_sa_q_lhd_ptr,
                    blk.self_attn.q_norm.as_bf16_ptr(),
                    d_sa_q_norm_ptr,
                    d_sa_k_lhd_ptr,
                    blk.self_attn.k_norm.as_bf16_ptr(),
                    d_sa_k_norm_ptr,
                    d_rope_cos_ptr,
                    d_rope_sin_ptr,
                    l_i,
                    nh_i,
                    hd_i,
                    DIT_EPS,
                )?;
            }
            dit_sdpa_flash_bf16_raw(
                dev,
                d_sa_q_norm_ptr,
                d_sa_k_norm_ptr,
                d_sa_v_lhd_ptr,
                d_sa_attn_lhd_ptr,
                d_sa_lse_ptr,
                l,
                l,
            )?;
        }
        fwd_linear_mode(
            dev,
            &sa_tmp,
            blk_idx,
            LoraTargetKind::SelfOut,
            d_sa_attn_lhd_ptr,
            blk.self_attn.output_proj.as_bf16_ptr(),
            mode,
            d_tmp_out_ptr,
            l,
            DIT_DIM,
            DIT_DIM,
            h_cache.single_ptr(LoraTargetKind::SelfOut),
        )?;
        if let Some((d_mod_ca_ptr, d_norm_ca_ptr)) = next_ca_ln {
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            dev.gated_residual_add_layernorm_adaln_bf16_raw(
                d_x0_ptr,
                d_tmp_out_ptr,
                d_mod_sa_ptr as *const u16,
                d_mod_ca_ptr,
                d_x1_ptr,
                d_norm_ca_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
                mod3_stride,
                DIT_EPS,
            )
        } else {
            let _prof = ProfileScope::enter(ProfileCat::GatedElem);
            dev.gated_residual_add_out_bf16_raw(
                d_x0_ptr,
                d_tmp_out_ptr,
                d_mod_sa_ptr as *const u16,
                d_x1_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sublayer_ca_fwd_to_raw(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        ctx_len: usize,
        tok_per_frame: usize,
        d_x1_ptr: *const u16,
        d_ctx_ptr: *const u16,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        mode: &mut TrainOrEvalMode<'_>,
        d_tmp_out_ptr: *mut u16,
        d_mod_ca_ptr: *mut u16,
        d_norm_ca_ptr: *mut u16,
        d_ca_q_lhd_ptr: *mut u16,
        d_ca_k_lhd_ptr: *mut u16,
        d_ca_q_norm_ptr: *mut u16,
        d_ca_k_norm_ptr: *mut u16,
        d_ca_v_lhd_ptr: *mut u16,
        d_ca_attn_lhd_ptr: *mut u16,
        d_ca_lse_ptr: *mut f32,
        d_x2_ptr: *mut u16,
        skip_initial_ln: bool,
        next_mlp_ln: Option<(*const u16, *mut u16)>,
        h_cache: BlockHCachePtrs,
    ) -> Result<(), String> {
        let blk = &self.blocks[blk_idx];
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;
        let nh_i = DIT_HEADS as i32;
        let hd_i = DIT_HEAD_DIM as i32;
        let ctx_i = ctx_len as i32;

        let ca_tmp = scope.child()?;
        if !skip_initial_ln {
            let d_mod_mid = ca_tmp.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
            compute_adaln_mod_ptr(
                dev,
                t_frames,
                3,
                d_t_emb_silu,
                d_adaln_lora,
                &blk.adaln_ca,
                d_mod_mid.as_bf16_mut_ptr(),
                d_mod_ca_ptr,
            )?;
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            dev.layernorm_adaln_bf16_raw(
                d_x1_ptr,
                d_mod_ca_ptr as *const u16,
                d_norm_ca_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                DIT_EPS,
            )?;
        }
        fwd_linear_mode(
            dev,
            &ca_tmp,
            blk_idx,
            LoraTargetKind::CrossQ,
            d_norm_ca_ptr,
            blk.cross_attn.q_ptr(),
            mode,
            d_ca_q_lhd_ptr,
            l,
            DIT_DIM,
            DIT_DIM,
            h_cache.single_ptr(LoraTargetKind::CrossQ),
        )?;
        fwd_packed_group_mode(
            dev,
            &ca_tmp,
            blk_idx,
            [LoraTargetKind::CrossK, LoraTargetKind::CrossV],
            LoraTargetKind::MASK_CROSS_KV,
            false,
            d_ctx_ptr,
            [
                blk.cross_attn.k_ptr(),
                blk.cross_attn.v_ptr(),
            ],
            mode,
            [d_ca_k_lhd_ptr, d_ca_v_lhd_ptr],
            ctx_len,
            DIT_CTX_DIM,
            DIT_DIM,
            h_cache.ca_kv,
            [
                h_cache.single_ptr(LoraTargetKind::CrossK),
                h_cache.single_ptr(LoraTargetKind::CrossV),
            ],
        )?;
        {
            let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
            dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                d_ca_q_lhd_ptr,
                blk.cross_attn.q_norm.as_bf16_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                d_ca_q_norm_ptr,
                l_i,
                nh_i,
                hd_i,
                DIT_EPS,
            )?;
            dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                d_ca_k_lhd_ptr,
                blk.cross_attn.k_norm.as_bf16_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                d_ca_k_norm_ptr,
                ctx_i,
                nh_i,
                hd_i,
                DIT_EPS,
            )?;
        }
        dit_sdpa_flash_bf16_raw(
            dev,
            d_ca_q_norm_ptr,
            d_ca_k_norm_ptr,
            d_ca_v_lhd_ptr,
            d_ca_attn_lhd_ptr,
            d_ca_lse_ptr,
            l,
            ctx_len,
        )?;
        fwd_linear_mode(
            dev,
            &ca_tmp,
            blk_idx,
            LoraTargetKind::CrossOut,
            d_ca_attn_lhd_ptr,
            blk.cross_attn.output_proj.as_bf16_ptr(),
            mode,
            d_tmp_out_ptr,
            l,
            DIT_DIM,
            DIT_DIM,
            h_cache.single_ptr(LoraTargetKind::CrossOut),
        )?;
        if let Some((d_mod_mlp_ptr, d_norm_mlp_ptr)) = next_mlp_ln {
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            dev.gated_residual_add_layernorm_adaln_bf16_raw(
                d_x1_ptr,
                d_tmp_out_ptr,
                d_mod_ca_ptr as *const u16,
                d_mod_mlp_ptr,
                d_x2_ptr,
                d_norm_mlp_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
                mod3_stride,
                DIT_EPS,
            )
        } else {
            let _prof = ProfileScope::enter(ProfileCat::GatedElem);
            dev.gated_residual_add_out_bf16_raw(
                d_x1_ptr,
                d_tmp_out_ptr,
                d_mod_ca_ptr as *const u16,
                d_x2_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sublayer_mlp_fwd_save_raw(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        tok_per_frame: usize,
        d_x_in_ptr: *const u16,
        d_x_out_ptr: *mut u16,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        mode: &mut TrainOrEvalMode<'_>,
        d_norm_mlp_ptr: *mut u16,
        d_z1_ptr: *mut u16,
        precomputed_mod_mlp: Option<*const u16>,
        next_sa_ln: Option<(*const u16, *mut u16)>,
        h_cache: BlockHCachePtrs,
        cached_h1_out: Option<*mut u16>,
    ) -> Result<(), String> {
        let blk = &self.blocks[blk_idx];
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;

        let mlp_tmp = scope.child()?;
        let _d_mod_owned;
        let d_mod_ptr = if let Some(ptr) = precomputed_mod_mlp {
            _d_mod_owned = None;
            ptr
        } else {
            let d_mod_mid = mlp_tmp.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
            let d_mod = mlp_tmp.alloc_bf16(t_frames * 3 * DIT_DIM)?;
            compute_adaln_mod(
                dev,
                t_frames,
                3,
                d_t_emb_silu,
                d_adaln_lora,
                &blk.adaln_mlp,
                &d_mod_mid,
                &d_mod,
            )?;
            {
                let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
                dev.layernorm_adaln_bf16_raw(
                    d_x_in_ptr,
                    d_mod.as_bf16_ptr(),
                    d_norm_mlp_ptr,
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    DIT_EPS,
                )?;
            }
            let ptr = d_mod.as_bf16_ptr();
            _d_mod_owned = Some(d_mod);
            ptr
        };
        let _d_h1_scratch;
        let d_h1_ptr = if let Some(ptr) = cached_h1_out {
            _d_h1_scratch = None;
            ptr
        } else {
            let b = mlp_tmp.alloc_bf16(l * DIT_MLP_DIM)?;
            let ptr = b.as_bf16_mut_ptr();
            _d_h1_scratch = Some(b);
            ptr
        };
        let d_mlp_out = mlp_tmp.alloc_bf16(l * DIT_DIM)?;

        fwd_linear_mode(
            dev,
            &mlp_tmp,
            blk_idx,
            LoraTargetKind::MlpLayer1,
            d_norm_mlp_ptr,
            blk.mlp_fc1.as_bf16_ptr(),
            mode,
            d_z1_ptr,
            l,
            DIT_DIM,
            DIT_MLP_DIM,
            h_cache.single_ptr(LoraTargetKind::MlpLayer1),
        )?;
        {
            let _prof = ProfileScope::enter(ProfileCat::Gelu);
            dev.gelu_bf16_raw(d_z1_ptr, d_h1_ptr, l * DIT_MLP_DIM)?;
        }
        fwd_linear_mode(
            dev,
            &mlp_tmp,
            blk_idx,
            LoraTargetKind::MlpLayer2,
            d_h1_ptr as *const u16,
            blk.mlp_fc2.as_bf16_ptr(),
            mode,
            d_mlp_out.as_bf16_mut_ptr(),
            l,
            DIT_MLP_DIM,
            DIT_DIM,
            h_cache.single_ptr(LoraTargetKind::MlpLayer2),
        )?;
        if let Some((d_next_mod_sa_ptr, d_next_norm_sa_ptr)) = next_sa_ln {
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            dev.gated_residual_add_layernorm_adaln_bf16_raw(
                d_x_in_ptr,
                d_mlp_out.as_bf16_ptr(),
                d_mod_ptr,
                d_next_mod_sa_ptr,
                d_x_out_ptr,
                d_next_norm_sa_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
                mod3_stride,
                DIT_EPS,
            )
        } else {
            let _prof = ProfileScope::enter(ProfileCat::GatedElem);
            dev.gated_residual_add_out_bf16_raw(
                d_x_in_ptr,
                d_mlp_out.as_bf16_ptr(),
                d_mod_ptr,
                d_x_out_ptr,
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sublayer_mlp_bwd_from_raw(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk_idx: usize,
        t_frames: usize,
        l: usize,
        tok_per_frame: usize,
        d_x2_ptr: *const u16,
        d_norm_mlp_ptr: *const u16,
        d_z1_ptr: *const u16,
        d_t_emb_silu: &GpuBuf,
        d_adaln_lora: &GpuBuf,
        d_mod_mlp_opt: Option<*const u16>,
        d_x_grad_ptr: *mut u16,
        need_dx_to_prev: bool,
        precomputed_dsub: Option<*const u16>,
        next_gated_mul: Option<(*const u16, *mut u16)>,
        mode: &mut TrainOrEvalMode<'_>,
        h_cache: BlockHCachePtrs,
        cached_h1_in: Option<*const u16>,
    ) -> Result<(), String> {
        let blk = &self.blocks[blk_idx];
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;

        let mlp_scope = scope.child()?;
        let _d_mod_owned;
        let d_mod_ptr = if let Some(ptr) = d_mod_mlp_opt {
            ptr
        } else {
            let d_mod = mlp_scope.alloc_bf16(t_frames * 3 * DIT_DIM)?;
            {
                let mod_tmp = mlp_scope.child()?;
                let d_mod_mid = mod_tmp.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
                compute_adaln_mod(
                    dev,
                    t_frames,
                    3,
                    d_t_emb_silu,
                    d_adaln_lora,
                    &blk.adaln_mlp,
                    &d_mod_mid,
                    &d_mod,
                )?;
            }
            let ptr = d_mod.as_bf16_ptr();
            _d_mod_owned = Some(d_mod);
            ptr
        };
        let d_dnorm = mlp_scope.alloc_bf16(l * DIT_DIM)?;
        let _d_mlp_out_buf;
        let d_mlp_out_ptr = if let Some(pre) = precomputed_dsub {
            pre
        } else {
            let buf = mlp_scope.alloc_bf16(l * DIT_DIM)?;
            {
                let _prof = ProfileScope::enter(ProfileCat::GatedElem);
                dev.gated_mul_bf16_raw(
                    d_x_grad_ptr,
                    d_mod_ptr,
                    buf.as_bf16_mut_ptr(),
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    (2 * DIT_DIM) as i32,
                )?;
            }
            let ptr = buf.as_bf16_ptr();
            _d_mlp_out_buf = Some(buf);
            ptr
        };
        let d_h1 = mlp_scope.alloc_bf16(l * DIT_MLP_DIM)?;

        let fc2_in_ptr = if mode.needs_input_for_bwd(LoraTargetKind::MlpLayer2) {
            if let Some(h1_ptr) = cached_h1_in {
                h1_ptr
            } else {
                let _prof = ProfileScope::enter(ProfileCat::Gelu);
                dev.gelu_bf16_raw(d_z1_ptr, d_h1.as_bf16_mut_ptr(), l * DIT_MLP_DIM)?;
                d_h1.as_bf16_ptr()
            }
        } else {
            d_h1.as_bf16_ptr()
        };
        bwd_linear_mode(
            dev,
            &mlp_scope,
            blk_idx,
            LoraTargetKind::MlpLayer2,
            fc2_in_ptr,
            blk.mlp_fc2.as_bf16_ptr(),
            d_mlp_out_ptr,
            mode,
            Some((d_h1.as_bf16_mut_ptr(), false)),
            l,
            DIT_MLP_DIM,
            DIT_DIM,
            None,
            h_cache.single_const_ptr(LoraTargetKind::MlpLayer2),
        )?;
        {
            let _prof = ProfileScope::enter(ProfileCat::Gelu);
            dev.gelu_bwd_bf16_raw(
                d_h1.as_bf16_ptr(),
                d_z1_ptr,
                d_h1.as_bf16_mut_ptr(),
                (l * DIT_MLP_DIM) as i64,
            )?;
        }
        bwd_linear_mode(
            dev,
            &mlp_scope,
            blk_idx,
            LoraTargetKind::MlpLayer1,
            d_norm_mlp_ptr,
            blk.mlp_fc1.as_bf16_ptr(),
            d_h1.as_bf16_ptr(),
            mode,
            if need_dx_to_prev { Some((d_dnorm.as_bf16_mut_ptr(), false)) } else { None },
            l,
            DIT_DIM,
            DIT_MLP_DIM,
            Some((d_z1_ptr, blk.mlp_fc2.as_bf16_ptr())),
            h_cache.single_const_ptr(LoraTargetKind::MlpLayer1),
        )?;
        if need_dx_to_prev {
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            if let Some((d_next_mod_ptr, d_next_dsub_ptr)) = next_gated_mul {
                dev.layernorm_adaln_bwd_gated_mul_bf16_raw(
                    d_dnorm.as_bf16_ptr(),
                    d_x2_ptr,
                    d_mod_ptr,
                    d_next_mod_ptr,
                    d_x_grad_ptr,
                    d_next_dsub_ptr,
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    mod3_stride,
                    (2 * DIT_DIM) as i32,
                    DIT_EPS,
                    true,
                )?;
            } else {
                dev.layernorm_adaln_bwd_bf16_raw(
                    d_dnorm.as_bf16_ptr(),
                    d_x2_ptr,
                    d_mod_ptr,
                    d_x_grad_ptr,
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    DIT_EPS,
                    true,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sublayer_ca_bwd_from_raw(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk_idx: usize,
        l: usize,
        ctx_len: usize,
        tok_per_frame: usize,
        d_x1_ptr: *const u16,
        d_ctx_ptr: *const u16,
        d_mod_ca_ptr: *const u16,
        d_norm_ca_ptr: *const u16,
        d_ca_q_lhd_ptr: *const u16,
        d_ca_k_lhd_ptr: *const u16,
        d_ca_q_norm_ptr: *const u16,
        d_ca_k_norm_ptr: *const u16,
        d_ca_v_lhd_ptr: *const u16,
        d_ca_attn_lhd_ptr: *const u16,
        d_ca_lse_ptr: *const f32,
        d_x_grad_ptr: *mut u16,
        need_dx_to_prev: bool,
        precomputed_dsub: Option<*const u16>,
        next_gated_mul: Option<(*const u16, *mut u16)>,
        mode: &mut TrainOrEvalMode<'_>,
        h_cache: BlockHCachePtrs,
    ) -> Result<(), String> {
        let blk = &self.blocks[blk_idx];
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;
        let nh_i = DIT_HEADS as i32;
        let hd_i = DIT_HEAD_DIM as i32;
        let ctx_i = ctx_len as i32;

        let sub = scope.child()?;
        let d_dnorm = sub.alloc_bf16(l * DIT_DIM)?;
        let d_dattn_lhd = sub.alloc_bf16(l * DIT_DIM)?;
        let d_dq_lhd = sub.alloc_bf16(l * DIT_DIM)?;
        let d_dk_lhd = sub.alloc_bf16(ctx_len * DIT_DIM)?;
        let d_dv_lhd = sub.alloc_bf16(ctx_len * DIT_DIM)?;

        let ca_out_dy_ptr = if let Some(pre) = precomputed_dsub {
            pre
        } else {
            let _prof = ProfileScope::enter(ProfileCat::GatedElem);
            dev.gated_mul_bf16_raw(
                d_x_grad_ptr,
                d_mod_ca_ptr,
                d_dnorm.as_bf16_mut_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )?;
            d_dnorm.as_bf16_ptr()
        };
        bwd_linear_mode(
            dev,
            &sub,
            blk_idx,
            LoraTargetKind::CrossOut,
            d_ca_attn_lhd_ptr,
            blk.cross_attn.output_proj.as_bf16_ptr(),
            ca_out_dy_ptr,
            mode,
            Some((d_dattn_lhd.as_bf16_mut_ptr(), false)),
            l,
            DIT_DIM,
            DIT_DIM,
            None,
            h_cache.single_const_ptr(LoraTargetKind::CrossOut),
        )?;
        let need_cross_k = mode.needs_input_for_bwd(LoraTargetKind::CrossK);
        let need_cross_v = mode.needs_input_for_bwd(LoraTargetKind::CrossV);
        let need_cross_kv = need_cross_k || need_cross_v;
        dit_sdpa_backward_bf16_raw(
            dev,
            &sub,
            d_ca_q_norm_ptr,
            d_ca_k_norm_ptr,
            d_ca_v_lhd_ptr,
            d_ca_attn_lhd_ptr,
            d_ca_lse_ptr,
            d_dattn_lhd.as_bf16_ptr(),
            d_dq_lhd.as_bf16_mut_ptr(),
            if need_cross_kv { d_dk_lhd.as_bf16_mut_ptr() } else { std::ptr::null_mut() },
            if need_cross_kv { d_dv_lhd.as_bf16_mut_ptr() } else { std::ptr::null_mut() },
            l,
            ctx_len,
        )?;
        {
            let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
            dev.dit_qk_norm_rope3d_lhd_bwd_bf16_raw(
                d_dq_lhd.as_bf16_ptr(),
                d_ca_q_lhd_ptr,
                blk.cross_attn.q_norm.as_bf16_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                d_dq_lhd.as_bf16_mut_ptr(),
                l_i,
                nh_i,
                hd_i,
                DIT_EPS,
            )?;
            if need_cross_k {
                dev.dit_qk_norm_rope3d_lhd_bwd_bf16_raw(
                    d_dk_lhd.as_bf16_ptr(),
                    d_ca_k_lhd_ptr,
                    blk.cross_attn.k_norm.as_bf16_ptr(),
                    std::ptr::null(),
                    std::ptr::null(),
                    d_dk_lhd.as_bf16_mut_ptr(),
                    ctx_i,
                    nh_i,
                    hd_i,
                    DIT_EPS,
                )?;
            }
        }
        if need_cross_kv {
            bwd_ca_kv_mode(
                dev,
                &sub,
                blk_idx,
                d_ctx_ptr,
                [
                    blk.cross_attn.k_ptr(),
                    blk.cross_attn.v_ptr(),
                ],
                [d_dk_lhd.as_bf16_ptr(), d_dv_lhd.as_bf16_ptr()],
                [need_cross_k, need_cross_v],
                mode,
                ctx_len,
                DIT_CTX_DIM,
                DIT_DIM,
                h_cache.ca_kv_const(),
                [
                    h_cache.single_const_ptr(LoraTargetKind::CrossK),
                    h_cache.single_const_ptr(LoraTargetKind::CrossV),
                ],
            )?;
        }
        bwd_linear_mode(
            dev,
            &sub,
            blk_idx,
            LoraTargetKind::CrossQ,
            d_norm_ca_ptr,
            blk.cross_attn.q_ptr(),
            d_dq_lhd.as_bf16_ptr(),
            mode,
            if need_dx_to_prev { Some((d_dnorm.as_bf16_mut_ptr(), false)) } else { None },
            l,
            DIT_DIM,
            DIT_DIM,
            None,
            h_cache.single_const_ptr(LoraTargetKind::CrossQ),
        )?;
        if need_dx_to_prev {
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            if let Some((d_next_mod_ptr, d_next_dsub_ptr)) = next_gated_mul {
                dev.layernorm_adaln_bwd_gated_mul_bf16_raw(
                    d_dnorm.as_bf16_ptr(),
                    d_x1_ptr,
                    d_mod_ca_ptr,
                    d_next_mod_ptr,
                    d_x_grad_ptr,
                    d_next_dsub_ptr,
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    mod3_stride,
                    (2 * DIT_DIM) as i32,
                    DIT_EPS,
                    true,
                )?;
            } else {
                dev.layernorm_adaln_bwd_bf16_raw(
                    d_dnorm.as_bf16_ptr(),
                    d_x1_ptr,
                    d_mod_ca_ptr,
                    d_x_grad_ptr,
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    DIT_EPS,
                    true,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sublayer_sa_bwd_from_raw(
        &self,
        dev: &CudaDevice,
        scope: &ArenaScope<'_>,
        blk_idx: usize,
        l: usize,
        tok_per_frame: usize,
        d_x0_ptr: *const u16,
        d_rope_cos_ptr: *const f32,
        d_rope_sin_ptr: *const f32,
        d_mod_sa_ptr: *const u16,
        d_norm_sa_ptr: *const u16,
        d_sa_qkv_lhd_ptr: *const u16,
        d_sa_q_norm_ptr: *const u16,
        d_sa_k_norm_ptr: *const u16,
        d_sa_attn_lhd_ptr: *const u16,
        d_sa_lse_ptr: *const f32,
        d_x_grad_ptr: *mut u16,
        precomputed_dsub: Option<*const u16>,
        next_gated_mul: Option<(*const u16, *mut u16)>,
        mode: &mut TrainOrEvalMode<'_>,
        h_cache: BlockHCachePtrs,
    ) -> Result<(), String> {
        let blk = &self.blocks[blk_idx];
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod3_stride = (3 * DIT_DIM) as i32;
        let nh_i = DIT_HEADS as i32;
        let hd_i = DIT_HEAD_DIM as i32;
        let need_dx_to_prev = blk_idx > 0;

        let sub = scope.child()?;
        let d_dnorm = sub.alloc_bf16(l * DIT_DIM)?;
        let d_dattn_lhd = sub.alloc_bf16(l * DIT_DIM)?;
        let d_dqkv_lhd = sub.alloc_bf16(l * 3 * DIT_DIM)?;

        let sa_out_dy_ptr = if let Some(pre) = precomputed_dsub {
            pre
        } else {
            let _prof = ProfileScope::enter(ProfileCat::GatedElem);
            dev.gated_mul_bf16_raw(
                d_x_grad_ptr,
                d_mod_sa_ptr,
                d_dnorm.as_bf16_mut_ptr(),
                l_i,
                dim_i,
                tpf_i,
                mod3_stride,
                (2 * DIT_DIM) as i32,
            )?;
            d_dnorm.as_bf16_ptr()
        };
        bwd_linear_mode(
            dev,
            &sub,
            blk_idx,
            LoraTargetKind::SelfOut,
            d_sa_attn_lhd_ptr,
            blk.self_attn.output_proj.as_bf16_ptr(),
            sa_out_dy_ptr,
            mode,
            Some((d_dattn_lhd.as_bf16_mut_ptr(), false)),
            l,
            DIT_DIM,
            DIT_DIM,
            None,
            h_cache.single_const_ptr(LoraTargetKind::SelfOut),
        )?;
        let fwd_fused = blk.self_attn.fused_qkv_ptr().filter(|_| base_qkv_fused_enabled());
        let (x_q_ptr, x_k_ptr, v_ptr, x_stride) = if fwd_fused.is_some() {
            (
                d_sa_qkv_lhd_ptr,
                d_sa_qkv_lhd_ptr.add(DIT_DIM),
                d_sa_qkv_lhd_ptr.add(2 * DIT_DIM),
                (3 * DIT_DIM) as i64,
            )
        } else {
            (
                d_sa_qkv_lhd_ptr,
                d_sa_qkv_lhd_ptr.add(l * DIT_DIM),
                d_sa_qkv_lhd_ptr.add(2 * l * DIT_DIM),
                0i64,
            )
        };
        let bwd_fused = if mode.woodbury_targets_sa_qkv(blk_idx) { None } else { fwd_fused };
        if let Some(w_qkv_fused) = bwd_fused {
            let stride3 = (3 * DIT_DIM) as i64;
            let dq_ptr = d_dqkv_lhd.as_bf16_mut_ptr();
            let dk_ptr = dq_ptr.add(DIT_DIM);
            let dv_ptr = dq_ptr.add(2 * DIT_DIM);
            dit_sdpa_backward_bf16_strided_raw(
                dev,
                &sub,
                d_sa_q_norm_ptr,
                d_sa_k_norm_ptr,
                v_ptr,
                d_sa_attn_lhd_ptr,
                d_sa_lse_ptr,
                d_dattn_lhd.as_bf16_ptr(),
                dq_ptr,
                dk_ptr,
                dv_ptr,
                l,
                l,
                x_stride,
                stride3,
                stride3,
                stride3,
            )?;
            {
                let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
                dev.dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16_raw(
                    dq_ptr as *const u16,
                    x_q_ptr,
                    blk.self_attn.q_norm.as_bf16_ptr(),
                    dq_ptr,
                    dk_ptr as *const u16,
                    x_k_ptr,
                    blk.self_attn.k_norm.as_bf16_ptr(),
                    dk_ptr,
                    d_rope_cos_ptr,
                    d_rope_sin_ptr,
                    l_i,
                    nh_i,
                    hd_i,
                    DIT_EPS,
                    stride3,
                    x_stride,
                    stride3,
                )?;
            }
            bwd_sa_qkv_fused_mode(
                dev,
                &sub,
                blk_idx,
                d_norm_sa_ptr,
                w_qkv_fused,
                dq_ptr as *const u16,
                mode,
                if need_dx_to_prev { Some(d_dnorm.as_bf16_mut_ptr()) } else { None },
                l,
                DIT_DIM,
                DIT_DIM,
                h_cache.sa_qkv_const(),
                [
                    h_cache.single_const_ptr(LoraTargetKind::SelfQ),
                    h_cache.single_const_ptr(LoraTargetKind::SelfK),
                    h_cache.single_const_ptr(LoraTargetKind::SelfV),
                ],
            )?;
        } else {
            let dq_ptr = d_dqkv_lhd.as_bf16_mut_ptr();
            let dk_ptr = dq_ptr.add(l * DIT_DIM);
            let dv_ptr = dq_ptr.add(2 * l * DIT_DIM);
            dit_sdpa_backward_bf16_strided_raw(
                dev,
                &sub,
                d_sa_q_norm_ptr,
                d_sa_k_norm_ptr,
                v_ptr,
                d_sa_attn_lhd_ptr,
                d_sa_lse_ptr,
                d_dattn_lhd.as_bf16_ptr(),
                dq_ptr,
                dk_ptr,
                dv_ptr,
                l,
                l,
                x_stride,
                0,
                0,
                0,
            )?;
            {
                let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
                dev.dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16_raw(
                    dq_ptr as *const u16,
                    x_q_ptr,
                    blk.self_attn.q_norm.as_bf16_ptr(),
                    dq_ptr,
                    dk_ptr as *const u16,
                    x_k_ptr,
                    blk.self_attn.k_norm.as_bf16_ptr(),
                    dk_ptr,
                    d_rope_cos_ptr,
                    d_rope_sin_ptr,
                    l_i,
                    nh_i,
                    hd_i,
                    DIT_EPS,
                    0,
                    x_stride,
                    0,
                )?;
            }
            bwd_sa_qkv_mode(
                dev,
                &sub,
                blk_idx,
                d_norm_sa_ptr,
                [
                    blk.self_attn.q_ptr(),
                    blk.self_attn.k_ptr(),
                    blk.self_attn.v_ptr(),
                ],
                [
                    dq_ptr as *const u16,
                    dk_ptr as *const u16,
                    dv_ptr as *const u16,
                ],
                mode,
                if need_dx_to_prev { Some(d_dnorm.as_bf16_mut_ptr()) } else { None },
                l,
                DIT_DIM,
                DIT_DIM,
                h_cache.sa_qkv_const(),
                [
                    h_cache.single_const_ptr(LoraTargetKind::SelfQ),
                    h_cache.single_const_ptr(LoraTargetKind::SelfK),
                    h_cache.single_const_ptr(LoraTargetKind::SelfV),
                ],
            )?;
        }
        if need_dx_to_prev {
            let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
            if let Some((d_next_mod_ptr, d_next_dsub_ptr)) = next_gated_mul {
                dev.layernorm_adaln_bwd_gated_mul_bf16_raw(
                    d_dnorm.as_bf16_ptr(),
                    d_x0_ptr,
                    d_mod_sa_ptr,
                    d_next_mod_ptr,
                    d_x_grad_ptr,
                    d_next_dsub_ptr,
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    mod3_stride,
                    (2 * DIT_DIM) as i32,
                    DIT_EPS,
                    true,
                )?;
            } else {
                dev.layernorm_adaln_bwd_bf16_raw(
                    d_dnorm.as_bf16_ptr(),
                    d_x0_ptr,
                    d_mod_sa_ptr,
                    d_x_grad_ptr,
                    l_i,
                    dim_i,
                    tpf_i,
                    mod3_stride,
                    DIT_EPS,
                    true,
                )?;
            }
        }
        Ok(())
    }

    fn forward_checkpointed_backward_core(
        &self,
        dev: &CudaDevice,
        ws: &mut DiTTrainWorkspace,
        mode: &mut TrainOrEvalMode<'_>,
        lat_input: LatentTargetInput<'_>,
        timesteps: &[f32],
        context: &[Bf16],
    ) -> Result<f32, String> {
        let t_frames = ws.t_frames;
        let h = ws.h;
        let w = ws.w;
        let ctx_len = ws.ctx_len;
        let l = ws.l;
        let tok_per_frame = ws.tok_per_frame;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;

        match lat_input {
            LatentTargetInput::Host { latent, target } => {
                if latent.len() != expected_lat || target.len() != expected_lat {
                    return Err(format!(
                        "forward_checkpointed_backward_core latent/target len ({}/{}) != {expected_lat}",
                        latent.len(),
                        target.len()
                    ));
                }
            }
            LatentTargetInput::GpuSplitMixRf { x0_f32, .. } => {
                if x0_f32.len() != expected_lat {
                    return Err(format!(
                        "forward_checkpointed_backward_core x0_f32 len {} != {expected_lat}",
                        x0_f32.len()
                    ));
                }
            }
        }
        if timesteps.len() != t_frames {
            return Err(format!(
                "forward_checkpointed_backward_core timesteps len {} != {t_frames}",
                timesteps.len()
            ));
        }
        if context.len() != ctx_len * DIT_CTX_DIM {
            return Err(format!(
                "forward_checkpointed_backward_core context len {} != {}",
                context.len(),
                ctx_len * DIT_CTX_DIM
            ));
        }

        ws.scratch.reset();
        ws.d_ctx.copy_from_bf16(context)?;
        if let LatentTargetInput::Host { target, .. } = lat_input {
            ws.d_target.copy_from_f32(target)?;
        }
        ws.d_loss_scalar.zero()?;

        let blk_h_ptrs: Vec<BlockHCachePtrs> = match mode {
            TrainOrEvalMode::Train {
                trainable,
                trainable_mask,
                ..
            } => {
                let sa_packed = lora_packed_enabled()
                    && (*trainable_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV
                    && trainable.sa_qkv_packed_down(0).is_some();
                let ca_packed = lora_packed_enabled()
                    && (*trainable_mask & LoraTargetKind::MASK_CROSS_KV)
                        == LoraTargetKind::MASK_CROSS_KV
                    && trainable.ca_kv_packed_down(0).is_some();
                ws.ensure_lora_h_cache(trainable.rank, *trainable_mask, sa_packed, ca_packed);
                (0..self.blocks.len())
                    .map(|blk_idx| {
                        ws.lora_h_cache
                            .as_mut()
                            .and_then(|c| c.blocks.get_mut(blk_idx))
                            .and_then(|o| o.as_mut())
                            .map(|b| b.ptrs())
                            .unwrap_or_default()
                    })
                    .collect()
            }
            TrainOrEvalMode::Woodbury { .. } => {
                ws.lora_h_cache = None;
                vec![BlockHCachePtrs::default(); self.blocks.len()]
            }
        };
        ws.ensure_mlp_h1_cache(dev, mode.needs_input_for_bwd(LoraTargetKind::MlpLayer2));
        let blk_mlp_h1_ptrs: Vec<Option<*mut u16>> = (0..self.blocks.len())
            .map(|blk_idx| {
                ws.mlp_h1_cache
                    .as_mut()
                    .and_then(|c| c.blocks.get_mut(blk_idx))
                    .and_then(|o| o.as_mut())
                    .map(|b| b.as_bf16_mut_ptr())
            })
            .collect();

        // 1. Checkpointed Forward
        {
            let scope = ws.scratch.scope();
            {
                let lat_init_scope = scope.child()?;
                match lat_input {
                    LatentTargetInput::Host { latent, .. } => {
                        self.init_tokens_and_timestep(
                            dev,
                            &lat_init_scope,
                            t_frames,
                            h,
                            w,
                            l,
                            expected_lat,
                            InitLatentSrc::HostBf16(latent),
                            timesteps,
                            &mut ws.d_x,
                            &mut ws.d_t_emb_silu,
                            &mut ws.d_adaln_lora,
                        )?;
                    }
                    LatentTargetInput::GpuSplitMixRf {
                        x0_f32,
                        rng_state0,
                        sigma,
                    } => {
                        ws.d_target.copy_from_f32(x0_f32)?;
                        let d_lat = lat_init_scope.alloc_bf16(expected_lat)?;
                        {
                            let _prof = ProfileScope::enter(ProfileCat::Other);
                            unsafe {
                                dev.rf_noisy_splitmix64_bf16_f32_raw(
                                    ws.d_target.as_f32_mut_ptr(),
                                    d_lat.as_bf16_mut_ptr(),
                                    expected_lat as i64,
                                    rng_state0,
                                    sigma,
                                )?;
                            }
                        }
                        self.init_tokens_and_timestep(
                            dev,
                            &lat_init_scope,
                            t_frames,
                            h,
                            w,
                            l,
                            expected_lat,
                            InitLatentSrc::GpuDevicePtr(d_lat.as_bf16_ptr()),
                            timesteps,
                            &mut ws.d_x,
                            &mut ws.d_t_emb_silu,
                            &mut ws.d_adaln_lora,
                        )?;
                    }
                }
            }

            let block_bytes = l * DIT_DIM * std::mem::size_of::<Bf16>();
            let num_blocks = self.blocks.len();
            let next_is_full: Vec<bool> = (0..num_blocks)
                .map(|i| {
                    i + 1 < num_blocks
                        && matches!(ws.d_block_caches[i + 1], BlockCacheSlot::Full { .. })
                })
                .collect();
            let next_sa_fat_ln: Vec<Option<(*mut u16, *mut u16)>> = (0..num_blocks)
                .map(|i| {
                    if i + 1 < num_blocks
                        && matches!(
                            ws.d_block_caches[i],
                            BlockCacheSlot::Full { fat: Some(_), .. }
                        )
                    {
                        if let BlockCacheSlot::Full {
                            d_mod_sa,
                            fat: Some(fat),
                            ..
                        } = &ws.d_block_caches[i + 1]
                        {
                            Some((
                                d_mod_sa.as_ptr() as *mut u16,
                                fat.d_norm_sa.as_ptr() as *mut u16,
                            ))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
                .collect();
            let mut x_already_in_block_input = false;
            let mut sa_ln_precomputed = false;
            for blk_idx in 0..num_blocks {
                if !x_already_in_block_input {
                    let _prof = ProfileScope::enter(ProfileCat::D2dCopy);
                    unsafe {
                        let rc = tsuki_cuda_memcpy_d2d(
                            ws.d_block_inputs[blk_idx].as_mut_ptr(),
                            ws.d_x.as_ptr(),
                            block_bytes,
                        );
                        check_rc(rc, "checkpoint block input d2d")?;
                    }
                }
                let x_in_ptr = ws.d_block_inputs[blk_idx].as_bf16_ptr();
                let next_blk_full = next_is_full[blk_idx];
                match &mut ws.d_block_caches[blk_idx] {
                    BlockCacheSlot::InputOnly => {
                        x_already_in_block_input = false;
                        sa_ln_precomputed = false;
                        let fwd_spec = mode.eval_spec();
                        self.forward_block_with_lora(
                            dev,
                            &scope,
                            blk_idx,
                            t_frames,
                            l,
                            ctx_len,
                            tok_per_frame,
                            &mut ws.d_x,
                            &ws.d_ctx,
                            &ws.d_rope_cos,
                            &ws.d_rope_sin,
                            &ws.d_t_emb_silu,
                            &ws.d_adaln_lora,
                            fwd_spec,
                            None,
                        )?;
                    }
                    BlockCacheSlot::MlpOnly { d_norm_mlp, d_z1 } => {
                        x_already_in_block_input = false;
                        sa_ln_precomputed = false;
                        let fwd_spec = mode.eval_spec();
                        let blk = &self.blocks[blk_idx];
                        self.run_sublayer_sa_fwd(
                            dev,
                            &scope,
                            blk,
                            blk_idx,
                            t_frames,
                            l,
                            tok_per_frame,
                            &mut ws.d_x,
                            &ws.d_t_emb_silu,
                            &ws.d_adaln_lora,
                            &ws.d_rope_cos,
                            &ws.d_rope_sin,
                            fwd_spec,
                            None,
                        )?;
                        self.run_sublayer_ca_fwd(
                            dev,
                            &scope,
                            blk,
                            blk_idx,
                            t_frames,
                            l,
                            ctx_len,
                            tok_per_frame,
                            &mut ws.d_x,
                            &ws.d_ctx,
                            &ws.d_t_emb_silu,
                            &ws.d_adaln_lora,
                            fwd_spec,
                            None,
                        )?;
                        let x_ptr = ws.d_x.as_bf16_mut_ptr();
                        unsafe {
                            self.run_sublayer_mlp_fwd_save_raw(
                                dev,
                                &scope,
                                blk_idx,
                                t_frames,
                                l,
                                tok_per_frame,
                                x_ptr as *const u16,
                                x_ptr,
                                &ws.d_t_emb_silu,
                                &ws.d_adaln_lora,
                                mode,
                                d_norm_mlp.as_bf16_mut_ptr(),
                                d_z1.as_bf16_mut_ptr(),
                                None,
                                None,
                                blk_h_ptrs[blk_idx],
                                blk_mlp_h1_ptrs[blk_idx],
                            )?;
                        }
                    }
                    BlockCacheSlot::Full {
                        d_mod_sa,
                        d_sa_qkv_lhd,
                        d_sa_attn_lhd,
                        d_sa_lse,
                        d_x1,
                        d_mod_ca,
                        d_ca_q_lhd,
                        d_ca_k_lhd,
                        d_ca_v_lhd,
                        d_ca_attn_lhd,
                        d_ca_lse,
                        d_x2,
                        d_mod_mlp,
                        d_z1,
                        fat,
                    } => {
                        let tmp_scope = scope.child()?;
                        let blk = &self.blocks[blk_idx];
                        let d_x_out_ptr = if next_blk_full {
                            x_already_in_block_input = true;
                            ws.d_block_inputs[blk_idx + 1].as_bf16_mut_ptr()
                        } else {
                            x_already_in_block_input = false;
                            ws.d_x.as_bf16_mut_ptr()
                        };
                        if let Some(fat) = fat {
                            let skip_sa_ln = sa_ln_precomputed;
                            let next_sa_ln_opt = if let Some((next_mod_sa_ptr, next_norm_sa_ptr)) =
                                next_sa_fat_ln[blk_idx]
                            {
                                let d_mod_mid = tmp_scope.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
                                compute_adaln_mod_ptr(
                                    dev,
                                    t_frames,
                                    3,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    &self.blocks[blk_idx + 1].adaln_sa,
                                    d_mod_mid.as_bf16_mut_ptr(),
                                    next_mod_sa_ptr,
                                )?;
                                compute_adaln_mod_ptr(
                                    dev,
                                    t_frames,
                                    3,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    &blk.adaln_ca,
                                    d_mod_mid.as_bf16_mut_ptr(),
                                    d_mod_ca.as_bf16_mut_ptr(),
                                )?;
                                compute_adaln_mod_ptr(
                                    dev,
                                    t_frames,
                                    3,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    &blk.adaln_mlp,
                                    d_mod_mid.as_bf16_mut_ptr(),
                                    d_mod_mlp.as_bf16_mut_ptr(),
                                )?;
                                Some((next_mod_sa_ptr as *const u16, next_norm_sa_ptr))
                            } else {
                                let d_mod_mid = tmp_scope.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
                                compute_adaln_mod_ptr(
                                    dev,
                                    t_frames,
                                    3,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    &blk.adaln_ca,
                                    d_mod_mid.as_bf16_mut_ptr(),
                                    d_mod_ca.as_bf16_mut_ptr(),
                                )?;
                                compute_adaln_mod_ptr(
                                    dev,
                                    t_frames,
                                    3,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    &blk.adaln_mlp,
                                    d_mod_mid.as_bf16_mut_ptr(),
                                    d_mod_mlp.as_bf16_mut_ptr(),
                                )?;
                                None
                            };
                            unsafe {
                                self.run_sublayer_sa_fwd_to_raw(
                                    dev,
                                    &tmp_scope,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    tok_per_frame,
                                    x_in_ptr,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    ws.d_rope_cos.as_f32_ptr(),
                                    ws.d_rope_sin.as_f32_ptr(),
                                    mode,
                                    ws.d_x.as_bf16_mut_ptr(),
                                    d_mod_sa.as_bf16_mut_ptr(),
                                    fat.d_norm_sa.as_bf16_mut_ptr(),
                                    d_sa_qkv_lhd.as_bf16_mut_ptr(),
                                    fat.d_sa_q_norm.as_bf16_mut_ptr(),
                                    fat.d_sa_k_norm.as_bf16_mut_ptr(),
                                    d_sa_attn_lhd.as_bf16_mut_ptr(),
                                    d_sa_lse.as_f32_mut_ptr(),
                                    d_x1.as_bf16_mut_ptr(),
                                    skip_sa_ln,
                                    Some((d_mod_ca.as_bf16_ptr(), fat.d_norm_ca.as_bf16_mut_ptr())),
                                    blk_h_ptrs[blk_idx],
                                )?;
                                self.run_sublayer_ca_fwd_to_raw(
                                    dev,
                                    &tmp_scope,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    ctx_len,
                                    tok_per_frame,
                                    d_x1.as_bf16_ptr(),
                                    ws.d_ctx.as_bf16_ptr(),
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    mode,
                                    ws.d_x.as_bf16_mut_ptr(),
                                    d_mod_ca.as_bf16_mut_ptr(),
                                    fat.d_norm_ca.as_bf16_mut_ptr(),
                                    d_ca_q_lhd.as_bf16_mut_ptr(),
                                    d_ca_k_lhd.as_bf16_mut_ptr(),
                                    fat.d_ca_q_norm.as_bf16_mut_ptr(),
                                    fat.d_ca_k_norm.as_bf16_mut_ptr(),
                                    d_ca_v_lhd.as_bf16_mut_ptr(),
                                    d_ca_attn_lhd.as_bf16_mut_ptr(),
                                    d_ca_lse.as_f32_mut_ptr(),
                                    d_x2.as_bf16_mut_ptr(),
                                    true,
                                    Some((d_mod_mlp.as_bf16_ptr(), fat.d_norm_mlp.as_bf16_mut_ptr())),
                                    blk_h_ptrs[blk_idx],
                                )?;
                                self.run_sublayer_mlp_fwd_save_raw(
                                    dev,
                                    &tmp_scope,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    tok_per_frame,
                                    d_x2.as_bf16_ptr(),
                                    d_x_out_ptr,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    mode,
                                    fat.d_norm_mlp.as_bf16_mut_ptr(),
                                    d_z1.as_bf16_mut_ptr(),
                                    Some(d_mod_mlp.as_bf16_ptr()),
                                    next_sa_ln_opt,
                                    blk_h_ptrs[blk_idx],
                                    blk_mlp_h1_ptrs[blk_idx],
                                )?;
                            }
                            sa_ln_precomputed = next_sa_ln_opt.is_some();
                        } else {
                            let d_norm_a = tmp_scope.alloc_bf16(l * DIT_DIM)?;
                            {
                                let sa_ca_scope = tmp_scope.child()?;
                                let d_norm_b = sa_ca_scope.alloc_bf16(l * DIT_DIM)?;
                                {
                                    let mod_s = sa_ca_scope.child()?;
                                    let d_mod_mid = mod_s.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
                                    compute_adaln_mod_ptr(
                                        dev,
                                        t_frames,
                                        3,
                                        &ws.d_t_emb_silu,
                                        &ws.d_adaln_lora,
                                        &blk.adaln_ca,
                                        d_mod_mid.as_bf16_mut_ptr(),
                                        d_mod_ca.as_bf16_mut_ptr(),
                                    )?;
                                    compute_adaln_mod_ptr(
                                        dev,
                                        t_frames,
                                        3,
                                        &ws.d_t_emb_silu,
                                        &ws.d_adaln_lora,
                                        &blk.adaln_mlp,
                                        d_mod_mid.as_bf16_mut_ptr(),
                                        d_mod_mlp.as_bf16_mut_ptr(),
                                    )?;
                                }
                                {
                                    let sa_s = sa_ca_scope.child()?;
                                    let d_sa_q_norm = sa_s.alloc_bf16(l * DIT_DIM)?;
                                    let d_sa_k_norm = sa_s.alloc_bf16(l * DIT_DIM)?;
                                    unsafe {
                                        self.run_sublayer_sa_fwd_to_raw(
                                            dev,
                                            &sa_s,
                                            blk_idx,
                                            t_frames,
                                            l,
                                            tok_per_frame,
                                            x_in_ptr,
                                            &ws.d_t_emb_silu,
                                            &ws.d_adaln_lora,
                                            ws.d_rope_cos.as_f32_ptr(),
                                            ws.d_rope_sin.as_f32_ptr(),
                                            mode,
                                            ws.d_x.as_bf16_mut_ptr(),
                                            d_mod_sa.as_bf16_mut_ptr(),
                                            d_norm_a.as_bf16_mut_ptr(),
                                            d_sa_qkv_lhd.as_bf16_mut_ptr(),
                                            d_sa_q_norm.as_bf16_mut_ptr(),
                                            d_sa_k_norm.as_bf16_mut_ptr(),
                                            d_sa_attn_lhd.as_bf16_mut_ptr(),
                                            d_sa_lse.as_f32_mut_ptr(),
                                            d_x1.as_bf16_mut_ptr(),
                                            false,
                                            Some((d_mod_ca.as_bf16_ptr(), d_norm_b.as_bf16_mut_ptr())),
                                            blk_h_ptrs[blk_idx],
                                        )?;
                                    }
                                }
                                {
                                    let ca_s = sa_ca_scope.child()?;
                                    let d_ca_q_norm = ca_s.alloc_bf16(l * DIT_DIM)?;
                                    let d_ca_k_norm = ca_s.alloc_bf16(ctx_len * DIT_DIM)?;
                                    unsafe {
                                        self.run_sublayer_ca_fwd_to_raw(
                                            dev,
                                            &ca_s,
                                            blk_idx,
                                            t_frames,
                                            l,
                                            ctx_len,
                                            tok_per_frame,
                                            d_x1.as_bf16_ptr(),
                                            ws.d_ctx.as_bf16_ptr(),
                                            &ws.d_t_emb_silu,
                                            &ws.d_adaln_lora,
                                            mode,
                                            ws.d_x.as_bf16_mut_ptr(),
                                            d_mod_ca.as_bf16_mut_ptr(),
                                            d_norm_b.as_bf16_mut_ptr(),
                                            d_ca_q_lhd.as_bf16_mut_ptr(),
                                            d_ca_k_lhd.as_bf16_mut_ptr(),
                                            d_ca_q_norm.as_bf16_mut_ptr(),
                                            d_ca_k_norm.as_bf16_mut_ptr(),
                                            d_ca_v_lhd.as_bf16_mut_ptr(),
                                            d_ca_attn_lhd.as_bf16_mut_ptr(),
                                            d_ca_lse.as_f32_mut_ptr(),
                                            d_x2.as_bf16_mut_ptr(),
                                            true,
                                            Some((d_mod_mlp.as_bf16_ptr(), d_norm_a.as_bf16_mut_ptr())),
                                            blk_h_ptrs[blk_idx],
                                        )?;
                                    }
                                }
                            }
                            unsafe {
                                self.run_sublayer_mlp_fwd_save_raw(
                                    dev,
                                    &tmp_scope,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    tok_per_frame,
                                    d_x2.as_bf16_ptr(),
                                    d_x_out_ptr,
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    mode,
                                    d_norm_a.as_bf16_mut_ptr(),
                                    d_z1.as_bf16_mut_ptr(),
                                    Some(d_mod_mlp.as_bf16_ptr()),
                                    None,
                                    blk_h_ptrs[blk_idx],
                                    blk_mlp_h1_ptrs[blk_idx],
                                )?;
                            }
                            sa_ln_precomputed = false;
                        }
                    }
                }
            }

            self.run_final_layer_fwd(
                dev,
                &scope,
                t_frames,
                h,
                w,
                l,
                tok_per_frame,
                &ws.d_x,
                &ws.d_t_emb_silu,
                &ws.d_adaln_lora,
                &mut ws.d_out_ncthw,
            )?;
        }

        // 2. MSE loss & FinalLayer Backward
        let l_i = l as i32;
        let dim_i = DIT_DIM as i32;
        let tpf_i = tok_per_frame as i32;
        let mod2_stride = (2 * DIT_DIM) as i32;
        {
            let scope = ws.scratch.scope();
            let d_dtokens = scope.alloc_bf16(l * DIT_PATCH_OUT_DIM)?;
            let d_dnorm = scope.alloc_bf16(l * DIT_DIM)?;
            let d_mod_mid = scope.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
            let d_mod = scope.alloc_bf16(t_frames * 2 * DIT_DIM)?;
            compute_adaln_mod(
                dev,
                t_frames,
                2,
                &ws.d_t_emb_silu,
                &ws.d_adaln_lora,
                &self.final_adaln,
                &d_mod_mid,
                &d_mod,
            )?;

            unsafe {
                let _prof = ProfileScope::enter(ProfileCat::Other);
                dev.mse_loss_bwd_bf16_raw(
                    ws.d_out_ncthw.as_bf16_ptr(),
                    ws.d_target.as_f32_ptr(),
                    ws.d_out_ncthw.as_bf16_mut_ptr(),
                    ws.d_loss_partial.as_f32_mut_ptr(),
                    DIT_MSE_PARTIAL_CAP as i32,
                    ws.d_loss_scalar.as_f32_mut_ptr(),
                    expected_lat as i64,
                )?;
                dev.dit_unpatchify_bwd_bf16_raw(
                    ws.d_out_ncthw.as_bf16_ptr(),
                    d_dtokens.as_bf16_mut_ptr(),
                    t_frames as i32,
                    h as i32,
                    w as i32,
                )?;
                dev.gemm_bf16_raw(
                    l_i,
                    dim_i,
                    DIT_PATCH_OUT_DIM as i32,
                    d_dtokens.as_bf16_ptr(),
                    false,
                    self.final_linear.as_bf16_ptr(),
                    false,
                    d_dnorm.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.layernorm_adaln_bwd_bf16_raw(
                    d_dnorm.as_bf16_ptr(),
                    ws.d_x.as_bf16_ptr(),
                    d_mod.as_bf16_ptr(),
                    ws.d_x_grad.as_bf16_mut_ptr(),
                    l_i,
                    dim_i,
                    tpf_i,
                    mod2_stride,
                    DIT_EPS,
                    false,
                )?;
            }
        }

        // 3. Reverse 28-block selective activation cache / LIFO recompute Backward (clears partial grads on Err)
        let mod3_stride = (3 * DIT_DIM) as i32;

        let bwd_res: Result<(), String> = (|| {
            let mut pending_mlp_dsub: Option<*const u16> = None;
            for blk_idx in (0..self.blocks.len()).rev() {
                let d_x0 = &ws.d_block_inputs[blk_idx];
                let blk_scope = ws.scratch.scope();
                let need_sa_bwd = blk_idx > 0 || mode.needs_any_sa_bwd();
                let need_ca_bwd = need_sa_bwd || mode.needs_any_ca_bwd();
                let prev_mlp_mod: Option<*const u16> = if blk_idx > 0 && need_sa_bwd {
                    if let BlockCacheSlot::Full { d_mod_mlp, .. } = &ws.d_block_caches[blk_idx - 1] {
                        Some(d_mod_mlp.as_bf16_ptr())
                    } else {
                        None
                    }
                } else {
                    None
                };
                let pre_mlp = pending_mlp_dsub.take();

                match &ws.d_block_caches[blk_idx] {
                    BlockCacheSlot::Full {
                        d_mod_sa,
                        d_sa_qkv_lhd,
                        d_sa_attn_lhd,
                        d_sa_lse,
                        d_x1,
                        d_mod_ca,
                        d_ca_q_lhd,
                        d_ca_k_lhd,
                        d_ca_v_lhd,
                        d_ca_attn_lhd,
                        d_ca_lse,
                        d_x2,
                        d_mod_mlp,
                        d_z1,
                        fat,
                    } => unsafe {
                        let d_handoff_ptr = ws.d_x.as_bf16_mut_ptr();
                        if let Some(fat) = fat {
                            self.run_sublayer_mlp_bwd_from_raw(
                                dev,
                                &blk_scope,
                                blk_idx,
                                t_frames,
                                l,
                                tok_per_frame,
                                d_x2.as_bf16_ptr(),
                                fat.d_norm_mlp.as_bf16_ptr(),
                                d_z1.as_bf16_ptr(),
                                &ws.d_t_emb_silu,
                                &ws.d_adaln_lora,
                                Some(d_mod_mlp.as_bf16_ptr()),
                                ws.d_x_grad.as_bf16_mut_ptr(),
                                need_ca_bwd,
                                pre_mlp,
                                if need_ca_bwd { Some((d_mod_ca.as_bf16_ptr(), d_handoff_ptr)) } else { None },
                                mode,
                                blk_h_ptrs[blk_idx],
                                blk_mlp_h1_ptrs[blk_idx].map(|p| p as *const u16),
                            )?;
                            if need_ca_bwd {
                                self.run_sublayer_ca_bwd_from_raw(
                                    dev,
                                    &blk_scope,
                                    blk_idx,
                                    l,
                                    ctx_len,
                                    tok_per_frame,
                                    d_x1.as_bf16_ptr(),
                                    ws.d_ctx.as_bf16_ptr(),
                                    d_mod_ca.as_bf16_ptr(),
                                    fat.d_norm_ca.as_bf16_ptr(),
                                    d_ca_q_lhd.as_bf16_ptr(),
                                    d_ca_k_lhd.as_bf16_ptr(),
                                    fat.d_ca_q_norm.as_bf16_ptr(),
                                    fat.d_ca_k_norm.as_bf16_ptr(),
                                    d_ca_v_lhd.as_bf16_ptr(),
                                    d_ca_attn_lhd.as_bf16_ptr(),
                                    d_ca_lse.as_f32_ptr(),
                                    ws.d_x_grad.as_bf16_mut_ptr(),
                                    need_sa_bwd,
                                    Some(d_handoff_ptr as *const u16),
                                    if need_sa_bwd { Some((d_mod_sa.as_bf16_ptr(), d_handoff_ptr)) } else { None },
                                    mode,
                                    blk_h_ptrs[blk_idx],
                                )?;
                            }
                            if need_sa_bwd {
                                let next_gm = prev_mlp_mod.map(|m| (m, d_handoff_ptr));
                                self.run_sublayer_sa_bwd_from_raw(
                                    dev,
                                    &blk_scope,
                                    blk_idx,
                                    l,
                                    tok_per_frame,
                                    d_x0.as_bf16_ptr(),
                                    ws.d_rope_cos.as_f32_ptr(),
                                    ws.d_rope_sin.as_f32_ptr(),
                                    d_mod_sa.as_bf16_ptr(),
                                    fat.d_norm_sa.as_bf16_ptr(),
                                    d_sa_qkv_lhd.as_bf16_ptr(),
                                    fat.d_sa_q_norm.as_bf16_ptr(),
                                    fat.d_sa_k_norm.as_bf16_ptr(),
                                    d_sa_attn_lhd.as_bf16_ptr(),
                                    d_sa_lse.as_f32_ptr(),
                                    ws.d_x_grad.as_bf16_mut_ptr(),
                                    if need_ca_bwd { Some(d_handoff_ptr as *const u16) } else { None },
                                    next_gm,
                                    mode,
                                    blk_h_ptrs[blk_idx],
                                )?;
                                if next_gm.is_some() {
                                    pending_mlp_dsub = Some(d_handoff_ptr as *const u16);
                                }
                            }
                        } else {
                            let blk = &self.blocks[blk_idx];
                            let nh_i = DIT_HEADS as i32;
                            let hd_i = DIT_HEAD_DIM as i32;
                            let ctx_i = ctx_len as i32;
                            {
                                let mlp_s = blk_scope.child()?;
                                let d_norm_mlp = mlp_s.alloc_bf16(l * DIT_DIM)?;
                                {
                                    let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
                                    dev.layernorm_adaln_bf16_raw(
                                        d_x2.as_bf16_ptr(),
                                        d_mod_mlp.as_bf16_ptr(),
                                        d_norm_mlp.as_bf16_mut_ptr(),
                                        l_i,
                                        dim_i,
                                        tpf_i,
                                        mod3_stride,
                                        DIT_EPS,
                                    )?;
                                }
                                self.run_sublayer_mlp_bwd_from_raw(
                                    dev,
                                    &mlp_s,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    tok_per_frame,
                                    d_x2.as_bf16_ptr(),
                                    d_norm_mlp.as_bf16_ptr(),
                                    d_z1.as_bf16_ptr(),
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    Some(d_mod_mlp.as_bf16_ptr()),
                                    ws.d_x_grad.as_bf16_mut_ptr(),
                                    need_ca_bwd,
                                    pre_mlp,
                                    if need_ca_bwd { Some((d_mod_ca.as_bf16_ptr(), d_handoff_ptr)) } else { None },
                                    mode,
                                    blk_h_ptrs[blk_idx],
                                    blk_mlp_h1_ptrs[blk_idx].map(|p| p as *const u16),
                                )?;
                            }
                            if need_ca_bwd {
                                let ca_s = blk_scope.child()?;
                                let d_norm_ca = ca_s.alloc_bf16(l * DIT_DIM)?;
                                let d_ca_q_norm = ca_s.alloc_bf16(l * DIT_DIM)?;
                                let d_ca_k_norm = ca_s.alloc_bf16(ctx_len * DIT_DIM)?;
                                {
                                    let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
                                    dev.layernorm_adaln_bf16_raw(
                                        d_x1.as_bf16_ptr(),
                                        d_mod_ca.as_bf16_ptr(),
                                        d_norm_ca.as_bf16_mut_ptr(),
                                        l_i,
                                        dim_i,
                                        tpf_i,
                                        mod3_stride,
                                        DIT_EPS,
                                    )?;
                                }
                                {
                                    let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
                                    dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                                        d_ca_q_lhd.as_bf16_ptr(),
                                        blk.cross_attn.q_norm.as_bf16_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        d_ca_q_norm.as_bf16_mut_ptr(),
                                        l_i,
                                        nh_i,
                                        hd_i,
                                        DIT_EPS,
                                    )?;
                                    dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                                        d_ca_k_lhd.as_bf16_ptr(),
                                        blk.cross_attn.k_norm.as_bf16_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        d_ca_k_norm.as_bf16_mut_ptr(),
                                        ctx_i,
                                        nh_i,
                                        hd_i,
                                        DIT_EPS,
                                    )?;
                                }
                                self.run_sublayer_ca_bwd_from_raw(
                                    dev,
                                    &ca_s,
                                    blk_idx,
                                    l,
                                    ctx_len,
                                    tok_per_frame,
                                    d_x1.as_bf16_ptr(),
                                    ws.d_ctx.as_bf16_ptr(),
                                    d_mod_ca.as_bf16_ptr(),
                                    d_norm_ca.as_bf16_ptr(),
                                    d_ca_q_lhd.as_bf16_ptr(),
                                    d_ca_k_lhd.as_bf16_ptr(),
                                    d_ca_q_norm.as_bf16_ptr(),
                                    d_ca_k_norm.as_bf16_ptr(),
                                    d_ca_v_lhd.as_bf16_ptr(),
                                    d_ca_attn_lhd.as_bf16_ptr(),
                                    d_ca_lse.as_f32_ptr(),
                                    ws.d_x_grad.as_bf16_mut_ptr(),
                                    need_sa_bwd,
                                    Some(d_handoff_ptr as *const u16),
                                    if need_sa_bwd { Some((d_mod_sa.as_bf16_ptr(), d_handoff_ptr)) } else { None },
                                    mode,
                                    blk_h_ptrs[blk_idx],
                                )?;
                            }
                            if need_sa_bwd {
                                let sa_s = blk_scope.child()?;
                                let d_norm_sa = sa_s.alloc_bf16(l * DIT_DIM)?;
                                let d_sa_q_norm = sa_s.alloc_bf16(l * DIT_DIM)?;
                                let d_sa_k_norm = sa_s.alloc_bf16(l * DIT_DIM)?;
                                {
                                    let _prof = ProfileScope::enter(ProfileCat::LayerNormAdaln);
                                    dev.layernorm_adaln_bf16_raw(
                                        d_x0.as_bf16_ptr(),
                                        d_mod_sa.as_bf16_ptr(),
                                        d_norm_sa.as_bf16_mut_ptr(),
                                        l_i,
                                        dim_i,
                                        tpf_i,
                                        mod3_stride,
                                        DIT_EPS,
                                    )?;
                                }
                                {
                                    let _prof = ProfileScope::enter(ProfileCat::QkNormRope);
                                    let q_ptr = d_sa_qkv_lhd.as_bf16_ptr();
                                    if blk.self_attn.fused_qkv_ptr().filter(|_| base_qkv_fused_enabled()).is_some() {
                                        dev.dit_qk_norm_rope3d_qk_lhd_strided_bf16_raw(
                                            q_ptr,
                                            blk.self_attn.q_norm.as_bf16_ptr(),
                                            d_sa_q_norm.as_bf16_mut_ptr(),
                                            q_ptr.add(DIT_DIM),
                                            blk.self_attn.k_norm.as_bf16_ptr(),
                                            d_sa_k_norm.as_bf16_mut_ptr(),
                                            ws.d_rope_cos.as_f32_ptr(),
                                            ws.d_rope_sin.as_f32_ptr(),
                                            l_i,
                                            nh_i,
                                            hd_i,
                                            DIT_EPS,
                                            (3 * DIT_DIM) as i64,
                                            0,
                                        )?;
                                    } else {
                                        dev.dit_qk_norm_rope3d_qk_lhd_bf16_raw(
                                            q_ptr,
                                            blk.self_attn.q_norm.as_bf16_ptr(),
                                            d_sa_q_norm.as_bf16_mut_ptr(),
                                            q_ptr.add(l * DIT_DIM),
                                            blk.self_attn.k_norm.as_bf16_ptr(),
                                            d_sa_k_norm.as_bf16_mut_ptr(),
                                            ws.d_rope_cos.as_f32_ptr(),
                                            ws.d_rope_sin.as_f32_ptr(),
                                            l_i,
                                            nh_i,
                                            hd_i,
                                            DIT_EPS,
                                        )?;
                                    }
                                }
                                let next_gm = prev_mlp_mod.map(|m| (m, d_handoff_ptr));
                                self.run_sublayer_sa_bwd_from_raw(
                                    dev,
                                    &sa_s,
                                    blk_idx,
                                    l,
                                    tok_per_frame,
                                    d_x0.as_bf16_ptr(),
                                    ws.d_rope_cos.as_f32_ptr(),
                                    ws.d_rope_sin.as_f32_ptr(),
                                    d_mod_sa.as_bf16_ptr(),
                                    d_norm_sa.as_bf16_ptr(),
                                    d_sa_qkv_lhd.as_bf16_ptr(),
                                    d_sa_q_norm.as_bf16_ptr(),
                                    d_sa_k_norm.as_bf16_ptr(),
                                    d_sa_attn_lhd.as_bf16_ptr(),
                                    d_sa_lse.as_f32_ptr(),
                                    ws.d_x_grad.as_bf16_mut_ptr(),
                                    if need_ca_bwd { Some(d_handoff_ptr as *const u16) } else { None },
                                    next_gm,
                                    mode,
                                    blk_h_ptrs[blk_idx],
                                )?;
                                if next_gm.is_some() {
                                    pending_mlp_dsub = Some(d_handoff_ptr as *const u16);
                                }
                            }
                        }
                    },
                    BlockCacheSlot::MlpOnly { d_norm_mlp, d_z1 } => {
                        if !need_ca_bwd {
                            unsafe {
                                self.run_sublayer_mlp_bwd_from_raw(
                                    dev,
                                    &blk_scope,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    tok_per_frame,
                                    std::ptr::null(),
                                    d_norm_mlp.as_bf16_ptr(),
                                    d_z1.as_bf16_ptr(),
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    None,
                                    ws.d_x_grad.as_bf16_mut_ptr(),
                                    false,
                                    None,
                                    None,
                                    mode,
                                    blk_h_ptrs[blk_idx],
                                    blk_mlp_h1_ptrs[blk_idx].map(|p| p as *const u16),
                                )?;
                            }
                        } else {
                            let d_mod_sa = blk_scope.alloc_bf16(t_frames * 3 * DIT_DIM)?;
                            let d_norm_sa = blk_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_sa_qkv_lhd = blk_scope.alloc_bf16(l * 3 * DIT_DIM)?;
                            let d_sa_q_norm = blk_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_sa_k_norm = blk_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_sa_attn_lhd = blk_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_sa_lse = blk_scope.alloc_f32(DIT_HEADS * l)?;
                            let d_x1 = blk_scope.alloc_bf16(l * DIT_DIM)?;

                            unsafe {
                                self.run_sublayer_sa_fwd_to_raw(
                                    dev,
                                    &blk_scope,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    tok_per_frame,
                                    d_x0.as_bf16_ptr(),
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    ws.d_rope_cos.as_f32_ptr(),
                                    ws.d_rope_sin.as_f32_ptr(),
                                    mode,
                                    ws.d_x.as_bf16_mut_ptr(),
                                    d_mod_sa.as_bf16_mut_ptr(),
                                    d_norm_sa.as_bf16_mut_ptr(),
                                    d_sa_qkv_lhd.as_bf16_mut_ptr(),
                                    d_sa_q_norm.as_bf16_mut_ptr(),
                                    d_sa_k_norm.as_bf16_mut_ptr(),
                                    d_sa_attn_lhd.as_bf16_mut_ptr(),
                                    d_sa_lse.as_f32_mut_ptr(),
                                    d_x1.as_bf16_mut_ptr(),
                                    false,
                                    None,
                                    BlockHCachePtrs::default(),
                                )?;
                            }
                            {
                                let ca_scope = blk_scope.child()?;
                                let d_mod_ca = ca_scope.alloc_bf16(t_frames * 3 * DIT_DIM)?;
                                let d_norm_ca = ca_scope.alloc_bf16(l * DIT_DIM)?;
                                let d_ca_q_lhd = ca_scope.alloc_bf16(l * DIT_DIM)?;
                                let d_ca_k_lhd = ca_scope.alloc_bf16(ctx_len * DIT_DIM)?;
                                let d_ca_q_norm = ca_scope.alloc_bf16(l * DIT_DIM)?;
                                let d_ca_k_norm = ca_scope.alloc_bf16(ctx_len * DIT_DIM)?;
                                let d_ca_v_lhd = ca_scope.alloc_bf16(ctx_len * DIT_DIM)?;
                                let d_ca_attn_lhd = ca_scope.alloc_bf16(l * DIT_DIM)?;
                                let d_ca_lse = ca_scope.alloc_f32(DIT_HEADS * l)?;
                                let d_x2 = ca_scope.alloc_bf16(l * DIT_DIM)?;

                                unsafe {
                                    self.run_sublayer_ca_fwd_to_raw(
                                        dev,
                                        &ca_scope,
                                        blk_idx,
                                        t_frames,
                                        l,
                                        ctx_len,
                                        tok_per_frame,
                                        d_x1.as_bf16_ptr(),
                                        ws.d_ctx.as_bf16_ptr(),
                                        &ws.d_t_emb_silu,
                                        &ws.d_adaln_lora,
                                        mode,
                                        ws.d_x.as_bf16_mut_ptr(),
                                        d_mod_ca.as_bf16_mut_ptr(),
                                        d_norm_ca.as_bf16_mut_ptr(),
                                        d_ca_q_lhd.as_bf16_mut_ptr(),
                                        d_ca_k_lhd.as_bf16_mut_ptr(),
                                        d_ca_q_norm.as_bf16_mut_ptr(),
                                        d_ca_k_norm.as_bf16_mut_ptr(),
                                        d_ca_v_lhd.as_bf16_mut_ptr(),
                                        d_ca_attn_lhd.as_bf16_mut_ptr(),
                                        d_ca_lse.as_f32_mut_ptr(),
                                        d_x2.as_bf16_mut_ptr(),
                                        false,
                                        None,
                                        BlockHCachePtrs::default(),
                                    )?;
                                    let d_handoff_ptr = ws.d_x.as_bf16_mut_ptr();
                                    self.run_sublayer_mlp_bwd_from_raw(
                                        dev,
                                        &ca_scope,
                                        blk_idx,
                                        t_frames,
                                        l,
                                        tok_per_frame,
                                        d_x2.as_bf16_ptr(),
                                        d_norm_mlp.as_bf16_ptr(),
                                        d_z1.as_bf16_ptr(),
                                        &ws.d_t_emb_silu,
                                        &ws.d_adaln_lora,
                                        None,
                                        ws.d_x_grad.as_bf16_mut_ptr(),
                                        true,
                                        None,
                                        Some((d_mod_ca.as_bf16_ptr(), d_handoff_ptr)),
                                        mode,
                                        blk_h_ptrs[blk_idx],
                                        blk_mlp_h1_ptrs[blk_idx].map(|p| p as *const u16),
                                    )?;
                                    self.run_sublayer_ca_bwd_from_raw(
                                        dev,
                                        &ca_scope,
                                        blk_idx,
                                        l,
                                        ctx_len,
                                        tok_per_frame,
                                        d_x1.as_bf16_ptr(),
                                        ws.d_ctx.as_bf16_ptr(),
                                        d_mod_ca.as_bf16_ptr(),
                                        d_norm_ca.as_bf16_ptr(),
                                        d_ca_q_lhd.as_bf16_ptr(),
                                        d_ca_k_lhd.as_bf16_ptr(),
                                        d_ca_q_norm.as_bf16_ptr(),
                                        d_ca_k_norm.as_bf16_ptr(),
                                        d_ca_v_lhd.as_bf16_ptr(),
                                        d_ca_attn_lhd.as_bf16_ptr(),
                                        d_ca_lse.as_f32_ptr(),
                                        ws.d_x_grad.as_bf16_mut_ptr(),
                                        need_sa_bwd,
                                        Some(d_handoff_ptr as *const u16),
                                        if need_sa_bwd { Some((d_mod_sa.as_bf16_ptr(), d_handoff_ptr)) } else { None },
                                        mode,
                                        BlockHCachePtrs::default(),
                                    )?;
                                }
                            }
                            if need_sa_bwd {
                                unsafe {
                                    let d_handoff_ptr = ws.d_x.as_bf16_mut_ptr();
                                    let next_gm = prev_mlp_mod.map(|m| (m, d_handoff_ptr));
                                    self.run_sublayer_sa_bwd_from_raw(
                                        dev,
                                        &blk_scope,
                                        blk_idx,
                                        l,
                                        tok_per_frame,
                                        d_x0.as_bf16_ptr(),
                                        ws.d_rope_cos.as_f32_ptr(),
                                        ws.d_rope_sin.as_f32_ptr(),
                                        d_mod_sa.as_bf16_ptr(),
                                        d_norm_sa.as_bf16_ptr(),
                                        d_sa_qkv_lhd.as_bf16_ptr(),
                                        d_sa_q_norm.as_bf16_ptr(),
                                        d_sa_k_norm.as_bf16_ptr(),
                                        d_sa_attn_lhd.as_bf16_ptr(),
                                        d_sa_lse.as_f32_ptr(),
                                        ws.d_x_grad.as_bf16_mut_ptr(),
                                        Some(d_handoff_ptr as *const u16),
                                        next_gm,
                                        mode,
                                        BlockHCachePtrs::default(),
                                    )?;
                                    if next_gm.is_some() {
                                        pending_mlp_dsub = Some(d_handoff_ptr as *const u16);
                                    }
                                }
                            }
                        }
                    }
                    BlockCacheSlot::InputOnly => {
                        let blk = &self.blocks[blk_idx];
                        let d_mod_sa = blk_scope.alloc_bf16(t_frames * 3 * DIT_DIM)?;
                        let d_norm_sa = blk_scope.alloc_bf16(l * DIT_DIM)?;
                        let d_sa_qkv_lhd = blk_scope.alloc_bf16(l * 3 * DIT_DIM)?;
                        let d_sa_q_norm = blk_scope.alloc_bf16(l * DIT_DIM)?;
                        let d_sa_k_norm = blk_scope.alloc_bf16(l * DIT_DIM)?;
                        let d_sa_attn_lhd = blk_scope.alloc_bf16(l * DIT_DIM)?;
                        let d_sa_lse = blk_scope.alloc_f32(DIT_HEADS * l)?;
                        let d_x1 = blk_scope.alloc_bf16(l * DIT_DIM)?;

                        unsafe {
                            self.run_sublayer_sa_fwd_to_raw(
                                dev,
                                &blk_scope,
                                blk_idx,
                                t_frames,
                                l,
                                tok_per_frame,
                                d_x0.as_bf16_ptr(),
                                &ws.d_t_emb_silu,
                                &ws.d_adaln_lora,
                                ws.d_rope_cos.as_f32_ptr(),
                                ws.d_rope_sin.as_f32_ptr(),
                                mode,
                                ws.d_x.as_bf16_mut_ptr(),
                                d_mod_sa.as_bf16_mut_ptr(),
                                d_norm_sa.as_bf16_mut_ptr(),
                                d_sa_qkv_lhd.as_bf16_mut_ptr(),
                                d_sa_q_norm.as_bf16_mut_ptr(),
                                d_sa_k_norm.as_bf16_mut_ptr(),
                                d_sa_attn_lhd.as_bf16_mut_ptr(),
                                d_sa_lse.as_f32_mut_ptr(),
                                d_x1.as_bf16_mut_ptr(),
                                false,
                                None,
                                BlockHCachePtrs::default(),
                            )?;
                        }
                        {
                            let ca_scope = blk_scope.child()?;
                            let d_mod_ca = ca_scope.alloc_bf16(t_frames * 3 * DIT_DIM)?;
                            let d_norm_ca = ca_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_ca_q_lhd = ca_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_ca_k_lhd = ca_scope.alloc_bf16(ctx_len * DIT_DIM)?;
                            let d_ca_q_norm = ca_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_ca_k_norm = ca_scope.alloc_bf16(ctx_len * DIT_DIM)?;
                            let d_ca_v_lhd = ca_scope.alloc_bf16(ctx_len * DIT_DIM)?;
                            let d_ca_attn_lhd = ca_scope.alloc_bf16(l * DIT_DIM)?;
                            let d_ca_lse = ca_scope.alloc_f32(DIT_HEADS * l)?;
                            let d_x2 = ca_scope.alloc_bf16(l * DIT_DIM)?;

                            unsafe {
                                self.run_sublayer_ca_fwd_to_raw(
                                    dev,
                                    &ca_scope,
                                    blk_idx,
                                    t_frames,
                                    l,
                                    ctx_len,
                                    tok_per_frame,
                                    d_x1.as_bf16_ptr(),
                                    ws.d_ctx.as_bf16_ptr(),
                                    &ws.d_t_emb_silu,
                                    &ws.d_adaln_lora,
                                    mode,
                                    ws.d_x.as_bf16_mut_ptr(),
                                    d_mod_ca.as_bf16_mut_ptr(),
                                    d_norm_ca.as_bf16_mut_ptr(),
                                    d_ca_q_lhd.as_bf16_mut_ptr(),
                                    d_ca_k_lhd.as_bf16_mut_ptr(),
                                    d_ca_q_norm.as_bf16_mut_ptr(),
                                    d_ca_k_norm.as_bf16_mut_ptr(),
                                    d_ca_v_lhd.as_bf16_mut_ptr(),
                                    d_ca_attn_lhd.as_bf16_mut_ptr(),
                                    d_ca_lse.as_f32_mut_ptr(),
                                    d_x2.as_bf16_mut_ptr(),
                                    false,
                                    None,
                                    BlockHCachePtrs::default(),
                                )?;
                            }
                            let d_handoff_ptr = ws.d_x.as_bf16_mut_ptr();
                            {
                                let mlp_scope = ca_scope.child()?;
                                let d_mod = mlp_scope.alloc_bf16(t_frames * 3 * DIT_DIM)?;
                                {
                                    let mod_tmp = mlp_scope.child()?;
                                    let d_mod_mid = mod_tmp.alloc_bf16(t_frames * DIT_ADALN_LORA_DIM)?;
                                    compute_adaln_mod(
                                        dev,
                                        t_frames,
                                        3,
                                        &ws.d_t_emb_silu,
                                        &ws.d_adaln_lora,
                                        &blk.adaln_mlp,
                                        &d_mod_mid,
                                        &d_mod,
                                    )?;
                                }
                                let d_norm = mlp_scope.alloc_bf16(l * DIT_DIM)?;
                                let d_z1 = mlp_scope.alloc_bf16(l * DIT_MLP_DIM)?;
                                unsafe {
                                    dev.layernorm_adaln_bf16_raw(
                                        d_x2.as_bf16_ptr(),
                                        d_mod.as_bf16_ptr(),
                                        d_norm.as_bf16_mut_ptr(),
                                        l_i,
                                        dim_i,
                                        tpf_i,
                                        mod3_stride,
                                        DIT_EPS,
                                    )?;
                                    fwd_linear_mode(
                                        dev,
                                        &mlp_scope,
                                        blk_idx,
                                        LoraTargetKind::MlpLayer1,
                                        d_norm.as_bf16_ptr(),
                                        blk.mlp_fc1.as_bf16_ptr(),
                                        mode,
                                        d_z1.as_bf16_mut_ptr(),
                                        l,
                                        DIT_DIM,
                                        DIT_MLP_DIM,
                                        None,
                                    )?;
                                    self.run_sublayer_mlp_bwd_from_raw(
                                        dev,
                                        &mlp_scope,
                                        blk_idx,
                                        t_frames,
                                        l,
                                        tok_per_frame,
                                        d_x2.as_bf16_ptr(),
                                        d_norm.as_bf16_ptr(),
                                        d_z1.as_bf16_ptr(),
                                        &ws.d_t_emb_silu,
                                        &ws.d_adaln_lora,
                                        Some(d_mod.as_bf16_ptr()),
                                        ws.d_x_grad.as_bf16_mut_ptr(),
                                        need_ca_bwd,
                                        None,
                                        if need_ca_bwd { Some((d_mod_ca.as_bf16_ptr(), d_handoff_ptr)) } else { None },
                                        mode,
                                        BlockHCachePtrs::default(),
                                        None,
                                    )?;
                                }
                            }
                            if need_ca_bwd {
                                unsafe {
                                    self.run_sublayer_ca_bwd_from_raw(
                                        dev,
                                        &ca_scope,
                                        blk_idx,
                                        l,
                                        ctx_len,
                                        tok_per_frame,
                                        d_x1.as_bf16_ptr(),
                                        ws.d_ctx.as_bf16_ptr(),
                                        d_mod_ca.as_bf16_ptr(),
                                        d_norm_ca.as_bf16_ptr(),
                                        d_ca_q_lhd.as_bf16_ptr(),
                                        d_ca_k_lhd.as_bf16_ptr(),
                                        d_ca_q_norm.as_bf16_ptr(),
                                        d_ca_k_norm.as_bf16_ptr(),
                                        d_ca_v_lhd.as_bf16_ptr(),
                                        d_ca_attn_lhd.as_bf16_ptr(),
                                        d_ca_lse.as_f32_ptr(),
                                        ws.d_x_grad.as_bf16_mut_ptr(),
                                        need_sa_bwd,
                                        Some(d_handoff_ptr as *const u16),
                                        if need_sa_bwd { Some((d_mod_sa.as_bf16_ptr(), d_handoff_ptr)) } else { None },
                                        mode,
                                        BlockHCachePtrs::default(),
                                    )?;
                                }
                            }
                        }
                        if need_sa_bwd {
                            unsafe {
                                let d_handoff_ptr = ws.d_x.as_bf16_mut_ptr();
                                let next_gm = prev_mlp_mod.map(|m| (m, d_handoff_ptr));
                                self.run_sublayer_sa_bwd_from_raw(
                                    dev,
                                    &blk_scope,
                                    blk_idx,
                                    l,
                                    tok_per_frame,
                                    d_x0.as_bf16_ptr(),
                                    ws.d_rope_cos.as_f32_ptr(),
                                    ws.d_rope_sin.as_f32_ptr(),
                                    d_mod_sa.as_bf16_ptr(),
                                    d_norm_sa.as_bf16_ptr(),
                                    d_sa_qkv_lhd.as_bf16_ptr(),
                                    d_sa_q_norm.as_bf16_ptr(),
                                    d_sa_k_norm.as_bf16_ptr(),
                                    d_sa_attn_lhd.as_bf16_ptr(),
                                    d_sa_lse.as_f32_ptr(),
                                    ws.d_x_grad.as_bf16_mut_ptr(),
                                    if need_ca_bwd { Some(d_handoff_ptr as *const u16) } else { None },
                                    next_gm,
                                    mode,
                                    BlockHCachePtrs::default(),
                                )?;
                                if next_gm.is_some() {
                                    pending_mlp_dsub = Some(d_handoff_ptr as *const u16);
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })();

        if let Err(e) = bwd_res {
            match mode {
                TrainOrEvalMode::Train {
                    trainable,
                    trainable_mask,
                    ..
                } => {
                    let _ = trainable.zero_grads_masked(*trainable_mask);
                }
                TrainOrEvalMode::Woodbury { accumulators, .. } => {
                    for acc in accumulators.values_mut() {
                        acc.tainted = true;
                    }
                }
            }
            return Err(e);
        }

        dev.sync()?;
        let loss = ws.d_loss_scalar.copy_to_f32(1)?[0];
        if !loss.is_finite() {
            match mode {
                TrainOrEvalMode::Train {
                    trainable,
                    trainable_mask,
                    ..
                } => {
                    let _ = trainable.zero_grads_masked(*trainable_mask);
                }
                TrainOrEvalMode::Woodbury { accumulators, .. } => {
                    for acc in accumulators.values_mut() {
                        acc.tainted = true;
                    }
                }
            }
            return Err(format!("forward_checkpointed_backward_core non-finite MSE loss: {loss}"));
        }
        dev.profile_flush_pass()?;
        Ok(loss)
    }

    /// Convenience one-shot forward allocating a temporary `DiTWorkspace`.
    /// Returns `(pred_latent_ncthw, scratch_peak_bytes)`.
    pub fn forward(
        &self,
        dev: &CudaDevice,
        latent: &[Bf16],
        t_frames: usize,
        h: usize,
        w: usize,
        timesteps: &[f32],
        context: &[Bf16],
        ctx_len: usize,
    ) -> Result<(Vec<Bf16>, usize), String> {
        let mut ws = DiTWorkspace::new(t_frames, h, w, ctx_len)?;
        let pred = self.forward_with_workspace(dev, &mut ws, latent, timesteps, context)?;
        Ok((pred, ws.scratch_peak_bytes()))
    }

    fn block_weight_slice_mut(
        &mut self,
        blk_idx: usize,
        kind: LoraTargetKind,
    ) -> Option<(*mut c_void, usize)> {
        let blk = self.blocks.get_mut(blk_idx)?;
        Some(match kind {
            LoraTargetKind::SelfQ => blk.self_attn.qkv_slice_mut(0),
            LoraTargetKind::SelfK => blk.self_attn.qkv_slice_mut(1),
            LoraTargetKind::SelfV => blk.self_attn.qkv_slice_mut(2),
            LoraTargetKind::SelfOut => (
                blk.self_attn.output_proj.as_mut_ptr(),
                blk.self_attn.output_proj.len_bytes(),
            ),
            LoraTargetKind::CrossQ => blk.cross_attn.qkv_slice_mut(0),
            LoraTargetKind::CrossK => blk.cross_attn.qkv_slice_mut(1),
            LoraTargetKind::CrossV => blk.cross_attn.qkv_slice_mut(2),
            LoraTargetKind::CrossOut => (
                blk.cross_attn.output_proj.as_mut_ptr(),
                blk.cross_attn.output_proj.len_bytes(),
            ),
            LoraTargetKind::MlpLayer1 => (blk.mlp_fc1.as_mut_ptr(), blk.mlp_fc1.len_bytes()),
            LoraTargetKind::MlpLayer2 => (blk.mlp_fc2.as_mut_ptr(), blk.mlp_fc2.len_bytes()),
        })
    }

    /// Temporarily merges `scale * (up @ down)` from `overlay` into the affected base weights in FP32 (single
    /// BF16 rounding), executes `f(&*self)`, and unconditionally restores all original BF16 base weights via a Drop guard.
    pub fn with_merged_overlay<T, F>(
        &mut self,
        dev: &CudaDevice,
        overlay: &LoraOverlay,
        scale: f32,
        f: F,
    ) -> Result<T, String>
    where
        F: FnOnce(&Self) -> Result<T, String>,
    {
        struct MergeGuard<'a> {
            dit: &'a mut AnimaDiT,
            backups: Vec<(usize, LoraTargetKind, GpuBuf)>,
        }
        impl MergeGuard<'_> {
            fn restore_inner(&mut self) -> Result<(), String> {
                for (blk_idx, kind, backup) in self.backups.drain(..) {
                    let Some((w_ptr, w_bytes)) = self.dit.block_weight_slice_mut(blk_idx, kind) else {
                        return Err(format!("with_merged_overlay restore missing block {blk_idx} {kind:?}"));
                    };
                    if w_bytes != backup.len_bytes() {
                        return Err(format!(
                            "with_merged_overlay restore size mismatch block {blk_idx} {kind:?}: {} != {}",
                            w_bytes,
                            backup.len_bytes()
                        ));
                    }
                    let rc = unsafe { tsuki_cuda_memcpy_d2d(w_ptr, backup.as_ptr(), backup.len_bytes()) };
                    check_rc(rc, "with_merged_overlay restore memcpy_d2d")?;
                }
                Ok(())
            }
            fn restore(mut self) -> Result<(), String> {
                self.restore_inner()
            }
        }
        impl Drop for MergeGuard<'_> {
            fn drop(&mut self) {
                if !self.backups.is_empty() {
                    if let Err(e) = self.restore_inner() {
                        eprintln!("[warn] with_merged_overlay Drop restore failed: {e}");
                    }
                }
            }
        }

        if scale == 0.0 || overlay.pairs.is_empty() {
            return f(self);
        }
        overlay.validate(self.blocks.len(), DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM)?;

        let max_elems = overlay
            .pairs
            .values()
            .filter(|p| p.rank > 0)
            .map(|p| p.out_dim * p.in_dim)
            .max()
            .unwrap_or(0);
        if max_elems == 0 {
            return f(self);
        }

        let mut d_delta_f32 = GpuBuf::alloc_f32(max_elems)?;
        let mut guard = MergeGuard {
            dit: self,
            backups: Vec::with_capacity(overlay.pairs.len()),
        };

        for (&(blk_idx, kind), pair) in &overlay.pairs {
            if pair.rank == 0 {
                continue;
            }
            let elems = pair.out_dim * pair.in_dim;
            let expected_bytes = elems * std::mem::size_of::<Bf16>();
            let w_ptr = {
                let (slice_ptr, slice_bytes) = guard
                    .dit
                    .block_weight_slice_mut(blk_idx, kind)
                    .ok_or_else(|| format!("with_merged_overlay missing block {blk_idx} {kind:?}"))?;
                if slice_bytes != expected_bytes {
                    return Err(format!(
                        "with_merged_overlay weight size mismatch block {blk_idx} {kind:?}: {slice_bytes} != {expected_bytes}",
                    ));
                }
                let mut backup = GpuBuf::alloc(expected_bytes)?;
                let rc = unsafe { tsuki_cuda_memcpy_d2d(backup.as_mut_ptr(), slice_ptr as *const c_void, expected_bytes) };
                check_rc(rc, "with_merged_overlay backup memcpy_d2d")?;
                let ptr = slice_ptr.cast::<u16>();
                guard.backups.push((blk_idx, kind, backup));
                ptr
            };
            unsafe {
                dev.gemm_f32_raw(
                    pair.up.as_f32_ptr(),
                    pair.down.as_f32_ptr(),
                    d_delta_f32.as_f32_mut_ptr(),
                    pair.out_dim as i32,
                    pair.in_dim as i32,
                    pair.rank as i32,
                    false,
                    false,
                    1.0,
                    0.0,
                )?;
                dev.add_f32_to_bf16_raw(d_delta_f32.as_f32_ptr(), w_ptr, scale, elems as i64)?;
            }
        }
        drop(d_delta_f32);
        dev.sync()?;

        let res = f(&*guard.dit);
        let restore_res = guard.restore();
        dev.sync()?;
        restore_res?;
        res
    }
}

pub fn compute_model_fingerprint(
    checkpoint_path: Option<&Path>,
    num_blocks: usize,
) -> Result<String, String> {
    use std::io::{Read, Seek, SeekFrom};
    fn read_chunk_up_to(f: &mut std::fs::File, buf: &mut [u8]) -> std::io::Result<usize> {
        let mut filled = 0usize;
        while filled < buf.len() {
            match f.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(filled)
    }

    let mut h = crate::dataset::Sha256::new();
    if let Some(p) = checkpoint_path {
        if p.exists() {
            let meta = std::fs::metadata(p)
                .map_err(|e| format!("Failed stating checkpoint {}: {e}", p.display()))?;
            let file_len = meta.len();
            let base = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.safetensors");
            h.update(format!("{base}:{file_len}").as_bytes());
            let mut f = std::fs::File::open(p)
                .map_err(|e| format!("Failed opening checkpoint {}: {e}", p.display()))?;
            let mut buf = vec![0u8; 65536];
            let n1 = read_chunk_up_to(&mut f, &mut buf)
                .map_err(|e| format!("Failed reading checkpoint header {}: {e}", p.display()))?;
            h.update(&buf[..n1]);
            if file_len > 131072 {
                let mid_off = (file_len / 2).saturating_sub(32768);
                f.seek(SeekFrom::Start(mid_off))
                    .map_err(|e| format!("Failed seeking checkpoint {}: {e}", p.display()))?;
                let n2 = read_chunk_up_to(&mut f, &mut buf)
                    .map_err(|e| format!("Failed reading checkpoint middle {}: {e}", p.display()))?;
                h.update(&buf[..n2]);
            }
            if file_len > 65536 {
                let tail_off = file_len.saturating_sub(65536);
                f.seek(SeekFrom::Start(tail_off))
                    .map_err(|e| format!("Failed seeking checkpoint tail {}: {e}", p.display()))?;
                let n3 = read_chunk_up_to(&mut f, &mut buf)
                    .map_err(|e| format!("Failed reading checkpoint tail {}: {e}", p.display()))?;
                h.update(&buf[..n3]);
            }
            return Ok(h.finalize_hex()[..24].to_string());
        }
    }
    h.update(format!("anima_dit:blocks={num_blocks}:dim={DIT_DIM}:mlp={DIT_MLP_DIM}").as_bytes());
    Ok(h.finalize_hex()[..24].to_string())
}

#[cfg(test)]
mod tests;
