use std::collections::BTreeMap;

use crate::bf16::Bf16;
use crate::cuda_ffi::CudaDevice;
use crate::lora::LoraTargetKind;
use crate::vram::{checked_align_up, GpuBuf, VramArena, VRAM_ALIGN_BYTES};

use super::lora_ops::lora_h_cache_enabled;
use super::{
    build_rope_3d_cos_sin, mask_has, DIT_ADALN_LORA_DIM, DIT_CTX_DIM, DIT_DIM, DIT_HEADS,
    DIT_HEAD_DIM, DIT_IN_CHANNELS, DIT_MLP_DIM, DIT_MSE_PARTIAL_CAP, DIT_NUM_BLOCKS,
    DIT_PATCH_IN_DIM, DIT_PATCH_OUT_DIM,
};

#[inline]
fn align_bf16_slot_bytes(elems: usize) -> Result<usize, String> {
    let bytes = elems
        .checked_mul(std::mem::size_of::<Bf16>())
        .ok_or_else(|| "DiTWorkspace slot byte size overflow".to_string())?;
    checked_align_up(bytes.max(1), VRAM_ALIGN_BYTES)
        .ok_or_else(|| "DiTWorkspace slot alignment overflow".to_string())
}

/// Host-side prefix block inputs cache for fast `DepthBudgetAllocator` group probes.
pub struct DiTBlockPrefixCache {
    pub t_frames: usize,
    pub h: usize,
    pub w: usize,
    pub ctx_len: usize,
    pub block_inputs_bf16: BTreeMap<usize, Vec<Bf16>>,
    pub t_emb_silu_bf16: Vec<Bf16>,
    pub adaln_lora_bf16: Vec<Bf16>,
    pub context_bf16: Vec<Bf16>,
    pub base_velocity_bf16: Vec<Bf16>,
}

/// Reusable GPU workspace holding persistent tensors, pre-uploaded 3D RoPE, and an exact-sized scratch arena.
pub struct DiTWorkspace {
    pub(super) t_frames: usize,
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) ctx_len: usize,
    pub(super) tok_per_frame: usize,
    pub(super) l: usize,
    pub(super) max_lora_rank: usize,
    cap_t_frames: usize,
    cap_l: usize,
    cap_expected_lat: usize,
    cap_ctx_len: usize,
    pub(super) d_x: GpuBuf,
    pub(super) d_ctx: GpuBuf,
    pub(super) d_rope_cos: GpuBuf,
    pub(super) d_rope_sin: GpuBuf,
    pub(super) d_t_emb_silu: GpuBuf,
    pub(super) d_adaln_lora: GpuBuf,
    pub(super) d_out_ncthw: GpuBuf,
    pub(super) scratch: VramArena,
}

impl DiTWorkspace {
    pub fn new(t_frames: usize, h: usize, w: usize, ctx_len: usize) -> Result<Self, String> {
        Self::new_with_max_lora_rank(t_frames, h, w, ctx_len, 0)
    }

    /// Single source of truth for eval workspace arena capacity so `new_with_max_lora_rank`
    /// and `try_reconfigure` stay strictly consistent.
    pub fn compute_scratch_capacity(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_lora_rank: usize,
    ) -> Result<usize, String> {
        let hp = h / 2;
        let wp = w / 2;
        let tok_per_frame = hp * wp;
        let l = t_frames * tok_per_frame;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;

        let f32_ld = align_f32_slot_bytes(l * DIT_DIM)?;
        let bf16_dim_rank = align_bf16_slot_bytes(DIT_DIM * max_lora_rank)?;
        let bf16_ctx_rank = align_bf16_slot_bytes(DIT_CTX_DIM * max_lora_rank)?;
        let bf16_mlp_rank = align_bf16_slot_bytes(DIT_MLP_DIM * max_lora_rank)?;
        let lora_dd_f32 = if max_lora_rank > 0 {
            (align_bf16_slot_bytes(l * 3 * max_lora_rank)? * 2 + bf16_dim_rank * 2)
                .max(align_bf16_slot_bytes(l * max_lora_rank)? + bf16_dim_rank * 2)
        } else {
            0
        };
        let lora_ca_kv_f32 = if max_lora_rank > 0 {
            (align_bf16_slot_bytes(ctx_len * 2 * max_lora_rank)? * 2 + bf16_ctx_rank + bf16_dim_rank)
                .max(align_bf16_slot_bytes(ctx_len * max_lora_rank)? + bf16_ctx_rank + bf16_dim_rank)
        } else {
            0
        };
        let lora_mlp_f32 = if max_lora_rank > 0 {
            (align_bf16_slot_bytes(l * max_lora_rank)? + bf16_dim_rank + bf16_mlp_rank)
                .max(align_f32_slot_bytes(l * DIT_MLP_DIM)?)
        } else {
            // Allow layer activation capture in F32 (e.g., Canary U0 extraction on MLP L2)
            align_f32_slot_bytes(l * DIT_MLP_DIM)?
        };

        let init_bytes = align_bf16_slot_bytes(expected_lat)?
            + align_bf16_slot_bytes(l * DIT_PATCH_IN_DIM)?
            + align_bf16_slot_bytes(t_frames * DIT_DIM)? * 2;
        let sa_bytes = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)?
            + align_bf16_slot_bytes(l * DIT_DIM)? * 5
            + lora_dd_f32.max(f32_ld);
        let ca_bytes = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)?
            + align_bf16_slot_bytes(l * DIT_DIM)? * 3
            + align_bf16_slot_bytes(ctx_len * DIT_DIM)? * 2
            + lora_dd_f32
                .max(lora_ca_kv_f32)
                .max(f32_ld)
                .max(align_f32_slot_bytes(ctx_len * DIT_CTX_DIM)?);
        let mlp_bytes = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)?
            + align_bf16_slot_bytes(l * DIT_DIM)?
            + align_bf16_slot_bytes(l * DIT_MLP_DIM)?
            + lora_mlp_f32;
        let final_bytes = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 2 * DIT_DIM)?
            + align_bf16_slot_bytes(l * DIT_DIM)?
            + align_bf16_slot_bytes(l * DIT_PATCH_OUT_DIM)?;

        Ok(init_bytes
            .max(sa_bytes)
            .max(ca_bytes)
            .max(mlp_bytes)
            .max(final_bytes))
    }

    pub fn new_with_max_lora_rank(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_lora_rank: usize,
    ) -> Result<Self, String> {
        if t_frames == 0 || h == 0 || w == 0 || (h & 1) != 0 || (w & 1) != 0 || ctx_len == 0 {
            return Err(format!(
                "DiTWorkspace::new invalid geometry T={t_frames}, H={h}, W={w}, ctx_len={ctx_len}"
            ));
        }
        let hp = h / 2;
        let wp = w / 2;
        let tok_per_frame = hp * wp;
        let l = t_frames * tok_per_frame;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;
        let scratch_cap = Self::compute_scratch_capacity(t_frames, h, w, ctx_len, max_lora_rank)?;

        let d_x = GpuBuf::alloc_bf16(l * DIT_DIM)?;
        let d_ctx = GpuBuf::alloc_bf16(ctx_len * DIT_CTX_DIM)?;
        let mut d_rope_cos = GpuBuf::alloc_f32(l * (DIT_HEAD_DIM / 2))?;
        let mut d_rope_sin = GpuBuf::alloc_f32(l * (DIT_HEAD_DIM / 2))?;
        let d_t_emb_silu = GpuBuf::alloc_bf16(t_frames * DIT_DIM)?;
        let d_adaln_lora = GpuBuf::alloc_bf16(t_frames * 3 * DIT_DIM)?;
        let d_out_ncthw = GpuBuf::alloc_bf16(expected_lat)?;
        let scratch = VramArena::new(scratch_cap)?;

        let (rope_cos, rope_sin) = build_rope_3d_cos_sin(t_frames, hp, wp);
        d_rope_cos.copy_from_f32(&rope_cos)?;
        d_rope_sin.copy_from_f32(&rope_sin)?;

        Ok(Self {
            t_frames,
            h,
            w,
            ctx_len,
            tok_per_frame,
            l,
            max_lora_rank,
            cap_t_frames: t_frames,
            cap_l: l,
            cap_expected_lat: expected_lat,
            cap_ctx_len: ctx_len,
            d_x,
            d_ctx,
            d_rope_cos,
            d_rope_sin,
            d_t_emb_silu,
            d_adaln_lora,
            d_out_ncthw,
            scratch,
        })
    }

    /// Reconfigures geometry in-place when all buffers and scratch arena already fit, avoiding VRAM free/malloc.
    pub fn try_reconfigure(
        &mut self,
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_lora_rank: usize,
    ) -> Result<bool, String> {
        if t_frames == 0 || h == 0 || w == 0 || (h & 1) != 0 || (w & 1) != 0 || ctx_len == 0 {
            return Err(format!(
                "DiTWorkspace::try_reconfigure invalid geometry T={t_frames}, H={h}, W={w}, ctx_len={ctx_len}"
            ));
        }
        if self.t_frames == t_frames
            && self.h == h
            && self.w == w
            && self.ctx_len == ctx_len
            && max_lora_rank <= self.max_lora_rank
        {
            return Ok(true);
        }
        let hp = h / 2;
        let wp = w / 2;
        let tok_per_frame = hp * wp;
        let l = t_frames * tok_per_frame;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;
        if t_frames > self.cap_t_frames
            || l > self.cap_l
            || expected_lat > self.cap_expected_lat
            || ctx_len > self.cap_ctx_len
            || max_lora_rank > self.max_lora_rank
        {
            return Ok(false);
        }
        let needed_scratch = Self::compute_scratch_capacity(t_frames, h, w, ctx_len, max_lora_rank)?;
        if needed_scratch > self.scratch.capacity_bytes() {
            return Ok(false);
        }
        if (self.t_frames, self.h, self.w) != (t_frames, h, w) {
            let (rope_cos, rope_sin) = build_rope_3d_cos_sin(t_frames, hp, wp);
            self.d_rope_cos.copy_from_f32(&rope_cos)?;
            self.d_rope_sin.copy_from_f32(&rope_sin)?;
        }
        self.t_frames = t_frames;
        self.h = h;
        self.w = w;
        self.ctx_len = ctx_len;
        self.tok_per_frame = tok_per_frame;
        self.l = l;
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn d_x_addr(&self) -> usize {
        self.d_x.as_ptr() as usize
    }

    #[inline]
    pub fn t_frames(&self) -> usize {
        self.t_frames
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.h
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.w
    }

    #[inline]
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    #[inline]
    pub fn persistent_bytes(&self) -> usize {
        self.d_x.len_bytes()
            + self.d_ctx.len_bytes()
            + self.d_rope_cos.len_bytes()
            + self.d_rope_sin.len_bytes()
            + self.d_t_emb_silu.len_bytes()
            + self.d_adaln_lora.len_bytes()
            + self.d_out_ncthw.len_bytes()
    }

    #[inline]
    pub fn scratch_capacity_bytes(&self) -> usize {
        self.scratch.capacity_bytes()
    }

    #[inline]
    pub fn scratch_peak_bytes(&self) -> usize {
        self.scratch.peak_bytes()
    }

    #[inline]
    pub fn total_vram_bytes(&self) -> usize {
        self.persistent_bytes() + self.scratch.capacity_bytes()
    }
}

#[inline]
fn align_f32_slot_bytes(elems: usize) -> Result<usize, String> {
    let bytes = elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "DiTTrainWorkspace slot byte size overflow".to_string())?;
    checked_align_up(bytes.max(1), VRAM_ALIGN_BYTES)
        .ok_or_else(|| "DiTTrainWorkspace slot alignment overflow".to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradCkptMode {
    Full,
    Mlp,
    None,
    Auto,
}

impl GradCkptMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "full" => Ok(Self::Full),
            "mlp" => Ok(Self::Mlp),
            "none" => Ok(Self::None),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "Invalid --grad-ckpt mode {other:?}: expected one of full|mlp|none|auto"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Mlp => "mlp",
            Self::None => "none",
            Self::Auto => "auto",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradCkptConfig {
    pub mode: GradCkptMode,
    pub keep_blocks: Option<usize>,
    pub vram_reserve_mb: usize,
}

impl Default for GradCkptConfig {
    fn default() -> Self {
        Self {
            mode: GradCkptMode::Full,
            keep_blocks: None,
            vram_reserve_mb: 1536,
        }
    }
}

#[inline]
pub(super) fn full_cache_force_slim() -> bool {
    std::env::var("TSUKI_FULL_CACHE_SLIM")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedGradCkpt {
    pub full_blocks: usize,
    pub full_fat_blocks: usize,
    pub full_slim_blocks: usize,
    pub mlp_blocks: usize,
    pub cache_bytes: usize,
}

pub(super) struct FullFatExtras {
    pub(super) d_norm_sa: GpuBuf,
    pub(super) d_sa_q_norm: GpuBuf,
    pub(super) d_sa_k_norm: GpuBuf,
    pub(super) d_norm_ca: GpuBuf,
    pub(super) d_ca_q_norm: GpuBuf,
    pub(super) d_ca_k_norm: GpuBuf,
    pub(super) d_norm_mlp: GpuBuf,
}

impl FullFatExtras {
    pub(super) fn vram_bytes(&self) -> usize {
        self.d_norm_sa.len_bytes()
            + self.d_sa_q_norm.len_bytes()
            + self.d_sa_k_norm.len_bytes()
            + self.d_norm_ca.len_bytes()
            + self.d_ca_q_norm.len_bytes()
            + self.d_ca_k_norm.len_bytes()
            + self.d_norm_mlp.len_bytes()
    }

    pub(super) fn alloc(l: usize, ctx_len: usize) -> Result<Self, String> {
        Ok(Self {
            d_norm_sa: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_sa_q_norm: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_sa_k_norm: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_norm_ca: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_ca_q_norm: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_ca_k_norm: GpuBuf::alloc_bf16(ctx_len * DIT_DIM)?,
            d_norm_mlp: GpuBuf::alloc_bf16(l * DIT_DIM)?,
        })
    }
}

pub(super) enum BlockCacheSlot {
    InputOnly,
    MlpOnly {
        d_norm_mlp: GpuBuf,
        d_z1: GpuBuf,
    },
    Full {
        d_mod_sa: GpuBuf,
        /// Holds either interleaved `[L, 3 * DIT_DIM]` (when base SA QKV is fused)
        /// or planar `[3, L, DIT_DIM]` (when separate).
        d_sa_qkv_lhd: GpuBuf,
        d_sa_attn_lhd: GpuBuf,
        d_sa_lse: GpuBuf,
        d_x1: GpuBuf,
        d_mod_ca: GpuBuf,
        d_ca_q_lhd: GpuBuf,
        d_ca_k_lhd: GpuBuf,
        d_ca_v_lhd: GpuBuf,
        d_ca_attn_lhd: GpuBuf,
        d_ca_lse: GpuBuf,
        d_x2: GpuBuf,
        d_mod_mlp: GpuBuf,
        d_z1: GpuBuf,
        fat: Option<FullFatExtras>,
    },
}

impl BlockCacheSlot {
    pub(super) fn vram_bytes(&self) -> usize {
        match self {
            Self::InputOnly => 0,
            Self::MlpOnly { d_norm_mlp, d_z1 } => d_norm_mlp.len_bytes() + d_z1.len_bytes(),
            Self::Full {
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
                d_mod_sa.len_bytes()
                    + d_sa_qkv_lhd.len_bytes()
                    + d_sa_attn_lhd.len_bytes()
                    + d_sa_lse.len_bytes()
                    + d_x1.len_bytes()
                    + d_mod_ca.len_bytes()
                    + d_ca_q_lhd.len_bytes()
                    + d_ca_k_lhd.len_bytes()
                    + d_ca_v_lhd.len_bytes()
                    + d_ca_attn_lhd.len_bytes()
                    + d_ca_lse.len_bytes()
                    + d_x2.len_bytes()
                    + d_mod_mlp.len_bytes()
                    + d_z1.len_bytes()
                    + fat.as_ref().map_or(0, FullFatExtras::vram_bytes)
            }
        }
    }

    pub(super) const fn mlp_slot_bytes(l: usize) -> usize {
        (l * DIT_DIM + l * DIT_MLP_DIM) * std::mem::size_of::<Bf16>()
    }

    pub(super) const fn full_slim_slot_bytes(t_frames: usize, l: usize, ctx_len: usize) -> usize {
        // 8 * [L, DIT_DIM] + 2 * [ctx_len, DIT_DIM] + 1 * [L, DIT_MLP_DIM] + 3 * [t_frames, 3*DIT_DIM] BF16
        // + 2 * [DIT_HEADS, L] F32 LSE
        (8 * l * DIT_DIM
            + 2 * ctx_len * DIT_DIM
            + l * DIT_MLP_DIM
            + 3 * t_frames * 3 * DIT_DIM)
            * std::mem::size_of::<Bf16>()
            + (2 * DIT_HEADS * l) * std::mem::size_of::<f32>()
    }

    pub(super) const fn full_fat_extra_bytes(l: usize, ctx_len: usize) -> usize {
        (6 * l * DIT_DIM + ctx_len * DIT_DIM) * std::mem::size_of::<Bf16>()
    }

    #[cfg(test)]
    pub(super) const fn full_fat_slot_bytes(t_frames: usize, l: usize, ctx_len: usize) -> usize {
        Self::full_slim_slot_bytes(t_frames, l, ctx_len) + Self::full_fat_extra_bytes(l, ctx_len)
    }

    #[cfg(test)]
    pub(super) const fn full_slot_bytes(t_frames: usize, l: usize, ctx_len: usize) -> usize {
        Self::full_slim_slot_bytes(t_frames, l, ctx_len)
    }

    pub(super) fn alloc_mlp(l: usize) -> Result<Self, String> {
        Ok(Self::MlpOnly {
            d_norm_mlp: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_z1: GpuBuf::alloc_bf16(l * DIT_MLP_DIM)?,
        })
    }

    pub(super) fn alloc_full(t_frames: usize, l: usize, ctx_len: usize, fat: bool) -> Result<Self, String> {
        let fat_extras = if fat {
            Some(FullFatExtras::alloc(l, ctx_len)?)
        } else {
            None
        };
        Ok(Self::Full {
            d_mod_sa: GpuBuf::alloc_bf16(t_frames * 3 * DIT_DIM)?,
            d_sa_qkv_lhd: GpuBuf::alloc_bf16(l * 3 * DIT_DIM)?,
            d_sa_attn_lhd: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_sa_lse: GpuBuf::alloc_f32(DIT_HEADS * l)?,
            d_x1: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_mod_ca: GpuBuf::alloc_bf16(t_frames * 3 * DIT_DIM)?,
            d_ca_q_lhd: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_ca_k_lhd: GpuBuf::alloc_bf16(ctx_len * DIT_DIM)?,
            d_ca_v_lhd: GpuBuf::alloc_bf16(ctx_len * DIT_DIM)?,
            d_ca_attn_lhd: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_ca_lse: GpuBuf::alloc_f32(DIT_HEADS * l)?,
            d_x2: GpuBuf::alloc_bf16(l * DIT_DIM)?,
            d_mod_mlp: GpuBuf::alloc_bf16(t_frames * 3 * DIT_DIM)?,
            d_z1: GpuBuf::alloc_bf16(l * DIT_MLP_DIM)?,
            fat: fat_extras,
        })
    }

    pub(super) fn alloc_full_slim(t_frames: usize, l: usize, ctx_len: usize) -> Result<Self, String> {
        Self::alloc_full(t_frames, l, ctx_len, false)
    }

    pub(super) fn alloc_full_fat(t_frames: usize, l: usize, ctx_len: usize) -> Result<Self, String> {
        Self::alloc_full(t_frames, l, ctx_len, true)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct BlockHCachePtrs {
    pub(super) sa_qkv: Option<*mut u16>,
    pub(super) ca_kv: Option<*mut u16>,
    pub(super) single: [Option<*mut u16>; 10],
}

impl BlockHCachePtrs {
    #[inline]
    pub(super) fn single_ptr(self, kind: LoraTargetKind) -> Option<*mut u16> {
        self.single[kind.index()]
    }

    #[inline]
    pub(super) fn single_const_ptr(self, kind: LoraTargetKind) -> Option<*const u16> {
        self.single[kind.index()].map(|p| p as *const u16)
    }

    #[inline]
    pub(super) fn sa_qkv_const(self) -> Option<*const u16> {
        self.sa_qkv.map(|p| p as *const u16)
    }

    #[inline]
    pub(super) fn ca_kv_const(self) -> Option<*const u16> {
        self.ca_kv.map(|p| p as *const u16)
    }
}

pub(super) struct BlockLoraHCache {
    sa_qkv: Option<GpuBuf>,
    ca_kv: Option<GpuBuf>,
    single: [Option<GpuBuf>; 10],
}

impl BlockLoraHCache {
    fn vram_bytes(&self) -> usize {
        self.sa_qkv.as_ref().map(|b| b.len_bytes()).unwrap_or(0)
            + self.ca_kv.as_ref().map(|b| b.len_bytes()).unwrap_or(0)
            + self
                .single
                .iter()
                .map(|o| o.as_ref().map(|b| b.len_bytes()).unwrap_or(0))
                .sum::<usize>()
    }

    pub(super) fn ptrs(&mut self) -> BlockHCachePtrs {
        let mut single = [None; 10];
        for (i, slot) in self.single.iter_mut().enumerate() {
            single[i] = slot.as_mut().map(|b| b.as_bf16_mut_ptr());
        }
        BlockHCachePtrs {
            sa_qkv: self.sa_qkv.as_mut().map(|b| b.as_bf16_mut_ptr()),
            ca_kv: self.ca_kv.as_mut().map(|b| b.as_bf16_mut_ptr()),
            single,
        }
    }
}

pub(super) struct MlpH1Cache {
    cap_l: usize,
    eligible: Vec<bool>,
    pub(super) blocks: Vec<Option<GpuBuf>>,
}

impl MlpH1Cache {
    fn vram_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|o| o.as_ref().map(|b| b.len_bytes()).unwrap_or(0))
            .sum()
    }
}

pub(super) fn mlp_h1_cache_enabled() -> bool {
    std::env::var("TSUKI_MLP_H1_CACHE")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(true)
}

pub(super) struct LoraHCache {
    cap_l: usize,
    cap_ctx_len: usize,
    rank: usize,
    trainable_mask: u16,
    sa_qkv_packed: bool,
    ca_kv_packed: bool,
    block_kinds: Vec<u8>,
    pub(super) blocks: Vec<Option<BlockLoraHCache>>,
}

impl LoraHCache {
    fn alloc(
        cap_l: usize,
        cap_ctx_len: usize,
        rank: usize,
        trainable_mask: u16,
        sa_qkv_packed: bool,
        ca_kv_packed: bool,
        block_kinds: Vec<u8>,
    ) -> Result<Self, String> {
        let mut blocks = Vec::with_capacity(block_kinds.len());
        for &bk in &block_kinds {
            if bk == 0 {
                blocks.push(None);
                continue;
            }
            let mut sa_qkv = None;
            let mut ca_kv = None;
            let mut single: [Option<GpuBuf>; 10] = std::array::from_fn(|_| None);
            if bk == 2 {
                if sa_qkv_packed {
                    sa_qkv = Some(GpuBuf::alloc_bf16(cap_l * 3 * rank)?);
                } else {
                    for k in [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV] {
                        if mask_has(trainable_mask, k) {
                            single[k.index()] = Some(GpuBuf::alloc_bf16(cap_l * rank)?);
                        }
                    }
                }
                if ca_kv_packed {
                    ca_kv = Some(GpuBuf::alloc_bf16(cap_ctx_len * 2 * rank)?);
                } else {
                    for k in [LoraTargetKind::CrossK, LoraTargetKind::CrossV] {
                        if mask_has(trainable_mask, k) {
                            single[k.index()] = Some(GpuBuf::alloc_bf16(cap_ctx_len * rank)?);
                        }
                    }
                }
                for k in [
                    LoraTargetKind::SelfOut,
                    LoraTargetKind::CrossQ,
                    LoraTargetKind::CrossOut,
                    LoraTargetKind::MlpLayer1,
                    LoraTargetKind::MlpLayer2,
                ] {
                    if mask_has(trainable_mask, k) {
                        single[k.index()] = Some(GpuBuf::alloc_bf16(cap_l * rank)?);
                    }
                }
            } else {
                // MlpOnly block caches MLP forward intermediates only.
                for k in [LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
                    if mask_has(trainable_mask, k) {
                        single[k.index()] = Some(GpuBuf::alloc_bf16(cap_l * rank)?);
                    }
                }
            }
            blocks.push(Some(BlockLoraHCache { sa_qkv, ca_kv, single }));
        }
        Ok(Self {
            cap_l,
            cap_ctx_len,
            rank,
            trainable_mask,
            sa_qkv_packed,
            ca_kv_packed,
            block_kinds,
            blocks,
        })
    }

    fn vram_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|o| o.as_ref().map(|b| b.vram_bytes()).unwrap_or(0))
            .sum()
    }
}

/// Training GPU workspace with configurable selective activation checkpointing (`bs=1` + `grad_accum`).
pub struct DiTTrainWorkspace {
    pub(super) t_frames: usize,
    pub(super) h: usize,
    pub(super) w: usize,
    pub(super) ctx_len: usize,
    pub(super) tok_per_frame: usize,
    pub(super) l: usize,
    pub(super) max_rank: usize,
    pub(super) max_sketch_k: usize,
    cap_t_frames: usize,
    cap_l: usize,
    cap_expected_lat: usize,
    cap_ctx_len: usize,
    grad_ckpt_cfg: GradCkptConfig,
    pub(super) d_x: GpuBuf,
    pub(super) d_ctx: GpuBuf,
    pub(super) d_rope_cos: GpuBuf,
    pub(super) d_rope_sin: GpuBuf,
    pub(super) d_t_emb_silu: GpuBuf,
    pub(super) d_adaln_lora: GpuBuf,
    pub(super) d_out_ncthw: GpuBuf,
    pub(super) d_block_inputs: Vec<GpuBuf>,
    pub(super) d_block_caches: Vec<BlockCacheSlot>,
    pub(super) lora_h_cache: Option<LoraHCache>,
    pub(super) mlp_h1_cache: Option<MlpH1Cache>,
    allow_mlp_h1_cache: bool,
    pub(super) d_x_grad: GpuBuf,
    pub(super) d_target: GpuBuf,
    pub(super) d_loss_partial: GpuBuf,
    pub(super) d_loss_scalar: GpuBuf,
    pub(super) scratch: VramArena,
}

impl DiTTrainWorkspace {
    pub fn new(t_frames: usize, h: usize, w: usize, ctx_len: usize) -> Result<Self, String> {
        Self::new_with_max_rank(t_frames, h, w, ctx_len, 128)
    }

    /// Single source of truth for arena sizing matching `forward_train_and_backward`'s LIFO scopes.
    pub fn compute_scratch_capacity(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_rank: usize,
    ) -> Result<usize, String> {
        Self::compute_scratch_capacity_with_sketch(t_frames, h, w, ctx_len, max_rank, 256)
    }

    pub fn compute_scratch_capacity_with_sketch(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_rank: usize,
        max_sketch_k: usize,
    ) -> Result<usize, String> {
        let hp = h / 2;
        let wp = w / 2;
        let l = t_frames * hp * wp;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;

        let f32_ld = align_f32_slot_bytes(l * DIT_DIM)?;
        let bf16_ld = align_bf16_slot_bytes(l * DIT_DIM)?;
        let bf16_ctxd = align_bf16_slot_bytes(ctx_len * DIT_DIM)?;
        let bf16_lrank = align_bf16_slot_bytes(l * max_rank)?;
        let bf16_dim_rank = align_bf16_slot_bytes(DIT_DIM * max_rank)?;
        let bf16_ctx_rank = align_bf16_slot_bytes(DIT_CTX_DIM * max_rank)?;
        let bf16_mlp_rank = align_bf16_slot_bytes(DIT_MLP_DIM * max_rank)?;

        let lora_dd_fwd_f32 = (align_bf16_slot_bytes(l * 3 * max_rank)? * 2 + bf16_dim_rank * 2)
            .max(bf16_lrank + bf16_dim_rank * 2);
        let lora_dd_bwd_f32 = (align_bf16_slot_bytes(l * 3 * max_rank)? * 2
            + align_f32_slot_bytes(3 * max_rank * DIT_DIM)?)
        .max(bf16_lrank * 2 + bf16_dim_rank * 2);
        let lora_ca_kv_fwd_f32 = (align_bf16_slot_bytes(ctx_len * 2 * max_rank)? * 2
            + bf16_ctx_rank
            + bf16_dim_rank)
            .max(align_bf16_slot_bytes(ctx_len * max_rank)? + bf16_ctx_rank + bf16_dim_rank);
        let lora_ca_kv_bwd_f32 = (align_bf16_slot_bytes(ctx_len * 2 * max_rank)? * 2
            + align_f32_slot_bytes(2 * max_rank * DIT_CTX_DIM)?)
        .max(align_bf16_slot_bytes(ctx_len * max_rank)? * 2 + bf16_ctx_rank + bf16_dim_rank);

        // Forward pass sublayers (init, SA, CA, MLP, Final)
        let fwd_init = align_bf16_slot_bytes(expected_lat)?
            + align_bf16_slot_bytes(l * DIT_PATCH_IN_DIM)?
            + align_bf16_slot_bytes(t_frames * DIT_DIM)? * 2;
        let fwd_sa = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)?
            + bf16_ld * 7
            + lora_dd_fwd_f32;
        let fwd_ca = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)?
            + bf16_ld * 3
            + bf16_ctxd * 4
            + lora_dd_fwd_f32.max(lora_ca_kv_fwd_f32);
        let fwd_mlp = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)?
            + bf16_ld
            + align_bf16_slot_bytes(l * DIT_MLP_DIM)?
            + bf16_lrank
            + bf16_dim_rank
            + bf16_mlp_rank;
        let final_bwd = align_bf16_slot_bytes(l * DIT_PATCH_OUT_DIM)?
            + bf16_ld
            + align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 2 * DIT_DIM)?;

        // Reverse LIFO block backward tree:
        // Level 1 (blk_scope): SA forward state + LSE kept until SA backward completes
        let f32_lse = align_f32_slot_bytes(DIT_HEADS * l)?;
        let sa_saved = align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)? + bf16_ld * 8 + f32_lse;
        let sa_fwd_tmp = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?;
        let peak_sa_fwd = sa_saved + sa_fwd_tmp + lora_dd_fwd_f32;

        // Level 2 (ca_and_mlp_scope): CA forward state + LSE kept until CA backward completes
        let ca_saved = align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)? + bf16_ld * 5 + bf16_ctxd * 3 + f32_lse;
        let ca_fwd_tmp = align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?;
        let peak_ca_fwd = sa_saved + ca_saved + ca_fwd_tmp + lora_dd_fwd_f32.max(lora_ca_kv_fwd_f32);

        // Level 3 (mlp_scope): MLP fwd + bwd inside ca_and_mlp_scope (and Woodbury hook peak)
        let mlp_lora_bwd = bf16_lrank * 2 + bf16_dim_rank + bf16_mlp_rank;
        let wb_mlp_hook = align_f32_slot_bytes(l * max_sketch_k.max(1))?
            + align_f32_slot_bytes(l * DIT_MLP_DIM)?
            + (f32_ld + align_bf16_slot_bytes(l * DIT_MLP_DIM)? + bf16_ld + align_f32_slot_bytes(DIT_MSE_PARTIAL_CAP)?);
        let peak_mlp_bwd = sa_saved
            + ca_saved
            + align_bf16_slot_bytes(t_frames * DIT_ADALN_LORA_DIM)?
            + align_bf16_slot_bytes(t_frames * 3 * DIT_DIM)?
            + bf16_ld * 3
            + align_bf16_slot_bytes(l * DIT_MLP_DIM)? * 2
            + mlp_lora_bwd.max(wb_mlp_hook);

        // Level 2 after mlp_scope drops: CA backward on saved ca_* tensors
        let wb_attn_hook = align_f32_slot_bytes(l.max(ctx_len) * max_sketch_k.max(1))?
            + align_f32_slot_bytes(l.max(ctx_len) * DIT_DIM.max(DIT_CTX_DIM))?
            + align_f32_slot_bytes(l.max(ctx_len) * DIT_DIM)?;
        let ca_sdpa_bwd = f32_lse + f32_ld;
        let peak_ca_bwd = sa_saved
            + ca_saved
            + bf16_ld * 3
            + bf16_ctxd * 2
            + ca_sdpa_bwd.max(lora_dd_bwd_f32).max(lora_ca_kv_bwd_f32).max(wb_attn_hook);

        // Level 1 after ca_and_mlp_scope drops: SA backward on saved sa_* tensors
        let sa_sdpa_bwd = f32_lse + f32_ld;
        let peak_sa_bwd = sa_saved + bf16_ld * 5 + sa_sdpa_bwd.max(lora_dd_bwd_f32).max(wb_attn_hook);

        // BlockCacheSlot::Full forward (<= 4*bf16_ld + sa_tmp / <= 3*bf16_ld + bf16_ctxd + ca_tmp / <= bf16_ld + mlp_tmp)
        // and Full backward recompute (mlp: +1*bf16_ld, ca: +2*bf16_ld + 1*bf16_ctxd, sa: +3*bf16_ld)
        // are strictly bounded by fwd_sa, fwd_ca, peak_mlp_bwd, peak_ca_bwd, and peak_sa_bwd.
        Ok(fwd_init
            .max(fwd_sa)
            .max(fwd_ca)
            .max(fwd_mlp)
            .max(final_bwd)
            .max(peak_sa_fwd)
            .max(peak_ca_fwd)
            .max(peak_mlp_bwd)
            .max(peak_ca_bwd)
            .max(peak_sa_bwd))
    }

    pub fn new_with_max_rank(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_rank: usize,
    ) -> Result<Self, String> {
        Self::new_with_max_rank_and_sketch(t_frames, h, w, ctx_len, max_rank, 256)
    }

    pub fn new_with_max_rank_and_sketch(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_rank: usize,
        max_sketch_k: usize,
    ) -> Result<Self, String> {
        Self::new_with_config(
            t_frames,
            h,
            w,
            ctx_len,
            max_rank,
            max_sketch_k,
            GradCkptConfig::default(),
        )
    }

    pub fn new_with_config(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_rank: usize,
        max_sketch_k: usize,
        grad_ckpt_cfg: GradCkptConfig,
    ) -> Result<Self, String> {
        if t_frames == 0 || h == 0 || w == 0 || (h & 1) != 0 || (w & 1) != 0 || ctx_len == 0 || max_rank == 0 {
            return Err(format!(
                "DiTTrainWorkspace::new invalid geometry T={t_frames}, H={h}, W={w}, ctx_len={ctx_len}, max_rank={max_rank}"
            ));
        }
        let max_sketch_k = max_sketch_k.max(1);
        let hp = h / 2;
        let wp = w / 2;
        let tok_per_frame = hp * wp;
        let l = t_frames * tok_per_frame;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;
        let scratch_cap = Self::compute_scratch_capacity_with_sketch(t_frames, h, w, ctx_len, max_rank, max_sketch_k)?;

        let d_x = GpuBuf::alloc_bf16(l * DIT_DIM)?;
        let d_ctx = GpuBuf::alloc_bf16(ctx_len * DIT_CTX_DIM)?;
        let mut d_rope_cos = GpuBuf::alloc_f32(l * (DIT_HEAD_DIM / 2))?;
        let mut d_rope_sin = GpuBuf::alloc_f32(l * (DIT_HEAD_DIM / 2))?;
        let d_t_emb_silu = GpuBuf::alloc_bf16(t_frames * DIT_DIM)?;
        let d_adaln_lora = GpuBuf::alloc_bf16(t_frames * 3 * DIT_DIM)?;
        let d_out_ncthw = GpuBuf::alloc_bf16(expected_lat)?;
        let mut d_block_inputs = Vec::with_capacity(DIT_NUM_BLOCKS);
        for _ in 0..DIT_NUM_BLOCKS {
            d_block_inputs.push(GpuBuf::alloc_bf16(l * DIT_DIM)?);
        }
        let d_x_grad = GpuBuf::alloc_bf16(l * DIT_DIM)?;
        let d_target = GpuBuf::alloc_f32(expected_lat)?;
        let d_loss_partial = GpuBuf::alloc_f32(DIT_MSE_PARTIAL_CAP)?;
        let d_loss_scalar = GpuBuf::alloc_f32(1)?;
        let scratch = VramArena::new(scratch_cap)?;

        let (rope_cos, rope_sin) = build_rope_3d_cos_sin(t_frames, hp, wp);
        d_rope_cos.copy_from_f32(&rope_cos)?;
        d_rope_sin.copy_from_f32(&rope_sin)?;

        // Resolve selective activation checkpointing AFTER base workspace buffers are allocated
        // so Auto accurately observes true remaining free VRAM.
        let mlp_slot_bytes = BlockCacheSlot::mlp_slot_bytes(l);
        let full_slim_bytes = BlockCacheSlot::full_slim_slot_bytes(t_frames, l, ctx_len);
        let full_fat_extra_bytes = BlockCacheSlot::full_fat_extra_bytes(l, ctx_len);
        let max_keep = grad_ckpt_cfg.keep_blocks.unwrap_or(DIT_NUM_BLOCKS).min(DIT_NUM_BLOCKS);
        let force_slim = full_cache_force_slim();
        let (target_fat, target_slim, target_mlp, free_before) = match grad_ckpt_cfg.mode {
            GradCkptMode::Full => (0usize, 0usize, 0usize, 0u64),
            GradCkptMode::Mlp => (0usize, 0usize, max_keep, 0u64),
            GradCkptMode::None => {
                if force_slim {
                    (0usize, max_keep, 0usize, 0u64)
                } else {
                    (max_keep, 0usize, 0usize, 0u64)
                }
            }
            GradCkptMode::Auto => {
                let free_b = match CudaDevice::mem_info_current() {
                    Ok((fb, _)) => fb,
                    Err(e) => {
                        eprintln!(
                            "[grad-ckpt] warn: mem_info_current failed ({e}); falling back to full checkpointing"
                        );
                        0
                    }
                };
                let reserve = (grad_ckpt_cfg.vram_reserve_mb as u64).saturating_mul(1024 * 1024);
                let budget = free_b.saturating_sub(reserve) as usize;
                let n_full = (budget / full_slim_bytes.max(1)).min(max_keep);
                if n_full == max_keep && !force_slim {
                    let rem = budget.saturating_sub(n_full * full_slim_bytes);
                    let n_fat = (rem / full_fat_extra_bytes.max(1)).min(n_full);
                    let n_slim = n_full - n_fat;
                    (n_fat, n_slim, 0usize, free_b)
                } else {
                    let rem = budget.saturating_sub(n_full * full_slim_bytes);
                    let n_mlp = (rem / mlp_slot_bytes.max(1)).min(max_keep.saturating_sub(n_full));
                    (0usize, n_full, n_mlp, free_b)
                }
            }
        };

        let mut d_block_caches = Vec::with_capacity(DIT_NUM_BLOCKS);
        let is_auto = grad_ckpt_cfg.mode == GradCkptMode::Auto;
        let mut auto_exhausted = false;
        let mut auto_fat_downgraded = false;
        for blk_idx in 0..DIT_NUM_BLOCKS {
            let slot = if auto_exhausted {
                BlockCacheSlot::InputOnly
            } else if blk_idx < target_fat {
                let try_fat = if auto_fat_downgraded {
                    Err("fat downgraded".to_string())
                } else {
                    BlockCacheSlot::alloc_full_fat(t_frames, l, ctx_len)
                };
                match try_fat {
                    Ok(s) => s,
                    Err(e) if is_auto => {
                        if !auto_fat_downgraded {
                            eprintln!(
                                "[grad-ckpt] warn: auto fat-cache alloc failed at block {blk_idx} ({e}); falling back to slim full slots"
                            );
                            auto_fat_downgraded = true;
                        }
                        match BlockCacheSlot::alloc_full_slim(t_frames, l, ctx_len) {
                            Ok(s) => s,
                            Err(e2) => {
                                eprintln!(
                                    "[grad-ckpt] warn: auto slim-cache fallback failed at block {blk_idx} ({e2}); stopping cache growth and releasing last cached slot"
                                );
                                if let Some(prev) = d_block_caches.last_mut() {
                                    *prev = BlockCacheSlot::InputOnly;
                                }
                                auto_exhausted = true;
                                BlockCacheSlot::InputOnly
                            }
                        }
                    }
                    Err(e) => return Err(e),
                }
            } else if blk_idx < target_fat + target_slim {
                match BlockCacheSlot::alloc_full_slim(t_frames, l, ctx_len) {
                    Ok(s) => s,
                    Err(e) if is_auto => {
                        eprintln!(
                            "[grad-ckpt] warn: auto full-cache alloc failed at block {blk_idx} ({e}); stopping cache growth and releasing last cached slot to preserve reserve"
                        );
                        if let Some(prev) = d_block_caches.last_mut() {
                            *prev = BlockCacheSlot::InputOnly;
                        }
                        auto_exhausted = true;
                        BlockCacheSlot::InputOnly
                    }
                    Err(e) => return Err(e),
                }
            } else if blk_idx < target_fat + target_slim + target_mlp {
                match BlockCacheSlot::alloc_mlp(l) {
                    Ok(s) => s,
                    Err(e) if is_auto => {
                        eprintln!(
                            "[grad-ckpt] warn: auto mlp-cache alloc failed at block {blk_idx} ({e}); stopping cache growth and releasing last cached slot to preserve reserve"
                        );
                        if let Some(prev) = d_block_caches.last_mut() {
                            *prev = BlockCacheSlot::InputOnly;
                        }
                        auto_exhausted = true;
                        BlockCacheSlot::InputOnly
                    }
                    Err(e) => return Err(e),
                }
            } else {
                BlockCacheSlot::InputOnly
            };
            d_block_caches.push(slot);
        }

        let ws = Self {
            t_frames,
            h,
            w,
            ctx_len,
            tok_per_frame,
            l,
            max_rank,
            max_sketch_k,
            cap_t_frames: t_frames,
            cap_l: l,
            cap_expected_lat: expected_lat,
            cap_ctx_len: ctx_len,
            grad_ckpt_cfg,
            d_x,
            d_ctx,
            d_rope_cos,
            d_rope_sin,
            d_t_emb_silu,
            d_adaln_lora,
            d_out_ncthw,
            d_block_inputs,
            d_block_caches,
            lora_h_cache: None,
            mlp_h1_cache: None,
            allow_mlp_h1_cache: mlp_h1_cache_enabled(),
            d_x_grad,
            d_target,
            d_loss_partial,
            d_loss_scalar,
            scratch,
        };
        if grad_ckpt_cfg.mode != GradCkptMode::Full {
            let res = ws.resolved_grad_ckpt();
            if is_auto {
                eprintln!(
                    "[grad-ckpt] mode=auto free_vram={:.1}MiB reserve={}MiB resolved: full={}/{} (fat={} slim={}) mlp={}/{} cache={:.1}MiB",
                    (free_before as f64) / (1024.0 * 1024.0),
                    grad_ckpt_cfg.vram_reserve_mb,
                    res.full_blocks,
                    DIT_NUM_BLOCKS,
                    res.full_fat_blocks,
                    res.full_slim_blocks,
                    res.mlp_blocks,
                    DIT_NUM_BLOCKS,
                    (res.cache_bytes as f64) / (1024.0 * 1024.0),
                );
            } else {
                eprintln!(
                    "[grad-ckpt] mode={} resolved: full={}/{} (fat={} slim={}) mlp={}/{} cache={:.1}MiB",
                    grad_ckpt_cfg.mode.as_str(),
                    res.full_blocks,
                    DIT_NUM_BLOCKS,
                    res.full_fat_blocks,
                    res.full_slim_blocks,
                    res.mlp_blocks,
                    DIT_NUM_BLOCKS,
                    (res.cache_bytes as f64) / (1024.0 * 1024.0),
                );
            }
        }
        Ok(ws)
    }

    #[cfg(test)]
    pub(crate) fn new_with_resolved_counts_for_test(
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_rank: usize,
        n_full: usize,
        n_mlp: usize,
    ) -> Result<Self, String> {
        let mut ws = Self::new_with_config(
            t_frames,
            h,
            w,
            ctx_len,
            max_rank,
            32,
            GradCkptConfig::default(),
        )?;
        let n_fat = n_full / 2;
        for blk_idx in 0..DIT_NUM_BLOCKS {
            ws.d_block_caches[blk_idx] = if blk_idx < n_full {
                BlockCacheSlot::alloc_full(ws.t_frames, ws.l, ws.ctx_len, blk_idx < n_fat)?
            } else if blk_idx < n_full + n_mlp {
                BlockCacheSlot::alloc_mlp(ws.l)?
            } else {
                BlockCacheSlot::InputOnly
            };
        }
        Ok(ws)
    }

    pub fn resolved_grad_ckpt(&self) -> ResolvedGradCkpt {
        let mut full_fat_blocks = 0usize;
        let mut full_slim_blocks = 0usize;
        let mut mlp_blocks = 0usize;
        let mut cache_bytes = 0usize;
        for slot in &self.d_block_caches {
            match slot {
                BlockCacheSlot::InputOnly => {}
                BlockCacheSlot::MlpOnly { .. } => mlp_blocks += 1,
                BlockCacheSlot::Full { fat, .. } => {
                    if fat.is_some() {
                        full_fat_blocks += 1;
                    } else {
                        full_slim_blocks += 1;
                    }
                }
            }
            cache_bytes += slot.vram_bytes();
        }
        ResolvedGradCkpt {
            full_blocks: full_fat_blocks + full_slim_blocks,
            full_fat_blocks,
            full_slim_blocks,
            mlp_blocks,
            cache_bytes,
        }
    }

    pub fn grad_ckpt_config(&self) -> GradCkptConfig {
        self.grad_ckpt_cfg
    }

    /// Reconfigures geometry in-place when all buffers and scratch arena already fit, avoiding VRAM free/malloc.
    pub fn try_reconfigure(
        &mut self,
        t_frames: usize,
        h: usize,
        w: usize,
        ctx_len: usize,
        max_rank: usize,
        max_sketch_k: usize,
    ) -> Result<bool, String> {
        if t_frames == 0 || h == 0 || w == 0 || (h & 1) != 0 || (w & 1) != 0 || ctx_len == 0 || max_rank == 0 {
            return Err(format!(
                "DiTTrainWorkspace::try_reconfigure invalid geometry T={t_frames}, H={h}, W={w}, ctx_len={ctx_len}, max_rank={max_rank}"
            ));
        }
        let max_sketch_k = max_sketch_k.max(1);
        if self.t_frames == t_frames
            && self.h == h
            && self.w == w
            && self.ctx_len == ctx_len
            && max_rank <= self.max_rank
            && max_sketch_k <= self.max_sketch_k
        {
            return Ok(true);
        }
        let hp = h / 2;
        let wp = w / 2;
        let tok_per_frame = hp * wp;
        let l = t_frames * tok_per_frame;
        let expected_lat = DIT_IN_CHANNELS * t_frames * h * w;
        if t_frames > self.cap_t_frames
            || l > self.cap_l
            || expected_lat > self.cap_expected_lat
            || ctx_len > self.cap_ctx_len
            || max_rank > self.max_rank
            || max_sketch_k > self.max_sketch_k
        {
            return Ok(false);
        }
        let needed_scratch =
            Self::compute_scratch_capacity_with_sketch(t_frames, h, w, ctx_len, max_rank, max_sketch_k)?;
        if needed_scratch > self.scratch.capacity_bytes() {
            return Ok(false);
        }
        if (self.t_frames, self.h, self.w) != (t_frames, h, w) {
            let (rope_cos, rope_sin) = build_rope_3d_cos_sin(t_frames, hp, wp);
            self.d_rope_cos.copy_from_f32(&rope_cos)?;
            self.d_rope_sin.copy_from_f32(&rope_sin)?;
        }
        self.t_frames = t_frames;
        self.h = h;
        self.w = w;
        self.ctx_len = ctx_len;
        self.tok_per_frame = tok_per_frame;
        self.l = l;
        Ok(true)
    }

    pub(super) fn ensure_lora_h_cache(&mut self, rank: usize, trainable_mask: u16, sa_qkv_packed: bool, ca_kv_packed: bool) {
        if !lora_h_cache_enabled() || rank == 0 || trainable_mask == 0 {
            self.lora_h_cache = None;
            return;
        }
        let block_kinds: Vec<u8> = self
            .d_block_caches
            .iter()
            .map(|s| match s {
                BlockCacheSlot::InputOnly => 0u8,
                BlockCacheSlot::MlpOnly { .. } => 1u8,
                BlockCacheSlot::Full { .. } => 2u8,
            })
            .collect();
        if !block_kinds.iter().any(|&k| k != 0) {
            self.lora_h_cache = None;
            return;
        }
        if let Some(c) = &self.lora_h_cache {
            if c.cap_l >= self.l
                && c.cap_ctx_len >= self.ctx_len
                && c.rank == rank
                && c.trainable_mask == trainable_mask
                && c.sa_qkv_packed == sa_qkv_packed
                && c.ca_kv_packed == ca_kv_packed
                && c.block_kinds == block_kinds
            {
                return;
            }
        }
        // Drop old cache before allocating new cache to avoid doubling VRAM on bucket switch.
        self.lora_h_cache = None;
        let alloc_l = self.cap_l.max(self.l);
        let alloc_ctx_len = self.cap_ctx_len.max(self.ctx_len);
        match LoraHCache::alloc(
            alloc_l,
            alloc_ctx_len,
            rank,
            trainable_mask,
            sa_qkv_packed,
            ca_kv_packed,
            block_kinds,
        ) {
            Ok(c) => {
                self.lora_h_cache = Some(c);
            }
            Err(e) => {
                eprintln!("[lora-h-cache] warn: alloc failed ({e}); falling back to recompute");
                self.lora_h_cache = None;
            }
        }
    }

    pub(super) fn ensure_mlp_h1_cache(&mut self, dev: &CudaDevice, need_mlp_layer2: bool) {
        if !self.allow_mlp_h1_cache || !mlp_h1_cache_enabled() || !need_mlp_layer2 {
            self.mlp_h1_cache = None;
            return;
        }
        let eligible: Vec<bool> = self
            .d_block_caches
            .iter()
            .map(|s| !matches!(s, BlockCacheSlot::InputOnly))
            .collect();
        if !eligible.iter().any(|&e| e) {
            self.mlp_h1_cache = None;
            return;
        }
        if let Some(c) = &self.mlp_h1_cache {
            if c.cap_l >= self.l && c.eligible == eligible {
                return;
            }
        }
        self.mlp_h1_cache = None;
        let Ok((free_vram_bytes, _total_vram_bytes)) = dev.mem_info() else {
            return;
        };
        let reserve = (self.grad_ckpt_cfg.vram_reserve_mb.max(1024) as usize)
            .saturating_mul(1024 * 1024);
        let budget = (free_vram_bytes as usize).saturating_sub(reserve);
        let alloc_l = self.cap_l.max(self.l);
        let slot_elems = alloc_l.saturating_mul(DIT_MLP_DIM);
        let slot_bytes = slot_elems.saturating_mul(std::mem::size_of::<Bf16>());
        let max_slots = if slot_bytes > 0 { budget / slot_bytes } else { 0 };
        if max_slots == 0 {
            return;
        }
        let mut blocks: Vec<Option<GpuBuf>> = Vec::with_capacity(eligible.len());
        let mut allocated = 0usize;
        for &ok in &eligible {
            if ok && allocated < max_slots {
                match GpuBuf::alloc_bf16(slot_elems) {
                    Ok(buf) => {
                        blocks.push(Some(buf));
                        allocated += 1;
                    }
                    Err(_) => {
                        blocks.push(None);
                        allocated = max_slots;
                    }
                }
            } else {
                blocks.push(None);
            }
        }
        if blocks.iter().any(|b| b.is_some()) {
            self.mlp_h1_cache = Some(MlpH1Cache {
                cap_l: alloc_l,
                eligible,
                blocks,
            });
        }
    }

    #[cfg(test)]
    pub(crate) fn set_mlp_h1_cache_enabled_for_test(&mut self, enabled: bool) {
        self.allow_mlp_h1_cache = enabled;
        if !enabled {
            self.mlp_h1_cache = None;
        }
    }

    #[cfg(test)]
    pub(crate) fn d_x_addr(&self) -> usize {
        self.d_x.as_ptr() as usize
    }

    #[inline]
    pub fn scratch_peak_bytes(&self) -> usize {
        self.scratch.peak_bytes()
    }

    #[inline]
    pub fn total_vram_bytes(&self) -> usize {
        let ckpt_bytes: usize = self.d_block_inputs.iter().map(|b| b.len_bytes()).sum();
        let cache_bytes: usize = self.d_block_caches.iter().map(|s| s.vram_bytes()).sum();
        self.d_x.len_bytes()
            + self.d_ctx.len_bytes()
            + self.d_rope_cos.len_bytes()
            + self.d_rope_sin.len_bytes()
            + self.d_t_emb_silu.len_bytes()
            + self.d_adaln_lora.len_bytes()
            + self.d_out_ncthw.len_bytes()
            + ckpt_bytes
            + cache_bytes
            + self.lora_h_cache.as_ref().map(|c| c.vram_bytes()).unwrap_or(0)
            + self.mlp_h1_cache.as_ref().map(|c| c.vram_bytes()).unwrap_or(0)
            + self.d_x_grad.len_bytes()
            + self.d_target.len_bytes()
            + self.d_loss_partial.len_bytes()
            + self.d_loss_scalar.len_bytes()
            + self.scratch.capacity_bytes()
    }
}

