//! FP32 LoRA adapters (280 pairs = 28 blocks * 10 linears) and ComfyUI 840-key Safetensors I/O.

use std::collections::BTreeMap;
use std::path::Path;

use crate::bf16::Bf16;
use crate::canary::{layer_name, parse_layer_name, U0Tensor};
use crate::cuda_ffi::{check_rc, tsuki_cuda_memcpy_d2d, CudaDevice, TsukiCopyDesc};
use crate::dit::{DIT_CTX_DIM, DIT_DIM, DIT_MLP_DIM, DIT_NUM_BLOCKS};
use crate::optim::project_rows_out_of_u0_f32;
use crate::safetensors::{write_safetensors_atomic, DType, SafetensorsFile, WriteTensor};
use crate::timestep_sampler::SplitMix64;
use crate::vram::GpuBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoraTargetKind {
    SelfQ,
    SelfK,
    SelfV,
    SelfOut,
    CrossQ,
    CrossK,
    CrossV,
    CrossOut,
    MlpLayer1,
    MlpLayer2,
}

impl LoraTargetKind {
    pub const ALL: [Self; 10] = [
        Self::SelfQ,
        Self::SelfK,
        Self::SelfV,
        Self::SelfOut,
        Self::CrossQ,
        Self::CrossK,
        Self::CrossV,
        Self::CrossOut,
        Self::MlpLayer1,
        Self::MlpLayer2,
    ];

    pub const MASK_ALL: u16 = (1u16 << 10) - 1;
    pub const MASK_SELF_ATTN: u16 =
        Self::SelfQ.bit() | Self::SelfK.bit() | Self::SelfV.bit() | Self::SelfOut.bit();
    pub const MASK_SA_QKV: u16 = Self::SelfQ.bit() | Self::SelfK.bit() | Self::SelfV.bit();
    pub const MASK_CROSS_ATTN: u16 =
        Self::CrossQ.bit() | Self::CrossK.bit() | Self::CrossV.bit() | Self::CrossOut.bit();
    pub const MASK_CROSS_KV: u16 = Self::CrossK.bit() | Self::CrossV.bit();
    pub const MASK_ATTN: u16 = Self::MASK_SELF_ATTN | Self::MASK_CROSS_ATTN;
    pub const MASK_MLP: u16 = Self::MlpLayer1.bit() | Self::MlpLayer2.bit();
    pub const MASK_WOODBURY_STYLE: u16 =
        Self::MlpLayer1.bit() | Self::MlpLayer2.bit() | Self::SelfOut.bit() | Self::CrossOut.bit();

    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u16)
    }

    #[inline]
    pub const fn is_self_attn(self) -> bool {
        (Self::MASK_SELF_ATTN & self.bit()) != 0
    }

    #[inline]
    pub const fn is_cross_attn(self) -> bool {
        (Self::MASK_CROSS_ATTN & self.bit()) != 0
    }

    #[inline]
    pub const fn is_mlp(self) -> bool {
        (Self::MASK_MLP & self.bit()) != 0
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn from_comfyui_suffix(suffix: &str) -> Option<Self> {
        match suffix {
            "self_attn_q_proj" => Some(Self::SelfQ),
            "self_attn_k_proj" => Some(Self::SelfK),
            "self_attn_v_proj" => Some(Self::SelfV),
            "self_attn_output_proj" => Some(Self::SelfOut),
            "cross_attn_q_proj" => Some(Self::CrossQ),
            "cross_attn_k_proj" => Some(Self::CrossK),
            "cross_attn_v_proj" => Some(Self::CrossV),
            "cross_attn_output_proj" => Some(Self::CrossOut),
            "mlp_layer1" => Some(Self::MlpLayer1),
            "mlp_layer2" => Some(Self::MlpLayer2),
            _ => None,
        }
    }

    pub fn comfyui_suffix(self) -> &'static str {
        match self {
            Self::SelfQ => "self_attn_q_proj",
            Self::SelfK => "self_attn_k_proj",
            Self::SelfV => "self_attn_v_proj",
            Self::SelfOut => "self_attn_output_proj",
            Self::CrossQ => "cross_attn_q_proj",
            Self::CrossK => "cross_attn_k_proj",
            Self::CrossV => "cross_attn_v_proj",
            Self::CrossOut => "cross_attn_output_proj",
            Self::MlpLayer1 => "mlp_layer1",
            Self::MlpLayer2 => "mlp_layer2",
        }
    }

    pub fn dims(self, dim: usize, mlp_hidden: usize, ctx_dim: usize) -> (usize, usize) {
        match self {
            Self::SelfQ | Self::SelfK | Self::SelfV | Self::SelfOut => (dim, dim),
            Self::CrossQ | Self::CrossOut => (dim, dim),
            Self::CrossK | Self::CrossV => (ctx_dim, dim),
            Self::MlpLayer1 => (dim, mlp_hidden),
            Self::MlpLayer2 => (mlp_hidden, dim),
        }
    }
}

pub fn comfyui_lora_prefix(block_idx: usize, kind: LoraTargetKind) -> String {
    format!("lora_unet_blocks_{}_{}", block_idx, kind.comfyui_suffix())
}

/// A single trainable FP32 LoRA `(down, up)` adapter pair on GPU, with cached BF16 shadow weights.
pub struct LoraPair {
    pub block_idx: usize,
    pub kind: LoraTargetKind,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub down: GpuBuf,      // [rank, in_dim] F32
    pub up: GpuBuf,        // [out_dim, rank] F32
    pub down_bf16: GpuBuf, // [rank, in_dim] BF16 cached shadow
    pub up_bf16: GpuBuf,   // [out_dim, rank] BF16 cached shadow
    pub grad_down: GpuBuf, // [rank, in_dim] F32
    pub grad_up: GpuBuf,   // [out_dim, rank] F32
}

impl LoraPair {
    pub fn prefix(&self) -> String {
        comfyui_lora_prefix(self.block_idx, self.kind)
    }

    pub fn zero_grads(&mut self) -> Result<(), String> {
        self.grad_down.zero()?;
        self.grad_up.zero()
    }
}

pub struct LoraSet {
    pub num_blocks: usize,
    pub dim: usize,
    pub mlp_hidden: usize,
    pub ctx_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub pairs: Vec<LoraPair>,
    pub(crate) bf16_synced_mask: u16,
    pub(crate) sa_qkv_down_bf16: Vec<GpuBuf>, // per-block [3 * rank, dim] BF16 packed Q/K/V down
    pub(crate) ca_kv_down_bf16: Vec<GpuBuf>,  // per-block [2 * rank, ctx_dim] BF16 packed K/V down
    pub(crate) sa_qkv_packed_synced: bool,
    pub(crate) ca_kv_packed_synced: bool,
    packed_copy_cache: Option<(GpuBuf, usize, usize, u64, u8)>,
}

impl LoraSet {
    pub fn new_default_2b(rank: usize, alpha: f32, seed: u64, init_up_std: f32) -> Result<Self, String> {
        Self::new_initialized(
            DIT_NUM_BLOCKS,
            DIT_DIM,
            DIT_MLP_DIM,
            DIT_CTX_DIM,
            rank,
            alpha,
            seed,
            init_up_std,
        )
    }

    pub fn new_initialized(
        num_blocks: usize,
        dim: usize,
        mlp_hidden: usize,
        ctx_dim: usize,
        rank: usize,
        alpha: f32,
        seed: u64,
        init_up_std: f32,
    ) -> Result<Self, String> {
        if rank == 0 || num_blocks == 0 || !alpha.is_finite() || alpha <= 0.0 {
            return Err(format!(
                "Invalid LoraSet config: num_blocks={num_blocks}, rank={rank}, alpha={alpha}"
            ));
        }
        let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A_1234_5678);
        let mut pairs = Vec::with_capacity(num_blocks * LoraTargetKind::ALL.len());

        for b in 0..num_blocks {
            for &kind in &LoraTargetKind::ALL {
                let (in_dim, out_dim) = kind.dims(dim, mlp_hidden, ctx_dim);
                // PyTorch kaiming_uniform_(w, a=sqrt(5)) has bound = 1 / sqrt(in_dim)
                let bound = 1.0f32 / (in_dim as f32).sqrt();
                let mut down_host = Vec::with_capacity(rank * in_dim);
                for _ in 0..(rank * in_dim) {
                    down_host.push(rng.next_uniform_f32(-bound, bound));
                }

                let mut up_host = vec![0.0f32; out_dim * rank];
                if init_up_std > 0.0 {
                    for v in &mut up_host {
                        *v = rng.next_normal_f32() * init_up_std;
                    }
                }

                let mut down = GpuBuf::alloc_f32(rank * in_dim)?;
                down.copy_from_f32(&down_host)?;
                let mut up = GpuBuf::alloc_f32(out_dim * rank)?;
                up.copy_from_f32(&up_host)?;
                let down_bf16_host: Vec<Bf16> = down_host.iter().map(|&v| Bf16::from_f32(v)).collect();
                let up_bf16_host: Vec<Bf16> = up_host.iter().map(|&v| Bf16::from_f32(v)).collect();
                let mut down_bf16 = GpuBuf::alloc_bf16(rank * in_dim)?;
                down_bf16.copy_from_bf16(&down_bf16_host)?;
                let mut up_bf16 = GpuBuf::alloc_bf16(out_dim * rank)?;
                up_bf16.copy_from_bf16(&up_bf16_host)?;
                let mut grad_down = GpuBuf::alloc_f32(rank * in_dim)?;
                grad_down.zero()?;
                let mut grad_up = GpuBuf::alloc_f32(out_dim * rank)?;
                grad_up.zero()?;

                pairs.push(LoraPair {
                    block_idx: b,
                    kind,
                    in_dim,
                    out_dim,
                    rank,
                    down,
                    up,
                    down_bf16,
                    up_bf16,
                    grad_down,
                    grad_up,
                });
            }
        }

        let mut sa_qkv_down_bf16 = Vec::with_capacity(num_blocks);
        let mut ca_kv_down_bf16 = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            sa_qkv_down_bf16.push(GpuBuf::alloc_bf16(3 * rank * dim)?);
            ca_kv_down_bf16.push(GpuBuf::alloc_bf16(2 * rank * ctx_dim)?);
        }

        let mut ls = Self {
            num_blocks,
            dim,
            mlp_hidden,
            ctx_dim,
            rank,
            alpha,
            pairs,
            bf16_synced_mask: LoraTargetKind::MASK_ALL,
            sa_qkv_down_bf16,
            ca_kv_down_bf16,
            sa_qkv_packed_synced: false,
            ca_kv_packed_synced: false,
            packed_copy_cache: None,
        };
        ls.repack_packed_down(true, true)?;
        Ok(ls)
    }

    fn repack_packed_down(&mut self, pack_sa: bool, pack_ca: bool) -> Result<(), String> {
        self.repack_packed_down_with_dev(None, pack_sa, pack_ca)
    }

    fn repack_packed_down_with_dev(
        &mut self,
        dev_opt: Option<&CudaDevice>,
        pack_sa: bool,
        pack_ca: bool,
    ) -> Result<(), String> {
        if !pack_sa && !pack_ca {
            return Ok(());
        }
        let mut req_bits: u8 = 0;
        let mut sa_ok = false;
        if pack_sa {
            let sa_kinds = [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV];
            sa_ok = self.rank > 0 && self.sa_qkv_down_bf16.len() == self.num_blocks;
            if sa_ok {
                'sa_chk: for b in 0..self.num_blocks {
                    for &k in &sa_kinds {
                        let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                        if p.rank != self.rank || p.in_dim != self.dim {
                            sa_ok = false;
                            break 'sa_chk;
                        }
                    }
                }
            }
            if sa_ok {
                req_bits |= 1;
            } else {
                self.sa_qkv_packed_synced = false;
            }
        }
        let mut ca_ok = false;
        if pack_ca {
            let ca_kinds = [LoraTargetKind::CrossK, LoraTargetKind::CrossV];
            ca_ok = self.rank > 0 && self.ca_kv_down_bf16.len() == self.num_blocks;
            if ca_ok {
                'ca_chk: for b in 0..self.num_blocks {
                    for &k in &ca_kinds {
                        let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                        if p.rank != self.rank || p.in_dim != self.ctx_dim {
                            ca_ok = false;
                            break 'ca_chk;
                        }
                    }
                }
            }
            if ca_ok {
                req_bits |= 2;
            } else {
                self.ca_kv_packed_synced = false;
            }
        }

        if let (Some(dev), true) = (dev_opt, req_bits != 0) {
            let mut sig = (req_bits as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut count = 0usize;
            let mut max_elems = 0usize;
            if (req_bits & 1) != 0 {
                let chunk_elems = self.rank * self.dim;
                let chunk_bytes = chunk_elems * std::mem::size_of::<Bf16>();
                max_elems = max_elems.max(chunk_elems);
                let sa_kinds = [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV];
                for b in 0..self.num_blocks {
                    for (slot, &k) in sa_kinds.iter().enumerate() {
                        let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                        let dst = unsafe { self.sa_qkv_down_bf16[b].as_bf16_ptr().add(slot * chunk_elems) } as usize;
                        let src = p.down_bf16.as_ptr() as usize;
                        let _ = chunk_bytes;
                        sig = sig.rotate_left(7) ^ ((dst as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)) ^ (src as u64);
                        count += 1;
                    }
                }
            }
            if (req_bits & 2) != 0 {
                let chunk_elems = self.rank * self.ctx_dim;
                max_elems = max_elems.max(chunk_elems);
                let ca_kinds = [LoraTargetKind::CrossK, LoraTargetKind::CrossV];
                for b in 0..self.num_blocks {
                    for (slot, &k) in ca_kinds.iter().enumerate() {
                        let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                        let dst = unsafe { self.ca_kv_down_bf16[b].as_bf16_ptr().add(slot * chunk_elems) } as usize;
                        let src = p.down_bf16.as_ptr() as usize;
                        sig = sig.rotate_left(7) ^ ((dst as u64).wrapping_mul(0x94D0_49BB_1331_11EB)) ^ (src as u64);
                        count += 1;
                    }
                }
            }

            let cache_hit = self
                .packed_copy_cache
                .as_ref()
                .map_or(false, |&(_, c_cnt, c_max, c_sig, c_bits)| {
                    c_cnt == count && c_max == max_elems && c_sig == sig && c_bits == req_bits
                });
            if !cache_hit {
                let mut descs: Vec<TsukiCopyDesc> = Vec::with_capacity(count);
                if (req_bits & 1) != 0 {
                    let chunk_elems = self.rank * self.dim;
                    let sa_kinds = [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV];
                    for b in 0..self.num_blocks {
                        for (slot, &k) in sa_kinds.iter().enumerate() {
                            let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                            let dst = unsafe { (self.sa_qkv_down_bf16[b].as_bf16_mut_ptr()).add(slot * chunk_elems) };
                            descs.push(TsukiCopyDesc {
                                dst: dst as *mut std::ffi::c_void,
                                src: p.down_bf16.as_ptr(),
                                n_elems: chunk_elems as i64,
                            });
                        }
                    }
                }
                if (req_bits & 2) != 0 {
                    let chunk_elems = self.rank * self.ctx_dim;
                    let ca_kinds = [LoraTargetKind::CrossK, LoraTargetKind::CrossV];
                    for b in 0..self.num_blocks {
                        for (slot, &k) in ca_kinds.iter().enumerate() {
                            let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                            let dst = unsafe { (self.ca_kv_down_bf16[b].as_bf16_mut_ptr()).add(slot * chunk_elems) };
                            descs.push(TsukiCopyDesc {
                                dst: dst as *mut std::ffi::c_void,
                                src: p.down_bf16.as_ptr(),
                                n_elems: chunk_elems as i64,
                            });
                        }
                    }
                }
                let mut buf = GpuBuf::alloc(std::mem::size_of_val(descs.as_slice()))?;
                unsafe {
                    buf.copy_from_pod_slice(&descs)?;
                }
                self.packed_copy_cache = Some((buf, count, max_elems, sig, req_bits));
            }
            if let Some((ref buf, c_cnt, c_max, _, _)) = self.packed_copy_cache {
                unsafe {
                    dev.copy_bf16_batch_raw(
                        buf.as_ptr() as *const TsukiCopyDesc,
                        c_cnt as i32,
                        c_max as i64,
                    )?;
                }
            }
            if (req_bits & 1) != 0 {
                self.sa_qkv_packed_synced = true;
            }
            if (req_bits & 2) != 0 {
                self.ca_kv_packed_synced = true;
            }
            return Ok(());
        }

        if sa_ok {
            let chunk_elems = self.rank * self.dim;
            let chunk_bytes = chunk_elems * std::mem::size_of::<Bf16>();
            let sa_kinds = [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV];
            for b in 0..self.num_blocks {
                for (slot, &k) in sa_kinds.iter().enumerate() {
                    let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                    unsafe {
                        let dst = (self.sa_qkv_down_bf16[b].as_bf16_mut_ptr() as *mut u8).add(slot * chunk_bytes);
                        let rc = tsuki_cuda_memcpy_d2d(
                            dst as *mut std::ffi::c_void,
                            p.down_bf16.as_ptr(),
                            chunk_bytes,
                        );
                        check_rc(rc, "repack sa_qkv_down_bf16")?;
                    }
                }
            }
            self.sa_qkv_packed_synced = true;
        }
        if ca_ok {
            let chunk_elems = self.rank * self.ctx_dim;
            let chunk_bytes = chunk_elems * std::mem::size_of::<Bf16>();
            let ca_kinds = [LoraTargetKind::CrossK, LoraTargetKind::CrossV];
            for b in 0..self.num_blocks {
                for (slot, &k) in ca_kinds.iter().enumerate() {
                    let p = &self.pairs[b * LoraTargetKind::ALL.len() + k.index()];
                    unsafe {
                        let dst = (self.ca_kv_down_bf16[b].as_bf16_mut_ptr() as *mut u8).add(slot * chunk_bytes);
                        let rc = tsuki_cuda_memcpy_d2d(
                            dst as *mut std::ffi::c_void,
                            p.down_bf16.as_ptr(),
                            chunk_bytes,
                        );
                        check_rc(rc, "repack ca_kv_down_bf16")?;
                    }
                }
            }
            self.ca_kv_packed_synced = true;
        }
        Ok(())
    }

    #[inline]
    pub fn pair_index(&self, block: usize, kind: LoraTargetKind) -> usize {
        block * LoraTargetKind::ALL.len() + kind.index()
    }

    #[inline]
    pub fn pair(&self, block: usize, kind: LoraTargetKind) -> &LoraPair {
        &self.pairs[self.pair_index(block, kind)]
    }

    /// Returns a mutable `LoraPair` and conservatively clears the BF16 shadow sync mask
    /// because callers may mutate `down` or `up`.
    #[inline]
    pub fn pair_mut(&mut self, block: usize, kind: LoraTargetKind) -> &mut LoraPair {
        self.bf16_synced_mask &= !kind.bit();
        if (kind.bit() & LoraTargetKind::MASK_SA_QKV) != 0 {
            self.sa_qkv_packed_synced = false;
        }
        if (kind.bit() & LoraTargetKind::MASK_CROSS_KV) != 0 {
            self.ca_kv_packed_synced = false;
        }
        let idx = self.pair_index(block, kind);
        &mut self.pairs[idx]
    }

    /// Returns a mutable `LoraPair` WITHOUT invalidating `bf16_synced_mask`
    /// (caller must mutate ONLY `grad_down`/`grad_up`, never `down`/`up`).
    #[inline]
    pub(crate) fn pair_mut_preserving_bf16(&mut self, block: usize, kind: LoraTargetKind) -> &mut LoraPair {
        let idx = self.pair_index(block, kind);
        &mut self.pairs[idx]
    }

    #[inline]
    pub fn bf16_is_synced(&self, kind: LoraTargetKind) -> bool {
        (self.bf16_synced_mask & kind.bit()) != 0
    }

    #[inline]
    pub fn invalidate_bf16_cache(&mut self) {
        self.bf16_synced_mask = 0;
        self.sa_qkv_packed_synced = false;
        self.ca_kv_packed_synced = false;
    }

    #[inline]
    pub(crate) fn sa_qkv_packed_down(&self, blk_idx: usize) -> Option<(*const u16, usize)> {
        if self.rank > 0
            && self.sa_qkv_packed_synced
            && (self.bf16_synced_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV
            && blk_idx < self.sa_qkv_down_bf16.len()
        {
            Some((self.sa_qkv_down_bf16[blk_idx].as_bf16_ptr(), self.rank))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn ca_kv_packed_down(&self, blk_idx: usize) -> Option<(*const u16, usize)> {
        if self.rank > 0
            && self.ca_kv_packed_synced
            && (self.bf16_synced_mask & LoraTargetKind::MASK_CROSS_KV) == LoraTargetKind::MASK_CROSS_KV
            && blk_idx < self.ca_kv_down_bf16.len()
        {
            Some((self.ca_kv_down_bf16[blk_idx].as_bf16_ptr(), self.rank))
        } else {
            None
        }
    }

    /// Synchronizes GPU `down_bf16`/`up_bf16` shadow buffers from FP32 `down`/`up` for all pairs matching `mask`.
    pub fn sync_bf16_cache(&mut self, dev: &CudaDevice, mask: u16) -> Result<(), String> {
        for p in &mut self.pairs {
            if (mask & p.kind.bit()) != 0 {
                unsafe {
                    dev.f32_to_bf16_raw(p.down.as_f32_ptr(), p.down_bf16.as_bf16_mut_ptr(), p.rank * p.in_dim)?;
                    dev.f32_to_bf16_raw(p.up.as_f32_ptr(), p.up_bf16.as_bf16_mut_ptr(), p.out_dim * p.rank)?;
                }
            }
        }
        self.bf16_synced_mask |= mask;
        let pack_sa = (self.bf16_synced_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV
            && ((mask & LoraTargetKind::MASK_SA_QKV) != 0 || !self.sa_qkv_packed_synced);
        let pack_ca = (self.bf16_synced_mask & LoraTargetKind::MASK_CROSS_KV) == LoraTargetKind::MASK_CROSS_KV
            && ((mask & LoraTargetKind::MASK_CROSS_KV) != 0 || !self.ca_kv_packed_synced);
        self.repack_packed_down_with_dev(Some(dev), pack_sa, pack_ca)?;
        Ok(())
    }

    /// Updates `bf16_synced_mask` to `mask` after in-place fused BF16 shadow writes and refreshes packed buffers.
    pub(crate) fn mark_trainable_bf16_synced_and_repack(
        &mut self,
        dev: &CudaDevice,
        mask: u16,
    ) -> Result<(), String> {
        self.bf16_synced_mask = mask;
        let pack_sa = (self.bf16_synced_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV;
        let pack_ca = (self.bf16_synced_mask & LoraTargetKind::MASK_CROSS_KV) == LoraTargetKind::MASK_CROSS_KV;
        self.repack_packed_down_with_dev(Some(dev), pack_sa, pack_ca)
    }

    pub fn zero_grads(&mut self) -> Result<(), String> {
        for p in &mut self.pairs {
            p.zero_grads()?;
        }
        Ok(())
    }

    pub fn zero_grads_masked(&mut self, mask: u16) -> Result<(), String> {
        for p in &mut self.pairs {
            if (mask & p.kind.bit()) != 0 {
                p.zero_grads()?;
            }
        }
        Ok(())
    }

    pub fn scale_grads(&mut self, dev: &CudaDevice, scale: f32) -> Result<(), String> {
        for p in &mut self.pairs {
            unsafe {
                dev.scale_f32_raw(p.grad_down.as_f32_mut_ptr(), scale, (p.rank * p.in_dim) as i64)?;
                dev.scale_f32_raw(p.grad_up.as_f32_mut_ptr(), scale, (p.out_dim * p.rank) as i64)?;
            }
        }
        Ok(())
    }

    /// Validates block count, dimensions, target order, and GPU buffer capacities for all LoRA pairs.
    pub fn validate(
        &self,
        expected_blocks: usize,
        dim: usize,
        mlp_hidden: usize,
        ctx_dim: usize,
    ) -> Result<(), String> {
        if self.num_blocks != expected_blocks
            || self.dim != dim
            || self.mlp_hidden != mlp_hidden
            || self.ctx_dim != ctx_dim
            || self.rank == 0
            || !self.alpha.is_finite()
            || self.alpha <= 0.0
        {
            return Err(format!(
                "LoraSet config invalid: blocks={}/{expected_blocks}, dim={}/{dim}, mlp={}/{mlp_hidden}, ctx={}/{ctx_dim}, rank={}, alpha={}",
                self.num_blocks, self.dim, self.mlp_hidden, self.ctx_dim, self.rank, self.alpha
            ));
        }
        let expected_pairs = expected_blocks * LoraTargetKind::ALL.len();
        if self.pairs.len() != expected_pairs {
            return Err(format!(
                "LoraSet pair count mismatch: {} != {expected_pairs}",
                self.pairs.len()
            ));
        }
        for b in 0..expected_blocks {
            for &kind in &LoraTargetKind::ALL {
                let p = self.pair(b, kind);
                let (exp_in, exp_out) = kind.dims(dim, mlp_hidden, ctx_dim);
                if p.block_idx != b
                    || p.kind != kind
                    || p.rank != self.rank
                    || p.in_dim != exp_in
                    || p.out_dim != exp_out
                {
                    return Err(format!(
                        "LoraPair mismatch at block {b} {kind:?}: got block={}, kind={:?}, r={}, in={}, out={}",
                        p.block_idx, p.kind, p.rank, p.in_dim, p.out_dim
                    ));
                }
                let down_bytes = p.rank * p.in_dim * std::mem::size_of::<f32>();
                let up_bytes = p.out_dim * p.rank * std::mem::size_of::<f32>();
                let down_bf16_bytes = p.rank * p.in_dim * std::mem::size_of::<Bf16>();
                let up_bf16_bytes = p.out_dim * p.rank * std::mem::size_of::<Bf16>();
                if p.down.len_bytes() < down_bytes
                    || p.grad_down.len_bytes() < down_bytes
                    || p.down_bf16.len_bytes() < down_bf16_bytes
                    || p.up.len_bytes() < up_bytes
                    || p.grad_up.len_bytes() < up_bytes
                    || p.up_bf16.len_bytes() < up_bf16_bytes
                {
                    return Err(format!("LoraPair buffer under-allocated at {}", p.prefix()));
                }
            }
        }
        Ok(())
    }

    /// Exports all `280 * 3 = 840` ComfyUI BF16 tensors + metadata atomically.
    pub fn export_comfyui_safetensors(
        &self,
        path: impl AsRef<Path>,
        title: &str,
    ) -> Result<(), String> {
        let alpha_bf16 = Bf16::from_f32(self.alpha);
        let alpha_eff = alpha_bf16.to_f32();
        if !alpha_eff.is_finite() || alpha_eff <= 0.0 {
            return Err(format!("Invalid BF16-rounded alpha {} from {}", alpha_eff, self.alpha));
        }
        let scale_up = (self.rank as f32) / alpha_eff;
        let alpha_bytes: [u8; 2] = alpha_bf16.0.to_le_bytes();

        struct OwnedEntry {
            name: String,
            shape: Vec<usize>,
            bytes: Vec<u8>,
        }
        let mut entries: Vec<OwnedEntry> = Vec::with_capacity(self.pairs.len() * 3);

        for p in &self.pairs {
            let prefix = p.prefix();
            let down_f32 = p.down.copy_to_f32(p.rank * p.in_dim)?;
            let mut down_bytes = Vec::with_capacity(down_f32.len() * 2);
            for &v in &down_f32 {
                down_bytes.extend_from_slice(&Bf16::from_f32(v).0.to_le_bytes());
            }

            let up_f32 = p.up.copy_to_f32(p.out_dim * p.rank)?;
            let mut up_bytes = Vec::with_capacity(up_f32.len() * 2);
            for &v in &up_f32 {
                up_bytes.extend_from_slice(&Bf16::from_f32(v * scale_up).0.to_le_bytes());
            }

            entries.push(OwnedEntry {
                name: format!("{prefix}.lora_down.weight"),
                shape: vec![p.rank, p.in_dim],
                bytes: down_bytes,
            });
            entries.push(OwnedEntry {
                name: format!("{prefix}.lora_up.weight"),
                shape: vec![p.out_dim, p.rank],
                bytes: up_bytes,
            });
            entries.push(OwnedEntry {
                name: format!("{prefix}.alpha"),
                shape: Vec::new(),
                bytes: alpha_bytes.to_vec(),
            });
        }

        let tensors: Vec<WriteTensor<'_>> = entries
            .iter()
            .map(|e| WriteTensor {
                name: &e.name,
                dtype: DType::BF16,
                shape: &e.shape,
                data: &e.bytes,
            })
            .collect();

        let mut meta = BTreeMap::new();
        meta.insert("modelspec.sai_model_spec".to_string(), "1.0.1".to_string());
        meta.insert("modelspec.architecture".to_string(), "anima-preview/lora".to_string());
        meta.insert(
            "modelspec.implementation".to_string(),
            "https://huggingface.co/circlestone-labs/Anima".to_string(),
        );
        meta.insert("modelspec.prediction_type".to_string(), "epsilon".to_string());
        meta.insert("modelspec.title".to_string(), title.to_string());
        meta.insert("ss_base_model_version".to_string(), "anima".to_string());
        meta.insert("ss_network_module".to_string(), "networks.lora_anima".to_string());
        meta.insert("ss_network_dim".to_string(), self.rank.to_string());
        let alpha_str = if self.alpha.fract() == 0.0 {
            format!("{:.1}", self.alpha)
        } else {
            format!("{}", self.alpha)
        };
        meta.insert("ss_network_alpha".to_string(), alpha_str);

        write_safetensors_atomic(path, &meta, &tensors)
    }

    /// Extracts FP32 `(down, up)` deltas for all pairs matching `mask`, keyed as `blocks.{i}.{module}`.
    pub fn extract_deltas(&self, mask: u16) -> Result<BTreeMap<String, LoraDelta>, String> {
        let mut out = BTreeMap::new();
        for p in &self.pairs {
            if (mask & p.kind.bit()) == 0 {
                continue;
            }
            let down = p.down.copy_to_f32(p.rank * p.in_dim)?;
            let up = p.up.copy_to_f32(p.out_dim * p.rank)?;
            out.insert(
                layer_name(p.block_idx, p.kind),
                LoraDelta {
                    down,
                    up,
                    rank: p.rank,
                    in_dim: p.in_dim,
                    out_dim: p.out_dim,
                },
            );
        }
        Ok(out)
    }

    /// Gauge-preserving warm-start from balanced deltas (`tsuki_anima/phase_b_refine.py::_warm_start_adapter_from_woodbury`),
    /// filtered by target `mask`.
    /// Preserves `B @ A == B_wb @ A_wb` and `A @ U0 == 0` while rescaling active `down` rows to `1/sqrt(3)`.
    /// Returns `(warm_started_count, total_matched)`.
    pub fn warm_start_from_deltas_masked(
        &mut self,
        deltas: &BTreeMap<String, LoraDelta>,
        u0_map: &BTreeMap<String, U0Tensor>,
        mask: u16,
    ) -> Result<(usize, usize), String> {
        let mut warm_started = 0usize;
        let mut total_matched = 0usize;
        let target_row_norm = 1.0f32 / 3.0f32.sqrt();

        for (name, delta) in deltas {
            let Some((blk_idx, kind)) = parse_layer_name(name) else {
                continue;
            };
            if blk_idx >= self.num_blocks || (mask & kind.bit()) == 0 {
                continue;
            }
            delta.validate()?;
            let pair = self.pair_mut(blk_idx, kind);
            if delta.in_dim != pair.in_dim || delta.out_dim != pair.out_dim {
                return Err(format!(
                    "warm_start_from_deltas shape mismatch for {name}: {}x{} != {}x{}",
                    delta.out_dim, delta.in_dim, pair.out_dim, pair.in_dim
                ));
            }
            total_matched += 1;

            let r_copy = pair.rank.min(delta.rank);
            if r_copy == 0 {
                continue;
            }

            let mut a_src = vec![0.0f32; r_copy * pair.in_dim];
            a_src.copy_from_slice(&delta.down[..r_copy * pair.in_dim]);

            let mut b_src = vec![0.0f32; pair.out_dim * r_copy];
            for r in 0..pair.out_dim {
                let src_row = &delta.up[r * delta.rank..r * delta.rank + r_copy];
                let dst_row = &mut b_src[r * r_copy..(r + 1) * r_copy];
                dst_row.copy_from_slice(src_row);
            }

            let u0_opt = u0_map.get(name);
            if let Some(u0) = u0_opt {
                if u0.r > 0 {
                    project_rows_out_of_u0_f32(&mut a_src, r_copy, pair.in_dim, &u0.data, u0.r)?;
                }
            }

            let mut active = vec![false; r_copy];
            let mut a_norms = vec![0.0f32; r_copy];
            let mut any_active = false;
            for k in 0..r_copy {
                let row = &a_src[k * pair.in_dim..(k + 1) * pair.in_dim];
                let an = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
                let mut bn_sq = 0.0f64;
                for r in 0..pair.out_dim {
                    let v = b_src[r * r_copy + k] as f64;
                    bn_sq += v * v;
                }
                let bn = bn_sq.sqrt() as f32;
                a_norms[k] = an;
                if an > 1e-8 && bn > 1e-8 {
                    active[k] = true;
                    any_active = true;
                }
            }

            if !any_active {
                if let Some(u0) = u0_opt {
                    if u0.r > 0 {
                        let mut down_cur = pair.down.copy_to_f32(pair.rank * pair.in_dim)?;
                        project_rows_out_of_u0_f32(
                            &mut down_cur,
                            pair.rank,
                            pair.in_dim,
                            &u0.data,
                            u0.r,
                        )?;
                        pair.down.copy_from_f32(&down_cur)?;
                    }
                }
                continue;
            }

            let mut down_new = pair.down.copy_to_f32(pair.rank * pair.in_dim)?;
            let mut up_new = vec![0.0f32; pair.out_dim * pair.rank];
            for k in 0..r_copy {
                if active[k] {
                    let scale_i = target_row_norm / a_norms[k];
                    let inv_scale = 1.0f32 / scale_i;
                    let src_row = &a_src[k * pair.in_dim..(k + 1) * pair.in_dim];
                    let dst_row = &mut down_new[k * pair.in_dim..(k + 1) * pair.in_dim];
                    for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                        *d = s * scale_i;
                    }
                    for r in 0..pair.out_dim {
                        up_new[r * pair.rank + k] = b_src[r * r_copy + k] * inv_scale;
                    }
                }
            }

            if let Some(u0) = u0_opt {
                if u0.r > 0 {
                    project_rows_out_of_u0_f32(
                        &mut down_new,
                        pair.rank,
                        pair.in_dim,
                        &u0.data,
                        u0.r,
                    )?;
                }
            }
            pair.down.copy_from_f32(&down_new)?;
            pair.up.copy_from_f32(&up_new)?;
            warm_started += 1;
        }

        Ok((warm_started, total_matched))
    }

    /// Gauge-preserving warm-start across all target kinds (`MASK_ALL`).
    pub fn warm_start_from_deltas(
        &mut self,
        deltas: &BTreeMap<String, LoraDelta>,
        u0_map: &BTreeMap<String, U0Tensor>,
    ) -> Result<(usize, usize), String> {
        self.warm_start_from_deltas_masked(deltas, u0_map, LoraTargetKind::MASK_ALL)
    }

    pub fn load_comfyui_safetensors(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let st = SafetensorsFile::open(path)?;
        for p in &mut self.pairs {
            let prefix = p.prefix();
            let down_key = format!("{prefix}.lora_down.weight");
            let up_key = format!("{prefix}.lora_up.weight");
            let alpha_key = format!("{prefix}.alpha");

            let down_info = st
                .tensor(&down_key)
                .ok_or_else(|| format!("Missing LoRA key {down_key}"))?;
            if down_info.shape != [p.rank, p.in_dim] {
                return Err(format!(
                    "Shape mismatch for {down_key}: {:?} != [{}, {}]",
                    down_info.shape, p.rank, p.in_dim
                ));
            }
            let up_info = st
                .tensor(&up_key)
                .ok_or_else(|| format!("Missing LoRA key {up_key}"))?;
            if up_info.shape != [p.out_dim, p.rank] {
                return Err(format!(
                    "Shape mismatch for {up_key}: {:?} != [{}, {}]",
                    up_info.shape, p.out_dim, p.rank
                ));
            }

            let file_alpha = if st.tensor(&alpha_key).is_some() {
                let av = st.read_as_f32(&alpha_key)?;
                if av.len() != 1 {
                    return Err(format!("Expected scalar alpha for {alpha_key}, got {:?}", av.len()));
                }
                av[0]
            } else {
                self.rank as f32
            };
            let inv_scale = file_alpha / (p.rank as f32);

            let down_vals = st.read_as_f32(&down_key)?;
            let mut up_vals = st.read_as_f32(&up_key)?;
            if (inv_scale - 1.0).abs() > 1e-6 {
                for v in &mut up_vals {
                    *v *= inv_scale;
                }
            }
            p.down.copy_from_f32(&down_vals)?;
            p.up.copy_from_f32(&up_vals)?;
            let down_bf16_vals: Vec<Bf16> = down_vals.iter().map(|&v| Bf16::from_f32(v)).collect();
            let up_bf16_vals: Vec<Bf16> = up_vals.iter().map(|&v| Bf16::from_f32(v)).collect();
            p.down_bf16.copy_from_bf16(&down_bf16_vals)?;
            p.up_bf16.copy_from_bf16(&up_bf16_vals)?;
        }
        self.bf16_synced_mask = LoraTargetKind::MASK_ALL;
        self.repack_packed_down(true, true)?;
        Ok(())
    }
}

/// Host FP32 LoRA `(down [rank, in_dim], up [out_dim, rank])` factor pair used by Woodbury / merge / DepthBudget.
#[derive(Debug, Clone)]
pub struct LoraDelta {
    pub down: Vec<f32>,
    pub up: Vec<f32>,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl LoraDelta {
    pub fn validate(&self) -> Result<(), String> {
        if self.down.len() != self.rank.saturating_mul(self.in_dim) {
            return Err(format!(
                "LoraDelta down len {} != {}*{}",
                self.down.len(),
                self.rank,
                self.in_dim
            ));
        }
        if self.up.len() != self.out_dim.saturating_mul(self.rank) {
            return Err(format!(
                "LoraDelta up len {} != {}*{}",
                self.up.len(),
                self.out_dim,
                self.rank
            ));
        }
        Ok(())
    }
}

/// GPU-resident sparse LoRA overlay (e.g. Phase B MLP/AttnOut adapters) for scaled eval without mutating `LoraSet`.
pub struct LoraOverlayPair {
    pub block_idx: usize,
    pub kind: LoraTargetKind,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub down: GpuBuf,      // [rank, in_dim] F32
    pub up: GpuBuf,        // [out_dim, rank] F32
    pub down_bf16: GpuBuf, // [rank, in_dim] BF16 cached shadow
    pub up_bf16: GpuBuf,   // [out_dim, rank] BF16 cached shadow
}

pub struct LoraOverlay {
    pub pairs: BTreeMap<(usize, LoraTargetKind), LoraOverlayPair>,
    pub max_rank: usize,
    pub(crate) sa_qkv_down_bf16: BTreeMap<usize, (GpuBuf, usize)>,
    pub(crate) ca_kv_down_bf16: BTreeMap<usize, (GpuBuf, usize)>,
}

impl LoraOverlay {
    pub fn from_pairs(deltas: &BTreeMap<(usize, LoraTargetKind), LoraDelta>) -> Result<Self, String> {
        let mut pairs = BTreeMap::new();
        let mut max_rank = 0usize;
        let mut block_ids = std::collections::BTreeSet::new();
        for (&(block_idx, kind), d) in deltas {
            d.validate()?;
            if d.rank == 0 {
                continue;
            }
            block_ids.insert(block_idx);
            let mut down = GpuBuf::alloc_f32(d.rank * d.in_dim)?;
            let mut up = GpuBuf::alloc_f32(d.out_dim * d.rank)?;
            down.copy_from_f32(&d.down)?;
            up.copy_from_f32(&d.up)?;
            let down_bf16_host: Vec<Bf16> = d.down.iter().map(|&v| Bf16::from_f32(v)).collect();
            let up_bf16_host: Vec<Bf16> = d.up.iter().map(|&v| Bf16::from_f32(v)).collect();
            let mut down_bf16 = GpuBuf::alloc_bf16(d.rank * d.in_dim)?;
            let mut up_bf16 = GpuBuf::alloc_bf16(d.out_dim * d.rank)?;
            down_bf16.copy_from_bf16(&down_bf16_host)?;
            up_bf16.copy_from_bf16(&up_bf16_host)?;
            max_rank = max_rank.max(d.rank);
            pairs.insert(
                (block_idx, kind),
                LoraOverlayPair {
                    block_idx,
                    kind,
                    in_dim: d.in_dim,
                    out_dim: d.out_dim,
                    rank: d.rank,
                    down,
                    up,
                    down_bf16,
                    up_bf16,
                },
            );
        }
        let mut sa_qkv_down_bf16 = BTreeMap::new();
        let mut ca_kv_down_bf16 = BTreeMap::new();
        for blk_idx in block_ids {
            if let (Some(pq), Some(pk), Some(pv)) = (
                pairs.get(&(blk_idx, LoraTargetKind::SelfQ)),
                pairs.get(&(blk_idx, LoraTargetKind::SelfK)),
                pairs.get(&(blk_idx, LoraTargetKind::SelfV)),
            ) {
                let r = pq.rank;
                if r > 0 && pk.rank == r && pv.rank == r && pk.in_dim == pq.in_dim && pv.in_dim == pq.in_dim {
                    let chunk_bytes = r * pq.in_dim * std::mem::size_of::<Bf16>();
                    let mut buf = GpuBuf::alloc_bf16(3 * r * pq.in_dim)?;
                    for (slot, src) in [pq, pk, pv].iter().enumerate() {
                        unsafe {
                            let dst = (buf.as_bf16_mut_ptr() as *mut u8).add(slot * chunk_bytes);
                            let rc = tsuki_cuda_memcpy_d2d(
                                dst as *mut std::ffi::c_void,
                                src.down_bf16.as_ptr(),
                                chunk_bytes,
                            );
                            check_rc(rc, "LoraOverlay pack sa_qkv_down_bf16")?;
                        }
                    }
                    sa_qkv_down_bf16.insert(blk_idx, (buf, r));
                }
            }
            if let (Some(pk), Some(pv)) = (
                pairs.get(&(blk_idx, LoraTargetKind::CrossK)),
                pairs.get(&(blk_idx, LoraTargetKind::CrossV)),
            ) {
                let r = pk.rank;
                if r > 0 && pv.rank == r && pv.in_dim == pk.in_dim {
                    let chunk_bytes = r * pk.in_dim * std::mem::size_of::<Bf16>();
                    let mut buf = GpuBuf::alloc_bf16(2 * r * pk.in_dim)?;
                    for (slot, src) in [pk, pv].iter().enumerate() {
                        unsafe {
                            let dst = (buf.as_bf16_mut_ptr() as *mut u8).add(slot * chunk_bytes);
                            let rc = tsuki_cuda_memcpy_d2d(
                                dst as *mut std::ffi::c_void,
                                src.down_bf16.as_ptr(),
                                chunk_bytes,
                            );
                            check_rc(rc, "LoraOverlay pack ca_kv_down_bf16")?;
                        }
                    }
                    ca_kv_down_bf16.insert(blk_idx, (buf, r));
                }
            }
        }
        Ok(Self {
            pairs,
            max_rank,
            sa_qkv_down_bf16,
            ca_kv_down_bf16,
        })
    }

    #[inline]
    pub fn get(&self, block_idx: usize, kind: LoraTargetKind) -> Option<&LoraOverlayPair> {
        self.pairs.get(&(block_idx, kind))
    }

    #[inline]
    pub(crate) fn sa_qkv_packed_down(&self, blk_idx: usize) -> Option<(*const u16, usize)> {
        self.sa_qkv_down_bf16
            .get(&blk_idx)
            .map(|(b, r)| (b.as_bf16_ptr(), *r))
    }

    #[inline]
    pub(crate) fn ca_kv_packed_down(&self, blk_idx: usize) -> Option<(*const u16, usize)> {
        self.ca_kv_down_bf16
            .get(&blk_idx)
            .map(|(b, r)| (b.as_bf16_ptr(), *r))
    }

    pub fn validate(&self, num_blocks: usize, dim: usize, mlp_hidden: usize, ctx_dim: usize) -> Result<(), String> {
        for (&(key_blk, key_kind), pair) in &self.pairs {
            if key_blk != pair.block_idx || key_kind != pair.kind {
                return Err(format!(
                    "LoraOverlay key ({key_blk}, {key_kind:?}) != pair ({}, {:?})",
                    pair.block_idx, pair.kind
                ));
            }
            if pair.block_idx >= num_blocks {
                return Err(format!(
                    "LoraOverlay block_idx {} >= num_blocks {num_blocks}",
                    pair.block_idx
                ));
            }
            if pair.rank == 0 {
                return Err(format!(
                    "LoraOverlay pair ({}, {:?}) has zero rank",
                    pair.block_idx, pair.kind
                ));
            }
            let (exp_in, exp_out) = pair.kind.dims(dim, mlp_hidden, ctx_dim);
            if pair.in_dim != exp_in || pair.out_dim != exp_out {
                return Err(format!(
                    "LoraOverlay dims mismatch for ({}, {:?}): got {}x{}, expected {exp_in}x{exp_out}",
                    pair.block_idx, pair.kind, pair.in_dim, pair.out_dim
                ));
            }
            if pair.down.len_bytes() < pair.rank * exp_in * std::mem::size_of::<f32>()
                || pair.up.len_bytes() < exp_out * pair.rank * std::mem::size_of::<f32>()
                || pair.down_bf16.len_bytes() < pair.rank * exp_in * std::mem::size_of::<Bf16>()
                || pair.up_bf16.len_bytes() < exp_out * pair.rank * std::mem::size_of::<Bf16>()
            {
                return Err(format!(
                    "LoraOverlay buffer byte len too small for ({}, {:?})",
                    pair.block_idx, pair.kind
                ));
            }
        }
        Ok(())
    }
}

/// Non-mutating evaluation adapter specification (supports outer Phase A LoRA + scaled sparse Phase B overlay).
#[derive(Clone, Copy)]
pub struct LoraEvalSpec<'a> {
    pub outer: Option<(&'a LoraSet, f32)>,
    pub outer_mask: u16,
    pub overlay: Option<(&'a LoraOverlay, f32)>,
    pub overlay_block_scales: Option<&'a [f32]>,
}

impl<'a> Default for LoraEvalSpec<'a> {
    fn default() -> Self {
        Self {
            outer: None,
            outer_mask: LoraTargetKind::MASK_ALL,
            overlay: None,
            overlay_block_scales: None,
        }
    }
}

impl<'a> LoraEvalSpec<'a> {
    pub fn validate(&self, num_blocks: usize, dim: usize, mlp_hidden: usize, ctx_dim: usize) -> Result<(), String> {
        if let Some((ls, scale)) = self.outer {
            if !scale.is_finite() {
                return Err(format!("LoraEvalSpec outer scale {scale} is not finite"));
            }
            ls.validate(num_blocks, dim, mlp_hidden, ctx_dim)?;
        }
        if let Some((ov, scale)) = self.overlay {
            if !scale.is_finite() {
                return Err(format!("LoraEvalSpec overlay scale {scale} is not finite"));
            }
            ov.validate(num_blocks, dim, mlp_hidden, ctx_dim)?;
        }
        if let Some(scales) = self.overlay_block_scales {
            if let Some(bad) = scales.iter().find(|s| !s.is_finite()) {
                return Err(format!("LoraEvalSpec overlay_block_scales contains non-finite value {bad}"));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn overlay_scale_for(&self, block_idx: usize) -> f32 {
        let Some((_, base_s)) = self.overlay else {
            return 0.0;
        };
        let blk_s = self
            .overlay_block_scales
            .and_then(|s| s.get(block_idx).copied())
            .unwrap_or(1.0);
        base_s * blk_s
    }

    #[inline]
    pub fn max_active_rank(&self) -> usize {
        let r_outer = self
            .outer
            .map(|(l, s)| {
                if s != 0.0 && self.outer_mask != 0 {
                    l.rank
                } else {
                    0
                }
            })
            .unwrap_or(0);
        let r_over = self
            .overlay
            .map(|(o, s)| if s != 0.0 { o.max_rank } else { 0 })
            .unwrap_or(0);
        r_outer.max(r_over)
    }
}

#[derive(Debug, Clone)]
pub struct ComfyExportReport {
    pub path: String,
    pub num_modules: usize,
    pub num_tensors: usize,
    pub ranks: Vec<usize>,
    pub alpha: Option<f32>,
}

#[derive(Debug, Clone)]
pub struct LoraValidationReport {
    pub ok: bool,
    pub num_modules: usize,
    pub num_tensors: usize,
    pub num_nonzero_modules: usize,
    pub architecture: String,
    pub errors: Vec<String>,
}

pub fn deltas_to_overlay(deltas: &BTreeMap<String, LoraDelta>) -> Result<LoraOverlay, String> {
    let mut pairs = BTreeMap::new();
    for (name, d) in deltas {
        let (blk_idx, kind) = parse_layer_name(name)
            .ok_or_else(|| format!("deltas_to_overlay: unparseable layer name {name:?}"))?;
        pairs.insert((blk_idx, kind), d.clone());
    }
    LoraOverlay::from_pairs(&pairs)
}

pub fn scale_lora_deltas(deltas: &BTreeMap<String, LoraDelta>, scale: f32) -> BTreeMap<String, LoraDelta> {
    deltas
        .iter()
        .map(|(k, d)| {
            let mut out = d.clone();
            for v in &mut out.up {
                *v *= scale;
            }
            (k.clone(), out)
        })
        .collect()
}

pub fn merge_lora_deltas(
    phase_a: &BTreeMap<String, LoraDelta>,
    phase_b: &BTreeMap<String, LoraDelta>,
    phase_b_scale: f32,
) -> Result<BTreeMap<String, LoraDelta>, String> {
    if !phase_b_scale.is_finite() {
        return Err(format!("merge_lora_deltas: non-finite scale {phase_b_scale}"));
    }
    let mut merged = BTreeMap::new();
    for (k, d) in phase_a {
        d.validate()?;
        merged.insert(k.clone(), d.clone());
    }
    for (k, d) in phase_b {
        if merged.contains_key(k) {
            return Err(format!("Overlapping LoRA key in merge_lora_deltas: {k}"));
        }
        d.validate()?;
        let mut scaled = d.clone();
        if (phase_b_scale - 1.0).abs() > 1e-12 {
            for v in &mut scaled.up {
                *v *= phase_b_scale;
            }
        }
        merged.insert(k.clone(), scaled);
    }
    Ok(merged)
}

pub fn module_name_to_comfy_key(module_name: &str) -> Result<String, String> {
    let (blk, kind) = parse_layer_name(module_name)
        .ok_or_else(|| format!("Invalid Anima module name {module_name:?}"))?;
    Ok(comfyui_lora_prefix(blk, kind))
}

pub fn export_comfyui_deltas(
    deltas: &BTreeMap<String, LoraDelta>,
    path: impl AsRef<Path>,
    alpha: Option<f32>,
    title: Option<&str>,
    extra_meta: &BTreeMap<String, String>,
) -> Result<ComfyExportReport, String> {
    if deltas.is_empty() {
        return Err("export_comfyui_deltas: cannot export empty delta map".to_string());
    }
    if let Some(a) = alpha {
        if !a.is_finite() || a <= 0.0 {
            return Err(format!("export_comfyui_deltas: invalid alpha {a}"));
        }
    }

    struct OwnedEntry {
        name: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    let mut entries: Vec<OwnedEntry> = Vec::with_capacity(deltas.len() * 3);
    let mut ranks: Vec<usize> = Vec::new();

    for (mod_name, d) in deltas {
        d.validate()?;
        if d.rank == 0 {
            return Err(format!("export_comfyui_deltas: zero rank for {mod_name}"));
        }
        if !ranks.contains(&d.rank) {
            ranks.push(d.rank);
        }
        let prefix = module_name_to_comfy_key(mod_name)?;
        let raw_alpha = alpha.unwrap_or(d.rank as f32);
        let alpha_bf16 = Bf16::from_f32(raw_alpha);
        let alpha_eff = alpha_bf16.to_f32();
        if !alpha_eff.is_finite() || alpha_eff <= 0.0 {
            return Err(format!(
                "export_comfyui_deltas: invalid BF16-rounded alpha {alpha_eff} for {mod_name}"
            ));
        }
        let scale_up = (d.rank as f32) / alpha_eff;

        let mut down_bytes = Vec::with_capacity(d.down.len() * 2);
        for &v in &d.down {
            if !v.is_finite() {
                return Err(format!("export_comfyui_deltas: non-finite down weight in {mod_name}"));
            }
            down_bytes.extend_from_slice(&Bf16::from_f32(v).0.to_le_bytes());
        }
        let mut up_bytes = Vec::with_capacity(d.up.len() * 2);
        for &v in &d.up {
            let scaled = v * scale_up;
            if !scaled.is_finite() {
                return Err(format!("export_comfyui_deltas: non-finite up weight in {mod_name}"));
            }
            up_bytes.extend_from_slice(&Bf16::from_f32(scaled).0.to_le_bytes());
        }

        entries.push(OwnedEntry {
            name: format!("{prefix}.lora_down.weight"),
            shape: vec![d.rank, d.in_dim],
            bytes: down_bytes,
        });
        entries.push(OwnedEntry {
            name: format!("{prefix}.lora_up.weight"),
            shape: vec![d.out_dim, d.rank],
            bytes: up_bytes,
        });
        entries.push(OwnedEntry {
            name: format!("{prefix}.alpha"),
            shape: Vec::new(),
            bytes: alpha_bf16.0.to_le_bytes().to_vec(),
        });
    }
    ranks.sort_unstable();

    let tensors: Vec<WriteTensor<'_>> = entries
        .iter()
        .map(|e| WriteTensor {
            name: &e.name,
            dtype: DType::BF16,
            shape: &e.shape,
            data: &e.bytes,
        })
        .collect();

    let p_ref = path.as_ref();
    let default_title = p_ref
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("tsuki-anima-rs LoRA");

    let mut meta = BTreeMap::new();
    meta.insert("modelspec.sai_model_spec".to_string(), "1.0.1".to_string());
    meta.insert("modelspec.architecture".to_string(), "anima-preview/lora".to_string());
    meta.insert(
        "modelspec.implementation".to_string(),
        "https://huggingface.co/circlestone-labs/Anima".to_string(),
    );
    meta.insert("modelspec.prediction_type".to_string(), "epsilon".to_string());
    meta.insert(
        "modelspec.title".to_string(),
        title.unwrap_or(default_title).to_string(),
    );
    meta.insert("ss_base_model_version".to_string(), "anima".to_string());
    meta.insert("ss_network_module".to_string(), "networks.lora_anima".to_string());
    if ranks.len() == 1 {
        let r0 = ranks[0];
        let alpha_val = alpha.unwrap_or(r0 as f32);
        let alpha_str = if alpha_val.fract() == 0.0 {
            format!("{alpha_val:.1}")
        } else {
            format!("{alpha_val}")
        };
        meta.insert("ss_network_dim".to_string(), r0.to_string());
        meta.insert("ss_network_alpha".to_string(), alpha_str);
    }
    for (k, v) in extra_meta {
        meta.insert(k.clone(), v.clone());
    }

    write_safetensors_atomic(p_ref, &meta, &tensors)?;
    Ok(ComfyExportReport {
        path: p_ref.display().to_string(),
        num_modules: deltas.len(),
        num_tensors: tensors.len(),
        ranks,
        alpha,
    })
}

pub fn validate_comfyui_lora_file(
    path: impl AsRef<Path>,
    expected_num_blocks: Option<usize>,
) -> Result<LoraValidationReport, String> {
    let st = SafetensorsFile::open(path)?;
    let mut errors: Vec<String> = Vec::new();
    let mut grouped: BTreeMap<String, BTreeMap<String, (Vec<usize>, Vec<f32>)>> = BTreeMap::new();

    if st.tensors().is_empty() {
        errors.push("Empty LoRA file: zero tensors".to_string());
    }

    for (k, meta) in st.tensors() {
        let rest = match k.strip_prefix("lora_unet_blocks_") {
            Some(r) => r,
            None => {
                errors.push(format!("Invalid ComfyUI Anima key format: {k}"));
                continue;
            }
        };
        let Some((blk_str, after_blk)) = rest.split_once('_') else {
            errors.push(format!("Invalid ComfyUI Anima key format: {k}"));
            continue;
        };
        let Ok(blk_idx) = blk_str.parse::<usize>() else {
            errors.push(format!("Invalid block index in ComfyUI key: {k}"));
            continue;
        };
        if let Some(nb) = expected_num_blocks {
            if blk_idx >= nb {
                errors.push(format!("Out-of-range block index {blk_idx} >= {nb} in {k}"));
            }
        }
        let Some((suffix, part)) = after_blk.split_once('.') else {
            errors.push(format!("Missing part suffix in ComfyUI key: {k}"));
            continue;
        };
        let Some(kind) = LoraTargetKind::from_comfyui_suffix(suffix) else {
            errors.push(format!("Unsupported ComfyUI module suffix {suffix:?} in {k}"));
            continue;
        };
        if !matches!(part, "lora_down.weight" | "lora_up.weight" | "alpha") {
            errors.push(format!("Invalid ComfyUI tensor suffix {part:?} in {k}"));
            continue;
        }
        let vals = st.read_as_f32(k)?;
        if vals.iter().any(|v| !v.is_finite()) {
            errors.push(format!("Non-finite values in {k}"));
        }
        let base = comfyui_lora_prefix(blk_idx, kind);
        grouped
            .entry(base)
            .or_default()
            .insert(part.to_string(), (meta.shape.clone(), vals));
    }

    let mut num_nonzero_modules = 0usize;
    for (base, parts) in &grouped {
        if !parts.contains_key("lora_down.weight")
            || !parts.contains_key("lora_up.weight")
            || !parts.contains_key("alpha")
        {
            errors.push(format!(
                "Incomplete module {base}: {:?}",
                parts.keys().collect::<Vec<_>>()
            ));
            continue;
        }
        let (down_shape, _) = &parts["lora_down.weight"];
        let (up_shape, up_vals) = &parts["lora_up.weight"];
        let (alpha_shape, alpha_vals) = &parts["alpha"];
        if down_shape.len() != 2 || up_shape.len() != 2 {
            errors.push(format!(
                "Non-2D LoRA weights in {base}: down={down_shape:?}, up={up_shape:?}"
            ));
            continue;
        }
        if down_shape[0] != up_shape[1] || down_shape[0] == 0 {
            errors.push(format!(
                "Rank mismatch in {base}: down={down_shape:?}, up={up_shape:?}"
            ));
        }
        if let Some(rest) = base.strip_prefix("lora_unet_blocks_") {
            if let Some((_, suffix)) = rest.split_once('_') {
                if let Some(kind) = LoraTargetKind::from_comfyui_suffix(suffix) {
                    let (exp_in, exp_out) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
                    if down_shape[1] != exp_in || up_shape[0] != exp_out {
                        errors.push(format!(
                            "Dimension mismatch in {base}: down={down_shape:?}, up={up_shape:?}, expected in={exp_in}, out={exp_out}"
                        ));
                    }
                }
            }
        }
        if !alpha_shape.is_empty() || alpha_vals.len() != 1 || alpha_vals[0] <= 0.0 {
            errors.push(format!(
                "Alpha is not positive 0-D scalar in {base}: shape={alpha_shape:?}"
            ));
        }
        if up_vals.iter().any(|&v| v.abs() > 1e-12) {
            num_nonzero_modules += 1;
        }
    }

    let arch = st
        .metadata()
        .get("modelspec.architecture")
        .cloned()
        .unwrap_or_default();
    if arch != "anima-preview/lora" {
        errors.push(format!("Unexpected modelspec.architecture: {arch:?}"));
    }

    Ok(LoraValidationReport {
        ok: errors.is_empty(),
        num_modules: grouped.len(),
        num_tensors: st.tensors().len(),
        num_nonzero_modules,
        architecture: arch,
        errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lora_key_count_and_roundtrip() {
        let dev = CudaDevice::init(0).expect("cuda init");
        let _ = &dev;
        let lora = LoraSet::new_initialized(2, 16, 32, 8, 4, 2.0, 42, 0.05).unwrap();
        assert_eq!(lora.pairs.len(), 20);
        assert_eq!(
            comfyui_lora_prefix(0, LoraTargetKind::CrossK),
            "lora_unet_blocks_0_cross_attn_k_proj"
        );
        assert_eq!(lora.pair(0, LoraTargetKind::CrossK).in_dim, 8);
        assert_eq!(lora.pair(0, LoraTargetKind::CrossK).out_dim, 16);

        let before_down = lora.pair(1, LoraTargetKind::MlpLayer1).down.copy_to_f32(4 * 16).unwrap();
        let before_up = lora.pair(1, LoraTargetKind::MlpLayer1).up.copy_to_f32(32 * 4).unwrap();

        let mut tmp = std::env::temp_dir();
        tmp.push(format!("tsuki_lora_rt_{}.safetensors", std::process::id()));
        lora.export_comfyui_safetensors(&tmp, "test_lora").unwrap();

        let st = SafetensorsFile::open(&tmp).unwrap();
        assert_eq!(st.tensors().len(), 60);
        assert_eq!(
            st.metadata().get("modelspec.architecture").map(String::as_str),
            Some("anima-preview/lora")
        );

        let mut loaded = LoraSet::new_initialized(2, 16, 32, 8, 4, 2.0, 999, 0.0).unwrap();
        loaded.load_comfyui_safetensors(&tmp).unwrap();
        let after_down = loaded.pair(1, LoraTargetKind::MlpLayer1).down.copy_to_f32(4 * 16).unwrap();
        let after_up = loaded.pair(1, LoraTargetKind::MlpLayer1).up.copy_to_f32(32 * 4).unwrap();

        for (a, b) in before_down.iter().zip(after_down.iter()) {
            assert!((a - b).abs() < 0.01);
        }
        for (a, b) in before_up.iter().zip(after_up.iter()) {
            assert!((a - b).abs() < 0.01);
        }
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_lora_overlay_validate_guards() {
        let _dev = CudaDevice::init(0).expect("cuda init");
        // Bad in_dim/out_dim vs target kind
        let mut bad_dims = BTreeMap::new();
        bad_dims.insert(
            (0usize, LoraTargetKind::SelfQ),
            LoraDelta {
                down: vec![0.0; 2 * 16],
                up: vec![0.0; 32 * 2],
                rank: 2,
                in_dim: 16,
                out_dim: 32,
            },
        );
        let ov_bad_dims = LoraOverlay::from_pairs(&bad_dims).unwrap();
        assert!(ov_bad_dims.validate(4, 16, 32, 8).is_err());

        // Out-of-range block_idx
        let mut bad_blk = BTreeMap::new();
        bad_blk.insert(
            (4usize, LoraTargetKind::SelfQ),
            LoraDelta {
                down: vec![0.0; 2 * 16],
                up: vec![0.0; 16 * 2],
                rank: 2,
                in_dim: 16,
                out_dim: 16,
            },
        );
        let ov_bad_blk = LoraOverlay::from_pairs(&bad_blk).unwrap();
        assert!(ov_bad_blk.validate(4, 16, 32, 8).is_err());

        // Valid overlay
        let mut good = BTreeMap::new();
        good.insert(
            (3usize, LoraTargetKind::SelfQ),
            LoraDelta {
                down: vec![0.0; 2 * 16],
                up: vec![0.0; 16 * 2],
                rank: 2,
                in_dim: 16,
                out_dim: 16,
            },
        );
        let ov_good = LoraOverlay::from_pairs(&good).unwrap();
        assert!(ov_good.validate(4, 16, 32, 8).is_ok());
    }

    #[test]
    fn test_sparse_export_validate_and_merge() {
        let mut pa = BTreeMap::new();
        pa.insert(
            "blocks.0.self_attn.q_proj".to_string(),
            LoraDelta {
                down: vec![0.1f32; 4 * DIT_DIM],
                up: vec![0.2f32; DIT_DIM * 4],
                rank: 4,
                in_dim: DIT_DIM,
                out_dim: DIT_DIM,
            },
        );
        let mut pb = BTreeMap::new();
        pb.insert(
            "blocks.0.mlp.layer1".to_string(),
            LoraDelta {
                down: vec![0.05f32; 4 * DIT_DIM],
                up: vec![0.1f32; DIT_MLP_DIM * 4],
                rank: 4,
                in_dim: DIT_DIM,
                out_dim: DIT_MLP_DIM,
            },
        );
        let merged = merge_lora_deltas(&pa, &pb, 0.5).unwrap();
        assert_eq!(merged.len(), 2);
        assert!((merged["blocks.0.mlp.layer1"].up[0] - 0.05).abs() < 1e-6);

        // Overlap must error
        assert!(merge_lora_deltas(&pa, &pa, 1.0).is_err());

        let stem = format!("tsuki_comfy_sparse_{}", std::process::id());
        let tmp = std::env::temp_dir().join(format!("{stem}.safetensors"));
        let rep = export_comfyui_deltas(&merged, &tmp, Some(16.0), None, &BTreeMap::new()).unwrap();
        assert_eq!(rep.num_modules, 2);
        assert_eq!(rep.num_tensors, 6);

        let v = validate_comfyui_lora_file(&tmp, Some(28)).unwrap();
        assert!(v.ok, "validation errors: {:?}", v.errors);
        assert_eq!(v.num_modules, 2);
        assert_eq!(v.num_tensors, 6);
        assert_eq!(v.num_nonzero_modules, 2);
        let st_check = SafetensorsFile::open(&tmp).unwrap();
        assert_eq!(
            st_check.metadata().get("ss_network_module").map(String::as_str),
            Some("networks.lora_anima")
        );
        assert_eq!(
            st_check.metadata().get("ss_base_model_version").map(String::as_str),
            Some("anima")
        );
        assert_eq!(
            st_check.metadata().get("ss_network_alpha").map(String::as_str),
            Some("16.0")
        );
        assert_eq!(
            st_check.metadata().get("modelspec.title").map(String::as_str),
            Some(stem.as_str())
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_warm_start_preserves_gauge_and_u0() {
        use crate::linalg::qr_reduced_f64;
        let _dev = CudaDevice::init(0).expect("cuda init");
        let num_blocks = 1usize;
        let dim = 16usize;
        let mlp_hidden = 32usize;
        let ctx_dim = 8usize;
        let rank = 4usize;

        // Orthonormal U0 [16, 3]
        let mut rng = SplitMix64::new(999);
        let mut u0_raw = vec![0.0f64; dim * 3];
        for v in &mut u0_raw {
            *v = rng.next_normal_f64();
        }
        let (u0_q, _) = qr_reduced_f64(&u0_raw, dim, 3).unwrap();
        let u0_f32: Vec<f32> = u0_q.iter().map(|&v| v as f32).collect();
        let mut u0_map = BTreeMap::new();
        u0_map.insert(
            "blocks.0.mlp.layer1".to_string(),
            U0Tensor {
                data: u0_f32.clone(),
                d_in: dim,
                r: 3,
            },
        );

        // Balanced Woodbury delta already orthogonal to U0
        let mut a_wb = vec![0.0f32; rank * dim];
        let mut b_wb = vec![0.0f32; mlp_hidden * rank];
        for v in &mut a_wb {
            *v = rng.next_normal_f32() * 0.03;
        }
        for v in &mut b_wb {
            *v = rng.next_normal_f32() * 0.02;
        }
        project_rows_out_of_u0_f32(&mut a_wb, rank, dim, &u0_f32, 3).unwrap();

        let mut delta_wb = vec![0.0f32; mlp_hidden * dim];
        for r in 0..mlp_hidden {
            for c in 0..dim {
                let mut acc = 0.0f32;
                for k in 0..rank {
                    acc += b_wb[r * rank + k] * a_wb[k * dim + c];
                }
                delta_wb[r * dim + c] = acc;
            }
        }

        let mut wb_map = BTreeMap::new();
        wb_map.insert(
            "blocks.0.mlp.layer1".to_string(),
            LoraDelta {
                down: a_wb,
                up: b_wb,
                rank,
                in_dim: dim,
                out_dim: mlp_hidden,
            },
        );

        let mut ls = LoraSet::new_initialized(num_blocks, dim, mlp_hidden, ctx_dim, rank, rank as f32, 7, 0.0).unwrap();
        let (ws_cnt, matched) = ls.warm_start_from_deltas(&wb_map, &u0_map).unwrap();
        assert_eq!(ws_cnt, 1);
        assert_eq!(matched, 1);

        let p = ls.pair(0, LoraTargetKind::MlpLayer1);
        let a_new = p.down.copy_to_f32(rank * dim).unwrap();
        let b_new = p.up.copy_to_f32(mlp_hidden * rank).unwrap();

        // 1. Row norms == 1/sqrt(3)
        let target_norm = 1.0f64 / 3.0f64.sqrt();
        for k in 0..rank {
            let rn = a_new[k * dim..(k + 1) * dim]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                .sqrt();
            assert!((rn - target_norm).abs() < 1e-4, "row {k} norm={rn}");
        }

        // 2. U0 orthogonality ||A_new @ U0||_F ~ 0
        let a_new_f64: Vec<f64> = a_new.iter().map(|&v| v as f64).collect();
        let err = crate::woodbury::compute_nullspace_orthogonality_error(&a_new_f64, rank, dim, Some((&u0_q, 3)));
        assert!(err < 1e-5, "U0 orth err={err}");

        // 3. Delta gauge preservation: B_new @ A_new == B_wb @ A_wb
        let mut max_diff = 0.0f32;
        for r in 0..mlp_hidden {
            for c in 0..dim {
                let mut acc = 0.0f32;
                for k in 0..rank {
                    acc += b_new[r * rank + k] * a_new[k * dim + c];
                }
                max_diff = max_diff.max((acc - delta_wb[r * dim + c]).abs());
            }
        }
        assert!(max_diff < 1e-5, "gauge preservation diff={max_diff}");
    }
}
