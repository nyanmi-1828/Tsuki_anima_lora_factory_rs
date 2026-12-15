//! Pure Rust + CUDA Qwen3-0.6B text encoder.

use std::path::Path;

use crate::bf16::Bf16;
use crate::cuda_ffi::CudaDevice;
use crate::safetensors::{DType, SafetensorsFile};
use crate::vram::{GpuBuf, VramArena};

pub const QWEN3_HIDDEN: usize = 1024;
pub const QWEN3_INTERMEDIATE: usize = 3072;
pub const QWEN3_HEADS: usize = 16;
pub const QWEN3_KV_HEADS: usize = 8;
pub const QWEN3_HEAD_DIM: usize = 128;
pub const QWEN3_NUM_LAYERS: usize = 28;
pub const QWEN3_RMS_EPS: f32 = 1e-6;
pub const QWEN3_ROPE_THETA: f32 = 1_000_000.0;
pub const QWEN3_PAD_TOKEN_ID: u32 = 151643;

struct Qwen3LayerWeights {
    input_ln: GpuBuf,
    q_proj: GpuBuf,
    k_proj: GpuBuf,
    v_proj: GpuBuf,
    o_proj: GpuBuf,
    q_norm: GpuBuf,
    k_norm: GpuBuf,
    post_attn_ln: GpuBuf,
    gate_proj: GpuBuf,
    up_proj: GpuBuf,
    down_proj: GpuBuf,
}

pub struct Qwen3Encoder {
    st_file: SafetensorsFile,
    embed_tensor_name: String,
    embed_vocab_size: usize,
    embed_dtype: DType,
    layers: Vec<Qwen3LayerWeights>,
    final_norm: GpuBuf,
}

fn upload_bf16_checked(
    st: &SafetensorsFile,
    name: &str,
    expected_shape: &[usize],
) -> Result<GpuBuf, String> {
    let meta = st
        .tensor(name)
        .ok_or_else(|| format!("Qwen3 missing tensor {name:?}"))?;
    if meta.shape.as_slice() != expected_shape {
        return Err(format!(
            "Qwen3 tensor {name:?} shape mismatch: got {:?}, expected {:?}",
            meta.shape, expected_shape
        ));
    }
    let bytes = st.read_as_bf16_bytes(name, false)?;
    let mut buf = GpuBuf::alloc(bytes.len())?;
    buf.copy_from_slice_u8(&bytes)?;
    Ok(buf)
}

impl Qwen3Encoder {
    pub fn load(_dev: &CudaDevice, path: impl AsRef<Path>) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;
        let embed_name = "model.embed_tokens.weight".to_string();
        let embed_meta = st
            .tensor(&embed_name)
            .ok_or_else(|| format!("Qwen3 missing {embed_name:?}"))?;
        if embed_meta.shape.len() != 2 || embed_meta.shape[0] == 0 || embed_meta.shape[1] != QWEN3_HIDDEN {
            return Err(format!(
                "Unexpected Qwen3 embed shape: {:?}",
                embed_meta.shape
            ));
        }
        if !matches!(embed_meta.dtype, DType::BF16 | DType::F16 | DType::F32) {
            return Err(format!(
                "Unsupported Qwen3 embed dtype: {:?}",
                embed_meta.dtype
            ));
        }
        let embed_vocab_size = embed_meta.shape[0];
        let embed_dtype = embed_meta.dtype;

        let q_dim = QWEN3_HEADS * QWEN3_HEAD_DIM;
        let kv_dim = QWEN3_KV_HEADS * QWEN3_HEAD_DIM;

        let mut layers = Vec::with_capacity(QWEN3_NUM_LAYERS);
        for i in 0..QWEN3_NUM_LAYERS {
            let p = format!("model.layers.{i}");
            layers.push(Qwen3LayerWeights {
                input_ln: upload_bf16_checked(&st, &format!("{p}.input_layernorm.weight"), &[QWEN3_HIDDEN])?,
                q_proj: upload_bf16_checked(&st, &format!("{p}.self_attn.q_proj.weight"), &[q_dim, QWEN3_HIDDEN])?,
                k_proj: upload_bf16_checked(&st, &format!("{p}.self_attn.k_proj.weight"), &[kv_dim, QWEN3_HIDDEN])?,
                v_proj: upload_bf16_checked(&st, &format!("{p}.self_attn.v_proj.weight"), &[kv_dim, QWEN3_HIDDEN])?,
                o_proj: upload_bf16_checked(&st, &format!("{p}.self_attn.o_proj.weight"), &[QWEN3_HIDDEN, q_dim])?,
                q_norm: upload_bf16_checked(&st, &format!("{p}.self_attn.q_norm.weight"), &[QWEN3_HEAD_DIM])?,
                k_norm: upload_bf16_checked(&st, &format!("{p}.self_attn.k_norm.weight"), &[QWEN3_HEAD_DIM])?,
                post_attn_ln: upload_bf16_checked(
                    &st,
                    &format!("{p}.post_attention_layernorm.weight"),
                    &[QWEN3_HIDDEN],
                )?,
                gate_proj: upload_bf16_checked(
                    &st,
                    &format!("{p}.mlp.gate_proj.weight"),
                    &[QWEN3_INTERMEDIATE, QWEN3_HIDDEN],
                )?,
                up_proj: upload_bf16_checked(
                    &st,
                    &format!("{p}.mlp.up_proj.weight"),
                    &[QWEN3_INTERMEDIATE, QWEN3_HIDDEN],
                )?,
                down_proj: upload_bf16_checked(
                    &st,
                    &format!("{p}.mlp.down_proj.weight"),
                    &[QWEN3_HIDDEN, QWEN3_INTERMEDIATE],
                )?,
            });
        }

        let final_norm = upload_bf16_checked(&st, "model.norm.weight", &[QWEN3_HIDDEN])?;

        Ok(Self {
            st_file: st,
            embed_tensor_name: embed_name,
            embed_vocab_size,
            embed_dtype,
            layers,
            final_norm,
        })
    }

    /// Stream only requested rows of `model.embed_tokens.weight` from disk without loading 311 MiB.
    fn lookup_embeddings_host(&self, token_ids: &[u32]) -> Result<Vec<Bf16>, String> {
        let elem_bytes = self.embed_dtype.elem_bytes();
        let row_bytes = QWEN3_HIDDEN * elem_bytes;
        let mut row_indices = Vec::with_capacity(token_ids.len());
        for &tid in token_ids {
            let id = tid as usize;
            if id >= self.embed_vocab_size {
                return Err(format!(
                    "Qwen3 token_id {id} >= vocab_size {}",
                    self.embed_vocab_size
                ));
            }
            row_indices.push(id);
        }

        let raw = self
            .st_file
            .read_rows_raw(&self.embed_tensor_name, row_bytes, &row_indices)?;
        let mut out = Vec::with_capacity(token_ids.len() * QWEN3_HIDDEN);
        match self.embed_dtype {
            DType::BF16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(Bf16(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            DType::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(crate::bf16::f16_to_bf16(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            DType::F32 => {
                for ch in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    out.push(Bf16::from_f32(v));
                }
            }
            other => {
                return Err(format!("Unsupported Qwen3 embed dtype: {:?}", other));
            }
        }
        Ok(out)
    }

    pub fn encode(&self, dev: &CudaDevice, token_ids: &[u32]) -> Result<Vec<Bf16>, String> {
        let seq_len = token_ids.len();
        if seq_len == 0 {
            return Err(format!(
                "Qwen3Encoder::encode requires non-empty token_ids (pad empty prompts with QWEN3_PAD_TOKEN_ID={QWEN3_PAD_TOKEN_ID})"
            ));
        }
        let host_embeds = self.lookup_embeddings_host(token_ids)?;

        let q_dim = QWEN3_HEADS * QWEN3_HEAD_DIM;
        let kv_dim = QWEN3_KV_HEADS * QWEN3_HEAD_DIM;
        let l = seq_len as i32;
        let h_dim = QWEN3_HIDDEN as i32;
        let f_dim = QWEN3_INTERMEDIATE as i32;

        // Allocate persistent x + reusable per-layer scratch arena
        let mut x_buf = GpuBuf::alloc_bf16(seq_len * QWEN3_HIDDEN)?;
        x_buf.copy_from_bf16(&host_embeds)?;

        let arena_elems = seq_len
            * (QWEN3_HIDDEN + q_dim + kv_dim + kv_dim + q_dim + QWEN3_HIDDEN + QWEN3_INTERMEDIATE * 3)
            + 4096;
        let arena = VramArena::new(arena_elems * 2)?;

        let s_norm = arena.alloc_bf16(seq_len * QWEN3_HIDDEN)?;
        let s_q = arena.alloc_bf16(seq_len * q_dim)?;
        let s_k = arena.alloc_bf16(seq_len * kv_dim)?;
        let s_v = arena.alloc_bf16(seq_len * kv_dim)?;
        let s_attn = arena.alloc_bf16(seq_len * q_dim)?;
        let s_proj = arena.alloc_bf16(seq_len * QWEN3_HIDDEN)?;
        let s_gate = arena.alloc_bf16(seq_len * QWEN3_INTERMEDIATE)?;
        let s_up = arena.alloc_bf16(seq_len * QWEN3_INTERMEDIATE)?;
        let s_swiglu = arena.alloc_bf16(seq_len * QWEN3_INTERMEDIATE)?;

        for layer in &self.layers {
            unsafe {
                // 1) Self-attention block
                dev.rmsnorm_bf16_raw(
                    x_buf.as_bf16_ptr(),
                    layer.input_ln.as_bf16_ptr(),
                    s_norm.as_bf16_mut_ptr(),
                    l,
                    h_dim,
                    QWEN3_RMS_EPS,
                )?;

                dev.gemm_bf16_raw(
                    l,
                    q_dim as i32,
                    h_dim,
                    s_norm.as_bf16_ptr(),
                    false,
                    layer.q_proj.as_bf16_ptr(),
                    true,
                    s_q.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.gemm_bf16_raw(
                    l,
                    kv_dim as i32,
                    h_dim,
                    s_norm.as_bf16_ptr(),
                    false,
                    layer.k_proj.as_bf16_ptr(),
                    true,
                    s_k.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.gemm_bf16_raw(
                    l,
                    kv_dim as i32,
                    h_dim,
                    s_norm.as_bf16_ptr(),
                    false,
                    layer.v_proj.as_bf16_ptr(),
                    true,
                    s_v.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;

                dev.rmsnorm_bf16_raw(
                    s_q.as_bf16_ptr(),
                    layer.q_norm.as_bf16_ptr(),
                    s_q.as_bf16_mut_ptr(),
                    l * (QWEN3_HEADS as i32),
                    QWEN3_HEAD_DIM as i32,
                    QWEN3_RMS_EPS,
                )?;
                dev.rmsnorm_bf16_raw(
                    s_k.as_bf16_ptr(),
                    layer.k_norm.as_bf16_ptr(),
                    s_k.as_bf16_mut_ptr(),
                    l * (QWEN3_KV_HEADS as i32),
                    QWEN3_HEAD_DIM as i32,
                    QWEN3_RMS_EPS,
                )?;

                dev.rope_1d_split_half_bf16_raw(
                    s_q.as_bf16_ptr(),
                    s_q.as_bf16_mut_ptr(),
                    l,
                    QWEN3_HEADS as i32,
                    QWEN3_HEAD_DIM as i32,
                    QWEN3_ROPE_THETA,
                )?;
                dev.rope_1d_split_half_bf16_raw(
                    s_k.as_bf16_ptr(),
                    s_k.as_bf16_mut_ptr(),
                    l,
                    QWEN3_KV_HEADS as i32,
                    QWEN3_HEAD_DIM as i32,
                    QWEN3_ROPE_THETA,
                )?;

                dev.sdpa_bf16_raw(
                    s_q.as_bf16_ptr(),
                    s_k.as_bf16_ptr(),
                    s_v.as_bf16_ptr(),
                    s_attn.as_bf16_mut_ptr(),
                    std::ptr::null(),
                    l,
                    l,
                    QWEN3_HEADS as i32,
                    QWEN3_KV_HEADS as i32,
                    QWEN3_HEAD_DIM as i32,
                    true,
                )?;

                dev.gemm_bf16_raw(
                    l,
                    h_dim,
                    q_dim as i32,
                    s_attn.as_bf16_ptr(),
                    false,
                    layer.o_proj.as_bf16_ptr(),
                    true,
                    s_proj.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.add_inplace_bf16_raw(
                    x_buf.as_bf16_mut_ptr(),
                    s_proj.as_bf16_ptr(),
                    seq_len * QWEN3_HIDDEN,
                )?;

                // 2) SwiGLU MLP block
                dev.rmsnorm_bf16_raw(
                    x_buf.as_bf16_ptr(),
                    layer.post_attn_ln.as_bf16_ptr(),
                    s_norm.as_bf16_mut_ptr(),
                    l,
                    h_dim,
                    QWEN3_RMS_EPS,
                )?;
                dev.gemm_bf16_raw(
                    l,
                    f_dim,
                    h_dim,
                    s_norm.as_bf16_ptr(),
                    false,
                    layer.gate_proj.as_bf16_ptr(),
                    true,
                    s_gate.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.gemm_bf16_raw(
                    l,
                    f_dim,
                    h_dim,
                    s_norm.as_bf16_ptr(),
                    false,
                    layer.up_proj.as_bf16_ptr(),
                    true,
                    s_up.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.swiglu_bf16_raw(
                    s_gate.as_bf16_ptr(),
                    s_up.as_bf16_ptr(),
                    s_swiglu.as_bf16_mut_ptr(),
                    seq_len * QWEN3_INTERMEDIATE,
                )?;
                dev.gemm_bf16_raw(
                    l,
                    h_dim,
                    f_dim,
                    s_swiglu.as_bf16_ptr(),
                    false,
                    layer.down_proj.as_bf16_ptr(),
                    true,
                    s_proj.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.add_inplace_bf16_raw(
                    x_buf.as_bf16_mut_ptr(),
                    s_proj.as_bf16_ptr(),
                    seq_len * QWEN3_HIDDEN,
                )?;
            }
        }

        unsafe {
            dev.rmsnorm_bf16_raw(
                x_buf.as_bf16_ptr(),
                self.final_norm.as_bf16_ptr(),
                x_buf.as_bf16_mut_ptr(),
                l,
                h_dim,
                QWEN3_RMS_EPS,
            )?;
        }
        dev.sync()?;
        x_buf.copy_to_bf16(seq_len * QWEN3_HIDDEN)
    }
}
