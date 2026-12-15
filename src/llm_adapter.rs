//! Pure Rust + CUDA Anima 6-layer LLMAdapter (Qwen3-0.6B hidden -> T5-XXL prompt space).

use std::path::Path;

use crate::bf16::Bf16;
use crate::cuda_ffi::CudaDevice;
use crate::qwen3::QWEN3_PAD_TOKEN_ID;
use crate::safetensors::SafetensorsFile;
use crate::vram::{GpuBuf, VramArena};

pub const ADAPTER_DIM: usize = 1024;
pub const ADAPTER_MLP_DIM: usize = 4096;
pub const ADAPTER_HEADS: usize = 16;
pub const ADAPTER_HEAD_DIM: usize = 64;
pub const ADAPTER_BLOCKS: usize = 6;
pub const ADAPTER_RMS_EPS: f32 = 1e-6;
pub const ADAPTER_ROPE_THETA: f32 = 10_000.0;
pub const ANIMA_CONTEXT_LEN: usize = 512;

/// Normalize Qwen3 token IDs: pad empty prompts to `[QWEN3_PAD_TOKEN_ID]` and optionally truncate.
pub fn normalize_qwen_ids(ids: &[u32], max_len: usize) -> Vec<u32> {
    if ids.is_empty() {
        return vec![QWEN3_PAD_TOKEN_ID];
    }
    if max_len > 0 && ids.len() > max_len {
        ids[..max_len].to_vec()
    } else {
        ids.to_vec()
    }
}

/// Normalize T5 token IDs: guarantee non-empty (`[eos_id]`) and preserve trailing `eos_id` if truncated.
pub fn normalize_t5_ids(ids: &[u32], max_len: usize, eos_id: u32) -> Vec<u32> {
    if ids.is_empty() {
        return vec![eos_id];
    }
    if max_len > 0 && ids.len() > max_len {
        if max_len == 1 {
            return vec![eos_id];
        }
        let mut out = ids[..max_len - 1].to_vec();
        out.push(eos_id);
        out
    } else {
        ids.to_vec()
    }
}

/// Pad or truncate `[seq_len, ADAPTER_DIM]` LLMAdapter output to `[target_len, ADAPTER_DIM]` with zeros.
pub fn pad_or_truncate_context_bf16(
    adapter_out: &[Bf16],
    seq_len: usize,
    target_len: usize,
) -> Result<Vec<Bf16>, String> {
    if adapter_out.len() != seq_len * ADAPTER_DIM {
        return Err(format!(
            "pad_or_truncate_context_bf16 length {} != {seq_len} * {ADAPTER_DIM}",
            adapter_out.len()
        ));
    }
    if target_len == 0 {
        return Err("pad_or_truncate_context_bf16 target_len must be > 0".to_string());
    }
    let out_elems = target_len * ADAPTER_DIM;
    if seq_len >= target_len {
        Ok(adapter_out[..out_elems].to_vec())
    } else {
        let mut out = Vec::with_capacity(out_elems);
        out.extend_from_slice(adapter_out);
        out.resize(out_elems, Bf16::ZERO);
        Ok(out)
    }
}

struct AdapterAttnWeights {
    q_proj: GpuBuf,
    k_proj: GpuBuf,
    v_proj: GpuBuf,
    o_proj: GpuBuf,
    q_norm: GpuBuf,
    k_norm: GpuBuf,
}

struct AdapterBlockWeights {
    norm_self_attn: GpuBuf,
    self_attn: AdapterAttnWeights,
    norm_cross_attn: GpuBuf,
    cross_attn: AdapterAttnWeights,
    norm_mlp: GpuBuf,
    mlp_fc1_w: GpuBuf,
    mlp_fc1_b: GpuBuf,
    mlp_fc2_w: GpuBuf,
    mlp_fc2_b: GpuBuf,
}

pub struct LlmAdapter {
    embed: GpuBuf,
    vocab_size: usize,
    blocks: Vec<AdapterBlockWeights>,
    out_proj_w: GpuBuf,
    out_proj_b: GpuBuf,
    norm: GpuBuf,
}

fn resolve_key<'a>(st: &'a SafetensorsFile, prefix: &str, suffix: &str) -> Result<String, String> {
    let cand1 = format!("{prefix}{suffix}");
    if st.tensor(&cand1).is_some() {
        return Ok(cand1);
    }
    Err(format!("LLMAdapter missing tensor {cand1:?}"))
}

fn upload_adapter_bf16_checked(
    st: &SafetensorsFile,
    prefix: &str,
    suffix: &str,
    expected_shape: &[usize],
) -> Result<GpuBuf, String> {
    let key = resolve_key(st, prefix, suffix)?;
    let meta = st.tensor(&key).unwrap();
    if meta.shape.as_slice() != expected_shape {
        return Err(format!(
            "LLMAdapter tensor {key:?} shape mismatch: got {:?}, expected {:?}",
            meta.shape, expected_shape
        ));
    }
    let bytes = st.read_as_bf16_bytes(&key, false)?;
    let mut buf = GpuBuf::alloc(bytes.len())?;
    buf.copy_from_slice_u8(&bytes)?;
    Ok(buf)
}

fn load_attn(
    st: &SafetensorsFile,
    prefix: &str,
    blk_prefix: &str,
) -> Result<AdapterAttnWeights, String> {
    let mat = &[ADAPTER_DIM, ADAPTER_DIM];
    Ok(AdapterAttnWeights {
        q_proj: upload_adapter_bf16_checked(st, prefix, &format!("{blk_prefix}.q_proj.weight"), mat)?,
        k_proj: upload_adapter_bf16_checked(st, prefix, &format!("{blk_prefix}.k_proj.weight"), mat)?,
        v_proj: upload_adapter_bf16_checked(st, prefix, &format!("{blk_prefix}.v_proj.weight"), mat)?,
        o_proj: upload_adapter_bf16_checked(st, prefix, &format!("{blk_prefix}.o_proj.weight"), mat)?,
        q_norm: upload_adapter_bf16_checked(st, prefix, &format!("{blk_prefix}.q_norm.weight"), &[ADAPTER_HEAD_DIM])?,
        k_norm: upload_adapter_bf16_checked(st, prefix, &format!("{blk_prefix}.k_norm.weight"), &[ADAPTER_HEAD_DIM])?,
    })
}

impl LlmAdapter {
    pub fn load(_dev: &CudaDevice, dit_path: impl AsRef<Path>) -> Result<Self, String> {
        let st = SafetensorsFile::open(dit_path)?;
        let prefix = if st.tensor("net.llm_adapter.embed.weight").is_some() {
            "net.llm_adapter."
        } else if st.tensor("llm_adapter.embed.weight").is_some() {
            "llm_adapter."
        } else {
            return Err("Could not find net.llm_adapter.embed.weight or llm_adapter.embed.weight".to_string());
        };

        let embed_meta = st.tensor(&format!("{prefix}embed.weight")).unwrap();
        if embed_meta.shape.len() != 2 || embed_meta.shape[0] == 0 || embed_meta.shape[1] != ADAPTER_DIM {
            return Err(format!("Unexpected LLMAdapter embed shape: {:?}", embed_meta.shape));
        }
        let vocab_size = embed_meta.shape[0];
        let embed = upload_adapter_bf16_checked(&st, prefix, "embed.weight", &[vocab_size, ADAPTER_DIM])?;

        let mut blocks = Vec::with_capacity(ADAPTER_BLOCKS);
        for i in 0..ADAPTER_BLOCKS {
            let bp = format!("blocks.{i}");
            blocks.push(AdapterBlockWeights {
                norm_self_attn: upload_adapter_bf16_checked(&st, prefix, &format!("{bp}.norm_self_attn.weight"), &[ADAPTER_DIM])?,
                self_attn: load_attn(&st, prefix, &format!("{bp}.self_attn"))?,
                norm_cross_attn: upload_adapter_bf16_checked(&st, prefix, &format!("{bp}.norm_cross_attn.weight"), &[ADAPTER_DIM])?,
                cross_attn: load_attn(&st, prefix, &format!("{bp}.cross_attn"))?,
                norm_mlp: upload_adapter_bf16_checked(&st, prefix, &format!("{bp}.norm_mlp.weight"), &[ADAPTER_DIM])?,
                mlp_fc1_w: upload_adapter_bf16_checked(&st, prefix, &format!("{bp}.mlp.0.weight"), &[ADAPTER_MLP_DIM, ADAPTER_DIM])?,
                mlp_fc1_b: upload_adapter_bf16_checked(&st, prefix, &format!("{bp}.mlp.0.bias"), &[ADAPTER_MLP_DIM])?,
                mlp_fc2_w: upload_adapter_bf16_checked(&st, prefix, &format!("{bp}.mlp.2.weight"), &[ADAPTER_DIM, ADAPTER_MLP_DIM])?,
                mlp_fc2_b: upload_adapter_bf16_checked(&st, prefix, &format!("{bp}.mlp.2.bias"), &[ADAPTER_DIM])?,
            });
        }

        let out_proj_w = upload_adapter_bf16_checked(&st, prefix, "out_proj.weight", &[ADAPTER_DIM, ADAPTER_DIM])?;
        let out_proj_b = upload_adapter_bf16_checked(&st, prefix, "out_proj.bias", &[ADAPTER_DIM])?;
        let norm = upload_adapter_bf16_checked(&st, prefix, "norm.weight", &[ADAPTER_DIM])?;

        Ok(Self {
            embed,
            vocab_size,
            blocks,
            out_proj_w,
            out_proj_b,
            norm,
        })
    }

    pub fn forward(
        &self,
        dev: &CudaDevice,
        source_hidden: &[Bf16],
        source_len: usize,
        target_ids: &[u32],
        target_mask: Option<&[u8]>,
        source_mask: Option<&[u8]>,
    ) -> Result<Vec<Bf16>, String> {
        let tgt_len = target_ids.len();
        if tgt_len == 0 {
            return Err("LlmAdapter::forward requires target_ids.len() > 0".to_string());
        }
        if source_len == 0 {
            return Err("LlmAdapter::forward requires source_len > 0 (pad empty Qwen3 input before encoding)".to_string());
        }
        if source_hidden.len() != source_len * ADAPTER_DIM {
            return Err(format!(
                "source_hidden len {} != source_len ({source_len}) * {ADAPTER_DIM}",
                source_hidden.len()
            ));
        }

        let mut ids_i32 = Vec::with_capacity(tgt_len);
        for &tid in target_ids {
            if (tid as usize) >= self.vocab_size {
                return Err(format!(
                    "LLMAdapter target token id {tid} >= vocab_size {}",
                    self.vocab_size
                ));
            }
            ids_i32.push(tid as i32);
        }
        let ids_bytes: Vec<u8> = ids_i32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut d_ids = GpuBuf::alloc(ids_bytes.len())?;
        d_ids.copy_from_slice_u8(&ids_bytes)?;

        let mut d_src = GpuBuf::alloc_bf16(source_hidden.len())?;
        d_src.copy_from_bf16(source_hidden)?;

        let d_tmask = if let Some(tm) = target_mask {
            if tm.len() != tgt_len {
                return Err(format!("target_mask len {} != {tgt_len}", tm.len()));
            }
            let mut b = GpuBuf::alloc(tgt_len)?;
            b.copy_from_slice_u8(tm)?;
            Some(b)
        } else {
            None
        };
        let d_smask = if let Some(sm) = source_mask {
            if sm.len() != source_len {
                return Err(format!("source_mask len {} != {source_len}", sm.len()));
            }
            let mut b = GpuBuf::alloc(source_len)?;
            b.copy_from_slice_u8(sm)?;
            Some(b)
        } else {
            None
        };

        let mut x_buf = GpuBuf::alloc_bf16(tgt_len * ADAPTER_DIM)?;
        unsafe {
            dev.embedding_lookup_bf16_raw(
                self.embed.as_bf16_ptr(),
                d_ids.as_ptr() as *const i32,
                x_buf.as_bf16_mut_ptr(),
                tgt_len as i32,
                ADAPTER_DIM as i32,
            )?;
        }

        let max_lk = tgt_len.max(source_len);
        let arena_elems =
            tgt_len * (ADAPTER_DIM * 4 + ADAPTER_MLP_DIM * 2) + max_lk * (ADAPTER_DIM * 2) + 4096;
        let arena = VramArena::new(arena_elems * 2)?;

        let s_norm = arena.alloc_bf16(tgt_len * ADAPTER_DIM)?;
        let s_q = arena.alloc_bf16(tgt_len * ADAPTER_DIM)?;
        let s_k = arena.alloc_bf16(max_lk * ADAPTER_DIM)?;
        let s_v = arena.alloc_bf16(max_lk * ADAPTER_DIM)?;
        let s_attn = arena.alloc_bf16(tgt_len * ADAPTER_DIM)?;
        let s_proj = arena.alloc_bf16(tgt_len * ADAPTER_DIM)?;
        let s_mlp_hid = arena.alloc_bf16(tgt_len * ADAPTER_MLP_DIM)?;
        let s_mlp_act = arena.alloc_bf16(tgt_len * ADAPTER_MLP_DIM)?;

        let lt = tgt_len as i32;
        let ls = source_len as i32;
        let dim = ADAPTER_DIM as i32;
        let mlp_dim = ADAPTER_MLP_DIM as i32;
        let nh = ADAPTER_HEADS as i32;
        let hd = ADAPTER_HEAD_DIM as i32;

        let tmask_ptr = d_tmask.as_ref().map_or(std::ptr::null(), |b| b.as_ptr() as *const u8);
        let smask_ptr = d_smask.as_ref().map_or(std::ptr::null(), |b| b.as_ptr() as *const u8);

        for blk in &self.blocks {
            unsafe {
                // 1) Self-attention (non-causal, target_mask)
                dev.rmsnorm_bf16_raw(
                    x_buf.as_bf16_ptr(),
                    blk.norm_self_attn.as_bf16_ptr(),
                    s_norm.as_bf16_mut_ptr(),
                    lt,
                    dim,
                    ADAPTER_RMS_EPS,
                )?;
                dev.gemm_bf16_raw(lt, dim, dim, s_norm.as_bf16_ptr(), false, blk.self_attn.q_proj.as_bf16_ptr(), true, s_q.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.gemm_bf16_raw(lt, dim, dim, s_norm.as_bf16_ptr(), false, blk.self_attn.k_proj.as_bf16_ptr(), true, s_k.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.gemm_bf16_raw(lt, dim, dim, s_norm.as_bf16_ptr(), false, blk.self_attn.v_proj.as_bf16_ptr(), true, s_v.as_bf16_mut_ptr(), 1.0, 0.0)?;

                dev.rmsnorm_bf16_raw(s_q.as_bf16_ptr(), blk.self_attn.q_norm.as_bf16_ptr(), s_q.as_bf16_mut_ptr(), lt * nh, hd, ADAPTER_RMS_EPS)?;
                dev.rmsnorm_bf16_raw(s_k.as_bf16_ptr(), blk.self_attn.k_norm.as_bf16_ptr(), s_k.as_bf16_mut_ptr(), lt * nh, hd, ADAPTER_RMS_EPS)?;

                dev.rope_1d_split_half_bf16_raw(s_q.as_bf16_ptr(), s_q.as_bf16_mut_ptr(), lt, nh, hd, ADAPTER_ROPE_THETA)?;
                dev.rope_1d_split_half_bf16_raw(s_k.as_bf16_ptr(), s_k.as_bf16_mut_ptr(), lt, nh, hd, ADAPTER_ROPE_THETA)?;

                dev.sdpa_bf16_raw(s_q.as_bf16_ptr(), s_k.as_bf16_ptr(), s_v.as_bf16_ptr(), s_attn.as_bf16_mut_ptr(), tmask_ptr, lt, lt, nh, nh, hd, false)?;
                dev.gemm_bf16_raw(lt, dim, dim, s_attn.as_bf16_ptr(), false, blk.self_attn.o_proj.as_bf16_ptr(), true, s_proj.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.add_inplace_bf16_raw(x_buf.as_bf16_mut_ptr(), s_proj.as_bf16_ptr(), tgt_len * ADAPTER_DIM)?;

                // 2) Cross-attention (Q from normed x, K/V from source_hidden, source_mask)
                dev.rmsnorm_bf16_raw(
                    x_buf.as_bf16_ptr(),
                    blk.norm_cross_attn.as_bf16_ptr(),
                    s_norm.as_bf16_mut_ptr(),
                    lt,
                    dim,
                    ADAPTER_RMS_EPS,
                )?;
                dev.gemm_bf16_raw(lt, dim, dim, s_norm.as_bf16_ptr(), false, blk.cross_attn.q_proj.as_bf16_ptr(), true, s_q.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.gemm_bf16_raw(ls, dim, dim, d_src.as_bf16_ptr(), false, blk.cross_attn.k_proj.as_bf16_ptr(), true, s_k.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.gemm_bf16_raw(ls, dim, dim, d_src.as_bf16_ptr(), false, blk.cross_attn.v_proj.as_bf16_ptr(), true, s_v.as_bf16_mut_ptr(), 1.0, 0.0)?;

                dev.rmsnorm_bf16_raw(s_q.as_bf16_ptr(), blk.cross_attn.q_norm.as_bf16_ptr(), s_q.as_bf16_mut_ptr(), lt * nh, hd, ADAPTER_RMS_EPS)?;
                dev.rmsnorm_bf16_raw(s_k.as_bf16_ptr(), blk.cross_attn.k_norm.as_bf16_ptr(), s_k.as_bf16_mut_ptr(), ls * nh, hd, ADAPTER_RMS_EPS)?;

                dev.rope_1d_split_half_bf16_raw(s_q.as_bf16_ptr(), s_q.as_bf16_mut_ptr(), lt, nh, hd, ADAPTER_ROPE_THETA)?;
                dev.rope_1d_split_half_bf16_raw(s_k.as_bf16_ptr(), s_k.as_bf16_mut_ptr(), ls, nh, hd, ADAPTER_ROPE_THETA)?;

                dev.sdpa_bf16_raw(s_q.as_bf16_ptr(), s_k.as_bf16_ptr(), s_v.as_bf16_ptr(), s_attn.as_bf16_mut_ptr(), smask_ptr, lt, ls, nh, nh, hd, false)?;
                dev.gemm_bf16_raw(lt, dim, dim, s_attn.as_bf16_ptr(), false, blk.cross_attn.o_proj.as_bf16_ptr(), true, s_proj.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.add_inplace_bf16_raw(x_buf.as_bf16_mut_ptr(), s_proj.as_bf16_ptr(), tgt_len * ADAPTER_DIM)?;

                // 3) GELU MLP with bias
                dev.rmsnorm_bf16_raw(
                    x_buf.as_bf16_ptr(),
                    blk.norm_mlp.as_bf16_ptr(),
                    s_norm.as_bf16_mut_ptr(),
                    lt,
                    dim,
                    ADAPTER_RMS_EPS,
                )?;
                dev.gemm_bf16_raw(lt, mlp_dim, dim, s_norm.as_bf16_ptr(), false, blk.mlp_fc1_w.as_bf16_ptr(), true, s_mlp_hid.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.add_bias_bf16_raw(s_mlp_hid.as_bf16_mut_ptr(), blk.mlp_fc1_b.as_bf16_ptr(), lt, mlp_dim)?;
                dev.gelu_bf16_raw(s_mlp_hid.as_bf16_ptr(), s_mlp_act.as_bf16_mut_ptr(), tgt_len * ADAPTER_MLP_DIM)?;
                dev.gemm_bf16_raw(lt, dim, mlp_dim, s_mlp_act.as_bf16_ptr(), false, blk.mlp_fc2_w.as_bf16_ptr(), true, s_proj.as_bf16_mut_ptr(), 1.0, 0.0)?;
                dev.add_bias_bf16_raw(s_proj.as_bf16_mut_ptr(), blk.mlp_fc2_b.as_bf16_ptr(), lt, dim)?;
                dev.add_inplace_bf16_raw(x_buf.as_bf16_mut_ptr(), s_proj.as_bf16_ptr(), tgt_len * ADAPTER_DIM)?;
            }
        }

        // Final out_proj (with bias) -> norm -> optional target_mask zeroing
        unsafe {
            dev.gemm_bf16_raw(lt, dim, dim, x_buf.as_bf16_ptr(), false, self.out_proj_w.as_bf16_ptr(), true, s_proj.as_bf16_mut_ptr(), 1.0, 0.0)?;
            dev.add_bias_bf16_raw(s_proj.as_bf16_mut_ptr(), self.out_proj_b.as_bf16_ptr(), lt, dim)?;
            dev.rmsnorm_bf16_raw(s_proj.as_bf16_ptr(), self.norm.as_bf16_ptr(), x_buf.as_bf16_mut_ptr(), lt, dim, ADAPTER_RMS_EPS)?;
            if !tmask_ptr.is_null() {
                dev.mask_zero_bf16_raw(x_buf.as_bf16_mut_ptr(), tmask_ptr, lt, dim)?;
            }
        }
        dev.sync()?;
        x_buf.copy_to_bf16(tgt_len * ADAPTER_DIM)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_ids_and_context_padding() {
        assert_eq!(normalize_qwen_ids(&[], 512), vec![QWEN3_PAD_TOKEN_ID]);
        assert_eq!(normalize_qwen_ids(&[10, 20, 30], 2), vec![10, 20]);
        assert_eq!(normalize_t5_ids(&[], 512, 1), vec![1]);
        assert_eq!(normalize_t5_ids(&[5, 6, 7, 1], 3, 1), vec![5, 6, 1]);
        assert_eq!(normalize_t5_ids(&[5, 6, 1], 3, 1), vec![5, 6, 1]);

        let one = vec![Bf16::from_f32(1.5); ADAPTER_DIM];
        let padded = pad_or_truncate_context_bf16(&one, 1, 4).unwrap();
        assert_eq!(padded.len(), 4 * ADAPTER_DIM);
        assert_eq!(padded[0].to_f32(), 1.5);
        assert!(padded[ADAPTER_DIM..].iter().all(|&x| x == Bf16::ZERO));
    }
}
