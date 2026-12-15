//! 3-bucket Canary Null-Space (`U0`) subspace extraction, combination, and Safetensors cache
//! matching `tsuki_anima/canary.py`.

use std::collections::BTreeMap;
use std::path::Path;

use crate::cuda_ffi::CudaDevice;
use crate::linalg::{qr_reduced_f64, sym_eigh_f64, thin_svd_f64};
use crate::lora::LoraTargetKind;
use crate::safetensors::{write_safetensors_atomic, DType, SafetensorsFile, WriteTensor};
use crate::timestep_sampler::SplitMix64;
use crate::vram::GpuBuf;

pub const BUCKET_REP_SIGMA: [(&str, f32); 3] = [("high", 0.85), ("mid", 0.50), ("low", 0.15)];
pub const CANARY_CACHE_ALGO_VERSION: &str = "v2_gpu_fp32_dedup";

/// Converts `(block_idx, LoraTargetKind)` to the canonical PyTorch/Canary module path,
/// e.g. `"blocks.0.mlp.layer1"`.
pub fn layer_name(block_idx: usize, kind: LoraTargetKind) -> String {
    let suffix = match kind {
        LoraTargetKind::SelfQ => "self_attn.q_proj",
        LoraTargetKind::SelfK => "self_attn.k_proj",
        LoraTargetKind::SelfV => "self_attn.v_proj",
        LoraTargetKind::SelfOut => "self_attn.output_proj",
        LoraTargetKind::CrossQ => "cross_attn.q_proj",
        LoraTargetKind::CrossK => "cross_attn.k_proj",
        LoraTargetKind::CrossV => "cross_attn.v_proj",
        LoraTargetKind::CrossOut => "cross_attn.output_proj",
        LoraTargetKind::MlpLayer1 => "mlp.layer1",
        LoraTargetKind::MlpLayer2 => "mlp.layer2",
    };
    format!("blocks.{block_idx}.{suffix}")
}

/// Parses `"blocks.{idx}.{sublayer}"` into `(block_idx, LoraTargetKind)`.
pub fn parse_layer_name(name: &str) -> Option<(usize, LoraTargetKind)> {
    let rest = name.strip_prefix("blocks.")?;
    let (blk_str, suffix) = rest.split_once('.')?;
    let block_idx: usize = blk_str.parse().ok()?;
    let kind = match suffix {
        "self_attn.q_proj" => LoraTargetKind::SelfQ,
        "self_attn.k_proj" => LoraTargetKind::SelfK,
        "self_attn.v_proj" => LoraTargetKind::SelfV,
        "self_attn.output_proj" => LoraTargetKind::SelfOut,
        "cross_attn.q_proj" => LoraTargetKind::CrossQ,
        "cross_attn.k_proj" => LoraTargetKind::CrossK,
        "cross_attn.v_proj" => LoraTargetKind::CrossV,
        "cross_attn.output_proj" => LoraTargetKind::CrossOut,
        "mlp.layer1" => LoraTargetKind::MlpLayer1,
        "mlp.layer2" => LoraTargetKind::MlpLayer2,
        _ => return None,
    };
    Some((block_idx, kind))
}

/// Streaming `O(d_in * (r0 + p))` orthonormal top-`r0` activation subspace extractor via Gram `eigh`,
/// matching `canary.py::IncrementalSubspaceSketch`.
/// Reusable single-allocation GPU/host scratch workspace shared across all DiT layers during Canary extraction.
#[derive(Default)]
pub struct CanaryGpuScratch {
    d_x_sub: Option<GpuBuf>,
    d_u0: Option<GpuBuf>,
    d_u0_proj: Option<GpuBuf>,
    d_q: Option<GpuBuf>,
    d_out: Option<GpuBuf>,
    d_comb: Option<GpuBuf>,
    d_gram: Option<GpuBuf>,
    d_vecs: Option<GpuBuf>,
    h_comb: Vec<f32>,
}

impl CanaryGpuScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

fn ensure_gpu_f32(slot: &mut Option<GpuBuf>, elems: usize) -> Result<&mut GpuBuf, String> {
    let needed = elems.max(1) * std::mem::size_of::<f32>();
    let need_alloc = match slot {
        Some(buf) => buf.len_bytes() < needed,
        None => true,
    };
    if need_alloc {
        *slot = Some(GpuBuf::alloc_f32(elems.max(1))?);
    }
    Ok(slot.as_mut().expect("allocated slot"))
}

/// Incremental low-rank subspace sketch matching `canary.py::IncrementalSubspaceSketch`.
pub struct IncrementalSubspaceSketch {
    pub d_in: usize,
    pub r0: usize,
    pub max_cols: usize,
    pub max_tokens_per_update: usize,
    pub total_tokens: usize,
    rng: SplitMix64,
    // Each chunk is stored row-major [d_in, cols] in FP32 to match GPU sketch transfers cleanly.
    sketch: Option<(Vec<f32>, usize)>,
    sketch_evals: Option<Vec<f64>>,
    chunks: Vec<(Vec<f32>, usize)>,
    buffered_cols: usize,
}

impl IncrementalSubspaceSketch {
    pub fn new(
        d_in: usize,
        r0: usize,
        oversample: usize,
        max_tokens_per_update: usize,
        seed: u64,
    ) -> Self {
        let r0_eff = r0.min(d_in);
        let max_cols = d_in.min(r0_eff.saturating_add(oversample));
        Self {
            d_in,
            r0: r0_eff,
            max_cols,
            max_tokens_per_update,
            total_tokens: 0,
            rng: SplitMix64::new(seed),
            sketch: None,
            sketch_evals: None,
            chunks: Vec::new(),
            buffered_cols: 0,
        }
    }

    fn compress(&mut self, target_k: Option<usize>) -> Result<Option<Vec<f64>>, String> {
        let mut total_cols = 0usize;
        if let Some((_, c)) = &self.sketch {
            if *c > 0 {
                total_cols += *c;
            }
        }
        for (_, c) in &self.chunks {
            total_cols += *c;
        }
        if total_cols == 0 {
            self.chunks.clear();
            self.buffered_cols = 0;
            return Ok(None);
        }

        // Assemble combined [d_in, total_cols] row-major FP64 without mutating state until eigh succeeds.
        let mut combined = vec![0.0f64; self.d_in * total_cols];
        let mut col_off = 0usize;
        if let Some((ref sk_data, sk_cols)) = self.sketch {
            if sk_cols > 0 {
                for r in 0..self.d_in {
                    let dst = &mut combined[r * total_cols + col_off..r * total_cols + col_off + sk_cols];
                    let src = &sk_data[r * sk_cols..(r + 1) * sk_cols];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s as f64;
                    }
                }
                col_off += sk_cols;
            }
        }
        for (ch_data, ch_cols) in &self.chunks {
            if *ch_cols > 0 {
                for r in 0..self.d_in {
                    let dst = &mut combined[r * total_cols + col_off..r * total_cols + col_off + *ch_cols];
                    let src = &ch_data[r * *ch_cols..(r + 1) * *ch_cols];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s as f64;
                    }
                }
                col_off += *ch_cols;
            }
        }

        let keep_req = target_k.unwrap_or(self.max_cols);
        let keep = keep_req.min(total_cols);
        if keep == 0 {
            return Ok(None);
        }

        // gram = combined^T @ combined [total_cols, total_cols]
        let mut gram = vec![0.0f64; total_cols * total_cols];
        for r in 0..self.d_in {
            let row = &combined[r * total_cols..(r + 1) * total_cols];
            for i in 0..total_cols {
                let ai = row[i];
                if ai == 0.0 {
                    continue;
                }
                for j in i..total_cols {
                    gram[i * total_cols + j] += ai * row[j];
                }
            }
        }
        for i in 0..total_cols {
            for j in (i + 1)..total_cols {
                gram[j * total_cols + i] = gram[i * total_cols + j];
            }
        }

        let (evals_asc, evecs_asc) = sym_eigh_f64(&gram, total_cols)?;
        // Descending top-`keep` eigenpairs
        let mut top_vals = Vec::with_capacity(keep);
        let mut new_sketch = vec![0.0f64; self.d_in * keep];
        for k in 0..keep {
            let src = total_cols - 1 - k;
            top_vals.push(evals_asc[src]);
        }
        for r in 0..self.d_in {
            let c_row = &combined[r * total_cols..(r + 1) * total_cols];
            let s_row = &mut new_sketch[r * keep..(r + 1) * keep];
            for k in 0..keep {
                let src_col = total_cols - 1 - k;
                let mut acc = 0.0f64;
                for i in 0..total_cols {
                    acc += c_row[i] * evecs_asc[i * total_cols + src_col];
                }
                s_row[k] = acc;
            }
        }
        let new_sketch_f32: Vec<f32> = new_sketch.into_iter().map(|v| v as f32).collect();
        self.chunks.clear();
        self.buffered_cols = 0;
        self.sketch = Some((new_sketch_f32, keep));
        self.sketch_evals = Some(top_vals.clone());
        Ok(Some(top_vals))
    }

    /// Updates sketch with token activations `x_tokens` of shape `[n_tok, d_in]` (row-major FP32).
    pub fn update(&mut self, x_tokens: &[f32], n_tok_orig: usize) -> Result<(), String> {
        if n_tok_orig == 0 {
            return Ok(());
        }
        if x_tokens.len() != n_tok_orig.saturating_mul(self.d_in) {
            return Err(format!(
                "IncrementalSubspaceSketch::update len {} != {}*{}",
                x_tokens.len(),
                n_tok_orig,
                self.d_in
            ));
        }
        self.total_tokens += n_tok_orig;

        // Uniform subsampling matching torch.linspace(0, n_tok_orig - 1, max_tokens_per_update).long()
        let selected_rows: Vec<usize> = if self.max_tokens_per_update > 0 && n_tok_orig > self.max_tokens_per_update {
            let m = self.max_tokens_per_update;
            if m == 1 {
                vec![0]
            } else {
                (0..m)
                    .map(|i| ((i as u128 * (n_tok_orig - 1) as u128) / ((m - 1) as u128)) as usize)
                    .collect()
            }
        } else {
            (0..n_tok_orig).collect()
        };

        let n_tok = selected_rows.len();
        let (incoming, in_cols) = if n_tok > self.max_cols && self.max_cols > 0 {
            let inv_sqrt_n = 1.0 / (n_tok as f64).sqrt();
            let k = self.max_cols;
            let mut out = vec![0.0f64; self.d_in * k];
            // Process token-by-token so Q_rand [n_tok, k] does not need allocation
            let mut q_row = vec![0.0f64; k];
            for &row_idx in &selected_rows {
                for j in 0..k {
                    q_row[j] = self.rng.next_normal_f64() * inv_sqrt_n;
                }
                let x_row = &x_tokens[row_idx * self.d_in..(row_idx + 1) * self.d_in];
                for d in 0..self.d_in {
                    let xd = x_row[d] as f64;
                    let o_row = &mut out[d * k..(d + 1) * k];
                    for j in 0..k {
                        o_row[j] += xd * q_row[j];
                    }
                }
            }
            (out.into_iter().map(|v| v as f32).collect(), k)
        } else {
            // Transpose [n_tok, d_in] -> [d_in, n_tok]
            let mut out = vec![0.0f32; self.d_in * n_tok];
            for (c, &row_idx) in selected_rows.iter().enumerate() {
                let x_row = &x_tokens[row_idx * self.d_in..(row_idx + 1) * self.d_in];
                for d in 0..self.d_in {
                    out[d * n_tok + c] = x_row[d];
                }
            }
            (out, n_tok)
        };

        self.chunks.push((incoming, in_cols));
        self.buffered_cols += in_cols;

        if self.buffered_cols >= 2 * self.max_cols.max(1) {
            let _ = self.compress(Some(self.max_cols))?;
        }
        Ok(())
    }

    /// Returns `(U0 [d_in, r_actual] F32 row-major, sigmas [r_actual] F32, r_actual)`.
    pub fn finalize_with_singular_values(&mut self) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
        if self.r0 == 0 {
            return Ok((Vec::new(), Vec::new(), 0));
        }
        let top_vals = if self.chunks.is_empty() {
            if let Some(ref cached) = self.sketch_evals {
                cached.clone()
            } else {
                let Some(tv) = self.compress(Some(self.max_cols))? else {
                    return Ok((Vec::new(), Vec::new(), 0));
                };
                tv
            }
        } else {
            let Some(tv) = self.compress(Some(self.max_cols))? else {
                return Ok((Vec::new(), Vec::new(), 0));
            };
            tv
        };
        let Some((ref sk_data, sk_cols)) = self.sketch else {
            return Ok((Vec::new(), Vec::new(), 0));
        };
        if sk_cols == 0 || top_vals.is_empty() {
            return Ok((Vec::new(), Vec::new(), 0));
        }
        let max_ev = top_vals[0].max(1e-12);
        let rank_eps = ((sk_cols as f64) * 8.0 * (f32::EPSILON as f64)).max(1e-5);
        let valid_n = top_vals.iter().filter(|&&v| v > rank_eps * max_ev).count();
        let r_actual = self.r0.min(sk_cols).min(valid_n.max(1));

        let mut sigmas_f64 = Vec::with_capacity(r_actual);
        let mut sigmas_f32 = Vec::with_capacity(r_actual);
        for j in 0..r_actual {
            let s = top_vals[j].max(1e-12).sqrt();
            sigmas_f64.push(s);
            sigmas_f32.push(s as f32);
        }

        let mut u_normed = vec![0.0f64; self.d_in * r_actual];
        for r in 0..self.d_in {
            for j in 0..r_actual {
                u_normed[r * r_actual + j] = (sk_data[r * sk_cols + j] as f64) / sigmas_f64[j];
            }
        }
        let (u0_f64, _) = qr_reduced_f64(&u_normed, self.d_in, r_actual)?;
        let u0_f32: Vec<f32> = u0_f64.into_iter().map(|v| v as f32).collect();
        Ok((u0_f32, sigmas_f32, r_actual))
    }

    pub fn finalize(&mut self) -> Result<(Vec<f32>, usize), String> {
        let (u0, _, r_actual) = self.finalize_with_singular_values()?;
        Ok((u0, r_actual))
    }

    fn total_combined_cols(&self) -> usize {
        let sk = self.sketch.as_ref().map(|(_, c)| *c).unwrap_or(0);
        let ch: usize = self.chunks.iter().map(|(_, c)| *c).sum();
        sk + ch
    }

    fn pack_combined_f32(&self, out: &mut Vec<f32>) -> usize {
        let total_cols = self.total_combined_cols();
        out.resize(self.d_in * total_cols, 0.0f32);
        let mut col_off = 0usize;
        if let Some((ref sk_data, sk_cols)) = self.sketch {
            if sk_cols > 0 {
                for r in 0..self.d_in {
                    let dst = &mut out[r * total_cols + col_off..r * total_cols + col_off + sk_cols];
                    let src = &sk_data[r * sk_cols..(r + 1) * sk_cols];
                    dst.copy_from_slice(src);
                }
                col_off += sk_cols;
            }
        }
        for (ch_data, ch_cols) in &self.chunks {
            if *ch_cols > 0 {
                for r in 0..self.d_in {
                    let dst = &mut out[r * total_cols + col_off..r * total_cols + col_off + *ch_cols];
                    let src = &ch_data[r * *ch_cols..(r + 1) * *ch_cols];
                    dst.copy_from_slice(src);
                }
                col_off += *ch_cols;
            }
        }
        total_cols
    }

    fn compute_gpu_gram64(
        &self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
    ) -> Result<(usize, Vec<f64>), String> {
        let total_cols = self.pack_combined_f32(&mut scratch.h_comb);
        let d_in_i32 = i32::try_from(self.d_in).map_err(|_| format!("Canary d_in overflow: {}", self.d_in))?;
        let total_i32 = i32::try_from(total_cols).map_err(|_| format!("Canary total_cols overflow: {total_cols}"))?;
        let d_comb = ensure_gpu_f32(&mut scratch.d_comb, self.d_in * total_cols)?;
        d_comb.copy_from_f32(&scratch.h_comb)?;
        let d_gram = ensure_gpu_f32(&mut scratch.d_gram, total_cols * total_cols)?;
        unsafe {
            dev.gemm_f32_raw(
                d_comb.as_f32_ptr(),
                d_comb.as_f32_ptr(),
                d_gram.as_f32_mut_ptr(),
                total_i32,
                total_i32,
                d_in_i32,
                true,
                false,
                1.0,
                0.0,
            )?;
        }
        let gram_f32 = d_gram.copy_to_f32(total_cols * total_cols)?;
        let mut gram64 = vec![0.0f64; total_cols * total_cols];
        for i in 0..total_cols {
            for j in i..total_cols {
                let sym = 0.5 * ((gram_f32[i * total_cols + j] as f64) + (gram_f32[j * total_cols + i] as f64));
                gram64[i * total_cols + j] = sym;
                gram64[j * total_cols + i] = sym;
            }
        }
        Ok((total_cols, gram64))
    }

    fn apply_gpu_projection(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
        total_cols: usize,
        keep: usize,
        top_vals: Vec<f64>,
        top_vecs_f32: &[f32],
    ) -> Result<Vec<f64>, String> {
        let d_in_i32 = i32::try_from(self.d_in).map_err(|_| format!("Canary d_in overflow: {}", self.d_in))?;
        let total_i32 = i32::try_from(total_cols).map_err(|_| format!("Canary total_cols overflow: {total_cols}"))?;
        let keep_i32 = i32::try_from(keep).map_err(|_| format!("Canary keep overflow: {keep}"))?;
        self.pack_combined_f32(&mut scratch.h_comb);
        let d_comb = ensure_gpu_f32(&mut scratch.d_comb, self.d_in * total_cols)?;
        d_comb.copy_from_f32(&scratch.h_comb)?;
        let d_vecs = ensure_gpu_f32(&mut scratch.d_vecs, total_cols * keep)?;
        d_vecs.copy_from_f32(top_vecs_f32)?;
        let d_out = ensure_gpu_f32(&mut scratch.d_out, self.d_in * keep)?;
        unsafe {
            dev.gemm_f32_raw(
                d_comb.as_f32_ptr(),
                d_vecs.as_f32_ptr(),
                d_out.as_f32_mut_ptr(),
                d_in_i32,
                keep_i32,
                total_i32,
                false,
                false,
                1.0,
                0.0,
            )?;
        }
        let out_f32 = d_out.copy_to_f32(self.d_in * keep)?;
        self.chunks.clear();
        self.buffered_cols = 0;
        self.sketch = Some((out_f32, keep));
        self.sketch_evals = Some(top_vals.clone());
        Ok(top_vals)
    }

    fn compress_gpu(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
        target_k: Option<usize>,
    ) -> Result<Option<Vec<f64>>, String> {
        let total_cols = self.total_combined_cols();
        if total_cols == 0 {
            self.chunks.clear();
            self.buffered_cols = 0;
            return Ok(None);
        }
        let keep_req = target_k.unwrap_or(self.max_cols);
        let keep = keep_req.min(total_cols);
        if keep == 0 {
            return Ok(None);
        }

        let (total_cols, gram64) = self.compute_gpu_gram64(dev, scratch)?;
        let (top_vals, top_vecs_f32) = extract_top_eigenpairs_f32(&gram64, total_cols, keep)?;
        let out_vals = self.apply_gpu_projection(dev, scratch, total_cols, keep, top_vals, &top_vecs_f32)?;
        Ok(Some(out_vals))
    }

    /// Updates sketch directly from GPU BF16 activations `d_x_bf16 [n_tok_orig, d_in]` via CUDA gather + cuBLAS GEMM.
    ///
    /// # Safety
    /// Caller must ensure `d_x_bf16` points to valid device BF16 memory of at least `n_tok_orig * self.d_in` elements.
    pub unsafe fn update_gpu_bf16(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
        d_x_bf16: *const u16,
        n_tok_orig: usize,
    ) -> Result<(), String> {
        self.push_gpu_bf16_inner(dev, scratch, d_x_bf16, n_tok_orig, None, true)
    }

    /// Buffers GPU BF16 sketch chunk without triggering synchronous per-sketch `sym_eigh_f64`,
    /// intended to be paired with `batch_compress_sketches_gpu`.
    ///
    /// # Safety
    /// Caller must ensure `d_x_bf16` points to valid device BF16 memory of at least `n_tok_orig * self.d_in` elements.
    pub unsafe fn update_gpu_bf16_deferred(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
        d_x_bf16: *const u16,
        n_tok_orig: usize,
    ) -> Result<(), String> {
        self.push_gpu_bf16_inner(dev, scratch, d_x_bf16, n_tok_orig, None, false)
    }

    /// Updates sketch from GPU BF16 activations `d_x_bf16 [n_tok_orig, d_in]`, optionally projecting gathered tokens
    /// out of `u0 [d_in, rank0]` on GPU (`X <- X - (X @ U0) @ U0^T`) before sketching/compression.
    ///
    /// # Safety
    /// Caller must ensure `d_x_bf16` points to valid device BF16 memory of at least `n_tok_orig * self.d_in` elements.
    pub unsafe fn update_gpu_bf16_projected(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
        d_x_bf16: *const u16,
        n_tok_orig: usize,
        u0_opt: Option<&U0Tensor>,
    ) -> Result<(), String> {
        self.push_gpu_bf16_inner(dev, scratch, d_x_bf16, n_tok_orig, u0_opt, true)
    }

    unsafe fn push_gpu_bf16_inner(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
        d_x_bf16: *const u16,
        n_tok_orig: usize,
        u0_opt: Option<&U0Tensor>,
        auto_compress: bool,
    ) -> Result<(), String> {
        if n_tok_orig == 0 {
            return Ok(());
        }
        if d_x_bf16.is_null() {
            return Err("IncrementalSubspaceSketch::update_gpu_bf16_projected: null device pointer".to_string());
        }
        self.total_tokens = self.total_tokens.saturating_add(n_tok_orig);

        let n_tok = if self.max_tokens_per_update > 0 && n_tok_orig > self.max_tokens_per_update {
            self.max_tokens_per_update
        } else {
            n_tok_orig
        };

        {
            let d_x_sub = ensure_gpu_f32(&mut scratch.d_x_sub, n_tok * self.d_in)?;
            dev.gather_rows_bf16_to_f32_raw(
                d_x_bf16,
                d_x_sub.as_f32_mut_ptr(),
                n_tok_orig as i64,
                n_tok as i64,
                self.d_in as i64,
            )?;
        }

        if let Some(u0) = u0_opt {
            if u0.r > 0 {
                if u0.d_in != self.d_in || u0.data.len() != u0.d_in.saturating_mul(u0.r) {
                    return Err(format!(
                        "update_gpu_bf16_projected: U0 shape ({}, {}) != d_in={}",
                        u0.d_in, u0.r, self.d_in
                    ));
                }
                let n_tok_i32 = i32::try_from(n_tok).map_err(|_| format!("Canary n_tok overflow: {n_tok}"))?;
                let d_in_i32 = i32::try_from(self.d_in).map_err(|_| format!("Canary d_in overflow: {}", self.d_in))?;
                let r0_i32 = i32::try_from(u0.r).map_err(|_| format!("Canary r0 overflow: {}", u0.r))?;

                let d_u0_ptr = {
                    let d_u0 = ensure_gpu_f32(&mut scratch.d_u0, self.d_in * u0.r)?;
                    d_u0.copy_from_f32(&u0.data)?;
                    d_u0.as_f32_ptr()
                };
                let d_proj_mut = ensure_gpu_f32(&mut scratch.d_u0_proj, n_tok * u0.r)?.as_f32_mut_ptr();
                let d_x_mut = scratch.d_x_sub.as_mut().expect("d_x_sub allocated").as_f32_mut_ptr();

                // proj = X_sub @ U0  [n_tok, r0] (distinct buffers: no aliasing)
                dev.gemm_f32_raw(
                    d_x_mut,
                    d_u0_ptr,
                    d_proj_mut,
                    n_tok_i32,
                    r0_i32,
                    d_in_i32,
                    false,
                    false,
                    1.0,
                    0.0,
                )?;
                // X_sub = -1.0 * proj @ U0^T + 1.0 * X_sub  [n_tok, d_in]
                dev.gemm_f32_raw(
                    d_proj_mut,
                    d_u0_ptr,
                    d_x_mut,
                    n_tok_i32,
                    d_in_i32,
                    r0_i32,
                    false,
                    true,
                    -1.0,
                    1.0,
                )?;
            }
        }

        let (incoming, in_cols) = if n_tok > self.max_cols && self.max_cols > 0 {
            let k = self.max_cols;
            let d_in_i32 = i32::try_from(self.d_in).map_err(|_| format!("Canary d_in overflow: {}", self.d_in))?;
            let k_i32 = i32::try_from(k).map_err(|_| format!("Canary k overflow: {k}"))?;
            let n_tok_i32 = i32::try_from(n_tok).map_err(|_| format!("Canary n_tok overflow: {n_tok}"))?;

            let inv_sqrt_n = (1.0f64 / (n_tok as f64).sqrt()) as f32;
            let seed = self.rng.next_u64();
            let d_q_ptr = {
                let d_q = ensure_gpu_f32(&mut scratch.d_q, n_tok * k)?;
                dev.fill_gaussian_sketch_f32_raw(
                    d_q.as_f32_mut_ptr(),
                    (n_tok * k) as i64,
                    seed,
                    inv_sqrt_n,
                )?;
                d_q.as_f32_ptr()
            };
            let d_out_mut = ensure_gpu_f32(&mut scratch.d_out, self.d_in * k)?.as_f32_mut_ptr();
            let d_x_ptr = scratch.d_x_sub.as_ref().expect("d_x_sub allocated").as_f32_ptr();
            dev.gemm_f32_raw(
                d_x_ptr,
                d_q_ptr,
                d_out_mut,
                d_in_i32,
                k_i32,
                n_tok_i32,
                true,
                false,
                1.0,
                0.0,
            )?;
            let out_f32 = scratch
                .d_out
                .as_ref()
                .expect("d_out allocated")
                .copy_to_f32(self.d_in * k)?;
            (out_f32, k)
        } else {
            let x_f32 = scratch
                .d_x_sub
                .as_ref()
                .expect("d_x_sub allocated")
                .copy_to_f32(n_tok * self.d_in)?;
            let mut out = vec![0.0f32; self.d_in * n_tok];
            for r in 0..n_tok {
                for d in 0..self.d_in {
                    out[d * n_tok + r] = x_f32[r * self.d_in + d];
                }
            }
            (out, n_tok)
        };

        self.chunks.push((incoming, in_cols));
        self.buffered_cols += in_cols;

        if auto_compress && self.buffered_cols >= 2 * self.max_cols.max(1) {
            let _ = self.compress_gpu(dev, scratch, Some(self.max_cols))?;
        }
        Ok(())
    }

    /// Runs final GPU Gram compression without CPU QR so multiple layers can run QR in parallel.
    pub fn prepare_finalize_gpu(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
    ) -> Result<Option<(Vec<f32>, Vec<f32>, usize, usize)>, String> {
        if self.r0 == 0 {
            return Ok(None);
        }
        let top_vals = if self.chunks.is_empty() {
            if let Some(ref cached) = self.sketch_evals {
                cached.clone()
            } else {
                let Some(tv) = self.compress_gpu(dev, scratch, Some(self.max_cols))? else {
                    return Ok(None);
                };
                tv
            }
        } else {
            let Some(tv) = self.compress_gpu(dev, scratch, Some(self.max_cols))? else {
                return Ok(None);
            };
            tv
        };
        let Some((ref sk_data, sk_cols)) = self.sketch else {
            return Ok(None);
        };
        if sk_cols == 0 || top_vals.is_empty() {
            return Ok(None);
        }
        let max_ev = top_vals[0].max(1e-12);
        let rank_eps = ((sk_cols as f64) * 8.0 * (f32::EPSILON as f64)).max(1e-5);
        let valid_n = top_vals.iter().filter(|&&v| v > rank_eps * max_ev).count();
        let r_actual = self.r0.min(sk_cols).min(valid_n.max(1));

        let mut sigmas_f32 = Vec::with_capacity(r_actual);
        for j in 0..r_actual {
            let s = top_vals[j].max(1e-12).sqrt();
            sigmas_f32.push(s as f32);
        }

        Ok(Some((sk_data.clone(), sigmas_f32, sk_cols, r_actual)))
    }

    /// Computes reduced FP64 QR on CPU for a prepared sketch `[d_in, sk_cols] -> U0 [d_in, r_actual]`.
    pub fn finalize_u0_qr_cpu(
        d_in: usize,
        sk_data: &[f32],
        sigmas_f32: &[f32],
        sk_cols: usize,
        r_actual: usize,
    ) -> Result<Vec<f32>, String> {
        let mut u_normed = vec![0.0f64; d_in * r_actual];
        for r in 0..d_in {
            for j in 0..r_actual {
                let s = (sigmas_f32[j] as f64).max(1e-12);
                u_normed[r * r_actual + j] = (sk_data[r * sk_cols + j] as f64) / s;
            }
        }
        let (u0_f64, _) = qr_reduced_f64(&u_normed, d_in, r_actual)?;
        Ok(u0_f64.into_iter().map(|v| v as f32).collect())
    }

    /// Finalizes `U0 [d_in, r_actual]` and `sigmas [r_actual]` using GPU Gram compression + CPU FP64 QR.
    pub fn finalize_with_singular_values_gpu(
        &mut self,
        dev: &CudaDevice,
        scratch: &mut CanaryGpuScratch,
    ) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
        let Some((sk_data, sigmas_f32, sk_cols, r_actual)) = self.prepare_finalize_gpu(dev, scratch)? else {
            return Ok((Vec::new(), Vec::new(), 0));
        };
        let u0_f32 = Self::finalize_u0_qr_cpu(self.d_in, &sk_data, &sigmas_f32, sk_cols, r_actual)?;
        Ok((u0_f32, sigmas_f32, r_actual))
    }
}

fn extract_top_eigenpairs_f32(
    gram64: &[f64],
    total_cols: usize,
    keep: usize,
) -> Result<(Vec<f64>, Vec<f32>), String> {
    let (evals_asc, evecs_asc) = sym_eigh_f64(gram64, total_cols)?;
    let mut top_vals = Vec::with_capacity(keep);
    for k in 0..keep {
        top_vals.push(evals_asc[total_cols - 1 - k]);
    }
    let mut top_vecs = vec![0.0f32; total_cols * keep];
    for i in 0..total_cols {
        for k in 0..keep {
            let src_col = total_cols - 1 - k;
            top_vecs[i * keep + k] = evecs_asc[i * total_cols + src_col] as f32;
        }
    }
    Ok((top_vals, top_vecs))
}

/// 3-stage batch compression across multiple sketches:
/// Stage A (GPU cuBLAS Grams on a single scratch) ->
/// Stage B (parallel CPU `sym_eigh_f64` via `std::thread::scope`) ->
/// Stage C (GPU cuBLAS projections).
pub fn batch_compress_sketches_gpu(
    dev: &CudaDevice,
    scratch: &mut CanaryGpuScratch,
    sketches: &mut [&mut IncrementalSubspaceSketch],
    force_all: bool,
) -> Result<(), String> {
    struct PrepGram {
        idx: usize,
        total_cols: usize,
        keep: usize,
        gram64: Vec<f64>,
    }

    let mut preps: Vec<PrepGram> = Vec::new();
    for (idx, sk) in sketches.iter_mut().enumerate() {
        let total_cols = sk.total_combined_cols();
        let should_run = if force_all {
            !sk.chunks.is_empty() || (sk.sketch_evals.is_none() && total_cols > 0)
        } else {
            sk.buffered_cols >= 2 * sk.max_cols.max(1)
        };
        if !should_run {
            continue;
        }
        if total_cols == 0 {
            sk.chunks.clear();
            sk.buffered_cols = 0;
            continue;
        }
        let keep = sk.max_cols.min(total_cols);
        if keep == 0 {
            continue;
        }
        let (tc, gram64) = sk.compute_gpu_gram64(dev, scratch)?;
        preps.push(PrepGram {
            idx,
            total_cols: tc,
            keep,
            gram64,
        });
    }

    if preps.is_empty() {
        return Ok(());
    }

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let n_items = preps.len();
    let results: Vec<Mutex<Option<Result<(Vec<f64>, Vec<f32>), String>>>> =
        (0..n_items).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(n_items);

    std::thread::scope(|s| {
        let preps_ref = &preps;
        let res_ref = &results;
        let counter = &next_idx;
        for _ in 0..n_threads {
            s.spawn(move || loop {
                let job_i = counter.fetch_add(1, Ordering::Relaxed);
                if job_i >= n_items {
                    break;
                }
                let p = &preps_ref[job_i];
                let eigh_res = extract_top_eigenpairs_f32(&p.gram64, p.total_cols, p.keep);
                *res_ref[job_i].lock().expect("mutex poisoned") = Some(eigh_res);
            });
        }
    });

    for (prep, slot) in preps.into_iter().zip(results.into_iter()) {
        let (top_vals, top_vecs_f32) = slot
            .into_inner()
            .expect("mutex poisoned")
            .expect("parallel eigh slot populated")?;
        let _ = sketches[prep.idx].apply_gpu_projection(
            dev,
            scratch,
            prep.total_cols,
            prep.keep,
            top_vals,
            &top_vecs_f32,
        )?;
    }
    Ok(())
}

/// Stored U0 matrix `[d_in, r_actual]` row-major FP32.
#[derive(Debug, Clone)]
pub struct U0Tensor {
    pub data: Vec<f32>,
    pub d_in: usize,
    pub r: usize,
}

/// Stored velocity tensor with its canonical shape `[N, C, T, H, W]`.
#[derive(Debug, Clone)]
pub struct VelocityTensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

/// 3-bucket Canary Null-Space bases `U0`, singular values `S0`, and baseline canary velocities.
#[derive(Debug, Clone)]
pub struct CanaryNullSpaceCache {
    pub algo_version: String,
    pub r0: usize,
    pub model_fingerprint: String,
    pub canary_hash: String,
    pub extract_seed: u64,
    pub u0_max_tokens: usize,
    pub u0_by_bucket: BTreeMap<String, BTreeMap<String, U0Tensor>>,
    pub s0_by_bucket: BTreeMap<String, BTreeMap<String, Vec<f32>>>,
    pub base_velocities: BTreeMap<String, VelocityTensor>,
}

impl CanaryNullSpaceCache {
    pub fn get_combined_u0(
        &self,
        layer_name: &str,
        bucket_weights: Option<&BTreeMap<String, f64>>,
        r0: Option<usize>,
    ) -> Result<Option<U0Tensor>, String> {
        let default_weights: BTreeMap<String, f64> = [
            ("high".to_string(), 1.0),
            ("mid".to_string(), 1.0),
            ("low".to_string(), 1.0),
        ]
        .into_iter()
        .collect();
        let weights = match bucket_weights {
            Some(w) if !w.is_empty() => w,
            _ => &default_weights,
        };
        let target_r0 = match r0 {
            Some(v) if v > 0 => v,
            _ => self.r0,
        };

        let mut parts: Vec<(&[f32], Option<&[f32]>, usize, usize, f64)> = Vec::new();
        let mut d_in_opt: Option<usize> = None;
        let mut total_cols = 0usize;

        for (b_name, &w) in weights {
            if w <= 0.0 {
                continue;
            }
            let Some(layer_map) = self.u0_by_bucket.get(b_name) else {
                continue;
            };
            let Some(u_t) = layer_map.get(layer_name) else {
                continue;
            };
            if u_t.data.is_empty() || u_t.r == 0 {
                continue;
            }
            if let Some(d) = d_in_opt {
                if d != u_t.d_in {
                    return Err(format!(
                        "get_combined_u0: inconsistent d_in {d} vs {} for {layer_name}",
                        u_t.d_in
                    ));
                }
            } else {
                d_in_opt = Some(u_t.d_in);
            }
            let s_vec = self
                .s0_by_bucket
                .get(b_name)
                .and_then(|m| m.get(layer_name))
                .filter(|v| v.len() == u_t.r)
                .map(|v| v.as_slice());
            parts.push((&u_t.data, s_vec, u_t.d_in, u_t.r, w.sqrt()));
            total_cols += u_t.r;
        }

        let Some(d_in) = d_in_opt else {
            return Ok(None);
        };
        if total_cols == 0 || d_in == 0 {
            return Ok(None);
        }

        // Build cat [d_in, total_cols] row-major FP64
        let mut cat = vec![0.0f64; d_in * total_cols];
        let mut col_off = 0usize;
        for (u_data, s_opt, _, cols, w_sqrt) in parts {
            for r in 0..d_in {
                let src_row = &u_data[r * cols..(r + 1) * cols];
                let dst_row = &mut cat[r * total_cols + col_off..r * total_cols + col_off + cols];
                for c in 0..cols {
                    let s_scale = s_opt.map(|s| s[c] as f64).unwrap_or(1.0);
                    dst_row[c] = (src_row[c] as f64) * s_scale * w_sqrt;
                }
            }
            col_off += cols;
        }

        let max_r0 = (d_in / 2).max(1);
        let (u_svd, _, _) = thin_svd_f64(&cat, d_in, total_cols)?;
        let svd_cols = d_in.min(total_cols);
        let keep = target_r0.min(svd_cols).min(max_r0);
        if keep == 0 {
            return Ok(None);
        }

        let mut u_trunc = vec![0.0f64; d_in * keep];
        for r in 0..d_in {
            u_trunc[r * keep..(r + 1) * keep]
                .copy_from_slice(&u_svd[r * svd_cols..r * svd_cols + keep]);
        }
        let (u_out, _) = qr_reduced_f64(&u_trunc, d_in, keep)?;
        let u_out_f32: Vec<f32> = u_out.into_iter().map(|v| v as f32).collect();
        Ok(Some(U0Tensor {
            data: u_out_f32,
            d_in,
            r: keep,
        }))
    }

    /// Batched GPU cuBLAS `combine_u0` across many layers with exact shared-input deduplication.
    ///
    /// Computes `cat^T @ cat` on GPU -> parallel CPU `sym_eigh_f64` -> `cat @ V_scaled` on GPU ->
    /// parallel CPU `qr_reduced_f64`, reproducing `get_combined_u0` for `d_in >= total_cols` while
    /// reusing identical canonical results (e.g. shared `SelfQ/K/V` and `CrossK/V` bases).
    pub fn combine_u0_batch_gpu(
        &self,
        dev: &CudaDevice,
        names: &[String],
        bucket_weights: Option<&BTreeMap<String, f64>>,
        r0: Option<usize>,
    ) -> Result<BTreeMap<String, U0Tensor>, String> {
        if names.is_empty() {
            return Ok(BTreeMap::new());
        }
        let default_weights: BTreeMap<String, f64> = [
            ("high".to_string(), 1.0),
            ("mid".to_string(), 1.0),
            ("low".to_string(), 1.0),
        ]
        .into_iter()
        .collect();
        let weights = match bucket_weights {
            Some(w) if !w.is_empty() => w,
            _ => &default_weights,
        };
        let target_r0 = match r0 {
            Some(v) if v > 0 => v,
            _ => self.r0,
        };

        type PartList<'a> = Vec<(&'a [f32], Option<&'a [f32]>, usize, usize, f64)>;

        fn hash_parts(parts: &[(&[f32], Option<&[f32]>, usize, usize, f64)], keep: usize) -> u64 {
            let mut h = 0xcbf29ce484222325u64 ^ (keep as u64);
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x100000001b3);
            };
            mix(&mut h, parts.len() as u64);
            for &(u_data, s_opt, d_in, cols, w_sqrt) in parts {
                mix(&mut h, d_in as u64);
                mix(&mut h, cols as u64);
                mix(&mut h, w_sqrt.to_bits());
                mix(&mut h, u_data.len() as u64);
                for &x in u_data.iter().step_by((u_data.len() / 16).max(1)) {
                    mix(&mut h, x.to_bits() as u64);
                }
                if let Some(s) = s_opt {
                    mix(&mut h, s.len() as u64);
                    for &x in s {
                        mix(&mut h, x.to_bits() as u64);
                    }
                }
            }
            h
        }

        fn parts_eq(a: &[(&[f32], Option<&[f32]>, usize, usize, f64)], b: &[(&[f32], Option<&[f32]>, usize, usize, f64)]) -> bool {
            if a.len() != b.len() {
                return false;
            }
            for (pa, pb) in a.iter().zip(b.iter()) {
                if pa.2 != pb.2
                    || pa.3 != pb.3
                    || (pa.4 - pb.4).abs() > 1e-12
                    || pa.1 != pb.1
                    || pa.0 != pb.0
                {
                    return false;
                }
            }
            true
        }

        struct UniqueJob {
            d_in: usize,
            total_cols: usize,
            keep: usize,
            cat_f32: Vec<f32>,
            out_tensor: Option<U0Tensor>,
        }

        let mut out: BTreeMap<String, U0Tensor> = BTreeMap::new();
        let mut unique_jobs: Vec<UniqueJob> = Vec::new();
        let mut unique_parts: Vec<(u64, usize, PartList<'_>)> = Vec::new();
        let mut bucket_lookup: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        // name_to_unique[i] = Some(u_idx) for layer i if mapped to a batched job
        let mut mapped: Vec<(String, usize)> = Vec::new();

        for name in names {
            let mut parts: PartList<'_> = Vec::new();
            let mut d_in_opt: Option<usize> = None;
            let mut total_cols = 0usize;

            for (b_name, &w) in weights {
                if w <= 0.0 {
                    continue;
                }
                let Some(layer_map) = self.u0_by_bucket.get(b_name) else {
                    continue;
                };
                let Some(u_t) = layer_map.get(name) else {
                    continue;
                };
                if u_t.data.is_empty() || u_t.r == 0 {
                    continue;
                }
                if let Some(d) = d_in_opt {
                    if d != u_t.d_in {
                        return Err(format!(
                            "combine_u0_batch_gpu: inconsistent d_in {d} vs {} for {name}",
                            u_t.d_in
                        ));
                    }
                } else {
                    d_in_opt = Some(u_t.d_in);
                }
                let s_vec = self
                    .s0_by_bucket
                    .get(b_name)
                    .and_then(|m| m.get(name))
                    .filter(|v| v.len() == u_t.r)
                    .map(|v| v.as_slice());
                parts.push((&u_t.data, s_vec, u_t.d_in, u_t.r, w.sqrt()));
                total_cols += u_t.r;
            }

            let Some(d_in) = d_in_opt else {
                continue;
            };
            if total_cols == 0 || d_in == 0 {
                continue;
            }

            // Fallback cleanly for wide small-dim synthetic tests where d_in < total_cols
            if d_in < total_cols {
                if let Some(u0) = self.get_combined_u0(name, Some(weights), Some(target_r0))? {
                    out.insert(name.clone(), u0);
                }
                continue;
            }

            let max_r0 = (d_in / 2).max(1);
            let keep = target_r0.min(d_in.min(total_cols)).min(max_r0);
            if keep == 0 {
                continue;
            }

            let h = hash_parts(&parts, keep);
            let mut matched_idx = None;
            if let Some(cands) = bucket_lookup.get(&h) {
                for &u_idx in cands {
                    if unique_parts[u_idx].1 == keep && parts_eq(&unique_parts[u_idx].2, &parts) {
                        matched_idx = Some(u_idx);
                        break;
                    }
                }
            }
            if let Some(u_idx) = matched_idx {
                mapped.push((name.clone(), u_idx));
                continue;
            }

            let mut max_abs = 0.0f64;
            for (u_data, s_opt, _, cols, w_sqrt) in &parts {
                if let Some(s) = s_opt {
                    for r in 0..d_in {
                        let row = &u_data[r * cols..(r + 1) * cols];
                        for c in 0..*cols {
                            let val = ((row[c] as f64) * (s[c] as f64) * *w_sqrt).abs();
                            if val > max_abs {
                                max_abs = val;
                            }
                        }
                    }
                } else {
                    for &v in *u_data {
                        let val = ((v as f64) * *w_sqrt).abs();
                        if val > max_abs {
                            max_abs = val;
                        }
                    }
                }
            }

            let u_idx = unique_jobs.len();
            if max_abs == 0.0 {
                let mut zero_basis = vec![0.0f32; d_in * keep];
                for k in 0..keep {
                    zero_basis[k * keep + k] = 1.0;
                }
                unique_jobs.push(UniqueJob {
                    d_in,
                    total_cols,
                    keep,
                    cat_f32: Vec::new(),
                    out_tensor: Some(U0Tensor {
                        data: zero_basis,
                        d_in,
                        r: keep,
                    }),
                });
            } else {
                let inv_scale = 1.0 / max_abs;
                let mut cat_f32 = vec![0.0f32; d_in * total_cols];
                let mut col_off = 0usize;
                for (u_data, s_opt, _, cols, w_sqrt) in &parts {
                    for r in 0..d_in {
                        let src_row = &u_data[r * cols..(r + 1) * cols];
                        let dst_row = &mut cat_f32[r * total_cols + col_off..r * total_cols + col_off + cols];
                        for c in 0..*cols {
                            let s_scale = s_opt.map(|s| s[c] as f64).unwrap_or(1.0);
                            dst_row[c] = ((src_row[c] as f64) * s_scale * *w_sqrt * inv_scale) as f32;
                        }
                    }
                    col_off += cols;
                }
                unique_jobs.push(UniqueJob {
                    d_in,
                    total_cols,
                    keep,
                    cat_f32,
                    out_tensor: None,
                });
            }
            unique_parts.push((h, keep, parts));
            bucket_lookup.entry(h).or_default().push(u_idx);
            mapped.push((name.clone(), u_idx));
        }

        let gpu_indices: Vec<usize> = unique_jobs
            .iter()
            .enumerate()
            .filter_map(|(i, j)| if j.out_tensor.is_none() { Some(i) } else { None })
            .collect();

        if !gpu_indices.is_empty() {
            let max_d_in = gpu_indices.iter().map(|&i| unique_jobs[i].d_in).max().unwrap_or(1);
            let max_tc = gpu_indices.iter().map(|&i| unique_jobs[i].total_cols).max().unwrap_or(1);
            let max_keep = gpu_indices.iter().map(|&i| unique_jobs[i].keep).max().unwrap_or(1);

            let mut d_cat = GpuBuf::alloc_f32(max_d_in * max_tc)?;
            let mut d_gram = GpuBuf::alloc_f32(max_tc * max_tc)?;
            let mut d_v = GpuBuf::alloc_f32(max_tc * max_keep)?;
            let mut d_u = GpuBuf::alloc_f32(max_d_in * max_keep)?;

            // Stage A (GPU): compute Grams cat^T @ cat [total_cols, total_cols]
            let mut grams_host: Vec<Vec<f32>> = Vec::with_capacity(gpu_indices.len());
            for &u_idx in &gpu_indices {
                let job = &unique_jobs[u_idx];
                d_cat.copy_from_f32(&job.cat_f32)?;
                let tc_i = i32::try_from(job.total_cols).map_err(|_| "total_cols overflow".to_string())?;
                let d_in_i = i32::try_from(job.d_in).map_err(|_| "d_in overflow".to_string())?;
                unsafe {
                    dev.gemm_f32_raw(
                        d_cat.as_f32_ptr(),
                        d_cat.as_f32_ptr(),
                        d_gram.as_f32_mut_ptr(),
                        tc_i,
                        tc_i,
                        d_in_i,
                        true,
                        false,
                        1.0,
                        0.0,
                    )?;
                }
                grams_host.push(d_gram.copy_to_f32(job.total_cols * job.total_cols)?);
            }

            // Stage B (parallel CPU sym_eigh_f64): compute V_scaled [total_cols, keep]
            // If any retained eigenvalue is below the FP32 Gram roundoff threshold, defer that item
            // to Stage C2 CPU FP64 `thin_svd_f64` so small singular values (e.g. 1e-4) match `get_combined_u0`.
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Mutex;
            enum StageBResult {
                ReadyScaledV(Vec<f32>),
                FallbackSvd,
            }
            let n_items = gpu_indices.len();
            let v_results: Vec<Mutex<Option<Result<StageBResult, String>>>> =
                (0..n_items).map(|_| Mutex::new(None)).collect();
            let next_idx = AtomicUsize::new(0);
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8)
                .min(n_items);

            std::thread::scope(|s| {
                let g_ref = &grams_host;
                let res_ref = &v_results;
                let idx_ref = &gpu_indices;
                let jobs_ref = &unique_jobs;
                let counter = &next_idx;
                for _ in 0..n_threads {
                    s.spawn(move || loop {
                        let item = counter.fetch_add(1, Ordering::Relaxed);
                        if item >= n_items {
                            break;
                        }
                        let job = &jobs_ref[idx_ref[item]];
                        let tc = job.total_cols;
                        let keep = job.keep;
                        let gf = &g_ref[item];
                        let r: Result<StageBResult, String> = (|| {
                            let mut gram64 = vec![0.0f64; tc * tc];
                            for i in 0..tc {
                                gram64[i * tc + i] = gf[i * tc + i] as f64;
                                for j in (i + 1)..tc {
                                    let sym = 0.5 * ((gf[i * tc + j] as f64) + (gf[j * tc + i] as f64));
                                    gram64[i * tc + j] = sym;
                                    gram64[j * tc + i] = sym;
                                }
                            }
                            let (evals_asc, evecs_asc) = sym_eigh_f64(&gram64, tc)?;
                            let lam_max = evals_asc.last().copied().unwrap_or(0.0).max(0.0);
                            let gram_reliable_tol = ((tc as f64 * 8.0 * f32::EPSILON as f64) * lam_max).max(1e-24);
                            let needs_fp64_fallback = lam_max <= 0.0
                                || (0..keep).any(|k| evals_asc[tc - 1 - k].max(0.0) <= gram_reliable_tol);
                            if needs_fp64_fallback {
                                return Ok(StageBResult::FallbackSvd);
                            }
                            let mut v_scaled = vec![0.0f32; tc * keep];
                            for k in 0..keep {
                                let src_col = tc - 1 - k;
                                let ev = evals_asc[src_col];
                                let inv_sig = 1.0 / ev.sqrt();
                                for r_i in 0..tc {
                                    v_scaled[r_i * keep + k] = (evecs_asc[r_i * tc + src_col] * inv_sig) as f32;
                                }
                            }
                            Ok(StageBResult::ReadyScaledV(v_scaled))
                        })();
                        *res_ref[item].lock().expect("mutex poisoned") = Some(r);
                    });
                }
            });

            // Stage C1 (GPU): U_trunc = cat @ V_scaled -> D2H (skipped for FallbackSvd jobs)
            let mut u_trunc_host: Vec<Option<Vec<f32>>> = Vec::with_capacity(n_items);
            for (item, &u_idx) in gpu_indices.iter().enumerate() {
                let job = &unique_jobs[u_idx];
                let stage_b = v_results[item]
                    .lock()
                    .expect("mutex poisoned")
                    .take()
                    .expect("combine_u0 v slot populated")?;
                match stage_b {
                    StageBResult::ReadyScaledV(v_scaled) => {
                        d_cat.copy_from_f32(&job.cat_f32)?;
                        d_v.copy_from_f32(&v_scaled)?;
                        let d_in_i = i32::try_from(job.d_in).map_err(|_| "d_in overflow".to_string())?;
                        let keep_i = i32::try_from(job.keep).map_err(|_| "keep overflow".to_string())?;
                        let tc_i = i32::try_from(job.total_cols).map_err(|_| "total_cols overflow".to_string())?;
                        unsafe {
                            dev.gemm_f32_raw(
                                d_cat.as_f32_ptr(),
                                d_v.as_f32_ptr(),
                                d_u.as_f32_mut_ptr(),
                                d_in_i,
                                keep_i,
                                tc_i,
                                false,
                                false,
                                1.0,
                                0.0,
                            )?;
                        }
                        u_trunc_host.push(Some(d_u.copy_to_f32(job.d_in * job.keep)?));
                    }
                    StageBResult::FallbackSvd => {
                        u_trunc_host.push(None);
                    }
                }
            }

            // Stage C2 (parallel CPU qr_reduced_f64, or FP64 thin_svd_f64 fallback matching CPU tolerance)
            let qr_results: Vec<Mutex<Option<Result<(Vec<f32>, usize), String>>>> =
                (0..n_items).map(|_| Mutex::new(None)).collect();
            let qr_next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                let ut_ref = &u_trunc_host;
                let res_ref = &qr_results;
                let idx_ref = &gpu_indices;
                let jobs_ref = &unique_jobs;
                let counter = &qr_next;
                for _ in 0..n_threads {
                    s.spawn(move || loop {
                        let item = counter.fetch_add(1, Ordering::Relaxed);
                        if item >= n_items {
                            break;
                        }
                        let job = &jobs_ref[idx_ref[item]];
                        let res = match &ut_ref[item] {
                            Some(ut_f32) => {
                                let ut64: Vec<f64> = ut_f32.iter().map(|&v| v as f64).collect();
                                qr_reduced_f64(&ut64, job.d_in, job.keep)
                                    .map(|(q, _)| (q.into_iter().map(|v| v as f32).collect(), job.keep))
                            }
                            None => (|| -> Result<(Vec<f32>, usize), String> {
                                let cat64: Vec<f64> = job.cat_f32.iter().map(|&v| v as f64).collect();
                                let (u_svd, s_vals, _) = thin_svd_f64(&cat64, job.d_in, job.total_cols)?;
                                let svd_cols = job.d_in.min(job.total_cols);
                                let s0 = s_vals.first().copied().unwrap_or(0.0);
                                let svd_tol = (1e-11 * s0).max(1e-22);
                                let eff_keep = s_vals
                                    .iter()
                                    .take(job.keep)
                                    .filter(|&&sv| sv > svd_tol)
                                    .count()
                                    .max(1);
                                let mut u_trunc = vec![0.0f64; job.d_in * eff_keep];
                                for r in 0..job.d_in {
                                    u_trunc[r * eff_keep..(r + 1) * eff_keep]
                                        .copy_from_slice(&u_svd[r * svd_cols..r * svd_cols + eff_keep]);
                                }
                                let (q, _) = qr_reduced_f64(&u_trunc, job.d_in, eff_keep)?;
                                Ok((q.into_iter().map(|v| v as f32).collect(), eff_keep))
                            })(),
                        };
                        *res_ref[item].lock().expect("mutex poisoned") = Some(res);
                    });
                }
            });

            for (item, &u_idx) in gpu_indices.iter().enumerate() {
                let (u_out_f32, out_r) = qr_results[item]
                    .lock()
                    .expect("mutex poisoned")
                    .take()
                    .expect("combine_u0 qr slot populated")?;
                let job = &mut unique_jobs[u_idx];
                job.out_tensor = Some(U0Tensor {
                    data: u_out_f32,
                    d_in: job.d_in,
                    r: out_r,
                });
            }
        }

        for (name, u_idx) in mapped {
            if let Some(ref t) = unique_jobs[u_idx].out_tensor {
                out.insert(name, t.clone());
            }
        }
        Ok(out)
    }

    pub fn validate_match(
        &self,
        r0: usize,
        model_fingerprint: &str,
        canary_hash: &str,
        extract_seed: u64,
        u0_max_tokens: usize,
        expected_layers: &[String],
        expected_vel_shape: Option<&[usize]>,
    ) -> bool {
        if self.algo_version != CANARY_CACHE_ALGO_VERSION
            || self.r0 != r0
            || self.model_fingerprint != model_fingerprint
            || self.canary_hash != canary_hash
            || self.extract_seed != extract_seed
            || self.u0_max_tokens != u0_max_tokens
        {
            return false;
        }
        for &(b_name, _) in &BUCKET_REP_SIGMA {
            let Some(u_map) = self.u0_by_bucket.get(b_name) else {
                return false;
            };
            let Some(vel) = self.base_velocities.get(b_name) else {
                return false;
            };
            if vel.shape.is_empty() || vel.data.len() != vel.shape.iter().product::<usize>() {
                return false;
            }
            if let Some(exp_shape) = expected_vel_shape {
                if vel.shape.as_slice() != exp_shape {
                    return false;
                }
            }
            if !expected_layers.iter().all(|ln| u_map.contains_key(ln)) {
                return false;
            }
        }
        true
    }

    /// Saves cache to `.safetensors` using atomic temp+fsync+rename with Python-compatible schema.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let buckets: Vec<&String> = self.u0_by_bucket.keys().collect();
        let buckets_json = format!(
            "[{}]",
            buckets
                .iter()
                .map(|b| format!("\"{}\"", b.replace('\"', "\\\"")))
                .collect::<Vec<_>>()
                .join(",")
        );

        let mut metadata = BTreeMap::new();
        metadata.insert("algo_version".to_string(), self.algo_version.clone());
        metadata.insert("r0".to_string(), self.r0.to_string());
        metadata.insert("model_fingerprint".to_string(), self.model_fingerprint.clone());
        metadata.insert("canary_hash".to_string(), self.canary_hash.clone());
        metadata.insert("buckets".to_string(), buckets_json);
        metadata.insert("extract_seed".to_string(), self.extract_seed.to_string());
        metadata.insert("u0_max_tokens".to_string(), self.u0_max_tokens.to_string());

        // Pre-allocate names, shapes, and byte vectors so WriteTensor slices borrow cleanly.
        struct OwnedEntry {
            name: String,
            shape: Vec<usize>,
            bytes: Vec<u8>,
        }
        let mut entries = Vec::new();
        let f32_to_le = |src: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(src.len() * 4);
            for &v in src {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };

        for (b_name, layer_map) in &self.u0_by_bucket {
            for (lname, t) in layer_map {
                entries.push(OwnedEntry {
                    name: format!("u0.{b_name}.{lname}"),
                    shape: vec![t.d_in, t.r],
                    bytes: f32_to_le(&t.data),
                });
            }
        }
        for (b_name, s_map) in &self.s0_by_bucket {
            for (lname, s_vec) in s_map {
                entries.push(OwnedEntry {
                    name: format!("s0.{b_name}.{lname}"),
                    shape: vec![s_vec.len()],
                    bytes: f32_to_le(s_vec),
                });
            }
        }
        for (b_name, v) in &self.base_velocities {
            entries.push(OwnedEntry {
                name: format!("vel.{b_name}"),
                shape: v.shape.clone(),
                bytes: f32_to_le(&v.data),
            });
        }

        let tensors: Vec<WriteTensor<'_>> = entries
            .iter()
            .map(|e| WriteTensor {
                name: &e.name,
                dtype: DType::F32,
                shape: &e.shape,
                data: &e.bytes,
            })
            .collect();

        write_safetensors_atomic(path, &metadata, &tensors)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let sf = SafetensorsFile::open(path)?;
        let meta = sf.metadata();
        let algo_version = meta.get("algo_version").cloned().unwrap_or_default();
        let r0: usize = match meta.get("r0") {
            Some(s) => s.parse().map_err(|e| format!("Invalid canary metadata r0={s:?}: {e}"))?,
            None => 64,
        };
        let model_fingerprint = meta.get("model_fingerprint").cloned().unwrap_or_default();
        let canary_hash = meta.get("canary_hash").cloned().unwrap_or_default();
        let extract_seed: u64 = match meta.get("extract_seed") {
            Some(s) => s
                .parse()
                .map_err(|e| format!("Invalid canary metadata extract_seed={s:?}: {e}"))?,
            None => 2026,
        };
        let u0_max_tokens: usize = match meta.get("u0_max_tokens") {
            Some(s) => s
                .parse()
                .map_err(|e| format!("Invalid canary metadata u0_max_tokens={s:?}: {e}"))?,
            None => 2048,
        };

        let mut u0_by_bucket: BTreeMap<String, BTreeMap<String, U0Tensor>> = BTreeMap::new();
        let mut s0_by_bucket: BTreeMap<String, BTreeMap<String, Vec<f32>>> = BTreeMap::new();
        let mut base_velocities: BTreeMap<String, VelocityTensor> = BTreeMap::new();

        for (key, tmeta) in sf.tensors() {
            if let Some(rest) = key.strip_prefix("u0.") {
                let Some((b_name, lname)) = rest.split_once('.') else {
                    return Err(format!("Malformed u0 key in canary cache: {key:?}"));
                };
                if tmeta.shape.len() != 2 {
                    return Err(format!("Expected 2D shape for {key:?}, got {:?}", tmeta.shape));
                }
                let data = sf.read_as_f32(key)?;
                let expected = tmeta.shape[0].saturating_mul(tmeta.shape[1]);
                if data.len() != expected {
                    return Err(format!(
                        "Canary cache tensor {key:?} len {} != {}*{}",
                        data.len(),
                        tmeta.shape[0],
                        tmeta.shape[1]
                    ));
                }
                u0_by_bucket.entry(b_name.to_string()).or_default().insert(
                    lname.to_string(),
                    U0Tensor {
                        data,
                        d_in: tmeta.shape[0],
                        r: tmeta.shape[1],
                    },
                );
            } else if let Some(rest) = key.strip_prefix("s0.") {
                let Some((b_name, lname)) = rest.split_once('.') else {
                    return Err(format!("Malformed s0 key in canary cache: {key:?}"));
                };
                let data = sf.read_as_f32(key)?;
                s0_by_bucket
                    .entry(b_name.to_string())
                    .or_default()
                    .insert(lname.to_string(), data);
            } else if let Some(b_name) = key.strip_prefix("vel.") {
                let data = sf.read_as_f32(key)?;
                let expected = tmeta.shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
                if tmeta.shape.is_empty() || expected != Some(data.len()) {
                    return Err(format!(
                        "Canary cache velocity {key:?} shape {:?} does not match len {}",
                        tmeta.shape,
                        data.len()
                    ));
                }
                base_velocities.insert(
                    b_name.to_string(),
                    VelocityTensor {
                        data,
                        shape: tmeta.shape.clone(),
                    },
                );
            }
        }

        Ok(Self {
            algo_version,
            r0,
            model_fingerprint,
            canary_hash,
            extract_seed,
            u0_max_tokens,
            u0_by_bucket,
            s0_by_bucket,
            base_velocities,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_incremental_subspace_sketch_recovers_rank() {
        let d_in = 32;
        let true_rank = 4;
        let mut rng = SplitMix64::new(77);
        // Build an orthonormal 4D basis via QR
        let raw_b: Vec<f64> = (0..d_in * true_rank).map(|_| rng.next_normal_f64()).collect();
        let (basis, _) = qr_reduced_f64(&raw_b, d_in, true_rank).unwrap();

        let mut sketch = IncrementalSubspaceSketch::new(d_in, 8, 8, 2048, 2026);
        let n_tok = 64;
        for _ in 0..3 {
            let mut x = vec![0.0f32; n_tok * d_in];
            for r in 0..n_tok {
                let coeffs: Vec<f64> = (0..true_rank)
                    .map(|k| rng.next_normal_f64() * (10.0 / ((k + 1) as f64)))
                    .collect();
                for d in 0..d_in {
                    let mut val = 0.0;
                    for k in 0..true_rank {
                        val += coeffs[k] * basis[d * true_rank + k];
                    }
                    x[r * d_in + d] = val as f32;
                }
            }
            sketch.update(&x, n_tok).unwrap();
        }
        let (u0, sigmas, r_act) = sketch.finalize_with_singular_values().unwrap();
        assert_eq!(r_act, true_rank);
        assert_eq!(sigmas.len(), true_rank);
        // Orthonormality U0^T U0 == I
        for i in 0..r_act {
            for j in 0..r_act {
                let dot: f64 = (0..d_in)
                    .map(|d| (u0[d * r_act + i] as f64) * (u0[d * r_act + j] as f64))
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-5, "U0^T U0[{i},{j}]={dot}");
            }
        }
        // Subspace projection overlap ||U0^T B||_F^2 == true_rank
        let mut proj_sq = 0.0;
        for i in 0..r_act {
            for j in 0..true_rank {
                let dot: f64 = (0..d_in)
                    .map(|d| (u0[d * r_act + i] as f64) * basis[d * true_rank + j])
                    .sum();
                proj_sq += dot * dot;
            }
        }
        assert!((proj_sq - true_rank as f64).abs() < 1e-4, "overlap={proj_sq}");
    }

    #[test]
    fn test_canary_cache_combined_u0_and_safetensors_roundtrip() {
        let mut rng = SplitMix64::new(99);
        let d_in = 16;
        let r = 4;
        let lname = layer_name(0, LoraTargetKind::MlpLayer1);
        let mut u0_by_bucket = BTreeMap::new();
        let mut s0_by_bucket = BTreeMap::new();
        let mut base_velocities = BTreeMap::new();
        for &(b, _) in &BUCKET_REP_SIGMA {
            let raw: Vec<f64> = (0..d_in * r).map(|_| rng.next_normal_f64()).collect();
            let (q, _) = qr_reduced_f64(&raw, d_in, r).unwrap();
            let mut lm = BTreeMap::new();
            lm.insert(
                lname.clone(),
                U0Tensor {
                    data: q.into_iter().map(|v| v as f32).collect(),
                    d_in,
                    r,
                },
            );
            u0_by_bucket.insert(b.to_string(), lm);
            let mut sm = BTreeMap::new();
            sm.insert(lname.clone(), vec![4.0, 3.0, 2.0, 1.0]);
            s0_by_bucket.insert(b.to_string(), sm);
            base_velocities.insert(
                b.to_string(),
                VelocityTensor {
                    data: vec![0.5; 16],
                    shape: vec![1, 16, 1, 1, 1],
                },
            );
        }

        let cache = CanaryNullSpaceCache {
            algo_version: CANARY_CACHE_ALGO_VERSION.to_string(),
            r0: 4,
            model_fingerprint: "fp_test".to_string(),
            canary_hash: "canary_test".to_string(),
            extract_seed: 2026,
            u0_max_tokens: 2048,
            u0_by_bucket,
            s0_by_bucket,
            base_velocities,
        };
        let comb = cache.get_combined_u0(&lname, None, None).unwrap().unwrap();
        assert_eq!(comb.r, 4);
        for i in 0..comb.r {
            for j in 0..comb.r {
                let dot: f64 = (0..d_in)
                    .map(|d| (comb.data[d * comb.r + i] as f64) * (comb.data[d * comb.r + j] as f64))
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-5);
            }
        }

        let tmp = std::env::temp_dir().join(format!("tsuki_canary_test_{}.safetensors", std::process::id()));
        cache.save(&tmp).unwrap();
        let loaded = CanaryNullSpaceCache::load(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(loaded.validate_match(
            4,
            "fp_test",
            "canary_test",
            2026,
            2048,
            &[lname.clone()],
            Some(&[1, 16, 1, 1, 1]),
        ));
        assert!(!loaded.validate_match(
            4,
            "fp_test",
            "canary_test",
            2026,
            2048,
            &[lname.clone()],
            Some(&[1, 16, 1, 2, 2]),
        ));
        let mut stale_ver = loaded.clone();
        stale_ver.algo_version = "v1_legacy".to_string();
        assert!(!stale_ver.validate_match(
            4,
            "fp_test",
            "canary_test",
            2026,
            2048,
            &[lname.clone()],
            Some(&[1, 16, 1, 1, 1]),
        ));
        assert_eq!(loaded.base_velocities["mid"].shape, vec![1, 16, 1, 1, 1]);

        // L2 edge parity: r0=Some(0) falls back to self.r0, empty weights falls back to defaults
        let empty_w = BTreeMap::new();
        let comb_edge = loaded.get_combined_u0(&lname, Some(&empty_w), Some(0)).unwrap().unwrap();
        assert_eq!(comb_edge.r, 4);

        // L15: malformed metadata errors rather than silently falling back
        let mut bad_meta = BTreeMap::new();
        bad_meta.insert("r0".to_string(), "not_a_number".to_string());
        let tmp_bad = std::env::temp_dir().join(format!("tsuki_canary_badmeta_{}.safetensors", std::process::id()));
        write_safetensors_atomic(&tmp_bad, &bad_meta, &[]).unwrap();
        assert!(CanaryNullSpaceCache::load(&tmp_bad).is_err());
        let _ = std::fs::remove_file(&tmp_bad);
    }

    #[test]
    #[ignore]
    fn bench_m7_canary_u0_896x1152_scale() {
        use std::time::Instant;
        // Simulate 896x1152 Anima 2B tokens: L = (112/2)*(144/2) = 4032, u0_max_tokens = 2048, r0 = 64, oversample = 16
        let n_tok = 4032usize;
        let max_tok = 2048usize;
        let r0 = 64usize;
        let oversample = 16usize;
        let n_samples = 4usize;

        let bench_dim = |d_in: usize| -> (f64, f64) {
            let mut rng = SplitMix64::new(42 + d_in as u64);
            let x_f32: Vec<f32> = (0..n_tok * d_in).map(|_| rng.next_normal_f32()).collect();
            let mut sk = IncrementalSubspaceSketch::new(d_in, r0, oversample, max_tok, 2026);
            let t_upd = Instant::now();
            for _ in 0..n_samples {
                sk.update(&x_f32, n_tok).unwrap();
            }
            let upd_ms = t_upd.elapsed().as_secs_f64() * 1000.0;
            let t_fin = Instant::now();
            let (_u0, _s0, r_act) = sk.finalize_with_singular_values().unwrap();
            let fin_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(r_act, r0);
            (upd_ms, fin_ms)
        };

        let (upd_2048, fin_2048) = bench_dim(2048);
        let (upd_8192, fin_8192) = bench_dim(8192);
        // 112 layers = 84x d_in=2048 (SelfOut, CrossOut, MlpLayer1 * 28) + 28x d_in=8192 (MlpLayer2 * 28)
        let one_bucket_s = (84.0 * (upd_2048 + fin_2048) + 28.0 * (upd_8192 + fin_8192)) / 1000.0;
        let three_bucket_s = 3.0 * one_bucket_s;
        println!(
            "[M7_BENCH 896x1152 L={n_tok} n_samples={n_samples} r0={r0}] d_in=2048: upd={upd_2048:.2}ms fin={fin_2048:.2}ms | d_in=8192: upd={upd_8192:.2}ms fin={fin_8192:.2}ms | est_1_bucket_112L={one_bucket_s:.2}s est_3_buckets={three_bucket_s:.2}s"
        );
    }

    #[test]
    fn test_incremental_subspace_sketch_gpu_matches_cpu() {
        use crate::bf16::Bf16;
        let dev = CudaDevice::init(0).expect("cuda init");
        let mut scratch = CanaryGpuScratch::new();

        // 1) Exact-SVD branch (n_tok=16 <= max_cols=24) with row subsampling verification (n_tok_orig=37 > max_tok=16)
        let mut rng = SplitMix64::new(101);
        let d_in = 64usize;
        let n_orig = 37usize;
        let x_bf16: Vec<Bf16> = (0..n_orig * d_in)
            .map(|_| Bf16::from_f32(rng.next_normal_f32()))
            .collect();
        let x_f32: Vec<f32> = x_bf16.iter().map(|v| v.to_f32()).collect();
        let mut d_x = GpuBuf::alloc_bf16(n_orig * d_in).unwrap();
        d_x.copy_from_bf16(&x_bf16).unwrap();

        let mut sk_cpu = IncrementalSubspaceSketch::new(d_in, 8, 16, 16, 2026);
        let mut sk_gpu = IncrementalSubspaceSketch::new(d_in, 8, 16, 16, 2026);
        sk_cpu.update(&x_f32, n_orig).unwrap();
        unsafe { sk_gpu.update_gpu_bf16(&dev, &mut scratch, d_x.as_bf16_ptr(), n_orig).unwrap() };
        let (u_cpu, s_cpu, r_cpu) = sk_cpu.finalize_with_singular_values().unwrap();
        let (u_gpu, s_gpu, r_gpu) = sk_gpu.finalize_with_singular_values_gpu(&dev, &mut scratch).unwrap();
        assert_eq!(r_cpu, r_gpu);
        for i in 0..u_cpu.len() {
            assert!((u_cpu[i] - u_gpu[i]).abs() < 1e-4, "exact-svd diff at {i}: {} vs {}", u_cpu[i], u_gpu[i]);
        }
        for i in 0..s_cpu.len() {
            assert!((s_cpu[i] - s_gpu[i]).abs() / s_cpu[i].max(1e-6) < 1e-4);
        }

        // 2) Random projection + multi-compress GPU vs CPU subspace match
        let d_in2 = 128usize;
        let n_tok2 = 256usize;
        let max_tok2 = 128usize;
        let r0_2 = 8usize;
        let ov2 = 8usize;
        let basis_raw: Vec<f64> = (0..d_in2 * r0_2).map(|_| rng.next_normal_f64()).collect();
        let (basis, _) = qr_reduced_f64(&basis_raw, d_in2, r0_2).unwrap();

        let mut sk2_cpu = IncrementalSubspaceSketch::new(d_in2, r0_2, ov2, max_tok2, 777);
        let mut sk2_gpu = IncrementalSubspaceSketch::new(d_in2, r0_2, ov2, max_tok2, 777);
        let mut d_x2 = GpuBuf::alloc_bf16(n_tok2 * d_in2).unwrap();

        for _step in 0..4 {
            let mut batch_bf16 = vec![Bf16::ZERO; n_tok2 * d_in2];
            for row in 0..n_tok2 {
                let coeffs: Vec<f64> = (0..r0_2).map(|j| rng.next_normal_f64() * (10.0 - j as f64)).collect();
                for col in 0..d_in2 {
                    let mut val = rng.next_normal_f64() * 1e-3;
                    for j in 0..r0_2 {
                        val += basis[col * r0_2 + j] * coeffs[j];
                    }
                    batch_bf16[row * d_in2 + col] = Bf16::from_f32(val as f32);
                }
            }
            let batch_f32: Vec<f32> = batch_bf16.iter().map(|v| v.to_f32()).collect();
            d_x2.copy_from_bf16(&batch_bf16).unwrap();
            sk2_cpu.update(&batch_f32, n_tok2).unwrap();
            unsafe { sk2_gpu.update_gpu_bf16(&dev, &mut scratch, d_x2.as_bf16_ptr(), n_tok2).unwrap() };
        }
        let (u2_cpu, _, r2_cpu) = sk2_cpu.finalize_with_singular_values().unwrap();
        let (u2_gpu, _, r2_gpu) = sk2_gpu.finalize_with_singular_values_gpu(&dev, &mut scratch).unwrap();
        assert_eq!(r2_cpu, r0_2);
        assert_eq!(r2_gpu, r0_2);

        // Check orthonormality ||U^T U - I|| and subspace overlap ||U_cpu^T U_gpu||_F^2 / r0
        let mut max_orth_err = 0.0f64;
        let mut overlap_sq = 0.0f64;
        for i in 0..r0_2 {
            for j in 0..r0_2 {
                let dot_orth: f64 = (0..d_in2)
                    .map(|d| (u2_gpu[d * r0_2 + i] as f64) * (u2_gpu[d * r0_2 + j] as f64))
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                max_orth_err = max_orth_err.max((dot_orth - target).abs());

                let dot_ov: f64 = (0..d_in2)
                    .map(|d| (u2_cpu[d * r0_2 + i] as f64) * (u2_gpu[d * r0_2 + j] as f64))
                    .sum();
                overlap_sq += dot_ov * dot_ov;
            }
        }
        let overlap = (overlap_sq / (r0_2 as f64)).sqrt();
        assert!(max_orth_err < 1e-5, "GPU U0 orth_err={max_orth_err}");
        assert!(overlap > 0.9999, "GPU vs CPU U0 subspace overlap={overlap}");
    }

    #[test]
    fn test_batch_compress_sketches_gpu_matches_single() {
        use crate::bf16::Bf16;
        let dev = CudaDevice::init(0).expect("cuda init");
        let mut scratch = CanaryGpuScratch::new();
        let mut rng = SplitMix64::new(303);
        let d_in = 128usize;
        let n_tok = 96usize;
        let r0 = 12usize;
        let max_tok = 48usize;

        let mut single_sk = IncrementalSubspaceSketch::new(d_in, r0, 12, max_tok, 9001);
        let mut batch_sk_a = IncrementalSubspaceSketch::new(d_in, r0, 12, max_tok, 9001);
        let mut batch_sk_b = IncrementalSubspaceSketch::new(d_in, r0, 12, max_tok, 9002);

        for _ in 0..4 {
            let x_bf16: Vec<Bf16> = (0..n_tok * d_in)
                .map(|_| Bf16::from_f32(rng.next_normal_f32()))
                .collect();
            let mut d_x = GpuBuf::alloc_bf16(n_tok * d_in).unwrap();
            d_x.copy_from_bf16(&x_bf16).unwrap();

            unsafe {
                single_sk.update_gpu_bf16(&dev, &mut scratch, d_x.as_bf16_ptr(), n_tok).unwrap();
                batch_sk_a.update_gpu_bf16_deferred(&dev, &mut scratch, d_x.as_bf16_ptr(), n_tok).unwrap();
                batch_sk_b.update_gpu_bf16_deferred(&dev, &mut scratch, d_x.as_bf16_ptr(), n_tok).unwrap();
            }
            let mut refs = [&mut batch_sk_a, &mut batch_sk_b];
            batch_compress_sketches_gpu(&dev, &mut scratch, &mut refs, false).unwrap();
        }
        let mut refs = [&mut batch_sk_a, &mut batch_sk_b];
        batch_compress_sketches_gpu(&dev, &mut scratch, &mut refs, true).unwrap();

        let (u_s, s_s, r_s) = single_sk.finalize_with_singular_values_gpu(&dev, &mut scratch).unwrap();
        let (u_b, s_b, r_b) = batch_sk_a.finalize_with_singular_values_gpu(&dev, &mut scratch).unwrap();
        assert_eq!(r_s, r_b);
        assert_eq!(s_s.len(), s_b.len());
        let max_s_diff: f32 = s_s.iter().zip(s_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let max_u_diff: f32 = u_s.iter().zip(u_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_s_diff < 1e-4, "batch singular diff={max_s_diff}");
        assert!(max_u_diff < 1e-4, "batch U0 diff={max_u_diff}");
    }

    #[test]
    fn test_fill_gaussian_sketch_seed_zero_no_collision() {
        let dev = CudaDevice::init(0).expect("cuda init");
        let n = 1024usize;
        let mut d_q = GpuBuf::alloc_f32(n).unwrap();
        unsafe {
            dev.fill_gaussian_sketch_f32_raw(d_q.as_f32_mut_ptr(), n as i64, 0, 1.0)
                .unwrap();
        }
        let host = d_q.copy_to_f32(n).unwrap();
        assert!(host.iter().all(|v| v.is_finite()));
        // Before L3 fix, seed=0 made pair p second word == pair p+1 first word (skewed box-muller)
        assert!((host[1] - host[2]).abs() > 1e-6, "collision at seed=0: {}, {}", host[1], host[2]);
        let mean: f64 = host.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
        let var: f64 = host.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / (n as f64);
        assert!(mean.abs() < 0.15, "gaussian mean={mean}");
        assert!((var - 1.0).abs() < 0.2, "gaussian var={var}");
    }

    #[test]
    #[ignore]
    fn bench_m7_canary_u0_896x1152_gpu_scale() {
        use std::time::Instant;
        use crate::bf16::Bf16;
        let dev = CudaDevice::init(0).expect("cuda init");
        let mut scratch = CanaryGpuScratch::new();
        // Warmup cuBLAS / GPU kernel dispatch before timing
        {
            let w_bf16 = vec![Bf16::from_f32(1.0); 256 * 128];
            let mut d_w = GpuBuf::alloc_bf16(256 * 128).unwrap();
            d_w.copy_from_bf16(&w_bf16).unwrap();
            let mut w_sk = IncrementalSubspaceSketch::new(128, 16, 16, 256, 1);
            unsafe { w_sk.update_gpu_bf16(&dev, &mut scratch, d_w.as_bf16_ptr(), 256).unwrap() };
            let _ = w_sk.finalize_with_singular_values_gpu(&dev, &mut scratch).unwrap();
            dev.sync().unwrap();
        }
        let n_tok = 4032usize;
        let max_tok = 2048usize;
        let r0 = 64usize;
        let oversample = 16usize;
        let n_samples = 4usize;

        let mut bench_dim = |d_in: usize| -> (f64, f64) {
            let mut rng = SplitMix64::new(42 + d_in as u64);
            let x_bf16: Vec<Bf16> = (0..n_tok * d_in)
                .map(|_| Bf16::from_f32(rng.next_normal_f32()))
                .collect();
            let mut d_x = GpuBuf::alloc_bf16(n_tok * d_in).unwrap();
            d_x.copy_from_bf16(&x_bf16).unwrap();
            let mut sk = IncrementalSubspaceSketch::new(d_in, r0, oversample, max_tok, 2026);
            dev.sync().unwrap();
            let t_upd = Instant::now();
            for _ in 0..n_samples {
                unsafe { sk.update_gpu_bf16(&dev, &mut scratch, d_x.as_bf16_ptr(), n_tok).unwrap() };
            }
            dev.sync().unwrap();
            let upd_ms = t_upd.elapsed().as_secs_f64() * 1000.0;
            let t_fin = Instant::now();
            let (_u0, _s0, r_act) = sk.finalize_with_singular_values_gpu(&dev, &mut scratch).unwrap();
            dev.sync().unwrap();
            let fin_ms = t_fin.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(r_act, r0);
            (upd_ms, fin_ms)
        };

        let (upd_2048, fin_2048) = bench_dim(2048);
        let (upd_8192, fin_8192) = bench_dim(8192);
        let one_bucket_s = (84.0 * (upd_2048 + fin_2048) + 28.0 * (upd_8192 + fin_8192)) / 1000.0;
        let three_bucket_s = 3.0 * one_bucket_s;
        println!(
            "[M7_GPU_BENCH 896x1152 L={n_tok} n_samples={n_samples} r0={r0}] d_in=2048: upd={upd_2048:.2}ms fin={fin_2048:.2}ms | d_in=8192: upd={upd_8192:.2}ms fin={fin_8192:.2}ms | est_1_bucket_112L={one_bucket_s:.2}s est_3_buckets={three_bucket_s:.2}s"
        );
    }

    #[test]
    fn test_combine_u0_batch_gpu_matches_cpu() {
        let dev = CudaDevice::init(0).expect("cuda init");
        let mut rng = SplitMix64::new(808);
        let r0 = 16usize;

        let make_basis = |rng: &mut SplitMix64, d_in: usize, cols: usize, decay: f64| -> (Vec<f32>, Vec<f32>) {
            let raw: Vec<f64> = (0..d_in * cols).map(|_| rng.next_normal_f64()).collect();
            let (q, _) = qr_reduced_f64(&raw, d_in, cols).unwrap();
            let q_f32: Vec<f32> = q.into_iter().map(|v| v as f32).collect();
            let s_f32: Vec<f32> = (0..cols).map(|k| ((cols - k) as f64 * decay + 0.5) as f32).collect();
            (q_f32, s_f32)
        };

        let mut u0_by_bucket: BTreeMap<String, BTreeMap<String, U0Tensor>> = BTreeMap::new();
        let mut s0_by_bucket: BTreeMap<String, BTreeMap<String, Vec<f32>>> = BTreeMap::new();
        for (b_idx, b_name) in ["high", "mid", "low"].iter().enumerate() {
            let mut u_map = BTreeMap::new();
            let mut s_map = BTreeMap::new();
            let (uq, sq) = make_basis(&mut rng, 128, 16, 1.0 + b_idx as f64);
            // Shared SelfQ/K/V deduplication case
            for l in ["block0.self_attn.q_proj", "block0.self_attn.k_proj", "block0.self_attn.v_proj"] {
                u_map.insert(l.to_string(), U0Tensor { data: uq.clone(), d_in: 128, r: 16 });
                s_map.insert(l.to_string(), sq.clone());
            }
            // Independent larger dimension layer (like MLP fc2 / dim=512)
            let (um, sm) = make_basis(&mut rng, 512, 16, 0.8 + 0.3 * b_idx as f64);
            u_map.insert("block0.mlp.layer2".to_string(), U0Tensor { data: um, d_in: 512, r: 16 });
            s_map.insert("block0.mlp.layer2".to_string(), sm);

            u0_by_bucket.insert((*b_name).to_string(), u_map);
            s0_by_bucket.insert((*b_name).to_string(), s_map);
        }

        let cache = CanaryNullSpaceCache {
            algo_version: CANARY_CACHE_ALGO_VERSION.to_string(),
            r0,
            model_fingerprint: "test".to_string(),
            canary_hash: "test".to_string(),
            extract_seed: 1,
            u0_max_tokens: 128,
            u0_by_bucket,
            s0_by_bucket,
            base_velocities: BTreeMap::new(),
        };

        let mut weights = BTreeMap::new();
        weights.insert("high".to_string(), 1.2);
        weights.insert("mid".to_string(), 1.0);
        weights.insert("low".to_string(), 0.4);

        let names: Vec<String> = [
            "block0.self_attn.q_proj",
            "block0.self_attn.k_proj",
            "block0.self_attn.v_proj",
            "block0.mlp.layer2",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();

        let gpu_map = cache.combine_u0_batch_gpu(&dev, &names, Some(&weights), Some(r0)).unwrap();
        assert_eq!(gpu_map.len(), names.len());
        // Shared inputs must produce identical vectors for SelfK/V vs SelfQ
        assert_eq!(gpu_map["block0.self_attn.q_proj"].data, gpu_map["block0.self_attn.k_proj"].data);
        assert_eq!(gpu_map["block0.self_attn.q_proj"].data, gpu_map["block0.self_attn.v_proj"].data);

        for name in &names {
            let cpu = cache.get_combined_u0(name, Some(&weights), Some(r0)).unwrap().unwrap();
            let gpu = &gpu_map[name];
            assert_eq!(gpu.d_in, cpu.d_in);
            assert_eq!(gpu.r, cpu.r);
            let d = cpu.d_in;
            let r = cpu.r;

            // Check orthonormality ||U^T U - I||_F
            let mut utu_err = 0.0f64;
            for i in 0..r {
                for j in 0..r {
                    let mut dot = 0.0f64;
                    for row in 0..d {
                        dot += (gpu.data[row * r + i] as f64) * (gpu.data[row * r + j] as f64);
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    utu_err += (dot - target) * (dot - target);
                }
            }
            utu_err = utu_err.sqrt();
            assert!(utu_err < 1e-6, "{name}: gpu orthonormality err={utu_err}");

            // Check subspace projector alignment: ||U_gpu^T U_cpu||_F^2 / r == 1.0 (invariant to sign/ties)
            let mut proj_sq = 0.0f64;
            for i in 0..r {
                for j in 0..r {
                    let mut dot = 0.0f64;
                    for row in 0..d {
                        dot += (gpu.data[row * r + i] as f64) * (cpu.data[row * r + j] as f64);
                    }
                    proj_sq += dot * dot;
                }
            }
            let diff = ((2.0 * (r as f64) - 2.0 * proj_sq).max(0.0).sqrt()) / (r as f64).sqrt();
            assert!(diff < 1e-4, "{name}: gpu vs cpu subspace projector diff={diff}");
        }
    }

    #[test]
    fn test_combine_u0_batch_gpu_ill_conditioned_matches_cpu() {
        let dev = CudaDevice::init(0).expect("cuda init");
        let d_in = 32usize;
        let r0 = 2usize;

        // Column 0 along e0 (sigma_1 = 1.0), Column 1 along e1 (sigma_2 = 1e-4)
        let mut u_data = vec![0.0f32; d_in * 2];
        u_data[0] = 1.0;
        u_data[1 * 2 + 1] = 1.0;

        let mut cache = CanaryNullSpaceCache {
            algo_version: CANARY_CACHE_ALGO_VERSION.to_string(),
            r0: 2,
            model_fingerprint: "test".to_string(),
            canary_hash: "test".to_string(),
            extract_seed: 0,
            u0_max_tokens: 0,
            u0_by_bucket: BTreeMap::new(),
            s0_by_bucket: BTreeMap::new(),
            base_velocities: BTreeMap::new(),
        };
        let mut u_map = BTreeMap::new();
        u_map.insert(
            "block0.mlp.layer1".to_string(),
            U0Tensor {
                data: u_data,
                d_in,
                r: 2,
            },
        );
        let mut s_map = BTreeMap::new();
        s_map.insert("block0.mlp.layer1".to_string(), vec![1.0f32, 1e-4f32]);
        cache.u0_by_bucket.insert("high".to_string(), u_map);
        cache.s0_by_bucket.insert("high".to_string(), s_map);

        let mut weights = BTreeMap::new();
        weights.insert("high".to_string(), 1.0);
        let names = vec!["block0.mlp.layer1".to_string()];

        let cpu = cache
            .get_combined_u0("block0.mlp.layer1", Some(&weights), Some(r0))
            .unwrap()
            .unwrap();
        let gpu_map = cache
            .combine_u0_batch_gpu(&dev, &names, Some(&weights), Some(r0))
            .unwrap();
        let gpu = &gpu_map["block0.mlp.layer1"];
        assert_eq!((gpu.d_in, gpu.r), (cpu.d_in, cpu.r));

        let mut proj_sq = 0.0f64;
        for i in 0..r0 {
            for j in 0..r0 {
                let mut dot = 0.0f64;
                for row in 0..d_in {
                    dot += (gpu.data[row * r0 + i] as f64) * (cpu.data[row * r0 + j] as f64);
                }
                proj_sq += dot * dot;
            }
        }
        let diff = ((2.0 * (r0 as f64) - 2.0 * proj_sq).max(0.0).sqrt()) / (r0 as f64).sqrt();
        assert!(diff < 1e-5, "ill-conditioned sigma_2=1e-4 subspace diff={diff}");
    }
}
