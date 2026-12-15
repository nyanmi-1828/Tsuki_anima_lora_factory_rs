//! Pure Rust + CUDA Wan2.1 / Qwen-Image VAE 3D Causal Conv Encoder (`T = 1` still image fast path).

use std::path::Path;

use crate::bf16::Bf16;
use crate::cuda_ffi::CudaDevice;
use crate::safetensors::{DType, SafetensorsFile};
use crate::vram::GpuBuf;

pub const VAE_Z_CHANNELS: usize = 16;

struct Conv3x3Weights {
    weight: GpuBuf, // [c_out, 9 * c_in] BF16 (row-major)
    bias: GpuBuf,   // [c_out] BF16
    c_in: usize,
    c_out: usize,
}

struct Conv1x1Weights {
    weight: GpuBuf, // [c_out, c_in] BF16
    bias: GpuBuf,   // [c_out] BF16
    c_in: usize,
    c_out: usize,
}

struct ResBlockWeights {
    gamma1: GpuBuf,
    conv1: Conv3x3Weights,
    gamma2: GpuBuf,
    conv2: Conv3x3Weights,
    shortcut: Option<Conv1x1Weights>,
}

struct AttnBlockWeights {
    norm_gamma: GpuBuf,
    to_qkv: Conv1x1Weights,
    proj: Conv1x1Weights,
    dim: usize,
}

enum DownLayer {
    Res(ResBlockWeights),
    Down(Conv3x3Weights),
}

pub struct WanVaeEncoder {
    init_conv: Conv3x3Weights,
    downsamples: Vec<DownLayer>,
    mid0: ResBlockWeights,
    mid_attn: AttnBlockWeights,
    mid2: ResBlockWeights,
    head_gamma: GpuBuf,
    head_conv: Conv3x3Weights,
    quant_conv1: Conv1x1Weights,
}

/// Rearrange `[c_out, c_in, 3, 3, 3]` (extracting causal temporal slice `kt = 2` for `T = 1`)
/// into `[c_out, 9 * c_in]` with input layout `(kh * 3 + kw) * c_in + ic` matching `k_im2col_nhwc_bf16`.
pub fn pack_conv3x3_weights(
    raw: &[Bf16],
    c_out: usize,
    c_in: usize,
    temporal_slices: usize,
) -> Result<Vec<Bf16>, String> {
    let expected = c_out * c_in * temporal_slices * 9;
    if raw.len() != expected {
        return Err(format!(
            "pack_conv3x3_weights length mismatch: got {}, expected {expected} ({c_out}x{c_in}x{temporal_slices}x3x3)",
            raw.len()
        ));
    }
    let kt = if temporal_slices == 1 {
        0usize
    } else if temporal_slices == 3 {
        // For T=1 causal left-zero-pad (2 zero frames + 1 live frame), only kt = 2 touches the live frame.
        2usize
    } else {
        return Err(format!("Unsupported temporal kernel size {temporal_slices}"));
    };

    let k_cols = 9 * c_in;
    let mut packed = vec![Bf16::ZERO; c_out * k_cols];
    for o in 0..c_out {
        for ic in 0..c_in {
            let src_base = ((o * c_in + ic) * temporal_slices + kt) * 9;
            for kh in 0..3usize {
                for kw in 0..3usize {
                    let kk = kh * 3 + kw;
                    packed[o * k_cols + kk * c_in + ic] = raw[src_base + kk];
                }
            }
        }
    }
    Ok(packed)
}

fn upload_bf16_vec(vals: &[Bf16]) -> Result<GpuBuf, String> {
    let mut buf = GpuBuf::alloc_bf16(vals.len())?;
    buf.copy_from_bf16(vals)?;
    Ok(buf)
}

fn upload_bf16_tensor_bytes(st: &SafetensorsFile, key: &str) -> Result<GpuBuf, String> {
    let bytes = st.read_as_bf16_bytes(key, false)?;
    let mut buf = GpuBuf::alloc(bytes.len())?;
    buf.copy_from_slice_u8(&bytes)?;
    Ok(buf)
}

fn load_gamma(st: &SafetensorsFile, key: &str, expected_dim: usize) -> Result<GpuBuf, String> {
    let meta = st
        .tensor(key)
        .ok_or_else(|| format!("VAE missing gamma {key:?}"))?;
    let shape_ok = meta.shape.first() == Some(&expected_dim)
        && meta.shape[1..].iter().all(|&d| d == 1);
    if !shape_ok {
        return Err(format!(
            "VAE gamma {key:?} shape mismatch: got {:?}, expected [{expected_dim}, (1..)]",
            meta.shape
        ));
    }
    upload_bf16_tensor_bytes(st, key)
}

fn load_conv3x3(st: &SafetensorsFile, w_key: &str, b_key: &str) -> Result<Conv3x3Weights, String> {
    let meta = st
        .tensor(w_key)
        .ok_or_else(|| format!("VAE missing weight {w_key:?}"))?;
    let (c_out, c_in, kt) = match meta.shape.as_slice() {
        [co, ci, kt, 3, 3] => (*co, *ci, *kt),
        [co, ci, 3, 3] => (*co, *ci, 1usize),
        other => {
            return Err(format!(
                "VAE conv3x3 {w_key:?} unexpected shape {other:?}"
            ));
        }
    };
    if c_out == 0 || c_in == 0 {
        return Err(format!("VAE conv3x3 {w_key:?} has zero channels ({c_out}x{c_in})"));
    }
    if !matches!(meta.dtype, DType::BF16 | DType::F16 | DType::F32 | DType::F64) {
        return Err(format!(
            "VAE conv3x3 {w_key:?} unsupported dtype {:?}",
            meta.dtype
        ));
    }
    let bias_meta = st
        .tensor(b_key)
        .ok_or_else(|| format!("VAE missing bias {b_key:?}"))?;
    if bias_meta.shape.as_slice() != [c_out] {
        return Err(format!(
            "VAE bias {b_key:?} shape {:?} != [{c_out}]",
            bias_meta.shape
        ));
    }
    let raw = st.read_as_bf16(w_key)?;
    let packed = pack_conv3x3_weights(&raw, c_out, c_in, kt)?;
    Ok(Conv3x3Weights {
        weight: upload_bf16_vec(&packed)?,
        bias: upload_bf16_tensor_bytes(st, b_key)?,
        c_in,
        c_out,
    })
}

fn load_conv1x1(st: &SafetensorsFile, w_key: &str, b_key: &str) -> Result<Conv1x1Weights, String> {
    let meta = st
        .tensor(w_key)
        .ok_or_else(|| format!("VAE missing 1x1 weight {w_key:?}"))?;
    let (c_out, c_in) = match meta.shape.as_slice() {
        [co, ci, 1, 1, 1] | [co, ci, 1, 1] | [co, ci] => (*co, *ci),
        other => {
            return Err(format!(
                "VAE conv1x1 {w_key:?} unexpected shape {other:?}"
            ));
        }
    };
    if c_out == 0 || c_in == 0 {
        return Err(format!("VAE conv1x1 {w_key:?} has zero channels ({c_out}x{c_in})"));
    }
    let bias_meta = st
        .tensor(b_key)
        .ok_or_else(|| format!("VAE missing 1x1 bias {b_key:?}"))?;
    if bias_meta.shape.as_slice() != [c_out] {
        return Err(format!(
            "VAE bias {b_key:?} shape {:?} != [{c_out}]",
            bias_meta.shape
        ));
    }
    Ok(Conv1x1Weights {
        weight: upload_bf16_tensor_bytes(st, w_key)?,
        bias: upload_bf16_tensor_bytes(st, b_key)?,
        c_in,
        c_out,
    })
}

fn load_resblock(st: &SafetensorsFile, prefix: &str) -> Result<ResBlockWeights, String> {
    let conv1 = load_conv3x3(
        st,
        &format!("{prefix}.residual.2.weight"),
        &format!("{prefix}.residual.2.bias"),
    )?;
    let conv2 = load_conv3x3(
        st,
        &format!("{prefix}.residual.6.weight"),
        &format!("{prefix}.residual.6.bias"),
    )?;
    if conv2.c_in != conv1.c_out {
        return Err(format!(
            "VAE resblock {prefix} channel mismatch: conv1.c_out={} != conv2.c_in={}",
            conv1.c_out, conv2.c_in
        ));
    }
    let gamma1 = load_gamma(st, &format!("{prefix}.residual.0.gamma"), conv1.c_in)?;
    let gamma2 = load_gamma(st, &format!("{prefix}.residual.3.gamma"), conv1.c_out)?;
    let sc_w_key = format!("{prefix}.shortcut.weight");
    let shortcut = if st.tensor(&sc_w_key).is_some() {
        let sc = load_conv1x1(st, &sc_w_key, &format!("{prefix}.shortcut.bias"))?;
        if sc.c_in != conv1.c_in || sc.c_out != conv2.c_out {
            return Err(format!(
                "VAE resblock {prefix} shortcut mismatch: ({}->{}) vs ({}->{})",
                sc.c_in, sc.c_out, conv1.c_in, conv2.c_out
            ));
        }
        Some(sc)
    } else {
        if conv1.c_in != conv2.c_out {
            return Err(format!(
                "VAE resblock {prefix} without shortcut has c_in={} != c_out={}",
                conv1.c_in, conv2.c_out
            ));
        }
        None
    };
    Ok(ResBlockWeights {
        gamma1,
        conv1,
        gamma2,
        conv2,
        shortcut,
    })
}

fn conv1x1_nhwc(
    dev: &CudaDevice,
    x: &GpuBuf,
    rows: usize,
    w: &Conv1x1Weights,
    out: &mut GpuBuf,
) -> Result<(), String> {
    unsafe {
        dev.gemm_bf16_raw(
            rows as i32,
            w.c_out as i32,
            w.c_in as i32,
            x.as_bf16_ptr(),
            false,
            w.weight.as_bf16_ptr(),
            true,
            out.as_bf16_mut_ptr(),
            1.0,
            0.0,
        )?;
        dev.add_bias_bf16_raw(
            out.as_bf16_mut_ptr(),
            w.bias.as_bf16_ptr(),
            rows as i32,
            w.c_out as i32,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn conv3x3_nhwc(
    dev: &CudaDevice,
    x: &GpuBuf,
    h_in: usize,
    w_in: usize,
    w: &Conv3x3Weights,
    stride: usize,
    pad: usize,
    out: &mut GpuBuf,
    col_scratch: &mut GpuBuf,
) -> Result<(usize, usize), String> {
    let h_out = if stride == 2 { h_in / 2 } else { h_in };
    let w_out = if stride == 2 { w_in / 2 } else { w_in };
    let k_dim = 9 * w.c_in;

    let y_chunk = 64usize;
    let needed_col = y_chunk.min(h_out) * w_out * k_dim * std::mem::size_of::<Bf16>();
    if col_scratch.len_bytes() < needed_col {
        *col_scratch = GpuBuf::alloc(needed_col)?;
    }

    let mut y0 = 0usize;
    while y0 < h_out {
        let cur_y = (h_out - y0).min(y_chunk);
        let rows = cur_y * w_out;
        let out_off = y0 * w_out * w.c_out;
        unsafe {
            dev.im2col_nhwc_bf16_raw(
                x.as_bf16_ptr(),
                col_scratch.as_bf16_mut_ptr(),
                h_in as i32,
                w_in as i32,
                w.c_in as i32,
                h_out as i32,
                w_out as i32,
                y0 as i32,
                cur_y as i32,
                stride as i32,
                pad as i32,
                pad as i32,
            )?;
            let out_ptr = out.as_bf16_mut_ptr().add(out_off);
            dev.gemm_bf16_raw(
                rows as i32,
                w.c_out as i32,
                k_dim as i32,
                col_scratch.as_bf16_ptr(),
                false,
                w.weight.as_bf16_ptr(),
                true,
                out_ptr,
                1.0,
                0.0,
            )?;
            dev.add_bias_bf16_raw(out_ptr, w.bias.as_bf16_ptr(), rows as i32, w.c_out as i32)?;
        }
        y0 += cur_y;
    }

    Ok((h_out, w_out))
}

fn resblock_nhwc(
    dev: &CudaDevice,
    x: &GpuBuf,
    h: usize,
    w_px: usize,
    blk: &ResBlockWeights,
    col_scratch: &mut GpuBuf,
) -> Result<GpuBuf, String> {
    let hw = h * w_px;
    let c_in = blk.conv1.c_in;
    let c_out = blk.conv2.c_out;

    let mut norm1 = GpuBuf::alloc_bf16(hw * c_in)?;
    unsafe {
        dev.vae_rmsnorm_bf16_raw(
            x.as_bf16_ptr(),
            blk.gamma1.as_bf16_ptr(),
            norm1.as_bf16_mut_ptr(),
            hw as i32,
            c_in as i32,
            true,
        )?;
    }

    let mut h1 = GpuBuf::alloc_bf16(hw * c_out)?;
    conv3x3_nhwc(dev, &norm1, h, w_px, &blk.conv1, 1, 1, &mut h1, col_scratch)?;
    drop(norm1);

    let mut norm2 = GpuBuf::alloc_bf16(hw * c_out)?;
    unsafe {
        dev.vae_rmsnorm_bf16_raw(
            h1.as_bf16_ptr(),
            blk.gamma2.as_bf16_ptr(),
            norm2.as_bf16_mut_ptr(),
            hw as i32,
            c_out as i32,
            true,
        )?;
    }
    drop(h1);

    let mut res = GpuBuf::alloc_bf16(hw * c_out)?;
    conv3x3_nhwc(dev, &norm2, h, w_px, &blk.conv2, 1, 1, &mut res, col_scratch)?;
    drop(norm2);

    if let Some(sc) = &blk.shortcut {
        let mut sc_out = GpuBuf::alloc_bf16(hw * c_out)?;
        conv1x1_nhwc(dev, x, hw, sc, &mut sc_out)?;
        unsafe {
            dev.add_inplace_bf16_raw(res.as_bf16_mut_ptr(), sc_out.as_bf16_ptr(), hw * c_out)?;
        }
    } else {
        unsafe {
            dev.add_inplace_bf16_raw(res.as_bf16_mut_ptr(), x.as_bf16_ptr(), hw * c_out)?;
        }
    }
    Ok(res)
}

fn attention_block_nhwc(
    dev: &CudaDevice,
    x: &mut GpuBuf,
    h: usize,
    w_px: usize,
    attn: &AttnBlockWeights,
) -> Result<(), String> {
    let hw = h * w_px;
    let dim = attn.dim;

    let mut normed = GpuBuf::alloc_bf16(hw * dim)?;
    unsafe {
        dev.vae_rmsnorm_bf16_raw(
            x.as_bf16_ptr(),
            attn.norm_gamma.as_bf16_ptr(),
            normed.as_bf16_mut_ptr(),
            hw as i32,
            dim as i32,
            false,
        )?;
    }

    let mut qkv = GpuBuf::alloc_bf16(hw * dim * 3)?;
    conv1x1_nhwc(dev, &normed, hw, &attn.to_qkv, &mut qkv)?;
    drop(normed);

    let mut q = GpuBuf::alloc_bf16(hw * dim)?;
    let mut k = GpuBuf::alloc_bf16(hw * dim)?;
    let mut v = GpuBuf::alloc_bf16(hw * dim)?;
    unsafe {
        dev.split_qkv_bf16_raw(
            qkv.as_bf16_ptr(),
            q.as_bf16_mut_ptr(),
            k.as_bf16_mut_ptr(),
            v.as_bf16_mut_ptr(),
            hw as i32,
            dim as i32,
        )?;
    }
    drop(qkv);

    let q_chunk = 512usize;
    let max_rows = q_chunk.min(hw);
    let mut scores = GpuBuf::alloc_bf16(max_rows * hw)?;
    let mut attn_out = GpuBuf::alloc_bf16(hw * dim)?;
    let scale = 1.0f32 / (dim as f32).sqrt();

    let mut row0 = 0usize;
    while row0 < hw {
        let cur_rows = (hw - row0).min(q_chunk);
        unsafe {
            let q_ptr = q.as_bf16_ptr().add(row0 * dim);
            let out_ptr = attn_out.as_bf16_mut_ptr().add(row0 * dim);
            dev.gemm_bf16_raw(
                cur_rows as i32,
                hw as i32,
                dim as i32,
                q_ptr,
                false,
                k.as_bf16_ptr(),
                true,
                scores.as_bf16_mut_ptr(),
                scale,
                0.0,
            )?;
            dev.softmax_rows_bf16_raw(scores.as_bf16_mut_ptr(), cur_rows as i32, hw as i32)?;
            dev.gemm_bf16_raw(
                cur_rows as i32,
                dim as i32,
                hw as i32,
                scores.as_bf16_ptr(),
                false,
                v.as_bf16_ptr(),
                false,
                out_ptr,
                1.0,
                0.0,
            )?;
        }
        row0 += cur_rows;
    }
    drop(scores);
    drop(q);
    drop(k);
    drop(v);

    let mut proj_out = GpuBuf::alloc_bf16(hw * dim)?;
    conv1x1_nhwc(dev, &attn_out, hw, &attn.proj, &mut proj_out)?;
    drop(attn_out);

    unsafe {
        dev.add_inplace_bf16_raw(x.as_bf16_mut_ptr(), proj_out.as_bf16_ptr(), hw * dim)?;
    }
    Ok(())
}

impl WanVaeEncoder {
    pub fn load(_dev: &CudaDevice, path: impl AsRef<Path>) -> Result<Self, String> {
        let st = SafetensorsFile::open(path)?;
        let init_conv = load_conv3x3(&st, "encoder.conv1.weight", "encoder.conv1.bias")?;
        if init_conv.c_in != 3 {
            return Err(format!(
                "VAE init_conv.c_in={} != 3",
                init_conv.c_in
            ));
        }
        let mut cur_c = init_conv.c_out;

        let mut downsamples = Vec::with_capacity(11);
        for idx in 0..=10usize {
            let p = format!("encoder.downsamples.{idx}");
            let res_key = format!("{p}.residual.2.weight");
            if st.tensor(&res_key).is_some() {
                let blk = load_resblock(&st, &p)?;
                if blk.conv1.c_in != cur_c {
                    return Err(format!(
                        "VAE downsamples.{idx} resblock c_in={} != {cur_c}",
                        blk.conv1.c_in
                    ));
                }
                cur_c = blk.conv2.c_out;
                downsamples.push(DownLayer::Res(blk));
            } else {
                let down = load_conv3x3(
                    &st,
                    &format!("{p}.resample.1.weight"),
                    &format!("{p}.resample.1.bias"),
                )?;
                if down.c_in != cur_c {
                    return Err(format!(
                        "VAE downsamples.{idx} downsample c_in={} != {cur_c}",
                        down.c_in
                    ));
                }
                cur_c = down.c_out;
                downsamples.push(DownLayer::Down(down));
            }
        }

        let mid0 = load_resblock(&st, "encoder.middle.0")?;
        if mid0.conv1.c_in != cur_c {
            return Err(format!(
                "VAE mid0 c_in={} != {cur_c}",
                mid0.conv1.c_in
            ));
        }
        cur_c = mid0.conv2.c_out;

        let mid_to_qkv = load_conv1x1(
            &st,
            "encoder.middle.1.to_qkv.weight",
            "encoder.middle.1.to_qkv.bias",
        )?;
        let mid_proj = load_conv1x1(
            &st,
            "encoder.middle.1.proj.weight",
            "encoder.middle.1.proj.bias",
        )?;
        if mid_to_qkv.c_in != cur_c || mid_to_qkv.c_out != 3 * cur_c {
            return Err(format!(
                "VAE mid_attn to_qkv mismatch: ({}->{}) vs ({cur_c}->{})",
                mid_to_qkv.c_in,
                mid_to_qkv.c_out,
                3 * cur_c
            ));
        }
        if mid_proj.c_in != cur_c || mid_proj.c_out != cur_c {
            return Err(format!(
                "VAE mid_attn proj mismatch: ({}->{}) vs ({cur_c}->{cur_c})",
                mid_proj.c_in, mid_proj.c_out
            ));
        }
        let mid_attn_dim = mid_proj.c_out;
        let mid_norm_gamma = load_gamma(&st, "encoder.middle.1.norm.gamma", mid_attn_dim)?;
        let mid_attn = AttnBlockWeights {
            norm_gamma: mid_norm_gamma,
            to_qkv: mid_to_qkv,
            proj: mid_proj,
            dim: mid_attn_dim,
        };
        let mid2 = load_resblock(&st, "encoder.middle.2")?;
        if mid2.conv1.c_in != cur_c {
            return Err(format!(
                "VAE mid2 c_in={} != {cur_c}",
                mid2.conv1.c_in
            ));
        }
        cur_c = mid2.conv2.c_out;

        let head_conv = load_conv3x3(&st, "encoder.head.2.weight", "encoder.head.2.bias")?;
        if head_conv.c_in != cur_c {
            return Err(format!(
                "VAE head_conv c_in={} != {cur_c}",
                head_conv.c_in
            ));
        }
        let head_gamma = load_gamma(&st, "encoder.head.0.gamma", head_conv.c_in)?;
        let quant_conv1 = load_conv1x1(&st, "conv1.weight", "conv1.bias")?;
        if quant_conv1.c_in != head_conv.c_out || quant_conv1.c_out < VAE_Z_CHANNELS {
            return Err(format!(
                "VAE quant_conv1 mismatch: ({}->{}) vs head_out={}, z_channels>={VAE_Z_CHANNELS}",
                quant_conv1.c_in, quant_conv1.c_out, head_conv.c_out
            ));
        }

        Ok(Self {
            init_conv,
            downsamples,
            mid0,
            mid_attn,
            mid2,
            head_gamma,
            head_conv,
            quant_conv1,
        })
    }

    /// Encode an NHWC `[h, w, 3]` `[-1, 1]` BF16 image (`h, w` multiples of 8)
    /// into a normalized NCHW `[16, h/8, w/8]` Wan2.1 latent vector (`Bf16`).
    pub fn encode_nhwc(
        &self,
        dev: &CudaDevice,
        pixels_nhwc: &[Bf16],
        h: usize,
        w: usize,
    ) -> Result<Vec<Bf16>, String> {
        if h % 8 != 0 || w % 8 != 0 || h == 0 || w == 0 {
            return Err(format!(
                "Image dimensions ({w}x{h}) must be positive multiples of 8"
            ));
        }
        if pixels_nhwc.len() != h * w * 3 {
            return Err(format!(
                "pixels_nhwc length {} != {h} * {w} * 3",
                pixels_nhwc.len()
            ));
        }

        let mut d_in = GpuBuf::alloc_bf16(pixels_nhwc.len())?;
        d_in.copy_from_bf16(pixels_nhwc)?;

        let mut col_scratch = GpuBuf::alloc(0)?;
        let mut x = GpuBuf::alloc_bf16(h * w * self.init_conv.c_out)?;
        let (mut cur_h, mut cur_w) =
            conv3x3_nhwc(dev, &d_in, h, w, &self.init_conv, 1, 1, &mut x, &mut col_scratch)?;
        drop(d_in);

        for layer in &self.downsamples {
            match layer {
                DownLayer::Res(blk) => {
                    x = resblock_nhwc(dev, &x, cur_h, cur_w, blk, &mut col_scratch)?;
                }
                DownLayer::Down(down) => {
                    let h_next = cur_h / 2;
                    let w_next = cur_w / 2;
                    let mut next = GpuBuf::alloc_bf16(h_next * w_next * down.c_out)?;
                    let (hn, wn) = conv3x3_nhwc(
                        dev,
                        &x,
                        cur_h,
                        cur_w,
                        down,
                        2,
                        0,
                        &mut next,
                        &mut col_scratch,
                    )?;
                    cur_h = hn;
                    cur_w = wn;
                    x = next;
                }
            }
        }

        x = resblock_nhwc(dev, &x, cur_h, cur_w, &self.mid0, &mut col_scratch)?;
        attention_block_nhwc(dev, &mut x, cur_h, cur_w, &self.mid_attn)?;
        x = resblock_nhwc(dev, &x, cur_h, cur_w, &self.mid2, &mut col_scratch)?;

        let hw_lat = cur_h * cur_w;
        let mut head_norm = GpuBuf::alloc_bf16(hw_lat * self.head_conv.c_in)?;
        unsafe {
            dev.vae_rmsnorm_bf16_raw(
                x.as_bf16_ptr(),
                self.head_gamma.as_bf16_ptr(),
                head_norm.as_bf16_mut_ptr(),
                hw_lat as i32,
                self.head_conv.c_in as i32,
                true,
            )?;
        }
        drop(x);

        let mut head_out = GpuBuf::alloc_bf16(hw_lat * self.head_conv.c_out)?;
        conv3x3_nhwc(
            dev,
            &head_norm,
            cur_h,
            cur_w,
            &self.head_conv,
            1,
            1,
            &mut head_out,
            &mut col_scratch,
        )?;
        drop(head_norm);
        drop(col_scratch);

        let mut moments = GpuBuf::alloc_bf16(hw_lat * self.quant_conv1.c_out)?;
        conv1x1_nhwc(dev, &head_out, hw_lat, &self.quant_conv1, &mut moments)?;
        drop(head_out);

        let mut out_nchw = GpuBuf::alloc_bf16(VAE_Z_CHANNELS * hw_lat)?;
        unsafe {
            dev.wan21_normalize_latent_bf16_raw(
                moments.as_bf16_ptr(),
                out_nchw.as_bf16_mut_ptr(),
                cur_h as i32,
                cur_w as i32,
                self.quant_conv1.c_out as i32,
            )?;
        }
        dev.sync()?;
        out_nchw.copy_to_bf16(VAE_Z_CHANNELS * hw_lat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pack_conv3x3_causal_and_2d() {
        // c_out=1, c_in=2, kt=3: live slice kt=2 has values [10..18] for ic=0 and [20..28] for ic=1
        let mut raw = vec![Bf16::ZERO; 1 * 2 * 3 * 9];
        for kh in 0..3 {
            for kw in 0..3 {
                let kk = kh * 3 + kw;
                raw[(0 * 2 + 0) * 27 + 2 * 9 + kk] = Bf16::from_f32((10 + kk) as f32);
                raw[(0 * 2 + 1) * 27 + 2 * 9 + kk] = Bf16::from_f32((20 + kk) as f32);
            }
        }
        let packed = pack_conv3x3_weights(&raw, 1, 2, 3).unwrap();
        assert_eq!(packed.len(), 18);
        // Layout: [kk=0, ic=0]=10, [kk=0, ic=1]=20, [kk=1, ic=0]=11, [kk=1, ic=1]=21, ...
        assert_eq!(packed[0].to_f32(), 10.0);
        assert_eq!(packed[1].to_f32(), 20.0);
        assert_eq!(packed[2].to_f32(), 11.0);
        assert_eq!(packed[17].to_f32(), 28.0);
    }
}
