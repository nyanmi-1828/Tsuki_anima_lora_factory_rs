use std::collections::BTreeMap;

use crate::cuda_ffi::{check_rc, CudaDevice, ProfileCat, ProfileScope};
use crate::lora::{LoraEvalSpec, LoraOverlay, LoraPair, LoraSet, LoraTargetKind};
use crate::vram::{ArenaScope, ArenaSlice};
use crate::woodbury::WoodburyTargetStats;

use super::{mask_has, DIT_DIM, DIT_MLP_DIM, DIT_MSE_PARTIAL_CAP};

#[cfg(test)]
pub(super) static TEST_LORA_PACKED_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
pub(super) static TEST_LORA_H_CACHE_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
pub(super) static TEST_BASE_QKV_FUSED_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
pub(super) static TEST_LORA_FUSED_BWD_OVERRIDE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

#[inline]
pub(super) fn base_qkv_fused_enabled() -> bool {
    #[cfg(test)]
    match TEST_BASE_QKV_FUSED_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("TSUKI_BASE_QKV_FUSED") {
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    })
}

#[inline]
pub(super) fn lora_packed_enabled() -> bool {
    #[cfg(test)]
    match TEST_LORA_PACKED_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TSUKI_LORA_PACKED")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

#[inline]
pub(super) fn lora_h_cache_enabled() -> bool {
    #[cfg(test)]
    match TEST_LORA_H_CACHE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TSUKI_LORA_H_CACHE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoraFusedBwdMode {
    Off,
    Auto,
    ForceSplit(i32),
}

#[inline]
pub(super) fn lora_fused_bwd_mode() -> LoraFusedBwdMode {
    #[cfg(test)]
    match TEST_LORA_FUSED_BWD_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return LoraFusedBwdMode::Off,
        2 => return LoraFusedBwdMode::ForceSplit(1),
        3 => return LoraFusedBwdMode::ForceSplit(4),
        4 => return LoraFusedBwdMode::Auto,
        _ => {}
    }
    static MODE: std::sync::OnceLock<LoraFusedBwdMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TSUKI_LORA_FUSED_BWD") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" | "cublas" => LoraFusedBwdMode::Off,
            "split1" => LoraFusedBwdMode::ForceSplit(1),
            "split2" => LoraFusedBwdMode::ForceSplit(2),
            "split4" => LoraFusedBwdMode::ForceSplit(4),
            "split8" => LoraFusedBwdMode::ForceSplit(8),
            "split16" => LoraFusedBwdMode::ForceSplit(16),
            _ => LoraFusedBwdMode::Auto,
        },
        Err(_) => match std::env::var("TSUKI_FA2_BWD_MODE")
            .map(|m| m.trim().to_ascii_lowercase())
            .as_deref()
        {
            Ok("det" | "deterministic") => LoraFusedBwdMode::Off,
            _ => LoraFusedBwdMode::Auto,
        },
    })
}

#[inline]
#[allow(dead_code)]
pub(super) fn lora_fused_bwd_enabled() -> bool {
    !matches!(lora_fused_bwd_mode(), LoraFusedBwdMode::Off)
}

/// Computes `grad_up += grad_scale * dy^T @ h` and `dh = dy @ up`, using the 1-pass fused kernel when eligible.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn lora_bwd_grad_up_and_dh_strided(
    dev: &CudaDevice,
    dy: *const u16,
    dy_ld: usize,
    h: *const u16,
    h_ld: usize,
    up: *const u16,
    grad_up: *mut f32,
    dh: *mut u16,
    dh_ld: usize,
    rows: usize,
    out_dim: usize,
    rank: usize,
    grad_scale: f32,
) -> Result<(), String> {
    let mode = lora_fused_bwd_mode();
    let eligible = !matches!(mode, LoraFusedBwdMode::Off)
        && rank == 32
        && rows >= 64
        && (out_dim % 64) == 0
        && out_dim > 0
        && (dy_ld & 7) == 0
        && (h_ld & 7) == 0
        && (dh_ld & 7) == 0
        && ((dy as usize) & 15) == 0
        && ((h as usize) & 15) == 0
        && ((up as usize) & 15) == 0
        && ((dh as usize) & 15) == 0
        && (dh as *const u16) != dy
        && (dh as *const u16) != h
        && (dh as *const u16) != up;
    if eligible {
        let chosen_split = match mode {
            LoraFusedBwdMode::ForceSplit(sp) => sp,
            LoraFusedBwdMode::Auto => {
                match dev.lora_bwd_autotune_query(rows as i32, out_dim as i32)? {
                    Some(sel) => sel,
                    None => {
                        let verbose = dev.profile_is_enabled()
                            || std::env::var_os("TSUKI_LORA_BWD_VERBOSE").is_some();
                        dev.lora_bwd_autotune_select_strided(
                            dy,
                            dy_ld as i64,
                            h,
                            h_ld as i64,
                            up,
                            dh,
                            dh_ld as i64,
                            rows as i32,
                            out_dim as i32,
                            grad_scale,
                            verbose,
                        )?
                    }
                }
            }
            LoraFusedBwdMode::Off => -1,
        };
        if chosen_split > 0 {
            return dev.lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided_raw(
                dy,
                dy_ld as i64,
                h,
                h_ld as i64,
                up,
                grad_up,
                dh,
                dh_ld as i64,
                rows as i32,
                out_dim as i32,
                grad_scale,
                chosen_split,
            );
        }
    }
    dev.gemm_bf16_f32out_strided_raw(
        dy,
        dy_ld as i32,
        h,
        h_ld as i32,
        grad_up,
        rank as i32,
        out_dim as i32,
        rank as i32,
        rows as i32,
        true,
        false,
        grad_scale,
        1.0,
    )?;
    dev.gemm_bf16_strided_raw(
        rows as i32,
        rank as i32,
        out_dim as i32,
        dy,
        dy_ld as i32,
        false,
        up,
        rank as i32,
        false,
        dh,
        dh_ld as i32,
        1.0,
        0.0,
    )
}

/// Computes `grad_up[g] += grad_scale * dy[g]^T @ h[g]` and `dh[g] = dy[g] @ up[g]` for a `K`-way (`2` or `3`) group,
/// launching one grouped CUDA kernel when autotuned & eligible, or falling back per item to cuBLAS.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn lora_bwd_grad_up_and_dh_group_strided<const K: usize>(
    dev: &CudaDevice,
    dy: [*const u16; K],
    dy_ld: usize,
    h: [*const u16; K],
    h_ld: usize,
    up: [*const u16; K],
    grad_up: [*mut f32; K],
    dh: [*mut u16; K],
    dh_ld: usize,
    rows: usize,
    out_dim: usize,
    rank: usize,
    grad_scale: f32,
) -> Result<(), String> {
    let mode = lora_fused_bwd_mode();
    let mut no_alias = true;
    for i in 0..K {
        if ((dy[i] as usize) & 15) != 0
            || ((h[i] as usize) & 15) != 0
            || ((up[i] as usize) & 15) != 0
            || ((dh[i] as usize) & 15) != 0
        {
            no_alias = false;
            break;
        }
        for j in 0..K {
            if (dh[i] as *const u16) == dy[j]
                || (dh[i] as *const u16) == h[j]
                || (dh[i] as *const u16) == up[j]
                || (i != j && dh[i] == dh[j])
            {
                no_alias = false;
                break;
            }
        }
    }
    let eligible = !matches!(mode, LoraFusedBwdMode::Off)
        && K <= 3
        && K > 0
        && rank == 32
        && rows >= 64
        && (out_dim % 64) == 0
        && out_dim > 0
        && (dy_ld & 7) == 0
        && (h_ld & 7) == 0
        && (dh_ld & 7) == 0
        && no_alias;
    if eligible {
        let chosen_split = match mode {
            LoraFusedBwdMode::ForceSplit(sp) => sp,
            LoraFusedBwdMode::Auto => {
                match dev.lora_bwd_group_autotune_query(K as i32, rows as i32, out_dim as i32)? {
                    Some(sel) => sel,
                    None => {
                        let verbose = dev.profile_is_enabled()
                            || std::env::var_os("TSUKI_LORA_BWD_VERBOSE").is_some();
                        dev.lora_bwd_group_autotune_select_strided(
                            &dy,
                            dy_ld as i64,
                            &h,
                            h_ld as i64,
                            &up,
                            &dh,
                            dh_ld as i64,
                            rows as i32,
                            out_dim as i32,
                            grad_scale,
                            verbose,
                        )?
                    }
                }
            }
            LoraFusedBwdMode::Off => -1,
        };
        if chosen_split > 0 {
            return dev.lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw(
                &dy,
                dy_ld as i64,
                &h,
                h_ld as i64,
                &up,
                &grad_up,
                &dh,
                dh_ld as i64,
                rows as i32,
                out_dim as i32,
                grad_scale,
                chosen_split,
            );
        }
    }
    for i in 0..K {
        dev.gemm_bf16_f32out_strided_raw(
            dy[i],
            dy_ld as i32,
            h[i],
            h_ld as i32,
            grad_up[i],
            rank as i32,
            out_dim as i32,
            rank as i32,
            rows as i32,
            true,
            false,
            grad_scale,
            1.0,
        )?;
        dev.gemm_bf16_strided_raw(
            rows as i32,
            rank as i32,
            out_dim as i32,
            dy[i],
            dy_ld as i32,
            false,
            up[i],
            rank as i32,
            false,
            dh[i],
            dh_ld as i32,
            1.0,
            0.0,
        )?;
    }
    Ok(())
}

/// Computes `y_bf16 = x_bf16 @ w_base^T` and adds scaled `outer` + sparse `overlay` adapters when active.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn linear_eval_forward(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    kind: LoraTargetKind,
    x_bf16: *const u16,
    w_base: *const u16,
    spec: LoraEvalSpec<'_>,
    y_bf16: *mut u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    h_cache_out: Option<*mut u16>,
) -> Result<(), String> {
    let outer_pair = spec.outer.and_then(|(ls, s)| {
        if s != 0.0 && mask_has(spec.outer_mask, kind) {
            Some((ls.pair(blk_idx, kind), s, ls.bf16_is_synced(kind)))
        } else {
            None
        }
    });
    let over_scale = spec.overlay_scale_for(blk_idx);
    let over_pair = spec
        .overlay
        .and_then(|(ov, _)| if over_scale != 0.0 { ov.get(blk_idx, kind) } else { None })
        .map(|p| (p, over_scale));

    let outer_active = outer_pair.filter(|(p, _, _)| p.rank > 0);
    let over_active = over_pair.filter(|(p, _)| p.rank > 0);
    if outer_active.is_none() && over_active.is_none() {
        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
        return dev.gemm_bf16_raw(
            rows as i32,
            out_dim as i32,
            in_dim as i32,
            x_bf16,
            false,
            w_base,
            true,
            y_bf16,
            1.0,
            0.0,
        );
    }

    let sub = scope.child()?;
    let need_cast_scratch = outer_active.map(|(_, _, synced)| !synced).unwrap_or(false);
    let _cast_down;
    let _cast_up;
    let (outer_down_ptr, outer_up_ptr) = if let Some((lp, _, synced)) = outer_active {
        if synced {
            _cast_down = None;
            _cast_up = None;
            (lp.down_bf16.as_bf16_ptr(), lp.up_bf16.as_bf16_ptr())
        } else {
            let d_down_bf16 = sub.alloc_bf16(lp.rank * in_dim)?;
            let d_up_bf16 = sub.alloc_bf16(out_dim * lp.rank)?;
            {
                let _prof = ProfileScope::enter(ProfileCat::LoraCast);
                dev.f32_to_bf16_raw(lp.down.as_f32_ptr(), d_down_bf16.as_bf16_mut_ptr(), lp.rank * in_dim)?;
                dev.f32_to_bf16_raw(lp.up.as_f32_ptr(), d_up_bf16.as_bf16_mut_ptr(), out_dim * lp.rank)?;
            }
            let dp = d_down_bf16.as_bf16_ptr();
            let up = d_up_bf16.as_bf16_ptr();
            _cast_down = Some(d_down_bf16);
            _cast_up = Some(d_up_bf16);
            (dp, up)
        }
    } else {
        let _ = need_cast_scratch;
        _cast_down = None;
        _cast_up = None;
        (std::ptr::null(), std::ptr::null())
    };

    // Compute tiny LoRA down projections while x_bf16 is hot in L2, before BaseGemm.
    let mut _d_h_outer_scratch = None;
    let d_h_outer: Option<(*const u16, usize)> = if let Some((lp, _, _)) = outer_active {
        let dst_ptr = if let Some(cache_ptr) = h_cache_out {
            cache_ptr
        } else {
            let buf = sub.alloc_bf16(rows * lp.rank)?;
            let ptr = buf.as_bf16_mut_ptr();
            _d_h_outer_scratch = Some(buf);
            ptr
        };
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            lp.rank as i32,
            in_dim as i32,
            x_bf16,
            false,
            outer_down_ptr,
            true,
            dst_ptr,
            1.0,
            0.0,
        )?;
        Some((dst_ptr as *const u16, lp.rank))
    } else {
        None
    };
    let d_h_over = if let Some((op, _)) = over_active {
        let buf = sub.alloc_bf16(rows * op.rank)?;
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            op.rank as i32,
            in_dim as i32,
            x_bf16,
            false,
            op.down_bf16.as_bf16_ptr(),
            true,
            buf.as_bf16_mut_ptr(),
            1.0,
            0.0,
        )?;
        Some((buf, op.rank, op.up_bf16.as_bf16_ptr()))
    } else {
        None
    };

    {
        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            out_dim as i32,
            in_dim as i32,
            x_bf16,
            false,
            w_base,
            true,
            y_bf16,
            1.0,
            0.0,
        )?;
    }

    // Accumulate LoRA up projections immediately while y_bf16 is hot in L2.
    if let (Some((h_ptr, r)), Some((_, s, _))) = (d_h_outer, outer_active) {
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            out_dim as i32,
            r as i32,
            h_ptr,
            false,
            outer_up_ptr,
            true,
            y_bf16,
            s,
            1.0,
        )?;
    }
    if let (Some((buf, r, up_ptr)), Some((_, s))) = (&d_h_over, over_active) {
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            out_dim as i32,
            *r as i32,
            buf.as_bf16_ptr(),
            false,
            *up_ptr,
            true,
            y_bf16,
            s,
            1.0,
        )?;
    }
    Ok(())
}

/// Fused forward projection for SA `(SelfQ, SelfK, SelfV)` sharing input `x_bf16`:
/// computes packed `h = x @ W_down_qkv^T` in 1 GEMM when all active adapters are packed, else falls back cleanly.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn linear_eval_forward_packed_group<const K: usize>(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    kinds: [LoraTargetKind; K],
    group_mask: u16,
    outer_packed_down: Option<(*const u16, usize)>,
    over_packed_down: Option<(*const u16, usize)>,
    x_bf16: *const u16,
    w_bases: [*const u16; K],
    spec: LoraEvalSpec<'_>,
    y_ptrs: [*mut u16; K],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    h_cache_out: Option<*mut u16>,
    h_cache_singles: [Option<*mut u16>; K],
) -> Result<(), String> {
    let outer_any = spec
        .outer
        .map(|(_, s)| s != 0.0 && (spec.outer_mask & group_mask) != 0)
        .unwrap_or(false);
    let over_scale = spec.overlay_scale_for(blk_idx);
    let over_any = spec
        .overlay
        .map(|(ov, _)| {
            over_scale != 0.0
                && kinds.iter().any(|&k| ov.get(blk_idx, k).is_some())
        })
        .unwrap_or(false);

    let outer_ready = if outer_any {
        match (spec.outer, outer_packed_down) {
            (Some((ls, s)), Some((down_ptr, r)))
                if (spec.outer_mask & group_mask) == group_mask && r > 0 =>
            {
                Some((ls, s, down_ptr, r))
            }
            _ => None,
        }
    } else {
        None
    };
    let over_ready = if over_any {
        match (spec.overlay, over_packed_down) {
            (Some((ov, _)), Some((down_ptr, r))) if r > 0 => Some((ov, over_scale, down_ptr, r)),
            _ => None,
        }
    } else {
        None
    };

    let can_pack = lora_packed_enabled()
        && (!outer_any || outer_ready.is_some())
        && (!over_any || over_ready.is_some());

    if !can_pack || (!outer_any && !over_any) {
        for i in 0..K {
            linear_eval_forward(
                dev,
                scope,
                blk_idx,
                kinds[i],
                x_bf16,
                w_bases[i],
                spec,
                y_ptrs[i],
                rows,
                in_dim,
                out_dim,
                h_cache_singles[i],
            )?;
        }
        return Ok(());
    }

    let sub = scope.child()?;
    let mut _h_outer_scratch = None;
    let h_outer = if let Some((ls, s, down_ptr, r)) = outer_ready {
        let dst_ptr = if let Some(cache_ptr) = h_cache_out {
            cache_ptr
        } else {
            let buf = sub.alloc_bf16(rows * K * r)?;
            let ptr = buf.as_bf16_mut_ptr();
            _h_outer_scratch = Some(buf);
            ptr
        };
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            (K * r) as i32,
            in_dim as i32,
            x_bf16,
            false,
            down_ptr,
            true,
            dst_ptr,
            1.0,
            0.0,
        )?;
        Some((ls, s, dst_ptr as *const u16, r))
    } else {
        None
    };

    let h_over = if let Some((ov, s, down_ptr, r)) = over_ready {
        let buf = sub.alloc_bf16(rows * K * r)?;
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            (K * r) as i32,
            in_dim as i32,
            x_bf16,
            false,
            down_ptr,
            true,
            buf.as_bf16_mut_ptr(),
            1.0,
            0.0,
        )?;
        Some((ov, s, buf, r))
    } else {
        None
    };

    for i in 0..K {
        {
            let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
            dev.gemm_bf16_raw(
                rows as i32,
                out_dim as i32,
                in_dim as i32,
                x_bf16,
                false,
                w_bases[i],
                true,
                y_ptrs[i],
                1.0,
                0.0,
            )?;
        }
        if let Some((ls, s, h_ptr, r)) = h_outer {
            let lp = ls.pair(blk_idx, kinds[i]);
            let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
            dev.gemm_bf16_strided_raw(
                rows as i32,
                out_dim as i32,
                r as i32,
                h_ptr.add(i * r),
                (K * r) as i32,
                false,
                lp.up_bf16.as_bf16_ptr(),
                r as i32,
                true,
                y_ptrs[i],
                out_dim as i32,
                s,
                1.0,
            )?;
        }
        if let Some((ov, s, ref buf, r)) = h_over {
            if let Some(op) = ov.get(blk_idx, kinds[i]) {
                let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    out_dim as i32,
                    r as i32,
                    buf.as_bf16_ptr().add(i * r),
                    (K * r) as i32,
                    false,
                    op.up_bf16.as_bf16_ptr(),
                    r as i32,
                    true,
                    y_ptrs[i],
                    out_dim as i32,
                    s,
                    1.0,
                )?;
            }
        }
    }
    Ok(())
}

/// Accumulates FP32 gradients into `lora.grad_up` and `lora.grad_down`, and optionally computes `dx_bf16`.
/// Note: `linear_lora_backward` reads BF16 inputs directly and computes `dx_bf16` after all reads of
/// `x_bf16` (for `d_h_bf16` and `grad_down`) have already been enqueued, so aliasing
/// `dx_bf16 == Some((x_bf16 as *mut u16, false))` is safe only as long as that GEMM order is preserved.
#[allow(clippy::too_many_arguments)]
unsafe fn linear_lora_backward(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    x_bf16: *const u16,
    w_base: *const u16,
    dy_bf16: *const u16,
    lora: &mut LoraPair,
    use_bf16_cache: bool,
    dx_bf16: Option<(*mut u16, bool)>,
    rows: usize,
    grad_scale: f32,
    cached_h_bf16: Option<*const u16>,
) -> Result<(), String> {
    let sub = scope.child()?;
    let in_dim = lora.in_dim;
    let out_dim = lora.out_dim;
    let rank = lora.rank;

    let _d_h_scratch;
    let h_bf16_ptr = if let Some(ptr) = cached_h_bf16 {
        _d_h_scratch = None;
        ptr
    } else {
        let buf = sub.alloc_bf16(rows * rank)?;
        let ptr = buf.as_bf16_mut_ptr();
        _d_h_scratch = Some(buf);
        ptr as *const u16
    };
    let d_dh_bf16 = sub.alloc_bf16(rows * rank)?;

    let _cast_down;
    let _cast_up;
    let (down_bf16_ptr, up_bf16_ptr) = if use_bf16_cache {
        _cast_down = None;
        _cast_up = None;
        (lora.down_bf16.as_bf16_ptr(), lora.up_bf16.as_bf16_ptr())
    } else {
        let d_down_bf16 = sub.alloc_bf16(rank * in_dim)?;
        let d_up_bf16 = sub.alloc_bf16(out_dim * rank)?;
        {
            let _prof = ProfileScope::enter(ProfileCat::LoraCast);
            dev.f32_to_bf16_raw(lora.down.as_f32_ptr(), d_down_bf16.as_bf16_mut_ptr(), rank * in_dim)?;
            dev.f32_to_bf16_raw(lora.up.as_f32_ptr(), d_up_bf16.as_bf16_mut_ptr(), out_dim * rank)?;
        }
        let dp = d_down_bf16.as_bf16_ptr();
        let up = d_up_bf16.as_bf16_ptr();
        _cast_down = Some(d_down_bf16);
        _cast_up = Some(d_up_bf16);
        (dp, up)
    };

    {
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        if cached_h_bf16.is_none() {
            // h = x @ down^T  [rows, rank]
            dev.gemm_bf16_raw(
                rows as i32,
                rank as i32,
                in_dim as i32,
                x_bf16,
                false,
                down_bf16_ptr,
                true,
                h_bf16_ptr as *mut u16,
                1.0,
                0.0,
            )?;
        }
        // grad_up += grad_scale * dy^T @ h [out_dim, rank] and dH = dy @ up [rows, rank]
        lora_bwd_grad_up_and_dh_strided(
            dev,
            dy_bf16,
            out_dim,
            h_bf16_ptr,
            rank,
            up_bf16_ptr,
            lora.grad_up.as_f32_mut_ptr(),
            d_dh_bf16.as_bf16_mut_ptr(),
            rank,
            rows,
            out_dim,
            rank,
            grad_scale,
        )?;
        // grad_down += grad_scale * dH^T @ x  [rank, in_dim] (FP32 accumulation)
        dev.gemm_bf16_f32out_raw(
            d_dh_bf16.as_bf16_ptr(),
            x_bf16,
            lora.grad_down.as_f32_mut_ptr(),
            rank as i32,
            in_dim as i32,
            rows as i32,
            true,
            false,
            grad_scale,
            1.0,
        )?;
    }

    if let Some((dx_ptr, accum_dx)) = dx_bf16 {
        let beta_bf = if accum_dx { 1.0 } else { 0.0 };
        {
            let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
            dev.gemm_bf16_raw(
                rows as i32,
                in_dim as i32,
                out_dim as i32,
                dy_bf16,
                false,
                w_base,
                false,
                dx_ptr,
                1.0,
                beta_bf,
            )?;
        }
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            in_dim as i32,
            rank as i32,
            d_dh_bf16.as_bf16_ptr(),
            false,
            down_bf16_ptr,
            false,
            dx_ptr,
            1.0,
            1.0,
        )?;
    }
    Ok(())
}

/// Propagates `dx_bf16` backward through frozen `w_base` and any active `LoraEvalSpec` adapters
/// without allocating or accumulating LoRA parameter gradients.
#[allow(clippy::too_many_arguments)]
unsafe fn linear_eval_backward_dx(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    kind: LoraTargetKind,
    w_base: *const u16,
    dy_bf16: *const u16,
    spec: LoraEvalSpec<'_>,
    dx_ptr: *mut u16,
    accum_dx: bool,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), String> {
    let beta_bf = if accum_dx { 1.0 } else { 0.0 };
    let outer_active = spec.outer.and_then(|(ls, s)| {
        if s != 0.0 && mask_has(spec.outer_mask, kind) {
            let p = ls.pair(blk_idx, kind);
            if p.rank > 0 { Some((p, s, ls.bf16_is_synced(kind))) } else { None }
        } else {
            None
        }
    });
    let over_scale = spec.overlay_scale_for(blk_idx);
    let over_active = spec
        .overlay
        .and_then(|(ov, _)| if over_scale != 0.0 { ov.get(blk_idx, kind) } else { None })
        .filter(|p| p.rank > 0)
        .map(|p| (p, over_scale));

    if outer_active.is_none() && over_active.is_none() {
        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
        return dev.gemm_bf16_raw(
            rows as i32,
            in_dim as i32,
            out_dim as i32,
            dy_bf16,
            false,
            w_base,
            false,
            dx_ptr,
            1.0,
            beta_bf,
        );
    }

    let sub = scope.child()?;
    let _cast_down;
    let _cast_up;
    let (outer_down_ptr, outer_up_ptr) = if let Some((lp, _, synced)) = outer_active {
        if synced {
            _cast_down = None;
            _cast_up = None;
            (lp.down_bf16.as_bf16_ptr(), lp.up_bf16.as_bf16_ptr())
        } else {
            let d_down_bf16 = sub.alloc_bf16(lp.rank * in_dim)?;
            let d_up_bf16 = sub.alloc_bf16(out_dim * lp.rank)?;
            {
                let _prof = ProfileScope::enter(ProfileCat::LoraCast);
                dev.f32_to_bf16_raw(lp.down.as_f32_ptr(), d_down_bf16.as_bf16_mut_ptr(), lp.rank * in_dim)?;
                dev.f32_to_bf16_raw(lp.up.as_f32_ptr(), d_up_bf16.as_bf16_mut_ptr(), out_dim * lp.rank)?;
            }
            let dp = d_down_bf16.as_bf16_ptr();
            let up = d_up_bf16.as_bf16_ptr();
            _cast_down = Some(d_down_bf16);
            _cast_up = Some(d_up_bf16);
            (dp, up)
        }
    } else {
        _cast_down = None;
        _cast_up = None;
        (std::ptr::null(), std::ptr::null())
    };

    // Guard in case a future caller aliases dy_bf16 == dx_ptr.
    if (dy_bf16 as usize) == (dx_ptr as usize) {
        let max_r = outer_active.map(|(p, _, _)| p.rank).unwrap_or(0).max(over_active.map(|(p, _)| p.rank).unwrap_or(0));
        let d_dh_bf16 = sub.alloc_bf16(rows * max_r)?;
        if let Some((lp, s, _)) = outer_active {
            let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
            dev.gemm_bf16_raw(rows as i32, lp.rank as i32, out_dim as i32, dy_bf16, false, outer_up_ptr, false, d_dh_bf16.as_bf16_mut_ptr(), 1.0, 0.0)?;
            dev.gemm_bf16_raw(rows as i32, in_dim as i32, lp.rank as i32, d_dh_bf16.as_bf16_ptr(), false, outer_down_ptr, false, dx_ptr, s, 1.0)?;
        }
        if let Some((op, s)) = over_active {
            let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
            dev.gemm_bf16_raw(rows as i32, op.rank as i32, out_dim as i32, dy_bf16, false, op.up_bf16.as_bf16_ptr(), false, d_dh_bf16.as_bf16_mut_ptr(), 1.0, 0.0)?;
            dev.gemm_bf16_raw(rows as i32, in_dim as i32, op.rank as i32, d_dh_bf16.as_bf16_ptr(), false, op.down_bf16.as_bf16_ptr(), false, dx_ptr, s, 1.0)?;
        }
        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
        return dev.gemm_bf16_raw(rows as i32, in_dim as i32, out_dim as i32, dy_bf16, false, w_base, false, dx_ptr, 1.0, beta_bf);
    }

    // Compute dH = dy @ up while dy_bf16 is hot in L2, before BaseGemm.
    let d_dh_outer = if let Some((lp, _, _)) = outer_active {
        let buf = sub.alloc_bf16(rows * lp.rank)?;
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            lp.rank as i32,
            out_dim as i32,
            dy_bf16,
            false,
            outer_up_ptr,
            false,
            buf.as_bf16_mut_ptr(),
            1.0,
            0.0,
        )?;
        Some((buf, lp.rank))
    } else {
        None
    };
    let d_dh_over = if let Some((op, _)) = over_active {
        let buf = sub.alloc_bf16(rows * op.rank)?;
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            op.rank as i32,
            out_dim as i32,
            dy_bf16,
            false,
            op.up_bf16.as_bf16_ptr(),
            false,
            buf.as_bf16_mut_ptr(),
            1.0,
            0.0,
        )?;
        Some((buf, op.rank, op.down_bf16.as_bf16_ptr()))
    } else {
        None
    };

    {
        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            in_dim as i32,
            out_dim as i32,
            dy_bf16,
            false,
            w_base,
            false,
            dx_ptr,
            1.0,
            beta_bf,
        )?;
    }

    if let (Some((buf, r)), Some((_, s, _))) = (&d_dh_outer, outer_active) {
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            in_dim as i32,
            *r as i32,
            buf.as_bf16_ptr(),
            false,
            outer_down_ptr,
            false,
            dx_ptr,
            s,
            1.0,
        )?;
    }
    if let (Some((buf, r, down_ptr)), Some((_, s))) = (&d_dh_over, over_active) {
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            in_dim as i32,
            *r as i32,
            buf.as_bf16_ptr(),
            false,
            *down_ptr,
            false,
            dx_ptr,
            s,
            1.0,
        )?;
    }
    Ok(())
}

pub(super) enum TrainOrEvalMode<'a> {
    Train {
        trainable: &'a mut LoraSet,
        trainable_mask: u16,
        frozen_outer: Option<(&'a LoraOverlay, f32)>,
        grad_scale: f32,
    },
    Woodbury {
        eval_spec: LoraEvalSpec<'a>,
        accumulators: &'a mut BTreeMap<(usize, LoraTargetKind), WoodburyTargetStats>,
        sample_weight: f32,
        expected_lat: usize,
    },
}

impl<'a> TrainOrEvalMode<'a> {
    #[inline]
    pub(super) fn needs_input_for_bwd(&self, kind: LoraTargetKind) -> bool {
        match self {
            Self::Train { trainable_mask, .. } => mask_has(*trainable_mask, kind),
            Self::Woodbury { .. } => true,
        }
    }

    #[inline]
    pub(super) fn needs_any_sa_bwd(&self) -> bool {
        match self {
            Self::Train { trainable_mask, .. } => (*trainable_mask & LoraTargetKind::MASK_SELF_ATTN) != 0,
            Self::Woodbury { .. } => true,
        }
    }

    #[inline]
    pub(super) fn needs_any_ca_bwd(&self) -> bool {
        match self {
            Self::Train { trainable_mask, .. } => (*trainable_mask & LoraTargetKind::MASK_CROSS_ATTN) != 0,
            Self::Woodbury { .. } => true,
        }
    }

    #[inline]
    pub(super) fn woodbury_targets_sa_qkv(&self, blk_idx: usize) -> bool {
        match self {
            Self::Woodbury { accumulators, .. } => {
                accumulators.contains_key(&(blk_idx, LoraTargetKind::SelfQ))
                    || accumulators.contains_key(&(blk_idx, LoraTargetKind::SelfK))
                    || accumulators.contains_key(&(blk_idx, LoraTargetKind::SelfV))
            }
            Self::Train { .. } => false,
        }
    }

    pub(super) fn eval_spec(&self) -> LoraEvalSpec<'_> {
        match self {
            Self::Train {
                trainable,
                trainable_mask,
                frozen_outer,
                ..
            } => LoraEvalSpec {
                outer: Some((&**trainable, 1.0)),
                outer_mask: *trainable_mask,
                overlay: *frozen_outer,
                overlay_block_scales: None,
            },
            Self::Woodbury { eval_spec, .. } => *eval_spec,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fwd_linear_mode(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    kind: LoraTargetKind,
    x_bf16: *const u16,
    w_base: *const u16,
    mode: &TrainOrEvalMode<'_>,
    y_bf16: *mut u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    h_cache_out: Option<*mut u16>,
) -> Result<(), String> {
    linear_eval_forward(
        dev,
        scope,
        blk_idx,
        kind,
        x_bf16,
        w_base,
        mode.eval_spec(),
        y_bf16,
        rows,
        in_dim,
        out_dim,
        h_cache_out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fwd_packed_group_mode<const K: usize>(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    kinds: [LoraTargetKind; K],
    group_mask: u16,
    is_sa_qkv: bool,
    x_bf16: *const u16,
    w_bases: [*const u16; K],
    mode: &TrainOrEvalMode<'_>,
    y_ptrs: [*mut u16; K],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    h_cache_out: Option<*mut u16>,
    h_cache_singles: [Option<*mut u16>; K],
) -> Result<(), String> {
    let spec = mode.eval_spec();
    let outer_packed = spec.outer.and_then(|(ls, _)| {
        if is_sa_qkv {
            ls.sa_qkv_packed_down(blk_idx)
        } else {
            ls.ca_kv_packed_down(blk_idx)
        }
    });
    let over_packed = spec.overlay.and_then(|(ov, _)| {
        if is_sa_qkv {
            ov.sa_qkv_packed_down(blk_idx)
        } else {
            ov.ca_kv_packed_down(blk_idx)
        }
    });
    linear_eval_forward_packed_group(
        dev,
        scope,
        blk_idx,
        kinds,
        group_mask,
        outer_packed,
        over_packed,
        x_bf16,
        w_bases,
        spec,
        y_ptrs,
        rows,
        in_dim,
        out_dim,
        h_cache_out,
        h_cache_singles,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn bwd_linear_mode(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    kind: LoraTargetKind,
    x_bf16: *const u16,
    w_base: *const u16,
    dy_bf16: *const u16,
    mode: &mut TrainOrEvalMode<'_>,
    dx_bf16: Option<(*mut u16, bool)>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    mlp_l1_ctx: Option<(*const u16, *const u16)>,
    cached_h_bf16: Option<*const u16>,
) -> Result<(), String> {
    match mode {
        TrainOrEvalMode::Train {
            trainable,
            trainable_mask,
            frozen_outer,
            grad_scale,
        } => {
            if mask_has(*trainable_mask, kind) {
                let use_bf16_cache = trainable.bf16_is_synced(kind);
                linear_lora_backward(
                    dev,
                    scope,
                    x_bf16,
                    w_base,
                    dy_bf16,
                    trainable.pair_mut_preserving_bf16(blk_idx, kind),
                    use_bf16_cache,
                    dx_bf16,
                    rows,
                    *grad_scale,
                    cached_h_bf16,
                )
            } else {
                if let Some((dx_ptr, accum_dx)) = dx_bf16 {
                    let frozen_spec = LoraEvalSpec {
                        outer: None,
                        outer_mask: 0,
                        overlay: *frozen_outer,
                        overlay_block_scales: None,
                    };
                    linear_eval_backward_dx(
                        dev,
                        scope,
                        blk_idx,
                        kind,
                        w_base,
                        dy_bf16,
                        frozen_spec,
                        dx_ptr,
                        accum_dx,
                        rows,
                        in_dim,
                        out_dim,
                    )?;
                }
                Ok(())
            }
        }
        TrainOrEvalMode::Woodbury {
            eval_spec,
            accumulators,
            sample_weight,
            expected_lat,
        } => {
            woodbury_accumulate_hook(
                dev,
                scope,
                accumulators,
                blk_idx,
                kind,
                x_bf16,
                dy_bf16,
                rows,
                *expected_lat,
                *sample_weight,
                mlp_l1_ctx,
            )?;
            if let Some((dx_ptr, accum_dx)) = dx_bf16 {
                linear_eval_backward_dx(
                    dev,
                    scope,
                    blk_idx,
                    kind,
                    w_base,
                    dy_bf16,
                    *eval_spec,
                    dx_ptr,
                    accum_dx,
                    rows,
                    in_dim,
                    out_dim,
                )?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn bwd_sa_qkv_mode(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    x_bf16: *const u16,
    w_bases: [*const u16; 3],
    dy_ptrs: [*const u16; 3],
    mode: &mut TrainOrEvalMode<'_>,
    dx_ptr_opt: Option<*mut u16>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    cached_h_qkv: Option<*const u16>,
    cached_h_single: [Option<*const u16>; 3],
) -> Result<(), String> {
    const KINDS: [LoraTargetKind; 3] = [
        LoraTargetKind::SelfQ,
        LoraTargetKind::SelfK,
        LoraTargetKind::SelfV,
    ];
    if lora_packed_enabled() {
        if let TrainOrEvalMode::Train {
            trainable,
            trainable_mask,
            frozen_outer,
            grad_scale,
        } = mode
        {
            if (*trainable_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV {
                if let Some((down_qkv_ptr, r)) = trainable.sa_qkv_packed_down(blk_idx) {
                    let sub = scope.child()?;
                    let _h_scratch;
                    let h_qkv_ptr = if let Some(ptr) = cached_h_qkv {
                        _h_scratch = None;
                        ptr
                    } else {
                        let buf = sub.alloc_bf16(rows * 3 * r)?;
                        let ptr = buf.as_bf16_mut_ptr();
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        dev.gemm_bf16_raw(
                            rows as i32,
                            (3 * r) as i32,
                            in_dim as i32,
                            x_bf16,
                            false,
                            down_qkv_ptr,
                            true,
                            ptr,
                            1.0,
                            0.0,
                        )?;
                        _h_scratch = Some(buf);
                        ptr as *const u16
                    };
                    let d_dh_qkv = sub.alloc_bf16(rows * 3 * r)?;
                    {
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        let mut up_ptrs = [std::ptr::null(); 3];
                        let mut gu_ptrs = [std::ptr::null_mut(); 3];
                        for (i, &kind) in KINDS.iter().enumerate() {
                            let lp = trainable.pair_mut_preserving_bf16(blk_idx, kind);
                            up_ptrs[i] = lp.up_bf16.as_bf16_ptr();
                            gu_ptrs[i] = lp.grad_up.as_f32_mut_ptr();
                        }
                        let h_ptrs = [h_qkv_ptr, h_qkv_ptr.add(r), h_qkv_ptr.add(2 * r)];
                        let dh_base = d_dh_qkv.as_bf16_mut_ptr();
                        let dh_ptrs = [dh_base, dh_base.add(r), dh_base.add(2 * r)];
                        lora_bwd_grad_up_and_dh_group_strided(
                            dev,
                            dy_ptrs,
                            out_dim,
                            h_ptrs,
                            3 * r,
                            up_ptrs,
                            gu_ptrs,
                            dh_ptrs,
                            3 * r,
                            rows,
                            out_dim,
                            r,
                            *grad_scale,
                        )?;
                        let d_grad_down_qkv = sub.alloc_f32(3 * r * in_dim)?;
                        dev.gemm_bf16_f32out_raw(
                            d_dh_qkv.as_bf16_ptr(),
                            x_bf16,
                            d_grad_down_qkv.as_f32_mut_ptr(),
                            (3 * r) as i32,
                            in_dim as i32,
                            rows as i32,
                            true,
                            false,
                            *grad_scale,
                            0.0,
                        )?;
                        let gd_q = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[0]).grad_down.as_f32_mut_ptr();
                        let gd_k = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[1]).grad_down.as_f32_mut_ptr();
                        let gd_v = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[2]).grad_down.as_f32_mut_ptr();
                        dev.add_split_f32_3way_raw(
                            d_grad_down_qkv.as_f32_ptr(),
                            gd_q,
                            gd_k,
                            gd_v,
                            (r * in_dim) as i64,
                        )?;
                    }
                    if let Some(dx_ptr) = dx_ptr_opt {
                        {
                            let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
                            for (i, &w_base) in w_bases.iter().enumerate() {
                                dev.gemm_bf16_raw(
                                    rows as i32,
                                    in_dim as i32,
                                    out_dim as i32,
                                    dy_ptrs[i],
                                    false,
                                    w_base,
                                    false,
                                    dx_ptr,
                                    1.0,
                                    if i == 0 { 0.0 } else { 1.0 },
                                )?;
                            }
                        }
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        dev.gemm_bf16_raw(
                            rows as i32,
                            in_dim as i32,
                            (3 * r) as i32,
                            d_dh_qkv.as_bf16_ptr(),
                            false,
                            down_qkv_ptr,
                            false,
                            dx_ptr,
                            1.0,
                            1.0,
                        )?;
                    }
                    return Ok(());
                }
            } else if (*trainable_mask & LoraTargetKind::MASK_SA_QKV) == 0 {
                if let Some(dx_ptr) = dx_ptr_opt {
                    if let Some((ov, ov_s)) = *frozen_outer {
                        if ov_s != 0.0 {
                            if let Some((down_qkv_ptr, r)) = ov.sa_qkv_packed_down(blk_idx) {
                                let sub = scope.child()?;
                                let d_dh_qkv = sub.alloc_bf16(rows * 3 * r)?;
                                {
                                    let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                                    for (i, &kind) in KINDS.iter().enumerate() {
                                        let op = ov
                                            .get(blk_idx, kind)
                                            .ok_or_else(|| format!("packed sa_qkv missing {kind:?} at block {blk_idx}"))?;
                                        dev.gemm_bf16_strided_raw(
                                            rows as i32,
                                            r as i32,
                                            out_dim as i32,
                                            dy_ptrs[i],
                                            out_dim as i32,
                                            false,
                                            op.up_bf16.as_bf16_ptr(),
                                            r as i32,
                                            false,
                                            d_dh_qkv.as_bf16_mut_ptr().add(i * r),
                                            (3 * r) as i32,
                                            1.0,
                                            0.0,
                                        )?;
                                    }
                                }
                                {
                                    let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
                                    for (i, &w_base) in w_bases.iter().enumerate() {
                                        dev.gemm_bf16_raw(
                                            rows as i32,
                                            in_dim as i32,
                                            out_dim as i32,
                                            dy_ptrs[i],
                                            false,
                                            w_base,
                                            false,
                                            dx_ptr,
                                            1.0,
                                            if i == 0 { 0.0 } else { 1.0 },
                                        )?;
                                    }
                                }
                                let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                                dev.gemm_bf16_raw(
                                    rows as i32,
                                    in_dim as i32,
                                    (3 * r) as i32,
                                    d_dh_qkv.as_bf16_ptr(),
                                    false,
                                    down_qkv_ptr,
                                    false,
                                    dx_ptr,
                                    ov_s,
                                    1.0,
                                )?;
                                return Ok(());
                            }
                        }
                    }
                }
            }
        }
    }

    for i in 0..3 {
        bwd_linear_mode(
            dev,
            scope,
            blk_idx,
            KINDS[i],
            x_bf16,
            w_bases[i],
            dy_ptrs[i],
            mode,
            dx_ptr_opt.map(|p| (p, i > 0)),
            rows,
            in_dim,
            out_dim,
            None,
            cached_h_single[i],
        )?;
    }
    Ok(())
}

/// Fused forward projection for Base Self-Attention QKV:
/// runs ONE Base GEMM `[rows, 3*out_dim] = x @ w_qkv_fused^T`, then adds active outer/overlay LoRA
/// contributions into interleaved `[rows, 3*out_dim]` (`y_qkv_ptr`, `c_ld = 3 * out_dim`).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn linear_eval_forward_sa_qkv_fused(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    x_bf16: *const u16,
    w_qkv_fused: *const u16,
    spec: LoraEvalSpec<'_>,
    y_qkv_ptr: *mut u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    h_cache_out: Option<*mut u16>,
    h_cache_singles: [Option<*mut u16>; 3],
) -> Result<(), String> {
    const KINDS: [LoraTargetKind; 3] = [
        LoraTargetKind::SelfQ,
        LoraTargetKind::SelfK,
        LoraTargetKind::SelfV,
    ];
    let y_ld = (3 * out_dim) as i32;
    let outer_packed_down = spec.outer.and_then(|(ls, _)| ls.sa_qkv_packed_down(blk_idx));
    let over_packed_down = spec.overlay.and_then(|(ov, _)| ov.sa_qkv_packed_down(blk_idx));

    let outer_any = spec
        .outer
        .map(|(_, s)| s != 0.0 && (spec.outer_mask & LoraTargetKind::MASK_SA_QKV) != 0)
        .unwrap_or(false);
    let over_scale = spec.overlay_scale_for(blk_idx);
    let over_any = spec
        .overlay
        .map(|(ov, _)| over_scale != 0.0 && KINDS.iter().any(|&k| ov.get(blk_idx, k).is_some()))
        .unwrap_or(false);

    if !outer_any && !over_any {
        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
        return dev.gemm_bf16_raw(
            rows as i32,
            y_ld,
            in_dim as i32,
            x_bf16,
            false,
            w_qkv_fused,
            true,
            y_qkv_ptr,
            1.0,
            0.0,
        );
    }

    let outer_ready = if outer_any {
        match (spec.outer, outer_packed_down) {
            (Some((ls, s)), Some((down_ptr, r)))
                if lora_packed_enabled()
                    && (spec.outer_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV
                    && r > 0 =>
            {
                Some((ls, s, down_ptr, r))
            }
            _ => None,
        }
    } else {
        None
    };
    let over_ready = if over_any {
        match (spec.overlay, over_packed_down) {
            (Some((ov, _)), Some((down_ptr, r))) if lora_packed_enabled() && r > 0 => {
                Some((ov, over_scale, down_ptr, r))
            }
            _ => None,
        }
    } else {
        None
    };

    let sub = scope.child()?;
    let mut _h_outer_scratch = None;
    let h_outer = if let Some((ls, s, down_ptr, r)) = outer_ready {
        let dst_ptr = if let Some(cache_ptr) = h_cache_out {
            cache_ptr
        } else {
            let buf = sub.alloc_bf16(rows * 3 * r)?;
            let ptr = buf.as_bf16_mut_ptr();
            _h_outer_scratch = Some(buf);
            ptr
        };
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            (3 * r) as i32,
            in_dim as i32,
            x_bf16,
            false,
            down_ptr,
            true,
            dst_ptr,
            1.0,
            0.0,
        )?;
        Some((ls, s, dst_ptr as *const u16, r))
    } else {
        None
    };

    let h_over = if let Some((ov, s, down_ptr, r)) = over_ready {
        let buf = sub.alloc_bf16(rows * 3 * r)?;
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            (3 * r) as i32,
            in_dim as i32,
            x_bf16,
            false,
            down_ptr,
            true,
            buf.as_bf16_mut_ptr(),
            1.0,
            0.0,
        )?;
        Some((ov, s, buf, r))
    } else {
        None
    };

    // Single fused Base QKV GEMM: Y_qkv = X @ W_qkv_fused^T -> [rows, 3*out_dim]
    {
        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
        dev.gemm_bf16_raw(
            rows as i32,
            y_ld,
            in_dim as i32,
            x_bf16,
            false,
            w_qkv_fused,
            true,
            y_qkv_ptr,
            1.0,
            0.0,
        )?;
    }

    // Add outer LoRA up projections directly into strided Y_qkv slices.
    if let Some((ls, s, h_ptr, r)) = h_outer {
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        for (i, &kind) in KINDS.iter().enumerate() {
            let lp = ls.pair(blk_idx, kind);
            dev.gemm_bf16_strided_raw(
                rows as i32,
                out_dim as i32,
                r as i32,
                h_ptr.add(i * r),
                (3 * r) as i32,
                false,
                lp.up_bf16.as_bf16_ptr(),
                r as i32,
                true,
                y_qkv_ptr.add(i * out_dim),
                y_ld,
                s,
                1.0,
            )?;
        }
    } else if outer_any {
        if let Some((ls, s)) = spec.outer {
            for (i, &kind) in KINDS.iter().enumerate() {
                if !mask_has(spec.outer_mask, kind) {
                    continue;
                }
                let lp = ls.pair(blk_idx, kind);
                if lp.rank == 0 {
                    continue;
                }
                let item_sub = sub.child()?;
                let _cast_down;
                let _cast_up;
                let (down_ptr, up_ptr) = if ls.bf16_is_synced(kind) {
                    _cast_down = None;
                    _cast_up = None;
                    (lp.down_bf16.as_bf16_ptr(), lp.up_bf16.as_bf16_ptr())
                } else {
                    let db = item_sub.alloc_bf16(lp.rank * in_dim)?;
                    let ub = item_sub.alloc_bf16(out_dim * lp.rank)?;
                    {
                        let _prof = ProfileScope::enter(ProfileCat::LoraCast);
                        dev.f32_to_bf16_raw(lp.down.as_f32_ptr(), db.as_bf16_mut_ptr(), lp.rank * in_dim)?;
                        dev.f32_to_bf16_raw(lp.up.as_f32_ptr(), ub.as_bf16_mut_ptr(), out_dim * lp.rank)?;
                    }
                    let dp = db.as_bf16_ptr();
                    let up = ub.as_bf16_ptr();
                    _cast_down = Some(db);
                    _cast_up = Some(ub);
                    (dp, up)
                };
                let mut _h_scratch = None;
                let dst_ptr = if let Some(cache_ptr) = h_cache_singles[i] {
                    cache_ptr
                } else {
                    let buf = item_sub.alloc_bf16(rows * lp.rank)?;
                    let ptr = buf.as_bf16_mut_ptr();
                    _h_scratch = Some(buf);
                    ptr
                };
                let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                dev.gemm_bf16_raw(
                    rows as i32,
                    lp.rank as i32,
                    in_dim as i32,
                    x_bf16,
                    false,
                    down_ptr,
                    true,
                    dst_ptr,
                    1.0,
                    0.0,
                )?;
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    out_dim as i32,
                    lp.rank as i32,
                    dst_ptr as *const u16,
                    lp.rank as i32,
                    false,
                    up_ptr,
                    lp.rank as i32,
                    true,
                    y_qkv_ptr.add(i * out_dim),
                    y_ld,
                    s,
                    1.0,
                )?;
            }
        }
    }

    // Add overlay LoRA up projections directly into strided Y_qkv slices.
    if let Some((ov, s, ref buf, r)) = h_over {
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        for (i, &kind) in KINDS.iter().enumerate() {
            if let Some(op) = ov.get(blk_idx, kind) {
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    out_dim as i32,
                    r as i32,
                    buf.as_bf16_ptr().add(i * r),
                    (3 * r) as i32,
                    false,
                    op.up_bf16.as_bf16_ptr(),
                    r as i32,
                    true,
                    y_qkv_ptr.add(i * out_dim),
                    y_ld,
                    s,
                    1.0,
                )?;
            }
        }
    } else if over_any {
        if let Some((ov, _)) = spec.overlay {
            for (i, &kind) in KINDS.iter().enumerate() {
                let Some(op) = ov.get(blk_idx, kind) else {
                    continue;
                };
                if op.rank == 0 {
                    continue;
                }
                let item_sub = sub.child()?;
                let h_buf = item_sub.alloc_bf16(rows * op.rank)?;
                let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                dev.gemm_bf16_raw(
                    rows as i32,
                    op.rank as i32,
                    in_dim as i32,
                    x_bf16,
                    false,
                    op.down_bf16.as_bf16_ptr(),
                    true,
                    h_buf.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )?;
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    out_dim as i32,
                    op.rank as i32,
                    h_buf.as_bf16_ptr(),
                    op.rank as i32,
                    false,
                    op.up_bf16.as_bf16_ptr(),
                    op.rank as i32,
                    true,
                    y_qkv_ptr.add(i * out_dim),
                    y_ld,
                    over_scale,
                    1.0,
                )?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fwd_sa_qkv_fused_mode(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    x_bf16: *const u16,
    w_qkv_fused: *const u16,
    mode: &TrainOrEvalMode<'_>,
    y_qkv_ptr: *mut u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    h_cache_out: Option<*mut u16>,
    h_cache_singles: [Option<*mut u16>; 3],
) -> Result<(), String> {
    linear_eval_forward_sa_qkv_fused(
        dev,
        scope,
        blk_idx,
        x_bf16,
        w_qkv_fused,
        mode.eval_spec(),
        y_qkv_ptr,
        rows,
        in_dim,
        out_dim,
        h_cache_out,
        h_cache_singles,
    )
}

/// Accumulates `dx += s * (dy_i @ up_i) @ down_i` from strided `dy_qkv` (`dy_ld = 3 * out_dim`)
/// into `dx_ptr` (`beta = 1.0`), using packed `down_qkv` when enabled and available.
#[allow(clippy::too_many_arguments)]
unsafe fn add_sa_qkv_strided_eval_spec_dx(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    dy_qkv: *const u16,
    spec: LoraEvalSpec<'_>,
    kinds_mask_filter: u16,
    dx_ptr: *mut u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), String> {
    const KINDS: [LoraTargetKind; 3] = [
        LoraTargetKind::SelfQ,
        LoraTargetKind::SelfK,
        LoraTargetKind::SelfV,
    ];
    let dy_ld = (3 * out_dim) as i32;

    if let Some((ls, s)) = spec.outer {
        let active_mask = spec.outer_mask & kinds_mask_filter;
        if s != 0.0 && active_mask != 0 {
            if lora_packed_enabled() && (active_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV {
                if let Some((down_qkv_ptr, r)) = ls.sa_qkv_packed_down(blk_idx) {
                    let sub = scope.child()?;
                    let d_dh_qkv = sub.alloc_bf16(rows * 3 * r)?;
                    let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                    for (i, &kind) in KINDS.iter().enumerate() {
                        let lp = ls.pair(blk_idx, kind);
                        dev.gemm_bf16_strided_raw(
                            rows as i32,
                            r as i32,
                            out_dim as i32,
                            dy_qkv.add(i * out_dim),
                            dy_ld,
                            false,
                            lp.up_bf16.as_bf16_ptr(),
                            r as i32,
                            false,
                            d_dh_qkv.as_bf16_mut_ptr().add(i * r),
                            (3 * r) as i32,
                            1.0,
                            0.0,
                        )?;
                    }
                    dev.gemm_bf16_raw(
                        rows as i32,
                        in_dim as i32,
                        (3 * r) as i32,
                        d_dh_qkv.as_bf16_ptr(),
                        false,
                        down_qkv_ptr,
                        false,
                        dx_ptr,
                        s,
                        1.0,
                    )?;
                    return add_sa_qkv_strided_overlay_dx(
                        dev,
                        scope,
                        blk_idx,
                        dy_qkv,
                        spec,
                        kinds_mask_filter,
                        dx_ptr,
                        rows,
                        in_dim,
                        out_dim,
                    );
                }
            }
            for (i, &kind) in KINDS.iter().enumerate() {
                if !mask_has(active_mask, kind) {
                    continue;
                }
                let lp = ls.pair(blk_idx, kind);
                if lp.rank == 0 {
                    continue;
                }
                let sub = scope.child()?;
                let d_dh = sub.alloc_bf16(rows * lp.rank)?;
                let _cast_down;
                let _cast_up;
                let (down_ptr, up_ptr) = if ls.bf16_is_synced(kind) {
                    _cast_down = None;
                    _cast_up = None;
                    (lp.down_bf16.as_bf16_ptr(), lp.up_bf16.as_bf16_ptr())
                } else {
                    let db = sub.alloc_bf16(lp.rank * in_dim)?;
                    let ub = sub.alloc_bf16(out_dim * lp.rank)?;
                    {
                        let _prof = ProfileScope::enter(ProfileCat::LoraCast);
                        dev.f32_to_bf16_raw(lp.down.as_f32_ptr(), db.as_bf16_mut_ptr(), lp.rank * in_dim)?;
                        dev.f32_to_bf16_raw(lp.up.as_f32_ptr(), ub.as_bf16_mut_ptr(), out_dim * lp.rank)?;
                    }
                    let dp = db.as_bf16_ptr();
                    let up = ub.as_bf16_ptr();
                    _cast_down = Some(db);
                    _cast_up = Some(ub);
                    (dp, up)
                };
                let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    lp.rank as i32,
                    out_dim as i32,
                    dy_qkv.add(i * out_dim),
                    dy_ld,
                    false,
                    up_ptr,
                    lp.rank as i32,
                    false,
                    d_dh.as_bf16_mut_ptr(),
                    lp.rank as i32,
                    1.0,
                    0.0,
                )?;
                dev.gemm_bf16_raw(
                    rows as i32,
                    in_dim as i32,
                    lp.rank as i32,
                    d_dh.as_bf16_ptr(),
                    false,
                    down_ptr,
                    false,
                    dx_ptr,
                    s,
                    1.0,
                )?;
            }
        }
    }

    add_sa_qkv_strided_overlay_dx(
        dev,
        scope,
        blk_idx,
        dy_qkv,
        spec,
        kinds_mask_filter,
        dx_ptr,
        rows,
        in_dim,
        out_dim,
    )
}

#[allow(clippy::too_many_arguments)]
unsafe fn add_sa_qkv_strided_overlay_dx(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    dy_qkv: *const u16,
    spec: LoraEvalSpec<'_>,
    kinds_mask_filter: u16,
    dx_ptr: *mut u16,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> Result<(), String> {
    const KINDS: [LoraTargetKind; 3] = [
        LoraTargetKind::SelfQ,
        LoraTargetKind::SelfK,
        LoraTargetKind::SelfV,
    ];
    let dy_ld = (3 * out_dim) as i32;
    let ov_s = spec.overlay_scale_for(blk_idx);
    let Some((ov, _)) = spec.overlay else {
        return Ok(());
    };
    if ov_s == 0.0 || kinds_mask_filter == 0 {
        return Ok(());
    }
    if lora_packed_enabled() && (kinds_mask_filter & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV {
        if let Some((down_qkv_ptr, r)) = ov.sa_qkv_packed_down(blk_idx) {
            let sub = scope.child()?;
            let d_dh_qkv = sub.alloc_bf16(rows * 3 * r)?;
            let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
            for (i, &kind) in KINDS.iter().enumerate() {
                let op = ov
                    .get(blk_idx, kind)
                    .ok_or_else(|| format!("packed sa_qkv missing {kind:?} at block {blk_idx}"))?;
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    r as i32,
                    out_dim as i32,
                    dy_qkv.add(i * out_dim),
                    dy_ld,
                    false,
                    op.up_bf16.as_bf16_ptr(),
                    r as i32,
                    false,
                    d_dh_qkv.as_bf16_mut_ptr().add(i * r),
                    (3 * r) as i32,
                    1.0,
                    0.0,
                )?;
            }
            dev.gemm_bf16_raw(
                rows as i32,
                in_dim as i32,
                (3 * r) as i32,
                d_dh_qkv.as_bf16_ptr(),
                false,
                down_qkv_ptr,
                false,
                dx_ptr,
                ov_s,
                1.0,
            )?;
            return Ok(());
        }
    }
    for (i, &kind) in KINDS.iter().enumerate() {
        if !mask_has(kinds_mask_filter, kind) {
            continue;
        }
        let Some(op) = ov.get(blk_idx, kind) else {
            continue;
        };
        if op.rank == 0 {
            continue;
        }
        let sub = scope.child()?;
        let d_dh = sub.alloc_bf16(rows * op.rank)?;
        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
        dev.gemm_bf16_strided_raw(
            rows as i32,
            op.rank as i32,
            out_dim as i32,
            dy_qkv.add(i * out_dim),
            dy_ld,
            false,
            op.up_bf16.as_bf16_ptr(),
            op.rank as i32,
            false,
            d_dh.as_bf16_mut_ptr(),
            op.rank as i32,
            1.0,
            0.0,
        )?;
        dev.gemm_bf16_raw(
            rows as i32,
            in_dim as i32,
            op.rank as i32,
            d_dh.as_bf16_ptr(),
            false,
            op.down_bf16.as_bf16_ptr(),
            false,
            dx_ptr,
            ov_s,
            1.0,
        )?;
    }
    Ok(())
}

/// Fused Base SA QKV backward: takes interleaved `dy_qkv` (`[rows, 3*out_dim]`) and fused `[3*out_dim, in_dim]`
/// base weight `w_qkv_fused`, computing `dx` in ONE Base GEMM (`[rows, 3*out_dim] @ [3*out_dim, in_dim]`)
/// while accumulating trainable LoRA grads and LoRA `dx` directly from strided `dy_qkv` slices.
/// Must not be called when `TrainOrEvalMode::Woodbury` targets any of `SelfQ/SelfK/SelfV` in `accumulators`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn bwd_sa_qkv_fused_mode(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    x_bf16: *const u16,
    w_qkv_fused: *const u16,
    dy_qkv: *const u16,
    mode: &mut TrainOrEvalMode<'_>,
    dx_ptr_opt: Option<*mut u16>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    cached_h_qkv: Option<*const u16>,
    cached_h_single: [Option<*const u16>; 3],
) -> Result<(), String> {
    const KINDS: [LoraTargetKind; 3] = [
        LoraTargetKind::SelfQ,
        LoraTargetKind::SelfK,
        LoraTargetKind::SelfV,
    ];
    let dy_ld = (3 * out_dim) as i32;

    match mode {
        TrainOrEvalMode::Train {
            trainable,
            trainable_mask,
            frozen_outer,
            grad_scale,
        } => {
            if lora_packed_enabled() && (*trainable_mask & LoraTargetKind::MASK_SA_QKV) == LoraTargetKind::MASK_SA_QKV {
                if let Some((down_qkv_ptr, r)) = trainable.sa_qkv_packed_down(blk_idx) {
                    let sub = scope.child()?;
                    let _h_scratch;
                    let h_qkv_ptr = if let Some(ptr) = cached_h_qkv {
                        _h_scratch = None;
                        ptr
                    } else {
                        let buf = sub.alloc_bf16(rows * 3 * r)?;
                        let ptr = buf.as_bf16_mut_ptr();
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        dev.gemm_bf16_raw(
                            rows as i32,
                            (3 * r) as i32,
                            in_dim as i32,
                            x_bf16,
                            false,
                            down_qkv_ptr,
                            true,
                            ptr,
                            1.0,
                            0.0,
                        )?;
                        _h_scratch = Some(buf);
                        ptr as *const u16
                    };
                    let d_dh_qkv = sub.alloc_bf16(rows * 3 * r)?;
                    {
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        let mut up_ptrs = [std::ptr::null(); 3];
                        let mut gu_ptrs = [std::ptr::null_mut(); 3];
                        for (i, &kind) in KINDS.iter().enumerate() {
                            let lp = trainable.pair_mut_preserving_bf16(blk_idx, kind);
                            up_ptrs[i] = lp.up_bf16.as_bf16_ptr();
                            gu_ptrs[i] = lp.grad_up.as_f32_mut_ptr();
                        }
                        let dy_ptrs = [dy_qkv, dy_qkv.add(out_dim), dy_qkv.add(2 * out_dim)];
                        let h_ptrs = [h_qkv_ptr, h_qkv_ptr.add(r), h_qkv_ptr.add(2 * r)];
                        let dh_base = d_dh_qkv.as_bf16_mut_ptr();
                        let dh_ptrs = [dh_base, dh_base.add(r), dh_base.add(2 * r)];
                        lora_bwd_grad_up_and_dh_group_strided(
                            dev,
                            dy_ptrs,
                            dy_ld as usize,
                            h_ptrs,
                            3 * r,
                            up_ptrs,
                            gu_ptrs,
                            dh_ptrs,
                            3 * r,
                            rows,
                            out_dim,
                            r,
                            *grad_scale,
                        )?;
                        let d_grad_down_qkv = sub.alloc_f32(3 * r * in_dim)?;
                        dev.gemm_bf16_f32out_raw(
                            d_dh_qkv.as_bf16_ptr(),
                            x_bf16,
                            d_grad_down_qkv.as_f32_mut_ptr(),
                            (3 * r) as i32,
                            in_dim as i32,
                            rows as i32,
                            true,
                            false,
                            *grad_scale,
                            0.0,
                        )?;
                        let gd_q = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[0]).grad_down.as_f32_mut_ptr();
                        let gd_k = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[1]).grad_down.as_f32_mut_ptr();
                        let gd_v = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[2]).grad_down.as_f32_mut_ptr();
                        dev.add_split_f32_3way_raw(
                            d_grad_down_qkv.as_f32_ptr(),
                            gd_q,
                            gd_k,
                            gd_v,
                            (r * in_dim) as i64,
                        )?;
                    }
                    if let Some(dx_ptr) = dx_ptr_opt {
                        {
                            let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
                            dev.gemm_bf16_raw(
                                rows as i32,
                                in_dim as i32,
                                dy_ld,
                                dy_qkv,
                                false,
                                w_qkv_fused,
                                false,
                                dx_ptr,
                                1.0,
                                0.0,
                            )?;
                        }
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        dev.gemm_bf16_raw(
                            rows as i32,
                            in_dim as i32,
                            (3 * r) as i32,
                            d_dh_qkv.as_bf16_ptr(),
                            false,
                            down_qkv_ptr,
                            false,
                            dx_ptr,
                            1.0,
                            1.0,
                        )?;
                    }
                    return Ok(());
                }
            }

            if (*trainable_mask & LoraTargetKind::MASK_SA_QKV) == 0 {
                if let Some(dx_ptr) = dx_ptr_opt {
                    {
                        let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
                        dev.gemm_bf16_raw(
                            rows as i32,
                            in_dim as i32,
                            dy_ld,
                            dy_qkv,
                            false,
                            w_qkv_fused,
                            false,
                            dx_ptr,
                            1.0,
                            0.0,
                        )?;
                    }
                    let frozen_spec = LoraEvalSpec {
                        outer: None,
                        outer_mask: 0,
                        overlay: *frozen_outer,
                        overlay_block_scales: None,
                    };
                    add_sa_qkv_strided_overlay_dx(
                        dev,
                        scope,
                        blk_idx,
                        dy_qkv,
                        frozen_spec,
                        LoraTargetKind::MASK_SA_QKV,
                        dx_ptr,
                        rows,
                        in_dim,
                        out_dim,
                    )?;
                }
                return Ok(());
            }

            // Unpacked or partial SA_QKV mask: accumulate per-target grads from strided dy_qkv,
            // saving d_dh per trainable head for reuse in dx after the single fused Base GEMM.
            let sub = scope.child()?;
            let mut trainable_dh: [Option<(crate::vram::ArenaSlice<'_>, *const u16, usize)>; 3] =
                [None, None, None];
            let mut non_trainable_mask = 0u16;
            for (i, &kind) in KINDS.iter().enumerate() {
                if !mask_has(*trainable_mask, kind) {
                    non_trainable_mask |= 1u16 << kind.index();
                    continue;
                }
                let use_bf16_cache = trainable.bf16_is_synced(kind);
                let lora = trainable.pair_mut_preserving_bf16(blk_idx, kind);
                let rank = lora.rank;
                if rank == 0 {
                    continue;
                }
                let _h_scratch;
                let h_ptr = if let Some(ptr) = cached_h_single[i] {
                    _h_scratch = None;
                    ptr
                } else {
                    let buf = sub.alloc_bf16(rows * rank)?;
                    let ptr = buf.as_bf16_mut_ptr();
                    _h_scratch = Some(buf);
                    ptr as *const u16
                };
                let d_dh = sub.alloc_bf16(rows * rank)?;
                let _cast_down;
                let _cast_up;
                let (down_ptr, up_ptr) = if use_bf16_cache {
                    _cast_down = None;
                    _cast_up = None;
                    (lora.down_bf16.as_bf16_ptr(), lora.up_bf16.as_bf16_ptr())
                } else {
                    let db = sub.alloc_bf16(rank * in_dim)?;
                    let ub = sub.alloc_bf16(out_dim * rank)?;
                    {
                        let _prof = ProfileScope::enter(ProfileCat::LoraCast);
                        dev.f32_to_bf16_raw(lora.down.as_f32_ptr(), db.as_bf16_mut_ptr(), rank * in_dim)?;
                        dev.f32_to_bf16_raw(lora.up.as_f32_ptr(), ub.as_bf16_mut_ptr(), out_dim * rank)?;
                    }
                    let dp = db.as_bf16_ptr();
                    let up = ub.as_bf16_ptr();
                    _cast_down = Some(db);
                    _cast_up = Some(ub);
                    (dp, up)
                };
                {
                    let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                    if cached_h_single[i].is_none() {
                        dev.gemm_bf16_raw(
                            rows as i32,
                            rank as i32,
                            in_dim as i32,
                            x_bf16,
                            false,
                            down_ptr,
                            true,
                            h_ptr as *mut u16,
                            1.0,
                            0.0,
                        )?;
                    }
                    dev.gemm_bf16_f32out_strided_raw(
                        dy_qkv.add(i * out_dim),
                        dy_ld,
                        h_ptr,
                        rank as i32,
                        lora.grad_up.as_f32_mut_ptr(),
                        rank as i32,
                        out_dim as i32,
                        rank as i32,
                        rows as i32,
                        true,
                        false,
                        *grad_scale,
                        1.0,
                    )?;
                    dev.gemm_bf16_strided_raw(
                        rows as i32,
                        rank as i32,
                        out_dim as i32,
                        dy_qkv.add(i * out_dim),
                        dy_ld,
                        false,
                        up_ptr,
                        rank as i32,
                        false,
                        d_dh.as_bf16_mut_ptr(),
                        rank as i32,
                        1.0,
                        0.0,
                    )?;
                    dev.gemm_bf16_f32out_raw(
                        d_dh.as_bf16_ptr(),
                        x_bf16,
                        lora.grad_down.as_f32_mut_ptr(),
                        rank as i32,
                        in_dim as i32,
                        rows as i32,
                        true,
                        false,
                        *grad_scale,
                        1.0,
                    )?;
                }
                if dx_ptr_opt.is_some() {
                    if let Some(persistent_down) = _cast_down {
                        // Reuse cast down buffer by recomputing or keep simple: recompute isn't needed when synced;
                        // if unsynced, fallback to casting down_ptr again via eval spec or keep buffer.
                        drop(persistent_down);
                    }
                    trainable_dh[i] = Some((d_dh, lora.down_bf16.as_bf16_ptr(), rank));
                }
            }

            if let Some(dx_ptr) = dx_ptr_opt {
                {
                    let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
                    dev.gemm_bf16_raw(
                        rows as i32,
                        in_dim as i32,
                        dy_ld,
                        dy_qkv,
                        false,
                        w_qkv_fused,
                        false,
                        dx_ptr,
                        1.0,
                        0.0,
                    )?;
                }
                for (i, slot) in trainable_dh.iter().enumerate() {
                    if let Some((ref d_dh, synced_down_ptr, rank)) = *slot {
                        let kind = KINDS[i];
                        let item_sub = sub.child()?;
                        let _cast;
                        let down_ptr = if trainable.bf16_is_synced(kind) {
                            _cast = None;
                            synced_down_ptr
                        } else {
                            let lp = trainable.pair(blk_idx, kind);
                            let db = item_sub.alloc_bf16(rank * in_dim)?;
                            {
                                let _prof = ProfileScope::enter(ProfileCat::LoraCast);
                                dev.f32_to_bf16_raw(lp.down.as_f32_ptr(), db.as_bf16_mut_ptr(), rank * in_dim)?;
                            }
                            let dp = db.as_bf16_ptr();
                            _cast = Some(db);
                            dp
                        };
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        dev.gemm_bf16_raw(
                            rows as i32,
                            in_dim as i32,
                            rank as i32,
                            d_dh.as_bf16_ptr(),
                            false,
                            down_ptr,
                            false,
                            dx_ptr,
                            1.0,
                            1.0,
                        )?;
                    }
                }
                if non_trainable_mask != 0 {
                    let frozen_spec = LoraEvalSpec {
                        outer: None,
                        outer_mask: 0,
                        overlay: *frozen_outer,
                        overlay_block_scales: None,
                    };
                    add_sa_qkv_strided_overlay_dx(
                        dev,
                        scope,
                        blk_idx,
                        dy_qkv,
                        frozen_spec,
                        non_trainable_mask,
                        dx_ptr,
                        rows,
                        in_dim,
                        out_dim,
                    )?;
                }
            }
            Ok(())
        }
        TrainOrEvalMode::Woodbury { eval_spec, .. } => {
            if let Some(dx_ptr) = dx_ptr_opt {
                {
                    let _prof = ProfileScope::enter(ProfileCat::BaseGemm);
                    dev.gemm_bf16_raw(
                        rows as i32,
                        in_dim as i32,
                        dy_ld,
                        dy_qkv,
                        false,
                        w_qkv_fused,
                        false,
                        dx_ptr,
                        1.0,
                        0.0,
                    )?;
                }
                add_sa_qkv_strided_eval_spec_dx(
                    dev,
                    scope,
                    blk_idx,
                    dy_qkv,
                    *eval_spec,
                    LoraTargetKind::MASK_SA_QKV,
                    dx_ptr,
                    rows,
                    in_dim,
                    out_dim,
                )?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn bwd_ca_kv_mode(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    blk_idx: usize,
    x_bf16: *const u16,
    w_bases: [*const u16; 2],
    dy_ptrs: [*const u16; 2],
    need_flags: [bool; 2],
    mode: &mut TrainOrEvalMode<'_>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    cached_h_kv: Option<*const u16>,
    cached_h_single: [Option<*const u16>; 2],
) -> Result<(), String> {
    const KINDS: [LoraTargetKind; 2] = [LoraTargetKind::CrossK, LoraTargetKind::CrossV];
    if need_flags[0] && need_flags[1] && lora_packed_enabled() {
        if let TrainOrEvalMode::Train {
            trainable,
            trainable_mask,
            grad_scale,
            ..
        } = mode
        {
            if (*trainable_mask & LoraTargetKind::MASK_CROSS_KV) == LoraTargetKind::MASK_CROSS_KV {
                if let Some((down_kv_ptr, r)) = trainable.ca_kv_packed_down(blk_idx) {
                    let sub = scope.child()?;
                    let _h_scratch;
                    let h_kv_ptr = if let Some(ptr) = cached_h_kv {
                        _h_scratch = None;
                        ptr
                    } else {
                        let buf = sub.alloc_bf16(rows * 2 * r)?;
                        let ptr = buf.as_bf16_mut_ptr();
                        let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                        dev.gemm_bf16_raw(
                            rows as i32,
                            (2 * r) as i32,
                            in_dim as i32,
                            x_bf16,
                            false,
                            down_kv_ptr,
                            true,
                            ptr,
                            1.0,
                            0.0,
                        )?;
                        _h_scratch = Some(buf);
                        ptr as *const u16
                    };
                    let d_dh_kv = sub.alloc_bf16(rows * 2 * r)?;
                    let _prof = ProfileScope::enter(ProfileCat::LoraGemm);
                    let mut up_ptrs = [std::ptr::null(); 2];
                    let mut gu_ptrs = [std::ptr::null_mut(); 2];
                    for (i, &kind) in KINDS.iter().enumerate() {
                        let lp = trainable.pair_mut_preserving_bf16(blk_idx, kind);
                        up_ptrs[i] = lp.up_bf16.as_bf16_ptr();
                        gu_ptrs[i] = lp.grad_up.as_f32_mut_ptr();
                    }
                    let h_ptrs = [h_kv_ptr, h_kv_ptr.add(r)];
                    let dh_base = d_dh_kv.as_bf16_mut_ptr();
                    let dh_ptrs = [dh_base, dh_base.add(r)];
                    lora_bwd_grad_up_and_dh_group_strided(
                        dev,
                        dy_ptrs,
                        out_dim,
                        h_ptrs,
                        2 * r,
                        up_ptrs,
                        gu_ptrs,
                        dh_ptrs,
                        2 * r,
                        rows,
                        out_dim,
                        r,
                        *grad_scale,
                    )?;
                    let d_grad_down_kv = sub.alloc_f32(2 * r * in_dim)?;
                    dev.gemm_bf16_f32out_raw(
                        d_dh_kv.as_bf16_ptr(),
                        x_bf16,
                        d_grad_down_kv.as_f32_mut_ptr(),
                        (2 * r) as i32,
                        in_dim as i32,
                        rows as i32,
                        true,
                        false,
                        *grad_scale,
                        0.0,
                    )?;
                    let gd_k = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[0]).grad_down.as_f32_mut_ptr();
                    let gd_v = trainable.pair_mut_preserving_bf16(blk_idx, KINDS[1]).grad_down.as_f32_mut_ptr();
                    dev.add_split_f32_2way_raw(
                        d_grad_down_kv.as_f32_ptr(),
                        gd_k,
                        gd_v,
                        (r * in_dim) as i64,
                    )?;
                    return Ok(());
                }
            }
        }
    }

    // Fallback order preserves original CrossV then CrossK ordering.
    if need_flags[1] {
        bwd_linear_mode(
            dev,
            scope,
            blk_idx,
            KINDS[1],
            x_bf16,
            w_bases[1],
            dy_ptrs[1],
            mode,
            None,
            rows,
            in_dim,
            out_dim,
            None,
            cached_h_single[1],
        )?;
    }
    if need_flags[0] {
        bwd_linear_mode(
            dev,
            scope,
            blk_idx,
            KINDS[0],
            x_bf16,
            w_bases[0],
            dy_ptrs[0],
            mode,
            None,
            rows,
            in_dim,
            out_dim,
            None,
            cached_h_single[0],
        )?;
    }
    Ok(())
}

unsafe fn sum_sq_f32_host(
    dev: &CudaDevice,
    x_ptr: *const f32,
    n: usize,
    partial_slice: &ArenaSlice<'_>,
) -> Result<f64, String> {
    if n == 0 {
        return Ok(0.0);
    }
    let n_blk = dev.sum_sq_f32_partial_raw(
        x_ptr,
        partial_slice.as_f32_mut_ptr(),
        n as i64,
        DIT_MSE_PARTIAL_CAP as i32,
    )?;
    if n_blk == 0 {
        return Ok(0.0);
    }
    dev.sync()?;
    let mut host = vec![0.0f32; n_blk];
    let rc = crate::cuda_ffi::tsuki_cuda_memcpy_d2h(
        host.as_mut_ptr() as *mut std::ffi::c_void,
        partial_slice.as_ptr(),
        n_blk * std::mem::size_of::<f32>(),
    );
    check_rc(rc, "sum_sq_f32 d2h")?;
    Ok(host.iter().map(|&v| v as f64).sum())
}

/// Accumulates Woodbury sufficient statistics `(G, R)` into `accumulators` when `(blk_idx, kind)` is targeted.
/// Computes block-local Gauss-Newton scalar curvature scaling `s1 in [1.0, 20.0]` on `MlpLayer1` (`mlp_l1_ctx`).
#[allow(clippy::too_many_arguments)]
unsafe fn woodbury_accumulate_hook(
    dev: &CudaDevice,
    scope: &ArenaScope<'_>,
    accumulators: &mut BTreeMap<(usize, LoraTargetKind), WoodburyTargetStats>,
    blk_idx: usize,
    kind: LoraTargetKind,
    x_bf16: *const u16,
    dy_bf16: *const u16,
    rows: usize,
    expected_lat: usize,
    sample_weight: f32,
    mlp_l1_ctx: Option<(*const u16, *const u16)>, // (d_z1_pre_gelu [rows, 8192], mlp_fc2 [2048, 8192])
) -> Result<(), String> {
    let Some(acc) = accumulators.get_mut(&(blk_idx, kind)) else {
        return Ok(());
    };
    if !sample_weight.is_finite() || sample_weight < 0.0 {
        return Err(format!(
            "woodbury_accumulate_hook({}): invalid sample_weight {sample_weight}",
            acc.name
        ));
    }
    if sample_weight == 0.0 || rows == 0 {
        return Ok(());
    }
    let d_in = acc.d_in;
    let d_out = acc.d_out;
    let k = acc.k;
    let rows_i32 = i32::try_from(rows).map_err(|_| format!("woodbury_accumulate_hook rows overflow: {rows}"))?;
    let k_i32 = i32::try_from(k).map_err(|_| format!("woodbury_accumulate_hook k overflow: {k}"))?;
    let d_in_i32 = i32::try_from(d_in).map_err(|_| format!("woodbury_accumulate_hook d_in overflow: {d_in}"))?;

    let hook_sub = scope.child()?;
    let d_xq_f32 = hook_sub.alloc_f32(rows * k)?;
    {
        let proj_sub = hook_sub.child()?;
        let d_x_f32 = proj_sub.alloc_f32(rows * d_in)?;
        dev.bf16_to_f32_raw(x_bf16, d_x_f32.as_f32_mut_ptr(), rows * d_in)?;
        dev.gemm_f32_raw(
            d_x_f32.as_f32_ptr(),
            acc.d_q.as_f32_ptr(),
            d_xq_f32.as_f32_mut_ptr(),
            rows_i32,
            k_i32,
            d_in_i32,
            false,
            false,
            1.0,
            0.0,
        )?;
    }

    let d_g_f32 = hook_sub.alloc_f32(rows * d_out)?;
    dev.bf16_to_f32_raw(dy_bf16, d_g_f32.as_f32_mut_ptr(), rows * d_out)?;
    // Rust MSE is mean((v-t)^2) vs Python 0.5*mean((v-t)^2) and woodbury g = (-grad_out)*numel
    let g_scale = -0.5f32 * (expected_lat as f32);
    dev.scale_f32_raw(d_g_f32.as_f32_mut_ptr(), g_scale, (rows * d_out) as i64)?;

    let mut r_weight = sample_weight;
    if kind == LoraTargetKind::MlpLayer1 {
        if let Some((d_z1_ptr, w2_ptr)) = mlp_l1_ctx {
            let gn_sub = hook_sub.child()?;
            let d_gg_bf16 = gn_sub.alloc_bf16(rows * DIT_MLP_DIM)?;
            let d_j1_bf16 = gn_sub.alloc_bf16(rows * DIT_DIM)?;
            let d_j1_f32 = gn_sub.alloc_f32(rows * DIT_DIM)?;
            let d_partial = gn_sub.alloc_f32(DIT_MSE_PARTIAL_CAP)?;

            let g_sq = sum_sq_f32_host(dev, d_g_f32.as_f32_ptr(), rows * d_out, &d_partial)?;
            dev.f32_to_bf16_raw(d_g_f32.as_f32_ptr(), d_gg_bf16.as_bf16_mut_ptr(), rows * d_out)?;
            // In-place gelu backward: d_gg_bf16 *= gelu'(d_z1)
            dev.gelu_bwd_bf16_raw(
                d_gg_bf16.as_bf16_ptr(),
                d_z1_ptr,
                d_gg_bf16.as_bf16_mut_ptr(),
                (rows * DIT_MLP_DIM) as i64,
            )?;
            let dit_dim_i32 = i32::try_from(DIT_DIM).map_err(|_| "DIT_DIM overflow".to_string())?;
            let dit_mlp_i32 = i32::try_from(DIT_MLP_DIM).map_err(|_| "DIT_MLP_DIM overflow".to_string())?;
            dev.gemm_bf16_raw(
                rows_i32,
                dit_dim_i32,
                dit_mlp_i32,
                d_gg_bf16.as_bf16_ptr(),
                false,
                w2_ptr,
                true,
                d_j1_bf16.as_bf16_mut_ptr(),
                1.0,
                0.0,
            )?;
            dev.bf16_to_f32_raw(d_j1_bf16.as_bf16_ptr(), d_j1_f32.as_f32_mut_ptr(), rows * DIT_DIM)?;
            let j_sq = sum_sq_f32_host(dev, d_j1_f32.as_f32_ptr(), rows * DIT_DIM, &d_partial)?;
            if !g_sq.is_finite() || !j_sq.is_finite() {
                return Err(format!(
                    "woodbury_accumulate_hook({}): non-finite curvature norm g_sq={g_sq}, j_sq={j_sq}",
                    acc.name
                ));
            }
            let s1 = (g_sq / (j_sq + 1e-4 * g_sq + 1e-12)).clamp(1.0, 20.0) as f32;
            if !s1.is_finite() {
                return Err(format!("woodbury_accumulate_hook({}): non-finite s1={s1}", acc.name));
            }
            r_weight *= s1;
            if !r_weight.is_finite() {
                return Err(format!(
                    "woodbury_accumulate_hook({}): non-finite r_weight={r_weight}",
                    acc.name
                ));
            }
        }
    }

    acc.accumulate_projected_gpu(
        dev,
        d_xq_f32.as_f32_ptr(),
        d_g_f32.as_f32_ptr(),
        rows,
        sample_weight,
        r_weight,
    )?;
    Ok(())
}

