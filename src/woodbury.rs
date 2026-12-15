//! Null-space orthogonal sketch Q, O(1)-VRAM Woodbury / Reduced-Rank Ridge (RRR) solver,
//! factor balancing, and multi-pass LoRA QR-SVD merger matching `tsuki_anima/woodbury.py`.

use std::collections::BTreeMap;

use crate::canary::{layer_name, U0Tensor};
use crate::cuda_ffi::CudaDevice;
use crate::linalg::{
    cholesky_factor_f64, qr_reduced_f64, solve_lower_tri_f64, sym_eigh_f64, thin_svd_f64,
};
use crate::lora::{LoraDelta, LoraTargetKind};
use crate::timestep_sampler::{stable_name_seed, SplitMix64};
use crate::vram::GpuBuf;

/// Mode-specific timestep importance weight `w(sigma)` matching `woodbury.py::default_noise_weight`.
pub fn default_noise_weight(sigma: f64, mode: &str) -> f64 {
    if mode.eq_ignore_ascii_case("style") {
        if sigma < 0.30 {
            1.35
        } else if sigma < 0.70 {
            1.00
        } else {
            0.25
        }
    } else if sigma < 0.30 {
        1.15
    } else if sigma < 0.70 {
        1.05
    } else {
        0.45
    }
}

/// Two-pass orthogonal projection in FP64 removing components along orthonormal `U0 [d_in, r0]`:
/// `X <- X - U0 (U0^T X)` twice (`woodbury.py::project_out_u0`). `x` is row-major `[d_in, cols]`.
pub fn project_out_u0_f64(
    x: &mut [f64],
    d_in: usize,
    cols: usize,
    u0: &[f64],
    r0: usize,
) -> Result<(), String> {
    if r0 == 0 || u0.is_empty() || cols == 0 || d_in == 0 {
        return Ok(());
    }
    if x.len() != d_in.saturating_mul(cols) {
        return Err(format!("project_out_u0_f64: x len {} != {}*{}", x.len(), d_in, cols));
    }
    if u0.len() != d_in.saturating_mul(r0) {
        return Err(format!("project_out_u0_f64: u0 len {} != {}*{}", u0.len(), d_in, r0));
    }

    let mut proj = vec![0.0f64; r0 * cols];
    for _pass in 0..2 {
        proj.fill(0.0);
        // proj [r0, cols] = U0^T [r0, d_in] @ X [d_in, cols]
        for r in 0..d_in {
            let u_row = &u0[r * r0..(r + 1) * r0];
            let x_row = &x[r * cols..(r + 1) * cols];
            for k in 0..r0 {
                let uk = u_row[k];
                if uk == 0.0 {
                    continue;
                }
                let p_row = &mut proj[k * cols..(k + 1) * cols];
                for c in 0..cols {
                    p_row[c] += uk * x_row[c];
                }
            }
        }
        // X -= U0 @ proj
        for r in 0..d_in {
            let u_row = &u0[r * r0..(r + 1) * r0];
            let x_row = &mut x[r * cols..(r + 1) * cols];
            for k in 0..r0 {
                let uk = u_row[k];
                if uk == 0.0 {
                    continue;
                }
                let p_row = &proj[k * cols..(k + 1) * cols];
                for c in 0..cols {
                    x_row[c] -= uk * p_row[c];
                }
            }
        }
    }
    Ok(())
}

/// Returns `||A @ U0||_F / (||A||_F + 1e-12)` in FP64 (`woodbury.py::compute_nullspace_orthogonality_error`).
/// `a` is `[rank, d_in]` row-major; `u0` is `[d_in, r0]` row-major.
pub fn compute_nullspace_orthogonality_error(
    a: &[f64],
    rank: usize,
    d_in: usize,
    u0: Option<(&[f64], usize)>,
) -> f64 {
    let Some((u0_slice, r0)) = u0 else {
        return 0.0;
    };
    if r0 == 0 || u0_slice.is_empty() || rank == 0 || d_in == 0 {
        return 0.0;
    }
    let a_norm = a.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut num_sq = 0.0f64;
    for i in 0..rank {
        let a_row = &a[i * d_in..(i + 1) * d_in];
        for k in 0..r0 {
            let mut dot = 0.0f64;
            for d in 0..d_in {
                dot += a_row[d] * u0_slice[d * r0 + k];
            }
            num_sq += dot * dot;
        }
    }
    num_sq.sqrt() / (a_norm + 1e-12)
}

/// Exact port of `woodbury.py::_reorthogonalize_qr_against_u0`:
/// project `cand [d_in, k]` out of `U0`, QR, replace only rank-deficient columns (`|R_ii| < 1e-7`)
/// from `gauss` projected out of `U0`, then 2-pass project and final QR.
pub fn reorthogonalize_qr_against_u0_f64(
    cand: &[f64],
    d_in: usize,
    k: usize,
    u0: Option<(&[f64], usize)>,
    gauss: &[f64],
) -> Result<Vec<f64>, String> {
    if cand.len() != d_in * k || gauss.len() != d_in * k {
        return Err("reorthogonalize_qr_against_u0_f64: shape mismatch".to_string());
    }
    if k == 0 || d_in < k {
        return Err(format!(
            "reorthogonalize_qr_against_u0_f64: invalid dimensions d_in={d_in}, k={k} (requires k > 0 and d_in >= k)"
        ));
    }
    let mut work = cand.to_vec();
    if let Some((u0_s, r0)) = u0 {
        project_out_u0_f64(&mut work, d_in, k, u0_s, r0)?;
    }
    let (mut q, r_mat) = qr_reduced_f64(&work, d_in, k)?;
    let bad_cols: Vec<usize> = (0..k).filter(|&i| r_mat[i * k + i].abs() < 1e-7).collect();
    if !bad_cols.is_empty() {
        let mut gauss_proj = gauss.to_vec();
        if let Some((u0_s, r0)) = u0 {
            project_out_u0_f64(&mut gauss_proj, d_in, k, u0_s, r0)?;
        }
        for &c in &bad_cols {
            for r in 0..d_in {
                q[r * k + c] = gauss_proj[r * k + c];
            }
        }
    }
    if let Some((u0_s, r0)) = u0 {
        project_out_u0_f64(&mut q, d_in, k, u0_s, r0)?;
    }
    let (q_final, _) = qr_reduced_f64(&q, d_in, k)?;
    Ok(q_final)
}

/// Constructs an orthonormal sketch basis `Q [d_in, k_eff]` (row-major FP32) strictly orthogonal to `U0`.
pub fn build_nullspace_sketch(
    d_in: usize,
    u0: Option<&U0Tensor>,
    k: usize,
    seed_activations: Option<(&[f32], usize)>,
    seed: u64,
) -> Result<(Vec<f32>, usize), String> {
    let r0 = u0.map(|u| u.r).unwrap_or(0);
    if r0 > 0 && u0.map(|u| u.d_in).unwrap_or(0) != d_in {
        return Err("build_nullspace_sketch: U0 d_in mismatch".to_string());
    }
    let max_null_dim = d_in.saturating_sub(r0).max(1);
    let k_eff = k.min(max_null_dim);
    let mut rng = SplitMix64::new(seed);
    let gauss: Vec<f64> = (0..d_in * k_eff).map(|_| rng.next_normal_f64()).collect();

    let cand = if let Some((act_f32, n_tok)) = seed_activations {
        if n_tok > 0 {
            if act_f32.len() != n_tok * d_in {
                return Err("build_nullspace_sketch: seed_activations len mismatch".to_string());
            }
            if n_tok >= k_eff {
                // act^T @ proj + 1e-3 * gauss
                let mut out = vec![0.0f64; d_in * k_eff];
                let mut p_row = vec![0.0f64; k_eff];
                for t in 0..n_tok {
                    for c in 0..k_eff {
                        p_row[c] = rng.next_normal_f64();
                    }
                    let a_row = &act_f32[t * d_in..(t + 1) * d_in];
                    for d in 0..d_in {
                        let ad = a_row[d] as f64;
                        let o_row = &mut out[d * k_eff..(d + 1) * k_eff];
                        for c in 0..k_eff {
                            o_row[c] += ad * p_row[c];
                        }
                    }
                }
                for (o, &g) in out.iter_mut().zip(gauss.iter()) {
                    *o += 1e-3 * g;
                }
                out
            } else {
                // [act^T, gauss[:, :k_eff - n_tok]]
                let mut out = vec![0.0f64; d_in * k_eff];
                for d in 0..d_in {
                    for t in 0..n_tok {
                        out[d * k_eff + t] = act_f32[t * d_in + d] as f64;
                    }
                    for c in n_tok..k_eff {
                        out[d * k_eff + c] = gauss[d * k_eff + (c - n_tok)];
                    }
                }
                out
            }
        } else {
            gauss.clone()
        }
    } else {
        gauss.clone()
    };

    let u0_f64_vec: Option<Vec<f64>> = u0
        .filter(|u| u.r > 0 && !u.data.is_empty())
        .map(|u| u.data.iter().map(|&v| v as f64).collect());
    let u0_ref = match (&u0_f64_vec, u0) {
        (Some(v), Some(u)) => Some((v.as_slice(), u.r)),
        _ => None,
    };

    let q64 = reorthogonalize_qr_against_u0_f64(&cand, d_in, k_eff, u0_ref, &gauss)?;
    let q32: Vec<f32> = q64.into_iter().map(|v| v as f32).collect();
    Ok((q32, k_eff))
}

#[derive(Debug, Clone)]
pub struct WoodburySolveConfig {
    pub ridge_lambda: f64,
    pub rank: usize,
    pub rel_ridge: f64,
    pub spectral_ridge: f64,
    pub use_rrr: bool,
    pub balance_factors: bool,
}

impl Default for WoodburySolveConfig {
    fn default() -> Self {
        Self {
            ridge_lambda: 1e-2,
            rank: 32,
            rel_ridge: 0.25,
            spectral_ridge: 0.0,
            use_rrr: true,
            balance_factors: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct WoodburySolveDiag {
    pub orthogonality_err: f64,
    pub delta_fro: f64,
    pub effective_rank: usize,
    pub cond_g: f64,
    pub effective_lambda: f64,
    pub mean_diag_norm: f64,
    pub max_eig_g: f64,
    pub non_finite_skipped: bool,
    pub used_eigh_fallback: bool,
    pub used_rrr: bool,
}

fn matmul_f64(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let ap = a_row[p];
            if ap == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += ap * b_row[j];
            }
        }
    }
    c
}

fn transpose_f64(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = a[r * cols + c];
        }
    }
    out
}

/// Pure-CPU FP64 Woodbury / RRR solver matching `WoodburyTargetStats.solve_and_compress`.
/// Inputs: `q_host [d_in, k]`, `g_host [k, k]`, `r_host [d_out, k]` (row-major).
#[allow(clippy::too_many_arguments)]
pub fn solve_and_compress_host(
    q_host: &[f32],
    g_host: &[f32],
    r_host: &[f32],
    d_in: usize,
    d_out: usize,
    k: usize,
    total_weight: f64,
    total_tokens: usize,
    cfg: &WoodburySolveConfig,
    u0: Option<&U0Tensor>,
) -> Result<(LoraDelta, WoodburySolveDiag), String> {
    if q_host.len() != d_in * k || g_host.len() != k * k || r_host.len() != d_out * k {
        return Err("solve_and_compress_host: input matrix dimension mismatch".to_string());
    }
    let zero_result = |non_finite: bool| -> (LoraDelta, WoodburySolveDiag) {
        let r_eff = cfg.rank.min(k).min(d_out).min(d_in);
        (
            LoraDelta {
                down: vec![0.0f32; r_eff * d_in],
                up: vec![0.0f32; d_out * r_eff],
                rank: r_eff,
                in_dim: d_in,
                out_dim: d_out,
            },
            WoodburySolveDiag {
                cond_g: 1.0,
                effective_lambda: cfg.ridge_lambda,
                non_finite_skipped: non_finite,
                used_rrr: cfg.use_rrr,
                ..Default::default()
            },
        )
    };

    if q_host.iter().any(|v| !v.is_finite())
        || g_host.iter().any(|v| !v.is_finite())
        || r_host.iter().any(|v| !v.is_finite())
        || !total_weight.is_finite()
    {
        return Ok(zero_result(true));
    }

    let r_abs_max = r_host.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if total_tokens == 0 || r_abs_max == 0.0 || k == 0 {
        return Ok(zero_result(false));
    }

    let denom = total_weight.max(1.0);
    let mut g64 = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..k {
            g64[i * k + j] = 0.5 * ((g_host[i * k + j] as f64) + (g_host[j * k + i] as f64)) / denom;
        }
    }
    let r64: Vec<f64> = r_host.iter().map(|&v| (v as f64) / denom).collect();
    let mut q64: Vec<f64> = q_host.iter().map(|&v| v as f64).collect();

    let u0_64_vec: Option<Vec<f64>> = u0
        .filter(|u| u.r > 0 && !u.data.is_empty())
        .map(|u| u.data.iter().map(|&v| v as f64).collect());
    if let (Some(u_vec), Some(u)) = (&u0_64_vec, u0) {
        project_out_u0_f64(&mut q64, d_in, k, u_vec, u.r)?;
    }

    if g64.iter().any(|v| !v.is_finite())
        || r64.iter().any(|v| !v.is_finite())
        || q64.iter().any(|v| !v.is_finite())
    {
        return Ok(zero_result(true));
    }

    let (ev_raw, _) = sym_eigh_f64(&g64, k)?;
    let max_eig_g = ev_raw.last().copied().unwrap_or(0.0).max(0.0);
    let trace_g: f64 = (0..k).map(|i| g64[i * k + i]).sum::<f64>().max(0.0);
    let mean_diag = trace_g / (k.max(1) as f64);
    if !max_eig_g.is_finite() || !mean_diag.is_finite() {
        return Ok(zero_result(true));
    }

    let lam = cfg
        .ridge_lambda
        .max(cfg.rel_ridge * mean_diag)
        .max(cfg.spectral_ridge * max_eig_g)
        .max(1e-8);

    let mut g_reg = g64.clone();
    for i in 0..k {
        g_reg[i * k + i] += lam;
    }

    let chol_res = cholesky_factor_f64(&g_reg, k);
    let (chol_opt, inv_sqrt_opt, used_eigh_fallback) = match chol_res {
        Ok(l) => (Some(l), None, false),
        Err(_) => {
            let (evals_fb, evecs_fb) = sym_eigh_f64(&g_reg, k)?;
            let floor = (lam * 0.5).max(1e-12);
            let mut inv_sqrt = vec![0.0f64; k * k];
            for i in 0..k {
                for j in i..k {
                    let mut acc = 0.0;
                    for p in 0..k {
                        let s_inv = 1.0 / evals_fb[p].max(floor).sqrt();
                        acc += evecs_fb[i * k + p] * s_inv * evecs_fb[j * k + p];
                    }
                    inv_sqrt[i * k + j] = acc;
                    inv_sqrt[j * k + i] = acc;
                }
            }
            (None, Some(inv_sqrt), true)
        }
    };

    let r_out = cfg.rank.min(k).min(d_out).min(d_in);
    let r64_t = transpose_f64(&r64, d_out, k); // [k, d_out]
    let q64_t = transpose_f64(&q64, d_in, k); // [k, d_in]

    let (mut a_mat, mut b_mat, top_vals) = if cfg.use_rrr {
        // y_t [k, d_out] = L^{-1} R^T (or inv_sqrt @ R^T)
        let y_t = match (&chol_opt, &inv_sqrt_opt) {
            (Some(l), _) => solve_lower_tri_f64(l, &r64_t, k, d_out, false)?,
            (None, Some(isq)) => matmul_f64(isq, &r64_t, k, d_out, k),
            _ => unreachable!(),
        };
        // m_mat [k, k] = y_t @ y_t^T
        let y = transpose_f64(&y_t, k, d_out); // [d_out, k]
        let mut m_mat = matmul_f64(&y_t, &y, k, k, d_out);
        for i in 0..k {
            for j in (i + 1)..k {
                let avg = 0.5 * (m_mat[i * k + j] + m_mat[j * k + i]);
                m_mat[i * k + j] = avg;
                m_mat[j * k + i] = avg;
            }
        }
        let (eigvals_asc, eigvecs_asc) = sym_eigh_f64(&m_mat, k)?;
        let mut top_vals = Vec::with_capacity(r_out);
        let mut w_r = vec![0.0f64; k * r_out];
        for col in 0..r_out {
            let src = k - 1 - col;
            top_vals.push(eigvals_asc[src].max(0.0));
            for row in 0..k {
                w_r[row * r_out + col] = eigvecs_asc[row * k + src];
            }
        }
        let b_mat = matmul_f64(&y, &w_r, d_out, r_out, k); // [d_out, r_out]
        let a_q_t = match (&chol_opt, &inv_sqrt_opt) {
            (Some(l), _) => solve_lower_tri_f64(l, &w_r, k, r_out, true)?, // L^T X = w_r [k, r_out]
            (None, Some(isq)) => matmul_f64(isq, &w_r, k, r_out, k),
            _ => unreachable!(),
        };
        let a_q = transpose_f64(&a_q_t, k, r_out); // [r_out, k]
        let a_mat = matmul_f64(&a_q, &q64_t, r_out, d_in, k); // [r_out, d_in]
        (a_mat, b_mat, top_vals)
    } else {
        let c_t = match (&chol_opt, &inv_sqrt_opt) {
            (Some(l), _) => {
                let y = solve_lower_tri_f64(l, &r64_t, k, d_out, false)?;
                solve_lower_tri_f64(l, &y, k, d_out, true)?
            }
            (None, Some(isq)) => {
                let tmp = matmul_f64(isq, &r64_t, k, d_out, k);
                matmul_f64(isq, &tmp, k, d_out, k)
            }
            _ => unreachable!(),
        };
        let c_mat = transpose_f64(&c_t, k, d_out); // [d_out, k]
        let mut m_mat = matmul_f64(&c_t, &c_mat, k, k, d_out); // C^T C [k, k]
        for i in 0..k {
            for j in (i + 1)..k {
                let avg = 0.5 * (m_mat[i * k + j] + m_mat[j * k + i]);
                m_mat[i * k + j] = avg;
                m_mat[j * k + i] = avg;
            }
        }
        let (eigvals_asc, eigvecs_asc) = sym_eigh_f64(&m_mat, k)?;
        let mut top_vals = Vec::with_capacity(r_out);
        let mut v_r = vec![0.0f64; k * r_out];
        for col in 0..r_out {
            let src = k - 1 - col;
            top_vals.push(eigvals_asc[src].max(0.0));
            for row in 0..k {
                v_r[row * r_out + col] = eigvecs_asc[row * k + src];
            }
        }
        let v_r_t = transpose_f64(&v_r, k, r_out); // [r_out, k]
        let a_mat = matmul_f64(&v_r_t, &q64_t, r_out, d_in, k); // [r_out, d_in]
        let b_mat = matmul_f64(&c_mat, &v_r, d_out, r_out, k); // [d_out, r_out]
        (a_mat, b_mat, top_vals)
    };

    if cfg.balance_factors && r_out > 0 {
        for i in 0..r_out {
            let a_norm = a_mat[i * d_in..(i + 1) * d_in]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-8);
            let b_norm = (0..d_out)
                .map(|r| b_mat[r * r_out + i].powi(2))
                .sum::<f64>()
                .sqrt()
                .max(1e-8);
            let row_scale = (b_norm / a_norm).sqrt();
            for c in 0..d_in {
                a_mat[i * d_in + c] *= row_scale;
            }
            for r in 0..d_out {
                b_mat[r * r_out + i] /= row_scale;
            }
        }
    }

    let u0_ref = match (&u0_64_vec, u0) {
        (Some(v), Some(u)) => Some((v.as_slice(), u.r)),
        _ => None,
    };
    let orth_err = compute_nullspace_orthogonality_error(&a_mat, r_out, d_in, u0_ref);

    // Compute exact ||B A||_F^2 = sum((B^T B) * (A A^T))
    let mut btb_aat = 0.0f64;
    for i in 0..r_out {
        for j in 0..r_out {
            let b_dot: f64 = (0..d_out).map(|r| b_mat[r * r_out + i] * b_mat[r * r_out + j]).sum();
            let a_dot: f64 = (0..d_in).map(|c| a_mat[i * d_in + c] * a_mat[j * d_in + c]).sum();
            btb_aat += b_dot * a_dot;
        }
    }
    let delta_fro = btb_aat.max(0.0).sqrt();

    let (ev_g_reg, _) = sym_eigh_f64(&g_reg, k)?;
    let g_min = ev_g_reg.first().copied().unwrap_or(1e-12).max(1e-12);
    let g_max = ev_g_reg.last().copied().unwrap_or(1e-12).max(1e-12);
    let cond_g = g_max / g_min;

    let top_max = top_vals.first().copied().unwrap_or(0.0).max(1e-12);
    let eff_rank = top_vals.iter().filter(|&&v| v > 1e-10 * top_max).count();

    let a_out: Vec<f32> = a_mat.into_iter().map(|v| v as f32).collect();
    let b_out: Vec<f32> = b_mat.into_iter().map(|v| v as f32).collect();
    if a_out.iter().any(|v| !v.is_finite()) || b_out.iter().any(|v| !v.is_finite()) {
        return Ok(zero_result(true));
    }

    Ok((
        LoraDelta {
            down: a_out,
            up: b_out,
            rank: r_out,
            in_dim: d_in,
            out_dim: d_out,
        },
        WoodburySolveDiag {
            orthogonality_err: orth_err,
            delta_fro,
            effective_rank: eff_rank,
            cond_g,
            effective_lambda: lam,
            mean_diag_norm: mean_diag,
            max_eig_g,
            non_finite_skipped: false,
            used_eigh_fallback,
            used_rrr: cfg.use_rrr,
        },
    ))
}

/// GPU-resident streaming Woodbury accumulator `(Q [d_in, k], G [k, k], R [d_out, k])`.
pub struct WoodburyTargetStats {
    pub name: String,
    pub block_idx: usize,
    pub kind: LoraTargetKind,
    pub d_in: usize,
    pub d_out: usize,
    pub k: usize,
    pub q_host: Vec<f32>,
    pub d_q: GpuBuf,
    pub d_g: GpuBuf,
    pub d_r: GpuBuf,
    pub total_weight: f64,
    pub total_tokens: usize,
    pub tainted: bool,
}

impl WoodburyTargetStats {
    pub fn new(
        block_idx: usize,
        kind: LoraTargetKind,
        q_host: Vec<f32>,
        d_in: usize,
        d_out: usize,
        k: usize,
    ) -> Result<Self, String> {
        if q_host.len() != d_in.saturating_mul(k) || k == 0 {
            return Err(format!(
                "WoodburyTargetStats::new invalid q_host len {} != {}*{k}",
                q_host.len(),
                d_in
            ));
        }
        let mut d_q = GpuBuf::alloc_f32(d_in * k)?;
        let mut d_g = GpuBuf::alloc_f32(k * k)?;
        let mut d_r = GpuBuf::alloc_f32(d_out * k)?;
        d_q.copy_from_f32(&q_host)?;
        d_g.zero()?;
        d_r.zero()?;
        Ok(Self {
            name: layer_name(block_idx, kind),
            block_idx,
            kind,
            d_in,
            d_out,
            k,
            q_host,
            d_q,
            d_g,
            d_r,
            total_weight: 0.0,
            total_tokens: 0,
            tainted: false,
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.d_g.zero()?;
        self.d_r.zero()?;
        self.total_weight = 0.0;
        self.total_tokens = 0;
        self.tainted = false;
        Ok(())
    }

    pub fn validate(
        &self,
        num_blocks: usize,
        dim: usize,
        mlp_hidden: usize,
        ctx_dim: usize,
        max_sketch_k: usize,
    ) -> Result<(), String> {
        if self.tainted {
            return Err(format!(
                "WoodburyTargetStats({}) is tainted from an earlier failed backward pass; call reset() before reusing",
                self.name
            ));
        }
        if self.block_idx >= num_blocks {
            return Err(format!(
                "WoodburyTargetStats({}) block_idx {} >= num_blocks {num_blocks}",
                self.name, self.block_idx
            ));
        }
        let (exp_in, exp_out) = self.kind.dims(dim, mlp_hidden, ctx_dim);
        if self.d_in != exp_in || self.d_out != exp_out {
            return Err(format!(
                "WoodburyTargetStats({}) dims mismatch: got {}x{}, expected {exp_in}x{exp_out}",
                self.name, self.d_in, self.d_out
            ));
        }
        if self.k == 0 || self.k > max_sketch_k {
            return Err(format!(
                "WoodburyTargetStats({}) invalid sketch k={} (expected 1..={max_sketch_k})",
                self.name, self.k
            ));
        }
        if self.q_host.len() != self.d_in * self.k
            || self.d_q.len_bytes() < self.d_in * self.k * std::mem::size_of::<f32>()
            || self.d_g.len_bytes() < self.k * self.k * std::mem::size_of::<f32>()
            || self.d_r.len_bytes() < self.d_out * self.k * std::mem::size_of::<f32>()
        {
            return Err(format!("WoodburyTargetStats({}) buffer size mismatch", self.name));
        }
        Ok(())
    }

    pub fn from_seed(
        block_idx: usize,
        kind: LoraTargetKind,
        d_in: usize,
        d_out: usize,
        sketch_dim: usize,
        u0: Option<&U0Tensor>,
        pass_seed: u64,
    ) -> Result<Self, String> {
        let name = layer_name(block_idx, kind);
        let layer_seed = pass_seed.wrapping_add(stable_name_seed(&name));
        let (q_host, k_eff) = build_nullspace_sketch(d_in, u0, sketch_dim, None, layer_seed)?;
        Self::new(block_idx, kind, q_host, d_in, d_out, k_eff)
    }

    /// Accumulates already-projected `d_xq [n_tok, k]` and `d_dy [n_tok, d_out]` (both FP32 on GPU) into `G` and `R`.
    /// Passing `r_weight != g_weight` supports `mlp.layer1` block-local Gauss-Newton scaling `s1` (`r_weight = g_weight * s1`).
    ///
    /// # Safety
    /// Caller must ensure `d_xq_f32` points to `>= n_tok * k` floats and `d_dy_f32` to `>= n_tok * d_out` floats.
    pub unsafe fn accumulate_projected_gpu(
        &mut self,
        dev: &CudaDevice,
        d_xq_f32: *const f32,
        d_dy_f32: *const f32,
        n_tok: usize,
        g_weight: f32,
        r_weight: f32,
    ) -> Result<(), String> {
        if self.tainted {
            return Err(format!(
                "WoodburyTargetStats({}) is tainted; call reset() before accumulating",
                self.name
            ));
        }
        if !g_weight.is_finite() || !r_weight.is_finite() || g_weight < 0.0 || r_weight < 0.0 {
            return Err(format!(
                "WoodburyTargetStats({}): invalid weights g_weight={g_weight}, r_weight={r_weight}",
                self.name
            ));
        }
        if n_tok == 0 || (g_weight == 0.0 && r_weight == 0.0) {
            return Ok(());
        }
        let k_i32 = i32::try_from(self.k).map_err(|_| format!("Woodbury k overflow: {}", self.k))?;
        let d_out_i32 = i32::try_from(self.d_out).map_err(|_| format!("Woodbury d_out overflow: {}", self.d_out))?;
        let n_tok_i32 = i32::try_from(n_tok).map_err(|_| format!("Woodbury n_tok overflow: {n_tok}"))?;
        if g_weight > 0.0 {
            dev.gemm_f32_raw(
                d_xq_f32,
                d_xq_f32,
                self.d_g.as_f32_mut_ptr(),
                k_i32,
                k_i32,
                n_tok_i32,
                true,
                false,
                g_weight,
                1.0,
            )?;
        }
        if r_weight > 0.0 {
            dev.gemm_f32_raw(
                d_dy_f32,
                d_xq_f32,
                self.d_r.as_f32_mut_ptr(),
                d_out_i32,
                k_i32,
                n_tok_i32,
                true,
                false,
                r_weight,
                1.0,
            )?;
        }
        if g_weight > 0.0 {
            self.total_weight += (g_weight as f64) * (n_tok as f64);
            self.total_tokens += n_tok;
        }
        Ok(())
    }

    pub fn download_g_r(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let g = self.d_g.copy_to_f32(self.k * self.k)?;
        let r = self.d_r.copy_to_f32(self.d_out * self.k)?;
        Ok((g, r))
    }

    pub fn solve_and_compress(
        &self,
        cfg: &WoodburySolveConfig,
        u0: Option<&U0Tensor>,
    ) -> Result<(LoraDelta, WoodburySolveDiag), String> {
        if self.tainted {
            return Err(format!(
                "WoodburyTargetStats({}) is tainted; cannot solve_and_compress",
                self.name
            ));
        }
        let (g_host, r_host) = self.download_g_r()?;
        solve_and_compress_host(
            &self.q_host,
            &g_host,
            &r_host,
            self.d_in,
            self.d_out,
            self.k,
            self.total_weight,
            self.total_tokens,
            cfg,
            u0,
        )
    }
}

/// Combines `B_prev @ A_prev + alpha_step * (B_new @ A_new)` via exact thin QR-SVD back to `rank`,
/// preserving `U0` row-space orthogonality (`woodbury.py::merge_multipass_loras`).
pub fn merge_multipass_loras(
    prev_loras: &BTreeMap<String, LoraDelta>,
    new_loras: &BTreeMap<String, LoraDelta>,
    alpha_step: f64,
    target_rank: usize,
    u0_map: Option<&BTreeMap<String, U0Tensor>>,
) -> Result<BTreeMap<String, LoraDelta>, String> {
    for (k, d) in prev_loras {
        d.validate().map_err(|e| format!("merge_multipass_loras prev[{k}]: {e}"))?;
    }
    for (k, d) in new_loras {
        d.validate().map_err(|e| format!("merge_multipass_loras new[{k}]: {e}"))?;
    }
    if prev_loras.is_empty() {
        let mut out = BTreeMap::new();
        for (k, d) in new_loras {
            out.insert(
                k.clone(),
                LoraDelta {
                    down: d.down.clone(),
                    up: d.up.iter().map(|&v| v * (alpha_step as f32)).collect(),
                    rank: d.rank,
                    in_dim: d.in_dim,
                    out_dim: d.out_dim,
                },
            );
        }
        return Ok(out);
    }

    let mut keys: Vec<String> = prev_loras.keys().cloned().collect();
    for k in new_loras.keys() {
        if !prev_loras.contains_key(k) {
            keys.push(k.clone());
        }
    }
    keys.sort();
    keys.dedup();

    let mut merged = BTreeMap::new();
    for k in keys {
        match (prev_loras.get(&k), new_loras.get(&k)) {
            (Some(d1), None) => {
                merged.insert(k, d1.clone());
            }
            (None, Some(d2)) => {
                merged.insert(
                    k,
                    LoraDelta {
                        down: d2.down.clone(),
                        up: d2.up.iter().map(|&v| v * (alpha_step as f32)).collect(),
                        rank: d2.rank,
                        in_dim: d2.in_dim,
                        out_dim: d2.out_dim,
                    },
                );
            }
            (Some(d1), Some(d2)) => {
                if d1.in_dim != d2.in_dim || d1.out_dim != d2.out_dim {
                    return Err(format!("merge_multipass_loras dim mismatch on {k}"));
                }
                let d_in = d1.in_dim;
                let d_out = d1.out_dim;
                let r1 = d1.rank;
                let r2 = d2.rank;
                let r_sum = r1 + r2;

                // a_stack_t [d_in, r1 + r2] directly (columns are rows of A1 and A2)
                let mut a_t = vec![0.0f64; d_in * r_sum];
                for c in 0..r1 {
                    for d in 0..d_in {
                        a_t[d * r_sum + c] = d1.down[c * d_in + d] as f64;
                    }
                }
                for c in 0..r2 {
                    for d in 0..d_in {
                        a_t[d * r_sum + r1 + c] = d2.down[c * d_in + d] as f64;
                    }
                }

                // b_stack [d_out, r1 + r2]
                let mut b_stack = vec![0.0f64; d_out * r_sum];
                for r in 0..d_out {
                    for c in 0..r1 {
                        b_stack[r * r_sum + c] = d1.up[r * r1 + c] as f64;
                    }
                    for c in 0..r2 {
                        b_stack[r * r_sum + r1 + c] = (d2.up[r * r2 + c] as f64) * alpha_step;
                    }
                }

                let u0_opt = u0_map.and_then(|m| m.get(&k)).filter(|u| u.r > 0 && !u.data.is_empty());
                let u0_f64: Option<Vec<f64>> =
                    u0_opt.map(|u| u.data.iter().map(|&v| v as f64).collect());
                if let (Some(u_vec), Some(u)) = (&u0_f64, u0_opt) {
                    project_out_u0_f64(&mut a_t, d_in, r_sum, u_vec, u.r)?;
                }

                let (qa, ra) = qr_reduced_f64(&a_t, d_in, r_sum)?; // qa [d_in, s1], ra [s1, r_sum]
                let s1 = d_in.min(r_sum);
                let (qb, rb) = qr_reduced_f64(&b_stack, d_out, r_sum)?; // qb [d_out, s2], rb [s2, r_sum]
                let s2 = d_out.min(r_sum);

                // core [s2, s1] = rb @ ra^T
                let ra_t = transpose_f64(&ra, s1, r_sum);
                let core = matmul_f64(&rb, &ra_t, s2, s1, r_sum);
                let (u_c, s_c, vt_c) = thin_svd_f64(&core, s2, s1)?;
                let k_core = s2.min(s1);
                let r_keep = target_rank.min(s_c.len()).min(k_core);

                // b_out [d_out, r_keep] = qb @ (u_c[:, :r_keep] * sqrt(s_c))
                let mut u_scaled = vec![0.0f64; s2 * r_keep];
                for r in 0..s2 {
                    for c in 0..r_keep {
                        u_scaled[r * r_keep + c] = u_c[r * k_core + c] * s_c[c].max(0.0).sqrt();
                    }
                }
                let b_out = matmul_f64(&qb, &u_scaled, d_out, r_keep, s2);

                // a_out [r_keep, d_in] = (sqrt(s_c) * vt_c[:r_keep, :]) @ qa^T
                let mut vt_scaled = vec![0.0f64; r_keep * s1];
                for r in 0..r_keep {
                    let sq = s_c[r].max(0.0).sqrt();
                    for c in 0..s1 {
                        vt_scaled[r * s1 + c] = sq * vt_c[r * s1 + c];
                    }
                }
                let qa_t = transpose_f64(&qa, d_in, s1);
                let a_out = matmul_f64(&vt_scaled, &qa_t, r_keep, d_in, s1);

                let a_final = if let (Some(u_vec), Some(u)) = (&u0_f64, u0_opt) {
                    let mut a_out_t = transpose_f64(&a_out, r_keep, d_in);
                    project_out_u0_f64(&mut a_out_t, d_in, r_keep, u_vec, u.r)?;
                    transpose_f64(&a_out_t, d_in, r_keep)
                } else {
                    a_out
                };

                merged.insert(
                    k,
                    LoraDelta {
                        down: a_final.into_iter().map(|v| v as f32).collect(),
                        up: b_out.into_iter().map(|v| v as f32).collect(),
                        rank: r_keep,
                        in_dim: d_in,
                        out_dim: d_out,
                    },
                );
            }
            (None, None) => {}
        }
    }
    Ok(merged)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solve_and_compress_rrr_and_ridge_nullspace() {
        let d_in = 32;
        let d_out = 24;
        let r0 = 4;
        let k = 12;
        let rank = 4;
        let mut rng = SplitMix64::new(314);
        let u_raw: Vec<f64> = (0..d_in * r0).map(|_| rng.next_normal_f64()).collect();
        let (u0_64, _) = qr_reduced_f64(&u_raw, d_in, r0).unwrap();
        let u0 = U0Tensor {
            data: u0_64.iter().map(|&v| v as f32).collect(),
            d_in,
            r: r0,
        };
        let (q_f32, k_eff) = build_nullspace_sketch(d_in, Some(&u0), k, None, 99).unwrap();
        assert_eq!(k_eff, k);

        // Synthetic batches X [n_tok, d_in], W_true rank-3 in nullspace
        let n_tok = 80;
        let mut w_true = vec![0.0f64; d_in * d_out];
        for _ in 0..3 {
            let u_col: Vec<f64> = (0..d_out).map(|_| rng.next_normal_f64()).collect();
            let mut v_row: Vec<f64> = (0..d_in).map(|_| rng.next_normal_f64()).collect();
            project_out_u0_f64(&mut v_row, d_in, 1, &u0_64, r0).unwrap();
            for d in 0..d_in {
                for o in 0..d_out {
                    w_true[d * d_out + o] += v_row[d] * u_col[o];
                }
            }
        }
        let mut g_host = vec![0.0f32; k * k];
        let mut r_host = vec![0.0f32; d_out * k];
        for _ in 0..n_tok {
            let x: Vec<f64> = (0..d_in).map(|_| rng.next_normal_f64()).collect();
            let xq: Vec<f64> = (0..k)
                .map(|c| (0..d_in).map(|d| x[d] * (q_f32[d * k + c] as f64)).sum())
                .collect();
            let dy: Vec<f64> = (0..d_out)
                .map(|o| (0..d_in).map(|d| x[d] * w_true[d * d_out + o]).sum())
                .collect();
            for i in 0..k {
                for j in 0..k {
                    g_host[i * k + j] += (xq[i] * xq[j]) as f32;
                }
            }
            for o in 0..d_out {
                for j in 0..k {
                    r_host[o * k + j] += (dy[o] * xq[j]) as f32;
                }
            }
        }

        for use_rrr in [true, false] {
            let cfg = WoodburySolveConfig {
                ridge_lambda: 1e-4,
                rank,
                rel_ridge: 1e-3,
                spectral_ridge: 0.0,
                use_rrr,
                balance_factors: true,
            };
            let (delta, diag) = solve_and_compress_host(
                &q_f32,
                &g_host,
                &r_host,
                d_in,
                d_out,
                k,
                n_tok as f64,
                n_tok,
                &cfg,
                Some(&u0),
            )
            .unwrap();
            assert!(diag.orthogonality_err < 1e-6, "orth_err={}", diag.orthogonality_err);
            assert!(diag.delta_fro > 0.0);
            assert!(!diag.used_eigh_fallback);
            assert_eq!(delta.rank, rank);
        }

        // L5: Exercise Cholesky-failure eigh fallback on both RRR and non-RRR with an indefinite G.
        let mut g_indef = vec![0.0f32; k * k];
        for i in 0..k {
            g_indef[i * k + i] = 1.0f32;
        }
        g_indef[0] = -10.0f32; // after /denom + lam (~0.25), eigenvalue [0] remains strongly negative
        for &use_rrr in &[true, false] {
            let cfg_fb = WoodburySolveConfig {
                ridge_lambda: 1e-2,
                rank: 4,
                rel_ridge: 0.0,
                spectral_ridge: 0.0,
                use_rrr,
                balance_factors: true,
            };
            let (d_fb, diag_fb) = solve_and_compress_host(
                &q_f32, &g_indef, &r_host, d_in, d_out, k, 1.0, n_tok, &cfg_fb, Some(&u0),
            )
            .unwrap();
            assert!(diag_fb.used_eigh_fallback, "expected eigh fallback for use_rrr={use_rrr}");
            assert!(!diag_fb.non_finite_skipped);
            assert!(d_fb.down.iter().all(|v| v.is_finite()));
            assert!(d_fb.up.iter().all(|v| v.is_finite()));
        }

        // L10 + M4 + M5/L13 guards
        assert!(reorthogonalize_qr_against_u0_f64(&vec![0.0; 16], 4, 4, None, &vec![0.0; 16]).is_ok());
        assert!(reorthogonalize_qr_against_u0_f64(&vec![0.0; 12], 3, 4, None, &vec![0.0; 12]).is_err());

        let mut bad_merge = BTreeMap::new();
        bad_merge.insert(
            "blocks.0.mlp.layer1".to_string(),
            LoraDelta {
                down: vec![0.0; 1], // broken shape
                up: vec![0.0; d_out * 2],
                rank: 2,
                in_dim: d_in,
                out_dim: d_out,
            },
        );
        assert!(merge_multipass_loras(&BTreeMap::new(), &bad_merge, 1.0, 2, None).is_err());

        let dev = CudaDevice::init(0).expect("cuda init");
        let mut stats = WoodburyTargetStats::from_seed(0, LoraTargetKind::SelfQ, 16, 16, 4, None, 1).unwrap();
        assert!(unsafe { stats.accumulate_projected_gpu(&dev, std::ptr::null(), std::ptr::null(), 4, -1.0, 1.0) }.is_err());
        assert!(unsafe { stats.accumulate_projected_gpu(&dev, std::ptr::null(), std::ptr::null(), 4, f32::NAN, 1.0) }.is_err());
        stats.tainted = true;
        assert!(stats.solve_and_compress(&WoodburySolveConfig::default(), None).is_err());
        stats.reset().unwrap();
        assert!(!stats.tainted);

        // Let's also test merge_multipass_loras exact reconstruction when r1 + r2 <= target_rank
        let cfg = WoodburySolveConfig {
            rank: 2,
            ..Default::default()
        };
        let (d1, _) = solve_and_compress_host(
            &q_f32, &g_host, &r_host, d_in, d_out, k, n_tok as f64, n_tok, &cfg, Some(&u0),
        )
        .unwrap();
        let (d2, _) = solve_and_compress_host(
            &q_f32, &g_host, &r_host, d_in, d_out, k, n_tok as f64, n_tok, &cfg, Some(&u0),
        )
        .unwrap();
        let mut p1 = BTreeMap::new();
        p1.insert("blocks.0.mlp.layer1".to_string(), d1.clone());
        let mut p2 = BTreeMap::new();
        p2.insert("blocks.0.mlp.layer1".to_string(), d2.clone());
        let mut u_map = BTreeMap::new();
        u_map.insert("blocks.0.mlp.layer1".to_string(), u0.clone());

        let merged = merge_multipass_loras(&p1, &p2, 0.5, 4, Some(&u_map)).unwrap();
        let dm = &merged["blocks.0.mlp.layer1"];
        assert_eq!(dm.rank, 4);
        // Check B_m @ A_m == B1 @ A1 + 0.5 * B2 @ A2
        let mut max_diff = 0.0f64;
        for o in 0..d_out {
            for i in 0..d_in {
                let wm: f64 = (0..dm.rank)
                    .map(|r| (dm.up[o * dm.rank + r] as f64) * (dm.down[r * d_in + i] as f64))
                    .sum();
                let w1: f64 = (0..d1.rank)
                    .map(|r| (d1.up[o * d1.rank + r] as f64) * (d1.down[r * d_in + i] as f64))
                    .sum();
                let w2: f64 = (0..d2.rank)
                    .map(|r| (d2.up[o * d2.rank + r] as f64) * (d2.down[r * d_in + i] as f64))
                    .sum();
                max_diff = max_diff.max((wm - (w1 + 0.5 * w2)).abs());
            }
        }
        assert!(max_diff < 1e-4, "merge reconstruction max_diff={max_diff}");
        let a_m64: Vec<f64> = dm.down.iter().map(|&v| v as f64).collect();
        let orth_m = compute_nullspace_orthogonality_error(&a_m64, dm.rank, d_in, Some((&u0_64, r0)));
        assert!(orth_m < 1e-6, "merged orth_err={orth_m}");
    }
}
