//! Optimizers (`YunagiNorMuon`, `AdamW`), `TauSchedule`, U0 row-space projection, and grad clipping
//! matching `tsuki_anima/yunagi_muon.py` and `tsuki_anima/phase_a_attn.py`.

use std::f64::consts::PI;

use crate::linalg::damped_spectral_orthogonalize_f32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TauSchedule {
    Constant,
    Cosine,
    Linear,
}

impl TauSchedule {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "constant" => Ok(Self::Constant),
            "cosine" => Ok(Self::Cosine),
            "linear" => Ok(Self::Linear),
            _ => Err(format!("Unknown tau_schedule: {s:?} (expected constant|cosine|linear)")),
        }
    }
}

/// Computes step-scheduled DSO noise floor `tau` matching `yunagi_muon.py::compute_scheduled_tau` (lines 16-50).
/// Supports `warmup_steps`, both decreasing (`tau_end < tau_start`) and increasing (`tau_end > tau_start`),
/// and validates non-negative finite `tau_start`/`tau_end`.
pub fn compute_scheduled_tau(
    step: usize,
    total_steps: usize,
    tau_start: f64,
    tau_end: Option<f64>,
    schedule: TauSchedule,
    warmup_steps: usize,
) -> Result<f64, String> {
    if !tau_start.is_finite() || tau_start < 0.0 {
        return Err(format!("tau_start must be finite and >= 0.0, got {tau_start}"));
    }
    if let Some(t1) = tau_end {
        if !t1.is_finite() || t1 < 0.0 {
            return Err(format!("tau_end must be finite and >= 0.0, got {t1}"));
        }
    }
    let Some(t1) = tau_end else {
        return Ok(tau_start);
    };
    if schedule == TauSchedule::Constant || total_steps <= 1 {
        return Ok(tau_start);
    }

    let warmup = warmup_steps.min(total_steps.saturating_sub(1));
    if step < warmup {
        return Ok(tau_start);
    }

    let denom = total_steps.saturating_sub(1).saturating_sub(warmup).max(1);
    let progress = ((step - warmup) as f64 / denom as f64).clamp(0.0, 1.0);
    Ok(match schedule {
        TauSchedule::Constant => tau_start,
        TauSchedule::Linear => tau_start + (t1 - tau_start) * progress,
        TauSchedule::Cosine => t1 + (tau_start - t1) * 0.5 * (1.0 + (PI * progress).cos()),
    })
}

/// Norm-preserving NorMuon row/col second-moment variance reduction matching `yunagi_muon.py:117-157`.
pub fn normuon_variance_reduce(
    u: &[f32],
    v_state: &mut [f32],
    rows: usize,
    cols: usize,
    beta2: f64,
    eps: f64,
    active: bool,
) -> Result<Vec<f32>, String> {
    if u.len() != rows.saturating_mul(cols) {
        return Err(format!("normuon_variance_reduce: u.len {} != {}*{}", u.len(), rows, cols));
    }
    let use_row = rows >= cols;
    let expected_v = if use_row { rows } else { cols };
    if v_state.len() != expected_v {
        return Err(format!(
            "normuon_variance_reduce: v_state.len {} != {}",
            v_state.len(),
            expected_v
        ));
    }

    if !active {
        return Ok(u.to_vec());
    }

    let mut v_mean = vec![0.0f64; expected_v];
    if use_row {
        for r in 0..rows {
            let mut mean_sq = 0.0f64;
            for c in 0..cols {
                let val = u[r * cols + c] as f64;
                mean_sq += val * val;
            }
            v_mean[r] = mean_sq / (cols.max(1) as f64);
        }
    } else {
        for c in 0..cols {
            let mut mean_sq = 0.0f64;
            for r in 0..rows {
                let val = u[r * cols + c] as f64;
                mean_sq += val * val;
            }
            v_mean[c] = mean_sq / (rows.max(1) as f64);
        }
    }

    let mut v_clamped = vec![0.0f64; expected_v];
    let mut vn = 0.0f64;
    let mut vnew = 0.0f64;
    for i in 0..expected_v {
        let updated = beta2 * (v_state[i] as f64) + (1.0 - beta2) * v_mean[i];
        v_state[i] = updated as f32;
        let vc = (v_state[i] as f64).max(eps);
        v_clamped[i] = vc;
        vn += v_mean[i];
        vnew += v_mean[i] / vc;
    }

    if !(vn > 1e-14 && vnew > 1e-14) {
        return Ok(u.to_vec());
    }

    let norm_factor = (vn / vnew.max(1e-14)).sqrt();
    let mut out = vec![0.0f32; u.len()];
    if use_row {
        for r in 0..rows {
            let sc = (1.0 / v_clamped[r].sqrt()) * norm_factor;
            for c in 0..cols {
                out[r * cols + c] = ((u[r * cols + c] as f64) * sc) as f32;
            }
        }
    } else {
        for r in 0..rows {
            for c in 0..cols {
                let sc = (1.0 / v_clamped[c].sqrt()) * norm_factor;
                out[r * cols + c] = ((u[r * cols + c] as f64) * sc) as f32;
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct YunagiNorMuonConfig {
    pub lr: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub beta2: f64,
    pub weight_decay: f64,
    pub cautious_wd: bool,
    pub rms_scale: f64,
    pub eps: f64,
    pub tau_start: f64,
    pub tau_end: Option<f64>,
    pub tau_schedule: TauSchedule,
    pub tau_warmup_steps: usize,
    pub frob_snap: bool,
    pub use_normuon: bool,
    pub total_steps: usize,
}

impl Default for YunagiNorMuonConfig {
    fn default() -> Self {
        Self {
            lr: 1.5e-4,
            momentum: 0.90,
            nesterov: true,
            beta2: 0.95,
            weight_decay: 0.01,
            cautious_wd: true,
            rms_scale: 0.2,
            eps: 1e-10,
            tau_start: 0.2,
            tau_end: None,
            tau_schedule: TauSchedule::Constant,
            tau_warmup_steps: 0,
            frob_snap: true,
            use_normuon: true,
            total_steps: 1000,
        }
    }
}

impl YunagiNorMuonConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(format!("Invalid YunagiNorMuon lr: {}", self.lr));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(format!("Invalid YunagiNorMuon weight_decay: {}", self.weight_decay));
        }
        if !self.momentum.is_finite() || self.momentum < 0.0 || self.momentum >= 1.0 {
            return Err(format!("Invalid YunagiNorMuon momentum: {}", self.momentum));
        }
        if !self.beta2.is_finite() || self.beta2 < 0.0 || self.beta2 >= 1.0 {
            return Err(format!("Invalid YunagiNorMuon beta2: {}", self.beta2));
        }
        if !self.rms_scale.is_finite() || self.rms_scale <= 0.0 {
            return Err(format!("Invalid YunagiNorMuon rms_scale: {}", self.rms_scale));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(format!("Invalid YunagiNorMuon eps: {}", self.eps));
        }
        if !self.tau_start.is_finite() || self.tau_start < 0.0 {
            return Err(format!("Invalid YunagiNorMuon tau_start: {}", self.tau_start));
        }
        if let Some(t1) = self.tau_end {
            if !t1.is_finite() || t1 < 0.0 {
                return Err(format!("Invalid YunagiNorMuon tau_end: {t1}"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MuonParamState {
    pub momentum_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
}

impl MuonParamState {
    pub fn new(rows: usize, cols: usize) -> Self {
        let v_len = if rows >= cols { rows } else { cols };
        Self {
            momentum_buf: vec![0.0f32; rows * cols],
            v_buf: vec![0.0f32; v_len],
        }
    }
}

pub struct YunagiNorMuon {
    pub cfg: YunagiNorMuonConfig,
    pub step_count: usize,
}

impl YunagiNorMuon {
    pub fn try_new(cfg: YunagiNorMuonConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self { cfg, step_count: 0 })
    }

    pub fn new(cfg: YunagiNorMuonConfig) -> Self {
        assert!(cfg.validate().is_ok(), "Invalid YunagiNorMuonConfig");
        Self { cfg, step_count: 0 }
    }

    pub fn current_tau(&self) -> Result<f64, String> {
        compute_scheduled_tau(
            self.step_count,
            self.cfg.total_steps,
            self.cfg.tau_start,
            self.cfg.tau_end,
            self.cfg.tau_schedule,
            self.cfg.tau_warmup_steps,
        )
    }

    /// Updates a single 2D matrix `w [rows, cols]` in-place using gradient `grad [rows, cols]`.
    /// Optional `u0_proj` is `(&[f32], k)` where `u0` has shape `[cols, k]` (orthonormal columns);
    /// projects `U` onto the right orthogonal complement `U - (U @ u0) @ u0^T`.
    pub fn step_matrix(
        &self,
        w: &mut [f32],
        grad: &[f32],
        rows: usize,
        cols: usize,
        state: &mut MuonParamState,
        u0_proj: Option<(&[f32], usize)>,
        lr_mult: f64,
    ) -> Result<(), String> {
        self.cfg.validate()?;
        let n = rows.saturating_mul(cols);
        if w.len() != n || grad.len() != n || state.momentum_buf.len() != n {
            return Err(format!("YunagiNorMuon::step_matrix size mismatch for [{rows}, {cols}]"));
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err("YunagiNorMuon::step_matrix: non-finite gradient".to_string());
        }
        if let Some((u0, rank0)) = u0_proj {
            if rank0 > 0 && u0.len() != cols.saturating_mul(rank0) {
                return Err(format!(
                    "YunagiNorMuon::step_matrix u0 shape mismatch: len {} != {cols}*{rank0}",
                    u0.len()
                ));
            }
        }

        let m = self.cfg.momentum;
        let mut u = vec![0.0f32; n];
        for i in 0..n {
            let g = grad[i] as f64;
            let buf_new = m * (state.momentum_buf[i] as f64) + (1.0 - m) * g;
            state.momentum_buf[i] = buf_new as f32;
            u[i] = if self.cfg.nesterov {
                ((1.0 - m) * g + m * buf_new) as f32
            } else {
                buf_new as f32
            };
        }

        let mut is_nonzero = frob_norm_f32(&u) > 1e-12;
        let use_row = rows >= cols;
        if let Some((u0, rank0)) = u0_proj {
            if rank0 > 0 {
                project_rows_out_of_u0_f32(&mut u, rows, cols, u0, rank0)?;
                is_nonzero = is_nonzero && (frob_norm_f32(&u) > 1e-12);
            }
        }

        let mut ortho = if !is_nonzero {
            vec![0.0f32; n]
        } else {
            let tau = self.current_tau()?;
            let mut out = damped_spectral_orthogonalize_f32(&u, rows, cols, tau, self.cfg.frob_snap)?;
            if self.cfg.use_normuon && self.cfg.beta2 > 0.0 {
                out = normuon_variance_reduce(
                    &out,
                    &mut state.v_buf,
                    rows,
                    cols,
                    self.cfg.beta2,
                    self.cfg.eps,
                    true,
                )?;
                if let Some((u0, rank0)) = u0_proj {
                    if !use_row && rank0 > 0 {
                        project_rows_out_of_u0_f32(&mut out, rows, cols, u0, rank0)?;
                        let norm = frob_norm_f32(&out);
                        if norm > 1e-12 {
                            let target = (rows.min(cols) as f64).sqrt();
                            let s = (target / norm) as f32;
                            for v in &mut out {
                                *v *= s;
                            }
                        } else {
                            out.fill(0.0);
                        }
                    }
                }
            }
            out
        };

        if !is_nonzero {
            ortho.fill(0.0);
        }

        let eff_lr = self.cfg.lr * lr_mult;
        let scale = self.cfg.rms_scale * (rows.max(cols) as f64).sqrt();
        let wd = self.cfg.weight_decay;

        for i in 0..n {
            let u_val = ortho[i] as f64;
            let w_val = w[i] as f64;
            if wd > 0.0 {
                if self.cfg.cautious_wd {
                    let decay = if (u_val * w_val) > 0.0 { wd * w_val } else { 0.0 };
                    w[i] = (w_val - eff_lr * (u_val * scale + decay)) as f32;
                } else {
                    w[i] = (w_val * (1.0 - eff_lr * wd) - eff_lr * scale * u_val) as f32;
                }
            } else {
                w[i] = (w_val - eff_lr * scale * u_val) as f32;
            }
        }
        Ok(())
    }

    pub fn advance_step(&mut self) {
        self.step_count += 1;
    }
}

#[inline]
pub fn frob_norm_f32(x: &[f32]) -> f64 {
    x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt()
}

/// Strictly removes `u0` (`[cols, k]` orthonormal columns) components from the row space of `mat` (`[rows, cols]`):
/// `mat <- mat - (mat @ u0) @ u0^T` in FP64 (matching `phase_a_attn.py::_project_rows_out_of_u0`).
pub fn project_rows_out_of_u0_f32(
    mat: &mut [f32],
    rows: usize,
    cols: usize,
    u0: &[f32],
    k: usize,
) -> Result<(), String> {
    if mat.len() != rows.saturating_mul(cols) {
        return Err(format!("project_rows_out_of_u0_f32: mat len {} != {rows}*{cols}", mat.len()));
    }
    if u0.len() != cols.saturating_mul(k) {
        return Err(format!("project_rows_out_of_u0_f32: u0 len {} != {cols}*{k}", u0.len()));
    }
    if k == 0 || rows == 0 || cols == 0 {
        return Ok(());
    }
    let mut proj = vec![0.0f64; rows * k];
    for r in 0..rows {
        let m_row = &mat[r * cols..(r + 1) * cols];
        let p_row = &mut proj[r * k..(r + 1) * k];
        for c in 0..cols {
            let mv = m_row[c] as f64;
            let u_row = &u0[c * k..(c + 1) * k];
            for j in 0..k {
                p_row[j] += mv * (u_row[j] as f64);
            }
        }
    }
    for r in 0..rows {
        let m_row = &mut mat[r * cols..(r + 1) * cols];
        let p_row = &proj[r * k..(r + 1) * k];
        for c in 0..cols {
            let u_row = &u0[c * k..(c + 1) * k];
            let mut sub = 0.0f64;
            for j in 0..k {
                sub += p_row[j] * (u_row[j] as f64);
            }
            m_row[c] = ((m_row[c] as f64) - sub) as f32;
        }
    }
    Ok(())
}

/// Global-L2 gradient norm clipping across arbitrary mutable FP32 gradient slices (matching `clip_grad_norm_`).
/// Returns the pre-clip global L2 norm.
pub fn clip_grad_norm_f32(grads: &mut [&mut [f32]], max_norm: f64) -> Result<f64, String> {
    if !max_norm.is_finite() || max_norm < 0.0 {
        return Err(format!("clip_grad_norm_f32 invalid max_norm: {max_norm}"));
    }
    let mut sq = 0.0f64;
    for g in grads.iter() {
        for &v in g.iter() {
            if !v.is_finite() {
                return Err("clip_grad_norm_f32: non-finite gradient".to_string());
            }
            let fv = v as f64;
            sq += fv * fv;
        }
    }
    let total_norm = sq.sqrt();
    if max_norm > 0.0 && total_norm > max_norm {
        let coef = (max_norm / (total_norm + 1e-12)) as f32;
        for g in grads.iter_mut() {
            for v in g.iter_mut() {
                *v *= coef;
            }
        }
    }
    Ok(total_norm)
}

#[derive(Debug, Clone)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

impl AdamWConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(format!("Invalid AdamW lr: {}", self.lr));
        }
        if !self.beta1.is_finite() || self.beta1 < 0.0 || self.beta1 >= 1.0 {
            return Err(format!("Invalid AdamW beta1: {}", self.beta1));
        }
        if !self.beta2.is_finite() || self.beta2 < 0.0 || self.beta2 >= 1.0 {
            return Err(format!("Invalid AdamW beta2: {}", self.beta2));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(format!("Invalid AdamW eps: {}", self.eps));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(format!("Invalid AdamW weight_decay: {}", self.weight_decay));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct AdamWParamState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamWParamState {
    pub fn new(len: usize) -> Self {
        Self {
            m: vec![0.0f32; len],
            v: vec![0.0f32; len],
        }
    }
}

pub struct AdamW {
    pub cfg: AdamWConfig,
    pub step_count: usize,
}

impl AdamW {
    pub fn try_new(cfg: AdamWConfig) -> Result<Self, String> {
        cfg.validate()?;
        Ok(Self { cfg, step_count: 0 })
    }

    pub fn new(cfg: AdamWConfig) -> Self {
        assert!(cfg.validate().is_ok(), "Invalid AdamWConfig");
        Self { cfg, step_count: 0 }
    }

    pub fn step_tensor(
        &self,
        w: &mut [f32],
        grad: &[f32],
        state: &mut AdamWParamState,
        lr_mult: f64,
    ) -> Result<(), String> {
        self.cfg.validate()?;
        let n = w.len();
        if grad.len() != n || state.m.len() != n || state.v.len() != n {
            return Err("AdamW::step_tensor size mismatch".to_string());
        }
        if grad.iter().any(|v| !v.is_finite()) {
            return Err("AdamW::step_tensor non-finite gradient".to_string());
        }
        let t = (self.step_count + 1) as i32;
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        let eff_lr = self.cfg.lr * lr_mult;
        let wd = self.cfg.weight_decay;

        for i in 0..n {
            let g = grad[i] as f64;
            let m_new = b1 * (state.m[i] as f64) + (1.0 - b1) * g;
            let v_new = b2 * (state.v[i] as f64) + (1.0 - b2) * (g * g);
            state.m[i] = m_new as f32;
            state.v[i] = v_new as f32;

            let m_hat = m_new / bc1;
            let v_hat = v_new / bc2;
            let w_val = w[i] as f64 * (1.0 - eff_lr * wd);
            w[i] = (w_val - eff_lr * m_hat / (v_hat.sqrt() + self.cfg.eps)) as f32;
        }
        Ok(())
    }

    pub fn advance_step(&mut self) {
        self.step_count += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_scheduled_tau_warmup_and_both_directions() {
        // Decreasing cosine with warmup_steps=2, total=11 -> progress=(step-2)/8
        assert!((compute_scheduled_tau(0, 11, 0.2, Some(0.05), TauSchedule::Cosine, 2).unwrap() - 0.2).abs() < 1e-12);
        assert!((compute_scheduled_tau(2, 11, 0.2, Some(0.05), TauSchedule::Cosine, 2).unwrap() - 0.2).abs() < 1e-12);
        assert!((compute_scheduled_tau(6, 11, 0.2, Some(0.05), TauSchedule::Cosine, 2).unwrap() - 0.125).abs() < 1e-12);
        assert!((compute_scheduled_tau(10, 11, 0.2, Some(0.05), TauSchedule::Cosine, 2).unwrap() - 0.05).abs() < 1e-12);

        // Increasing linear (tau_end > tau_start)
        assert!((compute_scheduled_tau(0, 11, 0.05, Some(0.25), TauSchedule::Linear, 0).unwrap() - 0.05).abs() < 1e-12);
        assert!((compute_scheduled_tau(5, 11, 0.05, Some(0.25), TauSchedule::Linear, 0).unwrap() - 0.15).abs() < 1e-12);
        assert!((compute_scheduled_tau(10, 11, 0.05, Some(0.25), TauSchedule::Linear, 0).unwrap() - 0.25).abs() < 1e-12);

        assert!(compute_scheduled_tau(0, 10, -0.1, None, TauSchedule::Constant, 0).is_err());
        assert!(compute_scheduled_tau(0, 10, 0.1, Some(-0.1), TauSchedule::Linear, 0).is_err());
    }

    #[test]
    fn test_normuon_preserves_frobenius_norm() {
        let u: Vec<f32> = (0..24).map(|i| (i as f32 - 11.5) * 0.25).collect();
        let before = frob_norm_f32(&u);
        let mut v_col = vec![0.0f32; 6];
        let out = normuon_variance_reduce(&u, &mut v_col, 4, 6, 0.95, 1e-10, true).unwrap();
        let after = frob_norm_f32(&out);
        assert!((before - after).abs() < 1e-4, "{before} vs {after}");
    }

    #[test]
    fn test_u0_projection_and_grad_clip() {
        // u0 = e_0 in R^4 ([4, 1])
        let u0 = vec![1.0f32, 0.0, 0.0, 0.0];
        let mut mat = vec![3.0f32, 1.0, 2.0, -1.0, -5.0, 4.0, 0.5, 2.0]; // 2x4
        project_rows_out_of_u0_f32(&mut mat, 2, 4, &u0, 1).unwrap();
        assert!(mat[0].abs() < 1e-6 && mat[4].abs() < 1e-6);
        assert!((mat[1] - 1.0).abs() < 1e-6 && (mat[5] - 4.0).abs() < 1e-6);

        let mut g1 = vec![3.0f32, 0.0];
        let mut g2 = vec![0.0f32, 4.0];
        let norm = clip_grad_norm_f32(&mut [&mut g1, &mut g2], 2.5).unwrap();
        assert!((norm - 5.0).abs() < 1e-6);
        assert!((g1[0] - 1.5).abs() < 1e-5 && (g2[1] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn test_yunagi_normuon_and_adamw_step() {
        let mut bad = YunagiNorMuonConfig::default();
        bad.momentum = 1.0;
        assert!(YunagiNorMuon::try_new(bad).is_err());

        let cfg = YunagiNorMuonConfig {
            lr: 0.01,
            weight_decay: 0.1,
            cautious_wd: true,
            ..Default::default()
        };
        let mut opt = YunagiNorMuon::try_new(cfg).unwrap();
        let mut w = vec![0.5f32; 4 * 8];
        let grad: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.1).cos()).collect();
        let mut st = MuonParamState::new(4, 8);
        opt.step_matrix(&mut w, &grad, 4, 8, &mut st, None, 1.0).unwrap();
        opt.advance_step();
        assert!(w.iter().all(|v| v.is_finite()));

        let w_before = w.clone();
        let zero_g = vec![0.0f32; 32];
        let mut st0 = MuonParamState::new(4, 8);
        opt.step_matrix(&mut w, &zero_g, 4, 8, &mut st0, None, 1.0).unwrap();
        assert_eq!(w, w_before);
        assert!(st0.v_buf.iter().all(|&v| v == 0.0));

        let mut aw = AdamW::try_new(AdamWConfig::default()).unwrap();
        let mut aw_w = vec![1.0f32; 16];
        let aw_g = vec![0.25f32; 16];
        let mut aw_st = AdamWParamState::new(16);
        aw.step_tensor(&mut aw_w, &aw_g, &mut aw_st, 1.0).unwrap();
        aw.advance_step();
        assert!(aw_w.iter().all(|&v| v < 1.0 && v.is_finite()));
    }
}
