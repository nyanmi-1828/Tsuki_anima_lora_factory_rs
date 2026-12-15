//! Variance-reduced timestep importance sampling (RayFlow) and deterministic RNG / antithetic helpers.
//! Note: `SplitMix64` is a standalone Rust deterministic PRNG (distinct from `torch.Generator`), so
//! parity with `tsuki_anima/timestep_sampler.py` is verified on distributions and subspace overlap.

use std::f64::consts::SQRT_2;

use crate::bf16::Bf16;

/// Deterministic SplitMix64 PRNG shared across Rust modules (distinct stream from `torch.Generator`).
#[derive(Debug, Clone)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn state(&self) -> u64 {
        self.0
    }

    #[inline]
    pub fn advance(&mut self, draws: u64) {
        self.0 = self.0.wrapping_add(draws.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    }

    #[inline]
    pub fn next_f64_01(&mut self) -> f64 {
        // Upper 53 bits in [0, 1)
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[inline]
    pub fn next_uniform_f32(&mut self, low: f32, high: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        low + (high - low) * u
    }

    #[inline]
    pub fn next_normal_f64(&mut self) -> f64 {
        let u1 = (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
        let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    #[inline]
    pub fn next_normal_f32(&mut self) -> f32 {
        self.next_normal_f64() as f32
    }
}

#[inline]
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Deterministic layer-name seed (`crc32(utf8) % 10000`) matching `woodbury.py::_stable_name_seed`.
#[inline]
pub fn stable_name_seed(name: &str) -> u64 {
    (crc32_ieee(name.as_bytes()) % 10_000) as u64
}

/// Complementary error function `erfc(x)` accurate to `< 1e-13` relative error across finite `f64`.
pub fn erfc_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x > 0.0 {
            0.0
        } else {
            2.0
        };
    }
    let ax = x.abs();
    // Crossover at 1.5 avoids 1 - erf(ax) cancellation near 2.0 while Lentz CF converges quickly for >= 1.5.
    let res = if ax < 1.5 {
        // erf(ax) = (2 / sqrt(pi)) * sum_{n=0}^inf (-1)^n ax^{2n+1} / (n! (2n+1))
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = term;
        for n in 1..=60 {
            term *= -x2 / (n as f64);
            let add = term / ((2 * n + 1) as f64);
            sum += add;
            if add.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }
        let erf_ax = (2.0 / std::f64::consts::PI.sqrt()) * sum;
        1.0 - erf_ax
    } else if ax > 27.0 {
        0.0
    } else {
        // Lentz continued fraction for erfc(ax) = (exp(-ax^2) / sqrt(pi)) * (1 / (ax + (1/2)/(ax + (2/2)/(ax + ...))))
        let mut b = ax;
        let mut c = 1e300_f64;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=120 {
            let a = 0.5 * (i as f64);
            b = ax;
            d = a * d + b;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = b + a / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        ((-ax * ax).exp() / std::f64::consts::PI.sqrt()) * h
    };
    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Draws standard Gaussian noise with antithetic `(+eps / -eps)` pairing across multi-draw sweeps.
/// Caller maintains `pair_cache` per `(batch_idx)` across `draw_idx in 0..num_draws`.
pub fn make_antithetic_noise(
    numel: usize,
    rng: &mut SplitMix64,
    draw_idx: usize,
    num_draws: usize,
    pair_cache: &mut std::collections::BTreeMap<usize, Vec<f32>>,
) -> Vec<f32> {
    let n_draws = num_draws.max(1);
    if n_draws >= 2 {
        let mirror = n_draws - 1 - draw_idx;
        if draw_idx < mirror {
            let eps: Vec<f32> = (0..numel).map(|_| rng.next_normal_f32()).collect();
            pair_cache.insert(draw_idx, eps.clone());
            return eps;
        }
        if draw_idx > mirror {
            if let Some(prev) = pair_cache.remove(&mirror) {
                return prev.into_iter().map(|v| -v).collect();
            }
        }
    }
    (0..numel).map(|_| rng.next_normal_f32()).collect()
}

/// Builds Rectified-Flow noisy latent `xt = (1 - sigma) * x0 + sigma * eps` (BF16) and target velocity `eps - x0` (FP32).
pub fn build_rf_noisy_sample(x0_f32: &[f32], eps_f32: &[f32], sigma: f32) -> Result<(Vec<Bf16>, Vec<f32>), String> {
    if x0_f32.len() != eps_f32.len() {
        return Err(format!(
            "build_rf_noisy_sample: len mismatch x0={} vs eps={}",
            x0_f32.len(),
            eps_f32.len()
        ));
    }
    let one_m_s = 1.0f32 - sigma;
    let mut xt = Vec::with_capacity(x0_f32.len());
    let mut v_target = Vec::with_capacity(x0_f32.len());
    for (&x0, &e) in x0_f32.iter().zip(eps_f32.iter()) {
        // Quantize x0 and eps to BF16 first to match Python's bf16 state mixing and target subtraction.
        let x0_q = Bf16::from_f32(x0).to_f32();
        let e_q = Bf16::from_f32(e).to_f32();
        xt.push(Bf16::from_f32(one_m_s * x0_q + sigma * e_q));
        v_target.push(Bf16::from_f32(e_q - x0_q).to_f32());
    }
    Ok((xt, v_target))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimestepPrior {
    Uniform,
    LogitNormal,
    Style,
}

impl TimestepPrior {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "uniform" => Ok(Self::Uniform),
            "logit_normal" => Ok(Self::LogitNormal),
            "style" => Ok(Self::Style),
            _ => Err(format!("Unsupported RayFlowTimestepSampler prior: {s:?}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::LogitNormal => "logit_normal",
            Self::Style => "style",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TimestepSamplerDiagnostics {
    pub prior: TimestepPrior,
    pub num_bins: usize,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    pub counts: Vec<u64>,
    pub xi_ema: Vec<f64>,
    pub ess: f64,
}

/// Piecewise-bin importance sampler minimizing timestep loss variance matching `RayFlowTimestepSampler`.
#[derive(Debug, Clone)]
pub struct RayFlowTimestepSampler {
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub num_bins: usize,
    pub prior: TimestepPrior,
    pub gamma: f64,
    pub explore_floor: f64,
    pub ema_decay: f64,
    pub weight_clip: (f64, f64),
    pub bin_edges: Vec<f64>,
    pub p: Vec<f64>,
    pub xi_ema: Vec<f64>,
    pub counts: Vec<u64>,
}

impl RayFlowTimestepSampler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sigma_min: f64,
        sigma_max: f64,
        num_bins: usize,
        prior: TimestepPrior,
        gamma: f64,
        explore_floor: f64,
        ema_decay: f64,
        weight_clip: (f64, f64),
    ) -> Result<Self, String> {
        if !sigma_min.is_finite() || !sigma_max.is_finite() || sigma_max <= sigma_min {
            return Err(format!("Expected sigma_max > sigma_min, got {sigma_min} >= {sigma_max}"));
        }
        let num_bins = num_bins.max(2);
        let gamma = gamma.max(0.0);
        let explore_floor = explore_floor.clamp(0.05, 1.0);
        let ema_decay = ema_decay.clamp(0.0, 0.999);
        if !weight_clip.0.is_finite()
            || !weight_clip.1.is_finite()
            || weight_clip.0 <= 0.0
            || weight_clip.0 > weight_clip.1
        {
            return Err(format!("Invalid weight_clip {:?}", weight_clip));
        }

        let mut bin_edges = Vec::with_capacity(num_bins + 1);
        for i in 0..=num_bins {
            let frac = (i as f64) / (num_bins as f64);
            bin_edges.push(sigma_min + frac * (sigma_max - sigma_min));
        }
        let p = Self::build_prior_probs(prior, &bin_edges)?;
        Ok(Self {
            sigma_min,
            sigma_max,
            num_bins,
            prior,
            gamma,
            explore_floor,
            ema_decay,
            weight_clip,
            bin_edges,
            p,
            xi_ema: vec![0.0; num_bins],
            counts: vec![0; num_bins],
        })
    }

    pub fn build_prior_probs(prior: TimestepPrior, bin_edges: &[f64]) -> Result<Vec<f64>, String> {
        if bin_edges.len() < 2 {
            return Err(format!(
                "build_prior_probs requires at least 2 bin edges, got {}",
                bin_edges.len()
            ));
        }
        let k = bin_edges.len() - 1;
        let s_min = bin_edges[0];
        let s_max = bin_edges[bin_edges.len() - 1];
        if !s_min.is_finite() || !s_max.is_finite() || s_max <= s_min {
            return Err(format!(
                "build_prior_probs requires finite strictly increasing range, got [{s_min}, {s_max}]"
            ));
        }
        let span = (s_max - s_min).max(1e-8);

        let probs = match prior {
            TimestepPrior::Uniform => vec![1.0 / (k as f64); k],
            TimestepPrior::LogitNormal => {
                let mut cdf = Vec::with_capacity(bin_edges.len());
                for &s in bin_edges {
                    let u = ((s - s_min) / span).clamp(1e-4, 1.0 - 1e-4);
                    let z = (u / (1.0 - u)).ln();
                    cdf.push(0.5 * erfc_f64(-z / SQRT_2));
                }
                cdf[0] = 0.0;
                cdf[k] = 1.0;
                let mut p: Vec<f64> = (0..k).map(|i| (cdf[i + 1] - cdf[i]).max(1e-6)).collect();
                let sum: f64 = p.iter().sum();
                for v in &mut p {
                    *v /= sum;
                }
                p
            }
            TimestepPrior::Style => {
                let style_cdf = |s: f64| -> f64 {
                    let part_lo = ((s - 0.03) / 0.67).clamp(0.0, 1.0);
                    let part_hi = ((s - 0.70) / 0.25).clamp(0.0, 1.0);
                    0.85 * part_lo + 0.15 * part_hi
                };
                let raw_cdf: Vec<f64> = bin_edges.iter().map(|&s| style_cdf(s)).collect();
                let lo_c = raw_cdf[0];
                let hi_c = raw_cdf[k];
                if hi_c - lo_c > 1e-8 {
                    let mut cdf: Vec<f64> = raw_cdf.iter().map(|&v| (v - lo_c) / (hi_c - lo_c)).collect();
                    cdf[0] = 0.0;
                    cdf[k] = 1.0;
                    let mut p: Vec<f64> = (0..k).map(|i| (cdf[i + 1] - cdf[i]).max(1e-6)).collect();
                    let sum: f64 = p.iter().sum();
                    for v in &mut p {
                        *v /= sum;
                    }
                    p
                } else {
                    vec![1.0 / (k as f64); k]
                }
            }
        };
        Ok(probs)
    }

    pub fn sampling_probs(&self) -> Vec<f64> {
        let obs_vals: Vec<f64> = (0..self.num_bins)
            .filter(|&i| self.counts[i] > 0)
            .map(|i| self.xi_ema[i])
            .collect();
        if obs_vals.len() < 2 {
            return self.p.clone();
        }
        let mean_obs = obs_vals.iter().sum::<f64>() / (obs_vals.len() as f64);
        let mut prop = vec![0.0f64; self.num_bins];
        for i in 0..self.num_bins {
            let xi = if self.counts[i] > 0 { self.xi_ema[i] } else { mean_obs };
            prop[i] = xi.max(1e-12).powf(self.gamma) * self.p[i];
        }
        let prop_sum: f64 = prop.iter().sum();
        if !prop_sum.is_finite() || prop_sum <= 1e-12 {
            return self.p.clone();
        }
        for v in &mut prop {
            *v /= prop_sum;
        }
        let mut q: Vec<f64> = (0..self.num_bins)
            .map(|i| (1.0 - self.explore_floor) * prop[i] + self.explore_floor * self.p[i])
            .collect();
        let q_sum = q.iter().sum::<f64>().max(1e-12);
        for v in &mut q {
            *v /= q_sum;
        }
        q
    }

    /// Samples `(sigmas, is_weights, bin_indices)` of length `batch_size`.
    pub fn sample(
        &self,
        batch_size: usize,
        rng: &mut SplitMix64,
        draw_idx: usize,
        num_draws: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<usize>) {
        let bs = batch_size.max(1);
        let q = self.sampling_probs();
        let mut cdf = Vec::with_capacity(self.num_bins + 1);
        cdf.push(0.0);
        let mut run = 0.0;
        for &qv in &q {
            run += qv;
            cdf.push(run);
        }
        cdf[self.num_bins] = 1.0;

        let n_draws = num_draws.max(1);
        let mut sigmas = Vec::with_capacity(bs);
        let mut is_w = Vec::with_capacity(bs);
        let mut idxs = Vec::with_capacity(bs);

        for _ in 0..bs {
            let u_raw = rng.next_f64_01();
            let u = if n_draws > 1 {
                ((draw_idx as f64 + u_raw) / (n_draws as f64)).clamp(0.0, 1.0 - 1e-12)
            } else {
                u_raw.clamp(0.0, 1.0 - 1e-12)
            };
            // searchsorted(cdf[1:-1], u, right=True): count inner edges <= u
            let mut b_idx = 0usize;
            for edge_i in 1..self.num_bins {
                if u >= cdf[edge_i] {
                    b_idx = edge_i;
                } else {
                    break;
                }
            }
            b_idx = b_idx.min(self.num_bins - 1);
            let q_k = q[b_idx].max(1e-12);
            let local_frac = ((u - cdf[b_idx]) / q_k).clamp(0.0, 1.0);
            let sigma = self.bin_edges[b_idx]
                + local_frac * (self.bin_edges[b_idx + 1] - self.bin_edges[b_idx]);
            let w = (self.p[b_idx] / q_k).clamp(self.weight_clip.0, self.weight_clip.1);
            sigmas.push(sigma as f32);
            is_w.push(w as f32);
            idxs.push(b_idx);
        }

        (sigmas, is_w, idxs)
    }

    pub fn update(&mut self, sigmas: &[f32], sample_mse: &[f32]) {
        let n = sigmas.len().min(sample_mse.len());
        for i in 0..n {
            let val = sample_mse[i] as f64;
            if !val.is_finite() || val < 0.0 {
                continue;
            }
            let s = sigmas[i] as f64;
            let mut b_idx = 0usize;
            for edge_i in 1..self.num_bins {
                if s >= self.bin_edges[edge_i] {
                    b_idx = edge_i;
                } else {
                    break;
                }
            }
            b_idx = b_idx.min(self.num_bins - 1);
            let c = self.counts[b_idx];
            if c == 0 {
                self.xi_ema[b_idx] = val;
            } else {
                self.xi_ema[b_idx] = self.ema_decay * self.xi_ema[b_idx] + (1.0 - self.ema_decay) * val;
            }
            self.counts[b_idx] = c + 1;
        }
    }

    pub fn diagnostics(&self) -> TimestepSamplerDiagnostics {
        let q = self.sampling_probs();
        let ess_inv: f64 = (0..self.num_bins)
            .map(|i| (self.p[i] * self.p[i]) / q[i].max(1e-12))
            .sum();
        TimestepSamplerDiagnostics {
            prior: self.prior,
            num_bins: self.num_bins,
            p: self.p.clone(),
            q,
            counts: self.counts.clone(),
            xi_ema: self.xi_ema.clone(),
            ess: 1.0 / ess_inv.max(1e-12),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_erfc_values() {
        let refs = [
            (0.0, 1.0),
            (0.5, 0.4795001221869534),
            (1.0, 0.1572992070502851),
            (1.49, 0.03510213515679579),
            (1.5, 0.033894853524689274),
            (1.51, 0.03272325187128837),
            (2.0, 0.004677734981047265),
            (2.1, 0.002979466656332984),
            (2.2, 0.0018628462979818905),
            (3.0, 2.209049699858544e-05),
            (5.0, 1.5374597944280351e-12),
            (-2.0, 1.9953222650189528),
        ];
        for (x, expected) in refs {
            let got = erfc_f64(x);
            let rel = (got - expected).abs() / expected.abs();
            assert!(rel < 1e-13, "erfc_f64({x}) got={got} expected={expected} rel={rel}");
        }
        assert_eq!(erfc_f64(f64::INFINITY), 0.0);
        assert_eq!(erfc_f64(f64::NEG_INFINITY), 2.0);
        assert!(erfc_f64(f64::NAN).is_nan());
    }

    #[test]
    fn test_stable_name_seed_and_prior_guards() {
        assert_eq!(stable_name_seed("blocks.0.mlp.layer1"), 2475);
        assert!(RayFlowTimestepSampler::build_prior_probs(TimestepPrior::Style, &[]).is_err());
        assert!(RayFlowTimestepSampler::build_prior_probs(TimestepPrior::Style, &[0.5]).is_err());
        assert!(RayFlowTimestepSampler::build_prior_probs(TimestepPrior::Style, &[0.8, 0.2]).is_err());
    }

    #[test]
    fn test_timestep_sampler_priors_update_and_antithetic() {
        for prior in [TimestepPrior::Uniform, TimestepPrior::LogitNormal, TimestepPrior::Style] {
            let mut s = RayFlowTimestepSampler::new(
                0.03,
                0.95,
                8,
                prior,
                0.5,
                0.25,
                0.85,
                (0.25, 4.0),
            )
            .unwrap();
            let p_sum: f64 = s.p.iter().sum();
            assert!((p_sum - 1.0).abs() < 1e-12);
            let mut rng = SplitMix64::new(42);
            let (sigmas, weights, _) = s.sample(4, &mut rng, 0, 4);
            assert_eq!(sigmas.len(), 4);
            for (&sv, &wv) in sigmas.iter().zip(weights.iter()) {
                assert!(sv >= 0.03 && sv <= 0.95);
                assert!(wv >= 0.25 && wv <= 4.0);
            }
            // High loss in lowest bin vs low loss in highest bin should increase lowest bin sampling prob
            s.update(&[0.05, 0.90], &[10.0, 0.1]);
            let q = s.sampling_probs();
            assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(q[0] > s.p[0]);
        }

        let mut rng = SplitMix64::new(123);
        let mut cache = std::collections::BTreeMap::new();
        let e0 = make_antithetic_noise(16, &mut rng, 0, 2, &mut cache);
        let e1 = make_antithetic_noise(16, &mut rng, 1, 2, &mut cache);
        assert!(cache.is_empty());
        for (a, b) in e0.iter().zip(e1.iter()) {
            assert!((a + b).abs() < 1e-7);
        }
    }
}
