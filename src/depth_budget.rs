//! Method X depth-block budget allocation (Equal-Drift NNQP across DiT depth groups)
//! matching `tsuki_anima/depth_budget.py`.

use std::collections::BTreeMap;

use crate::lora::LoraDelta;

#[derive(Debug, Clone)]
pub struct DepthBlockGroup {
    pub name: String,
    pub tier: &'static str, // "shallow" | "mid" | "deep"
    pub layers: Vec<usize>,
    pub prior_weight: f64,
}

/// Partition `0..num_blocks-1` into shallow / mid / deep groups (up to 7 groups on 28 blocks).
pub fn build_depth_groups(num_blocks: usize, mode: &str) -> Vec<DepthBlockGroup> {
    let is_style = mode.eq_ignore_ascii_case("style");
    let (p_shallow, p_mid, p_deep) = if is_style {
        (0.45, 1.00, 1.15)
    } else {
        (0.35, 1.05, 0.90)
    };

    let n_groups = num_blocks.max(1).min(7);
    let mut groups = Vec::with_capacity(n_groups);
    for gi in 0..n_groups {
        let start = (gi * num_blocks) / n_groups;
        let end = ((gi + 1) * num_blocks) / n_groups;
        if start >= end {
            continue;
        }
        let layers: Vec<usize> = (start..end).collect();
        let mid_pos = ((start + end - 1) as f64) / (2.0 * (num_blocks.saturating_sub(1).max(1) as f64));
        let (tier, prior_weight) = if mid_pos < 0.33 {
            ("shallow", p_shallow)
        } else if mid_pos < 0.67 {
            ("mid", p_mid)
        } else {
            ("deep", p_deep)
        };
        groups.push(DepthBlockGroup {
            name: format!("G{gi}_{tier}_L{}-{}", layers[0], layers[layers.len() - 1]),
            tier,
            layers,
            prior_weight,
        });
    }
    groups
}

/// Solves `min_{x >= 0} 0.5 x^T H x - rhs^T x` via restarted FISTA (accelerated projected gradient),
/// matching `depth_budget.py::solve_nnqp`.
pub fn solve_nnqp(h_mat: &[f64], rhs: &[f64], m: usize, steps: usize) -> Result<Vec<f64>, String> {
    if h_mat.len() != m.saturating_mul(m) || rhs.len() != m {
        return Err(format!(
            "solve_nnqp dimension mismatch: h={}, rhs={}, m={m}",
            h_mat.len(),
            rhs.len()
        ));
    }
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut h = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..m {
            h[i * m + j] = 0.5 * (h_mat[i * m + j] + h_mat[j * m + i]);
        }
    }

    let matvec = |v: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0f64; m];
        for i in 0..m {
            let mut acc = 0.0;
            for j in 0..m {
                acc += h[i * m + j] * v[j];
            }
            out[i] = acc;
        }
        out
    };

    // Power iteration for Lipschitz constant L = lambda_max(H)
    let mut v = vec![1.0 / (m as f64).sqrt(); m];
    for _ in 0..25 {
        let hv = matvec(&v);
        let nrm = hv.iter().map(|z| z * z).sum::<f64>().sqrt();
        if nrm < 1e-15 {
            break;
        }
        for i in 0..m {
            v[i] = hv[i] / nrm;
        }
    }
    let hv = matvec(&v);
    let rq: f64 = v.iter().zip(hv.iter()).map(|(a, b)| a * b).sum();
    let lip = rq.max(1e-8);
    let lr = 1.0 / lip;

    let mut x = vec![1.0f64; m];
    let mut y = x.clone();
    let mut t = 1.0f64;

    for _ in 0..steps {
        let hy = matvec(&y);
        let mut x_next = vec![0.0f64; m];
        let mut restart_dot = 0.0f64;
        for i in 0..m {
            let grad_i = hy[i] - rhs[i];
            let xi = (y[i] - lr * grad_i).max(0.0);
            x_next[i] = xi;
            restart_dot += (y[i] - xi) * (xi - x[i]);
        }
        if restart_dot > 0.0 {
            t = 1.0;
            y.copy_from_slice(&x_next);
        } else {
            let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
            let beta = (t - 1.0) / t_next;
            for i in 0..m {
                y[i] = x_next[i] + beta * (x_next[i] - x[i]);
            }
            t = t_next;
        }
        x = x_next;
    }

    Ok(x)
}

/// Zeroes out depth groups contributing `< min_share` of total estimated drift energy (keeps >=1 group).
pub fn prune_small_drift_blocks(
    gains: &[f64],
    drift_responses: Option<&[f64]>,
    min_share: f64,
) -> (Vec<f64>, Vec<(usize, f64)>) {
    let mut g = gains.to_vec();
    if g.is_empty() || min_share <= 0.0 {
        return (g, Vec::new());
    }
    let src = drift_responses.unwrap_or(&g);
    let energy: Vec<f64> = src.iter().map(|&v| v.max(0.0).powi(2)).collect();
    let total: f64 = energy.iter().sum();
    if total <= 1e-18 {
        return (g, Vec::new());
    }
    let shares: Vec<f64> = energy.iter().map(|&e| e / total).collect();
    let keep: Vec<bool> = shares.iter().map(|&s| s >= min_share).collect();
    if !keep.iter().any(|&k| k) {
        return (g, Vec::new());
    }
    let mut pruned = Vec::new();
    for i in 0..g.len() {
        if !keep[i] {
            if g[i] > 0.0 {
                pruned.push((i, shares[i]));
            }
            g[i] = 0.0;
        }
    }
    (g, pruned)
}

/// Computes per-block scaling multipliers using mode priors and Equal-Drift NNQP.
pub struct DepthBudgetAllocator {
    pub num_blocks: usize,
    pub mode: String,
    pub groups: Vec<DepthBlockGroup>,
    pub last_pruned_groups: Vec<(String, f64)>,
}

impl DepthBudgetAllocator {
    pub fn new(num_blocks: usize, mode: &str) -> Self {
        Self {
            num_blocks,
            mode: mode.to_string(),
            groups: build_depth_groups(num_blocks, mode),
            last_pruned_groups: Vec::new(),
        }
    }

    /// Allocates `(per_block_scale, group_summary)` normalized so mean active block scale is 1.0.
    /// `probe_drift_fn(group_layers, probe_scale)` evaluates `||v_probe - v_base|| / base_norm`.
    /// `probe_drift_fn(&group_layers, probe_scale)` returns `Ok(None)` when a group has no active LoRA layers
    /// (leaving `sens[gi] = 1.0`, matching `depth_budget.py`), or `Ok(Some(rel_drift))` when probed.
    pub fn allocate_with_probe<F>(
        &mut self,
        probe_drift_fn: Option<F>,
        min_drift_share: f64,
    ) -> Result<(BTreeMap<usize, f64>, BTreeMap<String, f64>), String>
    where
        F: FnMut(&[usize], f32) -> Result<Option<f64>, String>,
    {
        let m = self.groups.len();
        let priors: Vec<f64> = self.groups.iter().map(|g| g.prior_weight).collect();
        let mut sens = vec![1.0f64; m];
        let probed = probe_drift_fn.is_some();

        if let Some(mut probe_fn) = probe_drift_fn {
            for (gi, grp) in self.groups.iter().enumerate() {
                let Some(drift) = probe_fn(&grp.layers, 0.25)? else {
                    continue;
                };
                if !drift.is_finite() {
                    sens[gi] = 1.0;
                } else {
                    sens[gi] = (drift / 0.25).max(1e-4);
                }
            }
        }

        // H = diag(sens^2 / max(prior, 0.1)) + 0.05 * outer(sens, sens), rhs = priors * sens
        let mut h_mat = vec![0.0f64; m * m];
        let mut rhs = vec![0.0f64; m];
        for i in 0..m {
            rhs[i] = priors[i] * sens[i];
            for j in 0..m {
                h_mat[i * m + j] = 0.05 * sens[i] * sens[j];
            }
            h_mat[i * m + i] += (sens[i] * sens[i]) / priors[i].max(0.1);
        }

        let mut raw_scales = solve_nnqp(&h_mat, &rhs, m, 250)?;
        if raw_scales.iter().sum::<f64>() <= 1e-9 {
            raw_scales = priors.clone();
        }

        if probed && min_drift_share > 0.0 {
            let (pruned_scales, pruned_idx) =
                prune_small_drift_blocks(&raw_scales, Some(&sens), min_drift_share);
            raw_scales = pruned_scales;
            self.last_pruned_groups = pruned_idx
                .into_iter()
                .map(|(i, sh)| (self.groups[i].name.clone(), sh))
                .collect();
        } else {
            self.last_pruned_groups.clear();
        }

        let active_indices: Vec<usize> = (0..m).filter(|&i| raw_scales[i] > 0.0).collect();
        let mut blended = vec![0.0f64; m];
        if !active_indices.is_empty() {
            let raw_mean = (active_indices.iter().map(|&i| raw_scales[i]).sum::<f64>()
                / (active_indices.len() as f64))
                .max(1e-8);
            let prior_mean = (active_indices.iter().map(|&i| priors[i]).sum::<f64>()
                / (active_indices.len() as f64))
                .max(1e-8);
            for &i in &active_indices {
                let b = 0.5 * (raw_scales[i] / raw_mean) + 0.5 * (priors[i] / prior_mean);
                blended[i] = b.clamp(0.5, 1.5);
            }
        }

        let mut block_scales = BTreeMap::new();
        let mut active_vals = Vec::new();
        for (gi, grp) in self.groups.iter().enumerate() {
            let sc = blended[gi];
            let is_active = raw_scales[gi] > 0.0;
            for &l_idx in &grp.layers {
                block_scales.insert(l_idx, sc);
                if is_active {
                    active_vals.push(sc);
                }
            }
        }

        if !active_vals.is_empty() {
            let mean_active = active_vals.iter().sum::<f64>() / (active_vals.len() as f64);
            if mean_active > 0.0 {
                for sc in block_scales.values_mut() {
                    if *sc > 0.0 {
                        *sc /= mean_active;
                    }
                }
            }
        }

        let mut summary = BTreeMap::new();
        for grp in &self.groups {
            if let Some(&first_sc) = grp.layers.first().and_then(|idx| block_scales.get(idx)) {
                summary.insert(grp.name.clone(), first_sc);
            }
        }
        Ok((block_scales, summary))
    }
}

/// Extracts `blocks.<idx>.*` block index for any module suffix (matching `depth_budget.py`).
#[inline]
pub fn parse_block_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blocks.")?;
    let (idx_str, _) = rest.split_once('.')?;
    idx_str.parse().ok()
}

/// Scales `up` (B) factors per block according to allocated depth budget (`preserves A @ U0 = 0`).
pub fn apply_depth_budget_to_deltas(
    deltas: &mut BTreeMap<String, LoraDelta>,
    block_scales: &BTreeMap<usize, f64>,
) {
    for (name, delta) in deltas.iter_mut() {
        let scale = parse_block_index(name)
            .and_then(|blk_idx| block_scales.get(&blk_idx).copied())
            .unwrap_or(1.0) as f32;
        if (scale - 1.0).abs() > 1e-7 {
            for v in &mut delta.up {
                *v *= scale;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nnqp_and_depth_budget_normalization() {
        // SPD diagonal H -> analytic unconstrained x_i = rhs_i / H_ii clamped >= 0
        let h = vec![2.0, 0.0, 0.0, 4.0];
        let rhs = vec![3.0, -2.0];
        let x = solve_nnqp(&h, &rhs, 2, 300).unwrap();
        assert!((x[0] - 1.5).abs() < 1e-6, "x[0]={}", x[0]);
        assert!(x[1].abs() < 1e-6, "x[1]={}", x[1]);

        let mut alloc = DepthBudgetAllocator::new(28, "style");
        let (scales, summary) = alloc
            .allocate_with_probe(
                Some(|layers: &[usize], probe_scale: f32| -> Result<Option<f64>, String> {
                    // Group 0 has near-zero sensitivity so pruning catches it
                    let avg = layers.iter().sum::<usize>() as f64 / (layers.len() as f64);
                    if layers[0] == 0 {
                        Ok(Some(0.001 * (probe_scale as f64)))
                    } else {
                        Ok(Some((0.1 + 0.01 * avg) * (probe_scale as f64)))
                    }
                }),
                0.02,
            )
            .unwrap();
        assert_eq!(scales.len(), 28);
        assert_eq!(summary.len(), 7);
        assert_eq!(scales[&0], 0.0, "G0 should be pruned");
        let active: Vec<f64> = scales.values().copied().filter(|&v| v > 0.0).collect();
        let mean_active = active.iter().sum::<f64>() / (active.len() as f64);
        assert!((mean_active - 1.0).abs() < 1e-9, "mean_active={mean_active}");

        // M3: group returning None is skipped (stays sens = 1.0), not pruned to 0!
        let mut alloc_skip = DepthBudgetAllocator::new(28, "style");
        let (scales_skip, _) = alloc_skip
            .allocate_with_probe(
                Some(|layers: &[usize], probe_scale: f32| -> Result<Option<f64>, String> {
                    if layers[0] == 0 {
                        Ok(None)
                    } else {
                        Ok(Some(0.15 * (probe_scale as f64)))
                    }
                }),
                0.02,
            )
            .unwrap();
        assert!(scales_skip[&0] > 0.0, "empty group must remain unpruned at sens=1.0");

        // L7: arbitrary blocks.<num>.* module name gets scaled
        let mut custom = BTreeMap::new();
        custom.insert(
            "blocks.3.custom_proj".to_string(),
            LoraDelta {
                down: vec![1.0; 4],
                up: vec![2.0; 4],
                rank: 2,
                in_dim: 2,
                out_dim: 2,
            },
        );
        let mut blk_scales = BTreeMap::new();
        blk_scales.insert(3usize, 0.5f64);
        apply_depth_budget_to_deltas(&mut custom, &blk_scales);
        assert!((custom["blocks.3.custom_proj"].up[0] - 1.0).abs() < 1e-6);
    }
}
