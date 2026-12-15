//! Exact Velocity Drift Ray Line Search (`alpha`-sweep + >1.0 expansion + bisection)
//! matching `tsuki_anima/line_search.py`.

use std::collections::BTreeMap;

use crate::canary::BUCKET_REP_SIGMA;

#[derive(Debug, Clone)]
pub struct LineSearchPoint {
    pub alpha: f64,
    pub cal_loss: f64,
    pub max_drift: f64,
    pub drift_skipped: bool,
}

#[derive(Debug, Clone)]
pub struct LineSearchResult {
    pub best_alpha: f64,
    pub best_cal_loss: f64,
    pub base_cal_loss: f64,
    pub canary_drift: f64,
    pub base_drift_at_zero: f64,
    pub bucket_drifts: BTreeMap<String, f64>,
    pub evaluated_points: Vec<LineSearchPoint>,
    pub accepted: bool,
}

#[derive(Debug, Clone)]
pub struct LineSearchConfig {
    pub max_vel_drift: f64,
    pub grid: Vec<f64>,
    pub bisect_steps: usize,
    pub fast_shortcut: bool,
    pub max_alpha: f64,
    pub min_rel_improve: f64,
    pub eval_base_canary: bool,
    pub target_buckets: Vec<String>,
}

impl Default for LineSearchConfig {
    fn default() -> Self {
        Self {
            max_vel_drift: 0.08,
            grid: vec![0.05, 0.15, 0.35, 0.65, 1.00],
            bisect_steps: 3,
            fast_shortcut: true,
            max_alpha: 1.0,
            min_rel_improve: 5e-4,
            eval_base_canary: false,
            target_buckets: BUCKET_REP_SIGMA.iter().map(|(b, _)| (*b).to_string()).collect(),
        }
    }
}

pub struct VelocityDriftLineSearch;

struct SearchState {
    evaluated_points: Vec<LineSearchPoint>,
    best_alpha: f64,
    best_loss: f64,
    best_drift: f64,
    best_buckets: BTreeMap<String, f64>,
    eval_at_1: Option<(f64, f64)>,
}

fn eval_alpha_point<FLoss, FDrift>(
    cfg: &LineSearchConfig,
    st: &mut SearchState,
    eval_cal_loss: &mut FLoss,
    eval_canary_drift: &mut FDrift,
    a_val: f64,
    force_drift: bool,
) -> Result<(f64, f64), String>
where
    FLoss: FnMut(f64) -> Result<f64, String>,
    FDrift: FnMut(f64, Option<f64>) -> Result<(f64, BTreeMap<String, f64>), String>,
{
    let cal_loss = eval_cal_loss(a_val)?;
    let skip_gate = (!force_drift) && (st.best_alpha > 0.0);
    let loss_gate = st.best_loss * (1.0 - 1e-6) - 1e-12;
    let (drift, b_drifts, drift_skipped) = if skip_gate && cal_loss >= loss_gate {
        (1e9, BTreeMap::new(), true)
    } else {
        let (d, bm) = eval_canary_drift(a_val, Some(cfg.max_vel_drift))?;
        (d, bm, false)
    };

    st.evaluated_points.push(LineSearchPoint {
        alpha: a_val,
        cal_loss,
        max_drift: drift,
        drift_skipped,
    });
    if (a_val - 1.0).abs() < 1e-6 && !drift_skipped {
        st.eval_at_1 = Some((cal_loss, drift));
    }
    if drift <= cfg.max_vel_drift && cal_loss < st.best_loss * (1.0 - 1e-6) - 1e-12 {
        st.best_alpha = a_val;
        st.best_loss = cal_loss;
        st.best_drift = drift;
        st.best_buckets = b_drifts;
    }
    Ok((cal_loss, drift))
}

impl VelocityDriftLineSearch {
    /// Pure algorithmic line search over `(eval_cal_loss, eval_canary_drift)` closures
    /// matching `line_search.py::VelocityDriftLineSearch.search`.
    ///
    /// - `eval_cal_loss(alpha)` -> mean multi-sigma calibration MSE at LoRA scale `alpha`.
    /// - `eval_canary_drift(alpha, max_vel_drift_opt)` -> `(max_bucket_drift, bucket_drifts)`.
    pub fn search<FLoss, FDrift>(
        cfg: &LineSearchConfig,
        mut eval_cal_loss: FLoss,
        mut eval_canary_drift: FDrift,
    ) -> Result<LineSearchResult, String>
    where
        FLoss: FnMut(f64) -> Result<f64, String>,
        FDrift: FnMut(f64, Option<f64>) -> Result<(f64, BTreeMap<String, f64>), String>,
    {
        let base_loss = eval_cal_loss(0.0)?;
        let (base_drift_0, init_buckets) = if cfg.eval_base_canary {
            eval_canary_drift(0.0, None)?
        } else {
            let mut m = BTreeMap::new();
            for b in &cfg.target_buckets {
                m.insert(b.clone(), 0.0);
            }
            (0.0, m)
        };

        let mut st = SearchState {
            evaluated_points: vec![LineSearchPoint {
                alpha: 0.0,
                cal_loss: base_loss,
                max_drift: base_drift_0,
                drift_skipped: false,
            }],
            best_alpha: 0.0,
            best_loss: base_loss,
            best_drift: base_drift_0,
            best_buckets: init_buckets.clone(),
            eval_at_1: None,
        };

        let jitter_tol = cfg.min_rel_improve.max(1e-6) * base_loss.abs().max(1e-6) + 1e-9;
        let mut first_fail_alpha: Option<f64> = None;
        let mut last_pass_alpha = 0.0f64;

        let grid_vals = &cfg.grid;
        let mut run_bisect = true;

        if cfg.fast_shortcut && grid_vals.len() >= 3 {
            let mid_idx = grid_vals.len() / 2;
            let mid_a = grid_vals[mid_idx];
            let (mid_loss, mid_drift) =
                eval_alpha_point(cfg, &mut st, &mut eval_cal_loss, &mut eval_canary_drift, mid_a, true)?;

            if mid_drift <= cfg.max_vel_drift {
                last_pass_alpha = mid_a;
                let hi_a = *grid_vals.last().unwrap();
                if hi_a > mid_a {
                    let (hi_loss, hi_drift) =
                        eval_alpha_point(cfg, &mut st, &mut eval_cal_loss, &mut eval_canary_drift, hi_a, true)?;
                    if hi_drift <= cfg.max_vel_drift {
                        last_pass_alpha = last_pass_alpha.max(hi_a);
                        if hi_loss <= mid_loss && mid_loss <= base_loss && st.best_alpha > 0.0 {
                            run_bisect = false;
                        } else {
                            for &a_val in grid_vals[..mid_idx]
                                .iter()
                                .chain(grid_vals[mid_idx + 1..grid_vals.len() - 1].iter())
                            {
                                let (_, d_val) = eval_alpha_point(
                                    cfg,
                                    &mut st,
                                    &mut eval_cal_loss,
                                    &mut eval_canary_drift,
                                    a_val,
                                    false,
                                )?;
                                if d_val <= cfg.max_vel_drift {
                                    last_pass_alpha = last_pass_alpha.max(a_val);
                                }
                            }
                            run_bisect = false;
                        }
                    } else {
                        for &a_val in &grid_vals[mid_idx + 1..grid_vals.len() - 1] {
                            let (_, d_val) = eval_alpha_point(
                                cfg,
                                &mut st,
                                &mut eval_cal_loss,
                                &mut eval_canary_drift,
                                a_val,
                                true,
                            )?;
                            if d_val <= cfg.max_vel_drift {
                                last_pass_alpha = a_val;
                            } else {
                                first_fail_alpha = Some(a_val);
                                break;
                            }
                        }
                        if first_fail_alpha.is_none() {
                            first_fail_alpha = Some(hi_a);
                        }
                        if st.best_alpha == 0.0 || mid_loss >= base_loss * (1.0 - 1e-6) - 1e-12 {
                            for &a_val in &grid_vals[..mid_idx] {
                                let force = st.best_alpha == 0.0;
                                let _ = eval_alpha_point(
                                    cfg,
                                    &mut st,
                                    &mut eval_cal_loss,
                                    &mut eval_canary_drift,
                                    a_val,
                                    force,
                                )?;
                            }
                        }
                    }
                }
            } else {
                first_fail_alpha = Some(mid_a);
                for &a_val in &grid_vals[..mid_idx] {
                    let (_, d_val) = eval_alpha_point(
                        cfg,
                        &mut st,
                        &mut eval_cal_loss,
                        &mut eval_canary_drift,
                        a_val,
                        true,
                    )?;
                    if d_val <= cfg.max_vel_drift {
                        last_pass_alpha = a_val;
                    } else {
                        first_fail_alpha = Some(a_val);
                        break;
                    }
                }
            }
        } else {
            for &a_val in grid_vals {
                let (_, drift) = eval_alpha_point(
                    cfg,
                    &mut st,
                    &mut eval_cal_loss,
                    &mut eval_canary_drift,
                    a_val,
                    true,
                )?;
                if drift <= cfg.max_vel_drift {
                    last_pass_alpha = a_val;
                } else {
                    first_fail_alpha = Some(a_val);
                    break;
                }
            }
        }

        // Expand past 1.0 when max_alpha > 1.0 and alpha=1.0 is safe with headroom
        let max_alpha_f = cfg.max_alpha.max(1.0);
        let (drift_1_safe, drift_headroom_ok, improved_at_1, flat_plateau_at_1) =
            if let Some((loss_at_1, drift_at_1)) = st.eval_at_1 {
                let safe = drift_at_1 <= cfg.max_vel_drift;
                let headroom = if !cfg.eval_base_canary {
                    drift_at_1 < 0.85 * cfg.max_vel_drift
                } else {
                    (drift_at_1 - base_drift_0)
                        < 0.85 * (cfg.max_vel_drift - base_drift_0).max(1e-4)
                };
                let imp = (st.best_alpha - 1.0).abs() < 1e-6 && st.best_loss < base_loss;
                let flat =
                    (st.best_loss - base_loss).abs() <= jitter_tol && loss_at_1 <= st.best_loss + jitter_tol;
                (safe, headroom, imp, flat)
            } else {
                (false, false, false, false)
            };

        if max_alpha_f > 1.0
            && drift_1_safe
            && drift_headroom_ok
            && (improved_at_1 || flat_plateau_at_1)
        {
            let mut cand = max_alpha_f.min(2.0);
            loop {
                let step_cand = cand.min(max_alpha_f);
                let prev_best = st.best_loss;
                let (c_loss, c_drift) = eval_alpha_point(
                    cfg,
                    &mut st,
                    &mut eval_cal_loss,
                    &mut eval_canary_drift,
                    step_cand,
                    true,
                )?;
                if c_drift <= cfg.max_vel_drift {
                    last_pass_alpha = step_cand;
                    let still_in_plateau = st.best_loss >= base_loss - jitter_tol;
                    if still_in_plateau {
                        if c_loss > st.best_loss + jitter_tol {
                            break;
                        }
                    } else if c_loss >= prev_best * (1.0 - 1e-6) - 1e-12 {
                        break;
                    }
                } else {
                    first_fail_alpha = Some(step_cand);
                    run_bisect = true;
                    break;
                }
                if step_cand >= max_alpha_f - 1e-9 {
                    break;
                }
                cand = (cand * 2.0).min(max_alpha_f);
            }
        }

        if run_bisect {
            if let Some(fail_a) = first_fail_alpha {
                if cfg.bisect_steps > 0 {
                    let mut lo = last_pass_alpha;
                    let mut hi = fail_a;
                    for _ in 0..cfg.bisect_steps {
                        let mid = 0.5 * (lo + hi);
                        let (_, drift) = eval_alpha_point(
                            cfg,
                            &mut st,
                            &mut eval_cal_loss,
                            &mut eval_canary_drift,
                            mid,
                            true,
                        )?;
                        if drift <= cfg.max_vel_drift {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                }
            }
        }

        let accepted = st.best_alpha > 0.0 && st.best_loss < base_loss - jitter_tol;
        if !accepted {
            st.best_alpha = 0.0;
            st.best_loss = base_loss;
            st.best_drift = base_drift_0;
            st.best_buckets = init_buckets;
        }

        Ok(LineSearchResult {
            best_alpha: st.best_alpha,
            best_cal_loss: st.best_loss,
            base_cal_loss: base_loss,
            canary_drift: st.best_drift,
            base_drift_at_zero: base_drift_0,
            bucket_drifts: st.best_buckets,
            evaluated_points: st.evaluated_points,
            accepted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_line_search_bisection_expansion_and_rejection() {
        // Case 1: drift hits 0.08 at alpha=0.80 (drift = 0.1 * alpha), loss improves until alpha=1.2
        let cfg = LineSearchConfig {
            max_vel_drift: 0.08,
            bisect_steps: 4,
            ..Default::default()
        };
        let res = VelocityDriftLineSearch::search(
            &cfg,
            |a| Ok(1.0 - 0.3 * a + 0.125 * a * a),
            |a, _lim| {
                let mut m = BTreeMap::new();
                m.insert("mid".to_string(), 0.1 * a);
                Ok((0.1 * a, m))
            },
        )
        .unwrap();
        assert!(res.accepted);
        assert!(res.canary_drift <= 0.08 + 1e-12);
        assert!(res.best_alpha >= 0.70 && res.best_alpha <= 0.80, "alpha={}", res.best_alpha);
        assert!(res.best_cal_loss < res.base_cal_loss);

        // Case 2: >1.0 expansion when headroom exists
        let cfg_exp = LineSearchConfig {
            max_vel_drift: 0.20,
            max_alpha: 4.0,
            bisect_steps: 3,
            ..Default::default()
        };
        let res_exp = VelocityDriftLineSearch::search(
            &cfg_exp,
            |a| Ok(1.0 - 0.1 * a + 0.015 * a * a),
            |a, _lim| {
                let mut m = BTreeMap::new();
                m.insert("mid".to_string(), 0.02 * a);
                Ok((0.02 * a, m))
            },
        )
        .unwrap();
        assert!(res_exp.accepted);
        assert!(res_exp.best_alpha > 1.0, "expected expansion > 1.0, got {}", res_exp.best_alpha);

        // Case 3: rejection when loss monotonically increases
        let res_rej = VelocityDriftLineSearch::search(
            &cfg,
            |a| Ok(1.0 + 0.2 * a),
            |a, _| Ok((0.01 * a, BTreeMap::new())),
        )
        .unwrap();
        assert!(!res_rej.accepted);
        assert_eq!(res_rej.best_alpha, 0.0);
    }
}
