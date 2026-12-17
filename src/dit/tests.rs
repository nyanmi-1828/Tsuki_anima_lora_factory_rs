use super::*;
#[allow(unused_imports)]
use super::lora_ops::*;
#[allow(unused_imports)]
use super::workspace::*;
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Lets normal DiT tests run concurrently under `.read()`, while isolating tests that toggle
/// the process-global CUDA Event profiler via `.write()`.
static PROFILE_TEST_LOCK: RwLock<()> = RwLock::new(());

fn lock_profile_shared() -> RwLockReadGuard<'static, ()> {
    PROFILE_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

fn lock_profile_exclusive() -> RwLockWriteGuard<'static, ()> {
    PROFILE_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn test_build_timesteps_and_rope_3d() {
    let ts = build_timesteps_bf16(&[0.0], DIT_DIM);
    assert_eq!(ts.len(), DIT_DIM);
    for i in 0..DIT_DIM / 2 {
        assert!((ts[i].to_f32() - 1.0).abs() < 1e-3);
        assert!(ts[DIT_DIM / 2 + i].to_f32().abs() < 1e-6);
    }

    let (cos, sin) = build_rope_3d_cos_sin(1, 40, 32);
    assert_eq!(cos.len(), 1280 * 64);
    assert_eq!(sin.len(), 1280 * 64);
    // Token (0, 0, 0) has all angles == 0 => cos=1, sin=0
    for d in 0..64 {
        assert!((cos[d] - 1.0).abs() < 1e-6);
        assert!(sin[d].abs() < 1e-6);
    }
    // Check NTK ratio applied to axis h vs t: ft=0 for t=0, non-zero for py>0
    let tok_y1_x0 = 32usize;
    assert!((cos[tok_y1_x0 * 64 + 22] - 1.0f32.cos()).abs() < 1e-5);
    assert!(cos.iter().chain(sin.iter()).all(|x| x.is_finite()));
}

#[test]
fn test_train_workspace_scratch_budget() {
    let cap_16 = DiTTrainWorkspace::compute_scratch_capacity(1, 2, 2, 16, 32).unwrap();
    let cap_512 = DiTTrainWorkspace::compute_scratch_capacity(1, 64, 80, 512, 32).unwrap();
    let cap_896 = DiTTrainWorkspace::compute_scratch_capacity(1, 112, 144, 512, 32).unwrap();
    assert!(cap_16 > 512 * 1024);
    assert!(cap_512 < 300 * 1024 * 1024);
    assert!(cap_896 < 900 * 1024 * 1024);
}

#[test]
fn test_masked_backward_and_frozen_outer() {
    use crate::lora::deltas_to_overlay;
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(13579);
    fn rand_bf16(rng: &mut SplitMix64, len: usize, std_dev: f32) -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    }
    fn ones_bf16(len: usize) -> GpuBuf {
        let v = vec![Bf16::from_f32(1.0); len];
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    }
    fn rand_adaln(rng: &mut SplitMix64, chunks: usize) -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    }
    let blk = DiTBlockWeights {
        adaln_sa: rand_adaln(&mut rng, 3),
        self_attn: DiTAttentionWeights::from_qkv_fused(
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            ones_bf16(DIT_DIM),
            ones_bf16(DIT_DIM),
        ),
        adaln_ca: rand_adaln(&mut rng, 3),
        cross_attn: DiTAttentionWeights::from_qkv_separate(
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            ones_bf16(DIT_DIM),
            ones_bf16(DIT_DIM),
        ),
        adaln_mlp: rand_adaln(&mut rng, 3),
        mlp_fc1: rand_bf16(&mut rng, DIT_MLP_DIM * DIT_DIM, 0.02),
        mlp_fc2: rand_bf16(&mut rng, DIT_DIM * DIT_MLP_DIM, 0.02),
    };
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: vec![blk],
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let (h, w, ctx_len, rank) = (4usize, 4usize, 4usize, 4usize);
    let lat_n = DIT_IN_CHANNELS * h * w;
    let lat: Vec<Bf16> = (0..lat_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let ctx: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1))
        .collect();
    let tgt: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let ts = [0.5f32];

    let mut ws = DiTTrainWorkspace::new_with_max_rank(1, h, w, ctx_len, rank).unwrap();

    // Prepare LoRA with non-zero Attn and zeroed MLP `up` so MASK_ALL forward == MASK_ATTN forward
    let mut lora_all =
        LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 77, 0.02).unwrap();
    lora_all.pair_mut(0, LoraTargetKind::MlpLayer1).up.zero().unwrap();
    lora_all.pair_mut(0, LoraTargetKind::MlpLayer2).up.zero().unwrap();

    let mut lora_masked =
        LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 77, 0.02).unwrap();
    lora_masked.pair_mut(0, LoraTargetKind::MlpLayer1).up.zero().unwrap();
    lora_masked.pair_mut(0, LoraTargetKind::MlpLayer2).up.zero().unwrap();

    let loss_all = dit
        .forward_train_and_backward(&dev, &mut ws, &mut lora_all, &lat, &ts, &ctx, &tgt)
        .unwrap();
    let loss_masked = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws,
            &mut lora_masked,
            LoraTargetKind::MASK_ATTN,
            None,
            1.0,
            &lat,
            &ts,
            &ctx,
            &tgt,
        )
        .unwrap();
    assert!((loss_all - loss_masked).abs() < 1e-6);

    // MLP grads must be identically 0.0 under MASK_ATTN
    for kind in [LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
        let p = lora_masked.pair(0, kind);
        let gd = p.grad_down.copy_to_f32(p.rank * p.in_dim).unwrap();
        let gu = p.grad_up.copy_to_f32(p.out_dim * p.rank).unwrap();
        assert!(gd.iter().all(|&v| v == 0.0), "{kind:?} grad_down nonzero");
        assert!(gu.iter().all(|&v| v == 0.0), "{kind:?} grad_up nonzero");
    }
    // Attn grads must match MASK_ALL identically
    for kind in [LoraTargetKind::SelfQ, LoraTargetKind::CrossK, LoraTargetKind::CrossOut] {
        let pa = lora_all.pair(0, kind);
        let pm = lora_masked.pair(0, kind);
        let ga_d = pa.grad_down.copy_to_f32(pa.rank * pa.in_dim).unwrap();
        let gm_d = pm.grad_down.copy_to_f32(pm.rank * pm.in_dim).unwrap();
        let diff: f32 = ga_d.iter().zip(gm_d.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(diff < 1e-6, "{kind:?} grad_down diff={diff}");
        assert!(gm_d.iter().any(|&v| v.abs() > 1e-8), "{kind:?} grad_down unexpectedly zero");
    }

    // Now freeze Attn deltas as outer overlay, train MLP only, and check grad_scale = 0.5
    let attn_deltas = lora_masked.extract_deltas(LoraTargetKind::MASK_ATTN).unwrap();
    let attn_ov = deltas_to_overlay(&attn_deltas).unwrap();

    let mut mlp_lora =
        LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 88, 0.02).unwrap();
    // Overlap must error
    assert!(dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws,
            &mut mlp_lora,
            LoraTargetKind::MASK_ATTN,
            Some((&attn_ov, 1.0)),
            1.0,
            &lat,
            &ts,
            &ctx,
            &tgt,
        )
        .is_err());

    dit.forward_train_and_backward_masked(
        &dev,
        &mut ws,
        &mut mlp_lora,
        LoraTargetKind::MASK_MLP,
        Some((&attn_ov, 1.0)),
        1.0,
        &lat,
        &ts,
        &ctx,
        &tgt,
    )
    .unwrap();
    for kind in [LoraTargetKind::SelfQ, LoraTargetKind::CrossK, LoraTargetKind::CrossOut] {
        let p = mlp_lora.pair(0, kind);
        let gd = p.grad_down.copy_to_f32(p.rank * p.in_dim).unwrap();
        assert!(gd.iter().all(|&v| v == 0.0), "frozen {kind:?} got grad");
    }
    let m1_u1 = mlp_lora
        .pair(0, LoraTargetKind::MlpLayer1)
        .grad_up
        .copy_to_f32(DIT_MLP_DIM * rank)
        .unwrap();
    assert!(m1_u1.iter().any(|&v| v.abs() > 1e-8));

    mlp_lora.zero_grads().unwrap();
    dit.forward_train_and_backward_masked(
        &dev,
        &mut ws,
        &mut mlp_lora,
        LoraTargetKind::MASK_MLP,
        Some((&attn_ov, 1.0)),
        0.5,
        &lat,
        &ts,
        &ctx,
        &tgt,
    )
    .unwrap();
    let m1_u_half = mlp_lora
        .pair(0, LoraTargetKind::MlpLayer1)
        .grad_up
        .copy_to_f32(DIT_MLP_DIM * rank)
        .unwrap();
    let scale_diff: f32 = m1_u1
        .iter()
        .zip(m1_u_half.iter())
        .map(|(a, b)| (0.5 * a - b).abs())
        .fold(0.0, f32::max);
    assert!(scale_diff < 1e-6, "grad_scale=0.5 diff={scale_diff}");
}

#[test]
fn test_workspace_try_reconfigure_reuses_vram() {
    let _dev = CudaDevice::init(0).unwrap();

    let mut eval_ws = DiTWorkspace::new_with_max_lora_rank(1, 16, 12, 8, 8).unwrap();
    let eval_addr = eval_ws.d_x_addr();
    let rope_16_12 = eval_ws.d_rope_cos.copy_to_f32(48 * (DIT_HEAD_DIM / 2)).unwrap();

    assert!(eval_ws.try_reconfigure(1, 12, 16, 8, 8).unwrap());
    assert_eq!(eval_ws.d_x_addr(), eval_addr);
    assert_eq!((eval_ws.height(), eval_ws.width(), eval_ws.ctx_len()), (12, 16, 8));
    let rope_12_16 = eval_ws.d_rope_cos.copy_to_f32(48 * (DIT_HEAD_DIM / 2)).unwrap();
    assert_ne!(rope_16_12, rope_12_16);

    assert!(eval_ws.try_reconfigure(1, 12, 12, 6, 4).unwrap());
    assert_eq!(eval_ws.d_x_addr(), eval_addr);
    assert_eq!((eval_ws.height(), eval_ws.width(), eval_ws.ctx_len()), (12, 12, 6));

    assert!(!eval_ws.try_reconfigure(1, 16, 16, 8, 8).unwrap());
    assert_eq!((eval_ws.height(), eval_ws.width(), eval_ws.ctx_len()), (12, 12, 6));

    let mut train_ws = DiTTrainWorkspace::new_with_max_rank_and_sketch(1, 16, 12, 8, 8, 16).unwrap();
    let train_addr = train_ws.d_x_addr();
    let tr_rope_16_12 = train_ws.d_rope_cos.copy_to_f32(48 * (DIT_HEAD_DIM / 2)).unwrap();

    assert!(train_ws.try_reconfigure(1, 12, 16, 8, 8, 16).unwrap());
    assert_eq!(train_ws.d_x_addr(), train_addr);
    let tr_rope_12_16 = train_ws.d_rope_cos.copy_to_f32(48 * (DIT_HEAD_DIM / 2)).unwrap();
    assert_ne!(tr_rope_16_12, tr_rope_12_16);

    assert!(train_ws.try_reconfigure(1, 12, 12, 6, 4, 8).unwrap());
    assert_eq!(train_ws.d_x_addr(), train_addr);

    assert!(!train_ws.try_reconfigure(1, 16, 16, 8, 8, 16).unwrap());
}

#[test]
fn test_flash_attn_fwd_bwd_matches_cpu_f64() {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let rel_l2 = |a: &[f32], b: &[f64]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - bv;
            err_sq += d * d;
            ref_sq += bv * bv;
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    for (case_idx, (nh, sq, skv)) in [
        (2usize, 1usize, 1usize),
        (2usize, 31usize, 33usize),
        (4usize, 64usize, 64usize),
        (4usize, 65usize, 129usize),
        (4usize, 73usize, 59usize),
        (2usize, 130usize, 130usize),
        (16usize, 137usize, 137usize),
        (16usize, 193usize, 71usize),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = SplitMix64::new(5000 + case_idx as u64);
        let q_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let k_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let v_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let do_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();

        let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
        let mut d_do = GpuBuf::alloc_bf16(do_bf16.len()).unwrap();
        let mut d_out = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dq = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_dq_skip = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_dk = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_dv = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();

        d_q.copy_from_bf16(&q_bf16).unwrap();
        d_k.copy_from_bf16(&k_bf16).unwrap();
        d_v.copy_from_bf16(&v_bf16).unwrap();
        d_do.copy_from_bf16(&do_bf16).unwrap();

        unsafe {
            dev.flash_attn_fwd_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_mut_ptr(),
                d_lse.as_f32_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
            dev.flash_attn_bwd_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_ptr(),
                d_do.as_bf16_ptr(),
                d_lse.as_f32_ptr(),
                d_dot.as_f32_mut_ptr(),
                d_dq.as_bf16_mut_ptr(),
                d_dk.as_bf16_mut_ptr(),
                d_dv.as_bf16_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
            dev.flash_attn_bwd_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_ptr(),
                d_do.as_bf16_ptr(),
                d_lse.as_f32_ptr(),
                d_dot.as_f32_mut_ptr(),
                d_dq_skip.as_bf16_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
        }

        let out_gpu: Vec<f32> = d_out.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let lse_gpu = d_lse.copy_to_f32(nh * sq).unwrap();
        let dq_raw = d_dq.copy_to_bf16(q_bf16.len()).unwrap();
        let dq_skip_raw = d_dq_skip.copy_to_bf16(q_bf16.len()).unwrap();
        assert_eq!(dq_raw, dq_skip_raw, "case {case_idx} dk=null,dv=null dQ not bit-exact");
        let dq_gpu: Vec<f32> = dq_raw.into_iter().map(|x| x.to_f32()).collect();
        let dk_gpu: Vec<f32> = d_dk.copy_to_bf16(k_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let dv_gpu: Vec<f32> = d_dv.copy_to_bf16(v_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();

        let mut out_ref = vec![0.0f64; q_bf16.len()];
        let mut lse_ref = vec![0.0f64; nh * sq];
        let mut dq_ref = vec![0.0f64; q_bf16.len()];
        let mut dk_ref = vec![0.0f64; k_bf16.len()];
        let mut dv_ref = vec![0.0f64; v_bf16.len()];

        let q_idx = |i: usize, h: usize, d: usize| (i * nh + h) * hd + d;
        let kv_idx = |j: usize, h: usize, d: usize| (j * nh + h) * hd + d;

        for h in 0..nh {
            let mut scores = vec![0.0f64; sq * skv];
            let mut probs = vec![0.0f64; sq * skv];
            let mut d_row = vec![0.0f64; sq];

            for i in 0..sq {
                let mut m = f64::NEG_INFINITY;
                for j in 0..skv {
                    let mut acc = 0.0f64;
                    for d in 0..hd {
                        acc += (q_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (k_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let s = acc * (scale as f64);
                    scores[i * skv + j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f64;
                for j in 0..skv {
                    let e = (scores[i * skv + j] - m).exp();
                    probs[i * skv + j] = e;
                    sum += e;
                }
                lse_ref[h * sq + i] = m + sum.ln();
                for j in 0..skv {
                    probs[i * skv + j] /= sum;
                }
                let mut dot = 0.0f64;
                for d in 0..hd {
                    let mut o_val = 0.0f64;
                    for j in 0..skv {
                        o_val += probs[i * skv + j] * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    out_ref[q_idx(i, h, d)] = o_val;
                    dot += o_val * (do_bf16[q_idx(i, h, d)].to_f32() as f64);
                }
                d_row[i] = dot;
            }

            for i in 0..sq {
                for j in 0..skv {
                    let p = probs[i * skv + j];
                    let mut dp = 0.0f64;
                    for d in 0..hd {
                        dp += (do_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let ds = p * (dp - d_row[i]) * (scale as f64);
                    for d in 0..hd {
                        let kv_d = k_bf16[kv_idx(j, h, d)].to_f32() as f64;
                        let q_d = q_bf16[q_idx(i, h, d)].to_f32() as f64;
                        let do_d = do_bf16[q_idx(i, h, d)].to_f32() as f64;
                        dq_ref[q_idx(i, h, d)] += ds * kv_d;
                        dk_ref[kv_idx(j, h, d)] += ds * q_d;
                        dv_ref[kv_idx(j, h, d)] += p * do_d;
                    }
                }
            }
        }

        let err_o = rel_l2(&out_gpu, &out_ref);
        let err_lse = lse_gpu
            .iter()
            .zip(lse_ref.iter())
            .map(|(&a, &b)| ((a as f64) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_o < 5e-3, "case {case_idx} err_o={err_o}");
        assert!(err_lse < 1e-5, "case {case_idx} err_lse={err_lse}");
        if skv == 1 {
            // Single KV key forces attention probability = 1.0, so dQ and dK are identically zero.
            let ref_dq_max = dq_ref.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let ref_dk_max = dk_ref.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let abs_dq = dq_gpu.iter().zip(dq_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            let abs_dk = dk_gpu.iter().zip(dk_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            assert!(ref_dq_max < 1e-12 && ref_dk_max < 1e-12);
            assert!(abs_dq < 1e-3, "case {case_idx} abs_dq={abs_dq}");
            assert!(abs_dk < 1e-3, "case {case_idx} abs_dk={abs_dk}");
        } else {
            let err_dq = rel_l2(&dq_gpu, &dq_ref);
            let err_dk = rel_l2(&dk_gpu, &dk_ref);
            assert!(err_dq < 1e-2, "case {case_idx} err_dq={err_dq}");
            assert!(err_dk < 1e-2, "case {case_idx} err_dk={err_dk}");
        }
        let err_dv = rel_l2(&dv_gpu, &dv_ref);
        assert!(err_dv < 1e-2, "case {case_idx} err_dv={err_dv}");
    }
}

#[test]
fn test_grad_ckpt_modes_match_full() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let t = 1usize;
    let h = 16usize;
    let w = 16usize;
    let ctx_len = 8usize;
    let rank = 4usize;
    let n_blocks = 4usize;

    let mut rng = SplitMix64::new(98765);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let v = vec![Bf16::from_f32(1.0); len];
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        blocks.push(DiTBlockWeights {
            adaln_sa: rand_adaln(&mut rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(&mut rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(&mut rng, 3),
            mlp_fc1: rand_bf16(&mut rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(&mut rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        });
    }
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks,
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5))
        .collect();
    let target: Vec<f32> = (0..lat_n)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1))
        .collect();
    let timesteps = [0.42f32];

    let run_with_ws = |mut ws: DiTTrainWorkspace| -> (f32, Vec<(usize, LoraTargetKind, Vec<f32>, Vec<f32>)>) {
        let mut lora = LoraSet::new_initialized(
            n_blocks,
            DIT_DIM,
            DIT_MLP_DIM,
            DIT_CTX_DIM,
            rank,
            rank as f32,
            77,
            0.02,
        )
        .expect("lora init");
        let loss = dit
            .forward_train_and_backward(&dev, &mut ws, &mut lora, &latent, &timesteps, &context, &target)
            .expect("fwd+bwd");
        let mut grads = Vec::new();
        for blk_idx in 0..n_blocks {
            for &kind in &LoraTargetKind::ALL {
                let pair = lora.pair(blk_idx, kind);
                let gd = pair.grad_down.copy_to_f32(pair.grad_down.len_bytes() / 4).unwrap();
                let gu = pair.grad_up.copy_to_f32(pair.grad_up.len_bytes() / 4).unwrap();
                grads.push((blk_idx, kind, gd, gu));
            }
        }
        (loss, grads)
    };

    let ws_full = DiTTrainWorkspace::new_with_config(
        t,
        h,
        w,
        ctx_len,
        rank,
        4,
        GradCkptConfig {
            mode: GradCkptMode::Full,
            keep_blocks: None,
            vram_reserve_mb: 0,
        },
    )
    .expect("ws full");
    assert_eq!(
        BlockCacheSlot::alloc_full_slim(ws_full.t_frames, ws_full.l, ctx_len)
            .expect("alloc_full_slim")
            .vram_bytes(),
        BlockCacheSlot::full_slot_bytes(ws_full.t_frames, ws_full.l, ctx_len)
    );
    assert_eq!(
        BlockCacheSlot::alloc_full_fat(ws_full.t_frames, ws_full.l, ctx_len)
            .expect("alloc_full_fat")
            .vram_bytes(),
        BlockCacheSlot::full_fat_slot_bytes(ws_full.t_frames, ws_full.l, ctx_len)
    );
    assert_eq!(
        BlockCacheSlot::alloc_mlp(ws_full.l)
            .expect("alloc_mlp")
            .vram_bytes(),
        BlockCacheSlot::mlp_slot_bytes(ws_full.l)
    );
    let (loss_ref, grads_ref) = run_with_ws(ws_full);

    let ws_none_slim = {
        let mut ws = DiTTrainWorkspace::new_with_config(
            t,
            h,
            w,
            ctx_len,
            rank,
            4,
            GradCkptConfig::default(),
        )
        .expect("ws none slim");
        for blk_idx in 0..DIT_NUM_BLOCKS {
            ws.d_block_caches[blk_idx] = BlockCacheSlot::alloc_full_slim(ws.t_frames, ws.l, ws.ctx_len)
                .expect("alloc_full_slim");
        }
        ws
    };

    let ws_fat_input = {
        let mut ws = DiTTrainWorkspace::new_with_config(
            t,
            h,
            w,
            ctx_len,
            rank,
            4,
            GradCkptConfig::default(),
        )
        .expect("ws fat input");
        for blk_idx in 0..DIT_NUM_BLOCKS {
            ws.d_block_caches[blk_idx] = if blk_idx < 2 {
                BlockCacheSlot::alloc_full_fat(ws.t_frames, ws.l, ws.ctx_len)
                    .expect("alloc_full_fat")
            } else {
                BlockCacheSlot::InputOnly
            };
        }
        ws
    };

    let ws_fat_mlp = {
        let mut ws = DiTTrainWorkspace::new_with_config(
            t,
            h,
            w,
            ctx_len,
            rank,
            4,
            GradCkptConfig::default(),
        )
        .expect("ws fat mlp");
        for blk_idx in 0..DIT_NUM_BLOCKS {
            ws.d_block_caches[blk_idx] = if blk_idx < 2 {
                BlockCacheSlot::alloc_full_fat(ws.t_frames, ws.l, ws.ctx_len)
                    .expect("alloc_full_fat")
            } else if blk_idx == 2 {
                BlockCacheSlot::alloc_mlp(ws.l).expect("alloc_mlp")
            } else {
                BlockCacheSlot::InputOnly
            };
        }
        ws
    };

    let variants = vec![
        (
            "mlp",
            DiTTrainWorkspace::new_with_config(
                t,
                h,
                w,
                ctx_len,
                rank,
                4,
                GradCkptConfig {
                    mode: GradCkptMode::Mlp,
                    keep_blocks: None,
                    vram_reserve_mb: 0,
                },
            )
            .expect("ws mlp"),
        ),
        (
            "none(fat)",
            DiTTrainWorkspace::new_with_config(
                t,
                h,
                w,
                ctx_len,
                rank,
                4,
                GradCkptConfig {
                    mode: GradCkptMode::None,
                    keep_blocks: None,
                    vram_reserve_mb: 0,
                },
            )
            .expect("ws none"),
        ),
        ("none(slim)", ws_none_slim),
        ("fat_to_input_cutoff (2 fat + 2 input)", ws_fat_input),
        ("fat_to_mlp_cutoff (2 fat + 1 mlp + 1 input)", ws_fat_mlp),
        (
            "mixed(1 fat + 1 slim + 1 mlp + 1 input)",
            DiTTrainWorkspace::new_with_resolved_counts_for_test(t, h, w, ctx_len, rank, 2, 1)
                .expect("ws mixed"),
        ),
    ];

    for (label, ws) in variants {
        let (loss, grads) = run_with_ws(ws);
        let loss_diff = (loss - loss_ref).abs();
        assert!(
            loss_diff < 1e-6,
            "{label} loss mismatch: loss={loss} vs ref={loss_ref} (diff={loss_diff})"
        );
        assert_eq!(grads.len(), grads_ref.len());
        for ((b, k, gd, gu), (rb, rk, rd, ru)) in grads.iter().zip(grads_ref.iter()) {
            assert_eq!((b, k), (rb, rk));
            let err_d = gd
                .iter()
                .zip(rd.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_u = gu
                .iter()
                .zip(ru.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_d < 1e-5, "{label} blk={b} {k:?} grad_down max_err={err_d}");
            assert!(err_u < 1e-5, "{label} blk={b} {k:?} grad_up max_err={err_u}");
        }
    }
}

#[test]
fn test_woodbury_input_only_mlp_sketch256_fits_arena() {
    use crate::timestep_sampler::SplitMix64;
    use crate::woodbury::{build_nullspace_sketch, WoodburyTargetStats};

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let (t, h, w, ctx_len, rank, sketch_k) = (1usize, 4usize, 4usize, 4usize, 4usize, 256usize);
    let mut rng = SplitMix64::new(54321);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let v = vec![Bf16::from_f32(1.0); len];
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let blk = DiTBlockWeights {
        adaln_sa: rand_adaln(&mut rng, 3),
        self_attn: DiTAttentionWeights::from_qkv_fused(
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            ones_bf16(DIT_DIM),
            ones_bf16(DIT_DIM),
        ),
        adaln_ca: rand_adaln(&mut rng, 3),
        cross_attn: DiTAttentionWeights::from_qkv_separate(
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            ones_bf16(DIT_DIM),
            ones_bf16(DIT_DIM),
        ),
        adaln_mlp: rand_adaln(&mut rng, 3),
        mlp_fc1: rand_bf16(&mut rng, DIT_MLP_DIM * DIT_DIM, 0.02),
        mlp_fc2: rand_bf16(&mut rng, DIT_DIM * DIT_MLP_DIM, 0.02),
    };
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: vec![blk],
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5))
        .collect();
    let target: Vec<f32> = (0..lat_n)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1))
        .collect();
    let timesteps = [0.5f32];

    let mut ws = DiTTrainWorkspace::new_with_config(
        t,
        h,
        w,
        ctx_len,
        rank,
        sketch_k,
        GradCkptConfig {
            mode: GradCkptMode::Full,
            keep_blocks: None,
            vram_reserve_mb: 0,
        },
    )
    .expect("ws full sketch_k=256");

    let (q_host, k_eff) = build_nullspace_sketch(DIT_DIM, None, sketch_k, None, 999)
        .expect("build_nullspace_sketch");
    assert_eq!(k_eff, sketch_k);
    let acc = WoodburyTargetStats::new(0, LoraTargetKind::MlpLayer1, q_host, DIT_DIM, DIT_MLP_DIM, k_eff)
        .expect("WoodburyTargetStats");
    let mut accumulators = BTreeMap::new();
    accumulators.insert((0usize, LoraTargetKind::MlpLayer1), acc);

    let loss = dit
        .forward_woodbury_exact_backward(
            &dev,
            &mut ws,
            LoraEvalSpec::default(),
            &latent,
            &timesteps,
            &context,
            &target,
            1.0,
            &mut accumulators,
        )
        .expect("Woodbury MlpLayer1 InputOnly k=256 fits arena");
    assert!(loss.is_finite());
    assert_eq!(accumulators[&(0usize, LoraTargetKind::MlpLayer1)].total_tokens, h * w / 4);
}

#[test]
fn test_vectorized_gelu_and_gated_kernels_bit_exact() {
    use crate::timestep_sampler::SplitMix64;

    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(7771);
    let rows = 13usize;
    let tpf = 5usize;
    let dim = DIT_DIM; // 2048 -> multiple of 8
    let n_hidden = rows * DIT_MLP_DIM;

    let x_vec: Vec<Bf16> = (0..n_hidden)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 1.5))
        .collect();
    let dy_vec: Vec<Bf16> = (0..n_hidden)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5))
        .collect();

    // Test aligned vec8 vs unaligned-pointer scalar fallback (offset +1 Bf16 = 2 bytes)
    let mut dx_aligned = GpuBuf::alloc_bf16(n_hidden).unwrap();
    let mut dout_aligned = GpuBuf::alloc_bf16(n_hidden).unwrap();
    let mut ddy_aligned = GpuBuf::alloc_bf16(n_hidden).unwrap();
    let mut dx_unaligned = GpuBuf::alloc_bf16(n_hidden + 1).unwrap();
    let mut dout_unaligned = GpuBuf::alloc_bf16(n_hidden + 1).unwrap();
    let mut ddy_unaligned = GpuBuf::alloc_bf16(n_hidden + 1).unwrap();

    dx_aligned.copy_from_bf16(&x_vec).unwrap();
    ddy_aligned.copy_from_bf16(&dy_vec).unwrap();
    let mut x_pad = vec![Bf16::ZERO; n_hidden + 1];
    x_pad[1..].copy_from_slice(&x_vec);
    let mut dy_pad = vec![Bf16::ZERO; n_hidden + 1];
    dy_pad[1..].copy_from_slice(&dy_vec);
    dx_unaligned.copy_from_bf16(&x_pad).unwrap();
    ddy_unaligned.copy_from_bf16(&dy_pad).unwrap();

    unsafe {
        dev.gelu_bf16_raw(dx_aligned.as_bf16_ptr(), dout_aligned.as_bf16_mut_ptr(), n_hidden)
            .unwrap();
        dev.gelu_bf16_raw(
            dx_unaligned.as_bf16_ptr().add(1),
            dout_unaligned.as_bf16_mut_ptr().add(1),
            n_hidden,
        )
        .unwrap();
    }
    dev.sync().unwrap();
    let out_a = dout_aligned.copy_to_bf16(n_hidden).unwrap();
    let out_u = &dout_unaligned.copy_to_bf16(n_hidden + 1).unwrap()[1..];
    for i in 0..n_hidden {
        assert_eq!(out_a[i].0, out_u[i].0, "gelu mismatch at {i}");
    }

    // In-place gelu_bwd (d_out == d_x) vec8 vs scalar fallback
    unsafe {
        dev.gelu_bwd_bf16_raw(
            ddy_aligned.as_bf16_ptr(),
            dx_aligned.as_bf16_ptr(),
            ddy_aligned.as_bf16_mut_ptr(),
            n_hidden as i64,
        )
        .unwrap();
        dev.gelu_bwd_bf16_raw(
            ddy_unaligned.as_bf16_ptr().add(1),
            dx_unaligned.as_bf16_ptr().add(1),
            ddy_unaligned.as_bf16_mut_ptr().add(1),
            n_hidden as i64,
        )
        .unwrap();
    }
    dev.sync().unwrap();
    let bwd_a = ddy_aligned.copy_to_bf16(n_hidden).unwrap();
    let bwd_u = &ddy_unaligned.copy_to_bf16(n_hidden + 1).unwrap()[1..];
    for i in 0..n_hidden {
        assert_eq!(bwd_a[i].0, bwd_u[i].0, "gelu_bwd in-place mismatch at {i}");
    }

    // gated_mul and gated_residual_add_out (vec8 vs unaligned scalar fallback)
    let n_row = rows * dim;
    let t_frames = (rows + tpf - 1) / tpf;
    let mod_stride = 3 * dim;
    let gate_off = 2 * dim;
    let x_in_h: Vec<Bf16> = (0..n_row).map(|_| Bf16::from_f32(rng.next_normal_f32())).collect();
    let sub_h: Vec<Bf16> = (0..n_row).map(|_| Bf16::from_f32(rng.next_normal_f32())).collect();
    let mod_h: Vec<Bf16> = (0..t_frames * mod_stride)
        .map(|_| Bf16::from_f32(rng.next_normal_f32()))
        .collect();

    let mut d_xin = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_sub = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_mod = GpuBuf::alloc_bf16(mod_h.len()).unwrap();
    let mut d_out_v = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_out_s = GpuBuf::alloc_bf16(n_row + 1).unwrap();
    let mut d_xin_s = GpuBuf::alloc_bf16(n_row + 1).unwrap();
    d_xin.copy_from_bf16(&x_in_h).unwrap();
    d_sub.copy_from_bf16(&sub_h).unwrap();
    d_mod.copy_from_bf16(&mod_h).unwrap();
    let mut xin_pad = vec![Bf16::ZERO; n_row + 1];
    xin_pad[1..].copy_from_slice(&x_in_h);
    d_xin_s.copy_from_bf16(&xin_pad).unwrap();

    unsafe {
        dev.gated_residual_add_out_bf16_raw(
            d_xin.as_bf16_ptr(),
            d_sub.as_bf16_ptr(),
            d_mod.as_bf16_ptr(),
            d_out_v.as_bf16_mut_ptr(),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            gate_off as i32,
        )
        .unwrap();
        dev.gated_residual_add_out_bf16_raw(
            d_xin_s.as_bf16_ptr().add(1),
            d_sub.as_bf16_ptr(),
            d_mod.as_bf16_ptr(),
            d_out_s.as_bf16_mut_ptr().add(1),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            gate_off as i32,
        )
        .unwrap();
    }
    dev.sync().unwrap();
    let res_v = d_out_v.copy_to_bf16(n_row).unwrap();
    let res_s = &d_out_s.copy_to_bf16(n_row + 1).unwrap()[1..];
    for i in 0..n_row {
        assert_eq!(res_v[i].0, res_s[i].0, "gated_residual_add_out mismatch at {i}");
    }

    // gated_mul vec8 vs unaligned scalar fallback
    let mut d_gm_v = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_gm_s = GpuBuf::alloc_bf16(n_row + 1).unwrap();
    unsafe {
        dev.gated_mul_bf16_raw(
            d_xin.as_bf16_ptr(),
            d_mod.as_bf16_ptr(),
            d_gm_v.as_bf16_mut_ptr(),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            gate_off as i32,
        )
        .unwrap();
        dev.gated_mul_bf16_raw(
            d_xin_s.as_bf16_ptr().add(1),
            d_mod.as_bf16_ptr(),
            d_gm_s.as_bf16_mut_ptr().add(1),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            gate_off as i32,
        )
        .unwrap();
    }
    dev.sync().unwrap();
    let gm_v = d_gm_v.copy_to_bf16(n_row).unwrap();
    let gm_s = &d_gm_s.copy_to_bf16(n_row + 1).unwrap()[1..];
    for i in 0..n_row {
        assert_eq!(gm_v[i].0, gm_s[i].0, "gated_mul mismatch at {i}");
    }
}

#[test]
fn test_layernorm_adaln_1pass_and_fused_residual_bit_exact() {
    use crate::timestep_sampler::SplitMix64;

    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(8882);
    let rows = 9usize;
    let tpf = 4usize;
    let t_frames = (rows + tpf - 1) / tpf;
    let dim = DIT_DIM;
    let mod_stride = 3 * dim;
    let n_row = rows * dim;

    let x_in: Vec<Bf16> = (0..n_row).map(|_| Bf16::from_f32(rng.next_normal_f32())).collect();
    let sub: Vec<Bf16> = (0..n_row).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let mod_g: Vec<Bf16> = (0..t_frames * mod_stride)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.3))
        .collect();
    let mod_l: Vec<Bf16> = (0..t_frames * mod_stride)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.3))
        .collect();
    let dy: Vec<Bf16> = (0..n_row).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.2)).collect();
    let acc_init: Vec<Bf16> = (0..n_row).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();

    let mut d_xin = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_sub = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_mg = GpuBuf::alloc_bf16(mod_g.len()).unwrap();
    let mut d_ml = GpuBuf::alloc_bf16(mod_l.len()).unwrap();
    d_xin.copy_from_bf16(&x_in).unwrap();
    d_sub.copy_from_bf16(&sub).unwrap();
    d_mg.copy_from_bf16(&mod_g).unwrap();
    d_ml.copy_from_bf16(&mod_l).unwrap();

    // Separate (gated_residual_add_out + layernorm_adaln vec8) vs fused kernel
    let mut d_x_sep = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_n_sep = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_x_fus = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_n_fus = GpuBuf::alloc_bf16(n_row).unwrap();

    unsafe {
        dev.gated_residual_add_out_bf16_raw(
            d_xin.as_bf16_ptr(),
            d_sub.as_bf16_ptr(),
            d_mg.as_bf16_ptr(),
            d_x_sep.as_bf16_mut_ptr(),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            (2 * dim) as i32,
        )
        .unwrap();
        dev.layernorm_adaln_bf16_raw(
            d_x_sep.as_bf16_ptr(),
            d_ml.as_bf16_ptr(),
            d_n_sep.as_bf16_mut_ptr(),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            DIT_EPS,
        )
        .unwrap();
        dev.gated_residual_add_layernorm_adaln_bf16_raw(
            d_xin.as_bf16_ptr(),
            d_sub.as_bf16_ptr(),
            d_mg.as_bf16_ptr(),
            d_ml.as_bf16_ptr(),
            d_x_fus.as_bf16_mut_ptr(),
            d_n_fus.as_bf16_mut_ptr(),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            (2 * dim) as i32,
            mod_stride as i32,
            DIT_EPS,
        )
        .unwrap();
    }
    dev.sync().unwrap();
    let x_sep_h = d_x_sep.copy_to_bf16(n_row).unwrap();
    let x_fus_h = d_x_fus.copy_to_bf16(n_row).unwrap();
    let n_sep_h = d_n_sep.copy_to_bf16(n_row).unwrap();
    let n_fus_h = d_n_fus.copy_to_bf16(n_row).unwrap();
    for i in 0..n_row {
        assert_eq!(x_sep_h[i].0, x_fus_h[i].0, "fused x_out mismatch at {i}");
        assert_eq!(n_sep_h[i].0, n_fus_h[i].0, "fused norm_out mismatch at {i}");
    }

    // Compare vec8 layernorm_adaln + bwd against unaligned scalar fallback (expect <= 1e-2 BF16 ULP tolerance)
    let mut d_x_un = GpuBuf::alloc_bf16(n_row + 1).unwrap();
    let mut d_n_un = GpuBuf::alloc_bf16(n_row + 1).unwrap();
    let mut x_sep_pad = vec![Bf16::ZERO; n_row + 1];
    x_sep_pad[1..].copy_from_slice(&x_sep_h);
    d_x_un.copy_from_bf16(&x_sep_pad).unwrap();
    unsafe {
        dev.layernorm_adaln_bf16_raw(
            d_x_un.as_bf16_ptr().add(1),
            d_ml.as_bf16_ptr(),
            d_n_un.as_bf16_mut_ptr().add(1),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            DIT_EPS,
        )
        .unwrap();
    }
    dev.sync().unwrap();
    let n_un_h = &d_n_un.copy_to_bf16(n_row + 1).unwrap()[1..];
    let mut max_fwd_diff = 0.0f32;
    for i in 0..n_row {
        max_fwd_diff = max_fwd_diff.max((n_sep_h[i].to_f32() - n_un_h[i].to_f32()).abs());
    }
    assert!(max_fwd_diff < 1e-4, "LN vec8 vs scalar fwd max_diff={max_fwd_diff}");

    let mut d_dy = GpuBuf::alloc_bf16(n_row).unwrap();
    d_dy.copy_from_bf16(&dy).unwrap();
    let mut d_dy_un = GpuBuf::alloc_bf16(n_row + 1).unwrap();
    let mut dy_pad = vec![Bf16::ZERO; n_row + 1];
    dy_pad[1..].copy_from_slice(&dy);
    d_dy_un.copy_from_bf16(&dy_pad).unwrap();

    let mut d_dx_v = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_dx_u = GpuBuf::alloc_bf16(n_row + 1).unwrap();
    d_dx_v.copy_from_bf16(&acc_init).unwrap();
    let mut acc_pad = vec![Bf16::ZERO; n_row + 1];
    acc_pad[1..].copy_from_slice(&acc_init);
    d_dx_u.copy_from_bf16(&acc_pad).unwrap();

    unsafe {
        dev.layernorm_adaln_bwd_bf16_raw(
            d_dy.as_bf16_ptr(),
            d_x_sep.as_bf16_ptr(),
            d_ml.as_bf16_ptr(),
            d_dx_v.as_bf16_mut_ptr(),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            DIT_EPS,
            true,
        )
        .unwrap();
        dev.layernorm_adaln_bwd_bf16_raw(
            d_dy_un.as_bf16_ptr().add(1),
            d_x_un.as_bf16_ptr().add(1),
            d_ml.as_bf16_ptr(),
            d_dx_u.as_bf16_mut_ptr().add(1),
            rows as i32,
            dim as i32,
            tpf as i32,
            mod_stride as i32,
            DIT_EPS,
            true,
        )
        .unwrap();
    }
    dev.sync().unwrap();
    let dx_v = d_dx_v.copy_to_bf16(n_row).unwrap();
    let dx_u = &d_dx_u.copy_to_bf16(n_row + 1).unwrap()[1..];
    let mut max_bwd_diff = 0.0f32;
    for i in 0..n_row {
        max_bwd_diff = max_bwd_diff.max((dx_v[i].to_f32() - dx_u[i].to_f32()).abs());
    }
    assert!(max_bwd_diff < 1e-4, "LN bwd vec8 vs scalar max_diff={max_bwd_diff}");
}

#[test]
fn test_lora_bf16_shadow_sync_and_invalidation() {
    let dev = CudaDevice::init(0).expect("cuda init");
    let mut lora = LoraSet::new_initialized(1, 32, 64, 16, 4, 4.0, 123, 0.05).unwrap();
    assert!(lora.bf16_is_synced(LoraTargetKind::SelfQ));
    // Mutating via pair_mut clears that kind's bf16 sync bit cleanly
    {
        let p = lora.pair_mut(0, LoraTargetKind::SelfQ);
        p.up.copy_from_f32(&vec![0.25f32; p.out_dim * p.rank]).unwrap();
    }
    assert!(!lora.bf16_is_synced(LoraTargetKind::SelfQ));
    assert!(lora.bf16_is_synced(LoraTargetKind::SelfK));
    // Resyncing restores it and writes matching BF16 shadow weights
    lora.sync_bf16_cache(&dev, LoraTargetKind::SelfQ.bit()).unwrap();
    dev.sync().unwrap();
    assert!(lora.bf16_is_synced(LoraTargetKind::SelfQ));
    let p = lora.pair(0, LoraTargetKind::SelfQ);
    let shadow = p.up_bf16.copy_to_bf16(p.out_dim * p.rank).unwrap();
    for &v in &shadow {
        assert_eq!(v.0, Bf16::from_f32(0.25).0);
    }
}

#[test]
fn test_phase_a_mlp_bwd_skips_unused_gelu_bit_exact() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let (t, h, w, ctx_len, rank) = (1usize, 4usize, 4usize, 4usize, 4usize);
    let mut rng = SplitMix64::new(9191);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let v = vec![Bf16::from_f32(1.0); len];
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let make_blk = |rng: &mut SplitMix64| -> DiTBlockWeights {
        DiTBlockWeights {
            adaln_sa: rand_adaln(rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(rng, 3),
            mlp_fc1: rand_bf16(rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        }
    };
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: vec![make_blk(&mut rng), make_blk(&mut rng)],
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let target: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();

    let mut lora_a = LoraSet::new_initialized(2, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 55, 0.02).unwrap();
    let mut lora_all = LoraSet::new_initialized(2, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 55, 0.02).unwrap();
    // Zero MLP weights in both sets so forward outputs are bit-identical while MASK_ALL runs gelu_bf16
    for b in 0..2 {
        for k in [LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
            lora_a.pair_mut(b, k).up.zero().unwrap();
            lora_all.pair_mut(b, k).up.zero().unwrap();
        }
    }
    lora_a.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
    lora_all.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();

    let mut ws = DiTTrainWorkspace::new_with_config(
        t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::None, keep_blocks: None, vram_reserve_mb: 0 },
    ).unwrap();
    let l1 = dit.forward_train_and_backward_masked(
        &dev, &mut ws, &mut lora_a, LoraTargetKind::MASK_ATTN, None, 1.0, &latent, &[0.5], &context, &target,
    ).unwrap();
    let l2 = dit.forward_train_and_backward_masked(
        &dev, &mut ws, &mut lora_all, LoraTargetKind::MASK_ALL, None, 1.0, &latent, &[0.5], &context, &target,
    ).unwrap();
    assert_eq!(l1, l2);
    for b in 0..2 {
        for &k in &[
            LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV, LoraTargetKind::SelfOut,
            LoraTargetKind::CrossQ, LoraTargetKind::CrossK, LoraTargetKind::CrossV, LoraTargetKind::CrossOut,
        ] {
            let pa = lora_a.pair(b, k);
            let pb = lora_all.pair(b, k);
            let gda = pa.grad_down.copy_to_f32(pa.rank * pa.in_dim).unwrap();
            let gdb = pb.grad_down.copy_to_f32(pb.rank * pb.in_dim).unwrap();
            let gua = pa.grad_up.copy_to_f32(pa.out_dim * pa.rank).unwrap();
            let gub = pb.grad_up.copy_to_f32(pb.out_dim * pb.rank).unwrap();
            assert_eq!(gda, gdb, "grad_down mismatch blk={b} {k:?}");
            assert_eq!(gua, gub, "grad_up mismatch blk={b} {k:?}");
        }
    }
}

#[test]
fn test_cuda_event_profiler_records_nonzero_categories() {
    use crate::timestep_sampler::SplitMix64;

    struct ProfileRestore<'a> {
        dev: &'a CudaDevice,
        was_enabled: bool,
    }
    impl Drop for ProfileRestore<'_> {
        fn drop(&mut self) {
            let _ = self.dev.profile_set_enabled(self.was_enabled);
            self.dev.profile_reset();
        }
    }

    let _prof_guard = lock_profile_exclusive();
    let dev = CudaDevice::init(0).expect("cuda init");
    let _restore = ProfileRestore {
        dev: &dev,
        was_enabled: dev.profile_is_enabled(),
    };
    dev.profile_reset();
    dev.profile_set_enabled(true).expect("enable profiler");

    let (t, h, w, ctx_len, rank) = (1usize, 4usize, 4usize, 4usize, 4usize);
    let mut rng = SplitMix64::new(3131);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len).map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev)).collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&vec![Bf16::from_f32(1.0); len]).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let blk = DiTBlockWeights {
        adaln_sa: rand_adaln(&mut rng, 3),
        self_attn: DiTAttentionWeights::from_qkv_fused(
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            ones_bf16(DIT_DIM),
            ones_bf16(DIT_DIM),
        ),
        adaln_ca: rand_adaln(&mut rng, 3),
        cross_attn: DiTAttentionWeights::from_qkv_separate(
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
            rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
            ones_bf16(DIT_DIM),
            ones_bf16(DIT_DIM),
        ),
        adaln_mlp: rand_adaln(&mut rng, 3),
        mlp_fc1: rand_bf16(&mut rng, DIT_MLP_DIM * DIT_DIM, 0.02),
        mlp_fc2: rand_bf16(&mut rng, DIT_DIM * DIT_MLP_DIM, 0.02),
    };
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: vec![blk],
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };
    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let target: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();
    let mut lora = LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 11, 0.02).unwrap();
    let mut ws = DiTTrainWorkspace::new_with_config(
        t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::None, keep_blocks: None, vram_reserve_mb: 0 },
    ).unwrap();
    let _ = dit.forward_train_and_backward_masked(
        &dev, &mut ws, &mut lora, LoraTargetKind::MASK_ALL, None, 1.0, &latent, &[0.5], &context, &target,
    ).unwrap();
    let stats = dev.profile_stats().unwrap();
    drop(_restore);

    assert_eq!(stats.passes, 1);
    assert_eq!(stats.dropped_spans, 0);
    assert!(stats.totals_ms[ProfileCat::BaseGemm as usize] > 0.0);
    assert!(stats.totals_ms[ProfileCat::LoraGemm as usize] > 0.0);
    assert!(stats.totals_ms[ProfileCat::Fa2Fwd as usize] > 0.0);
    assert!(stats.totals_ms[ProfileCat::Fa2Bwd as usize] > 0.0);
    assert!(stats.totals_ms[ProfileCat::LayerNormAdaln as usize] > 0.0);
    assert!(stats.totals_ms[ProfileCat::Gelu as usize] > 0.0);
}

#[test]
fn test_merged_overlay_precision_realistic_scale() {
    use crate::lora::{LoraDelta, LoraOverlay};
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let (t, h, w, ctx_len, rank) = (1usize, 8usize, 8usize, 16usize, 32usize);
    let mut rng = SplitMix64::new(202612);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len).map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev)).collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&vec![Bf16::from_f32(1.0); len]).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let make_blk = |rng: &mut SplitMix64| -> DiTBlockWeights {
        DiTBlockWeights {
            adaln_sa: rand_adaln(rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(rng, 3),
            mlp_fc1: rand_bf16(rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        }
    };
    let n_blocks = 4usize;
    let mut dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: (0..n_blocks).map(|_| make_blk(&mut rng)).collect(),
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    // Build realistic Phase A Attention overlay with ||up @ down||_F ~= 0.32
    let mut overlay_map = BTreeMap::new();
    for b in 0..n_blocks {
        for kind in [
            LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV, LoraTargetKind::SelfOut,
            LoraTargetKind::CrossQ, LoraTargetKind::CrossK, LoraTargetKind::CrossV, LoraTargetKind::CrossOut,
        ] {
            let (in_dim, out_dim) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
            let mut down: Vec<f32> = (0..rank * in_dim).map(|_| rng.next_normal_f32()).collect();
            let mut up: Vec<f32> = (0..out_dim * rank).map(|_| rng.next_normal_f32()).collect();
            // Normalize down rows and scale up so ||up @ down||_F == 0.32
            let d_norm = down.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
            let u_norm = up.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
            for v in &mut down { *v /= d_norm.max(1e-6); }
            for v in &mut up { *v = (*v / u_norm.max(1e-6)) * 0.32 * (rank as f32).sqrt(); }
            overlay_map.insert((b, kind), LoraDelta { down, up, rank, in_dim, out_dim });
        }
    }
    let overlay = LoraOverlay::from_pairs(&overlay_map).unwrap();

    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let target: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();

    // 1. Compare forward velocity outputs (unmerged vs merged)
    let mut ws_eval = DiTWorkspace::new_with_max_lora_rank(t, h, w, ctx_len, rank).unwrap();
    let base_vel = dit.forward_with_workspace(&dev, &mut ws_eval, &latent, &[0.5], &context).unwrap();
    let sep_vel = dit.forward_with_lora(
        &dev, &mut ws_eval, &latent, &[0.5], &context,
        LoraEvalSpec { overlay: Some((&overlay, 1.0)), ..Default::default() },
    ).unwrap();
    let merged_vel = dit.with_merged_overlay(&dev, &overlay, 1.0, |d| {
        d.forward_with_workspace(&dev, &mut ws_eval, &latent, &[0.5], &context)
    }).unwrap();
    // Verify restore also restores exact base_vel!
    let restored_vel = dit.forward_with_workspace(&dev, &mut ws_eval, &latent, &[0.5], &context).unwrap();
    assert_eq!(base_vel.iter().map(|x| x.0).collect::<Vec<_>>(), restored_vel.iter().map(|x| x.0).collect::<Vec<_>>());

    let norm_sq = |a: &[Bf16]| -> f64 { a.iter().map(|x| (x.to_f32() as f64).powi(2)).sum::<f64>().sqrt() };
    let diff_sq = |a: &[Bf16], b: &[Bf16]| -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| ((x.to_f32() - y.to_f32()) as f64).powi(2)).sum::<f64>().sqrt()
    };
    let fwd_rel_err = diff_sq(&merged_vel, &sep_vel) / norm_sq(&sep_vel).max(1e-12);
    let sep_drift = diff_sq(&sep_vel, &base_vel) / norm_sq(&base_vel).max(1e-12);
    let merged_drift = diff_sq(&merged_vel, &base_vel) / norm_sq(&base_vel).max(1e-12);
    let drift_delta = (merged_drift - sep_drift).abs();

    // 2. Compare Phase B-Refine MLP gradients (unmerged vs merged)
    let mut lora_sep = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 808, 0.02).unwrap();
    let mut lora_mrg = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 808, 0.02).unwrap();
    let mut ws_tr = DiTTrainWorkspace::new_with_config(
        t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::None, keep_blocks: None, vram_reserve_mb: 0 },
    ).unwrap();
    let _ = dit.forward_train_and_backward_masked(
        &dev, &mut ws_tr, &mut lora_sep, LoraTargetKind::MASK_MLP, Some((&overlay, 1.0)), 1.0, &latent, &[0.5], &context, &target,
    ).unwrap();
    let _ = dit.with_merged_overlay(&dev, &overlay, 1.0, |d| {
        d.forward_train_and_backward_masked(
            &dev, &mut ws_tr, &mut lora_mrg, LoraTargetKind::MASK_MLP, None, 1.0, &latent, &[0.5], &context, &target,
        )
    }).unwrap();

    let mut max_gd_rel = 0.0f64;
    let mut max_gu_rel = 0.0f64;
    for b in 0..n_blocks {
        for k in [LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
            let ps = lora_sep.pair(b, k);
            let pm = lora_mrg.pair(b, k);
            let gds = ps.grad_down.copy_to_f32(ps.rank * ps.in_dim).unwrap();
            let gdm = pm.grad_down.copy_to_f32(pm.rank * pm.in_dim).unwrap();
            let gus = ps.grad_up.copy_to_f32(ps.out_dim * ps.rank).unwrap();
            let gum = pm.grad_up.copy_to_f32(pm.out_dim * pm.rank).unwrap();
            let rel_d = gds.iter().zip(gdm.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt()
                / gds.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            let rel_u = gus.iter().zip(gum.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt()
                / gus.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt().max(1e-12);
            max_gd_rel = max_gd_rel.max(rel_d);
            max_gu_rel = max_gu_rel.max(rel_u);
        }
    }
    eprintln!(
        "[precision:merged_overlay] fwd_rel_err={fwd_rel_err:.6e} drift_delta={drift_delta:.6e} (sep={sep_drift:.6e} merged={merged_drift:.6e}) mlp_grad_down_rel={max_gd_rel:.6e} mlp_grad_up_rel={max_gu_rel:.6e}"
    );
    // Sanity guards (thresholds well within numerical noise expectations)
    assert!(fwd_rel_err < 1e-1 && fwd_rel_err.is_finite());
    assert!(max_gd_rel < 1e-1 && max_gu_rel < 1e-1);
}

#[test]
fn test_blk0_mlp_only_skip_and_lt_skinny_gemm() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(77777);

    // 1. Verify skinny Split-K cublasLt paths match CPU FP64 and are bitwise deterministic.
    for &(m, n, k, ta, tb, f32out, beta) in &[
        (2048usize, 32usize, 2304usize, false, true, false, 0.0f32),
        (32usize, 2048usize, 2304usize, true, false, true, 0.0f32),
        (32usize, 2048usize, 2304usize, true, false, true, 1.0f32),
        (2304usize, 32usize, 576usize, false, false, false, 1.0f32),
    ] {
        let a_len = m * k;
        let b_len = k * n;
        let c_len = m * n;
        let a_bf16: Vec<Bf16> = (0..a_len).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25)).collect();
        let b_bf16: Vec<Bf16> = (0..b_len).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25)).collect();
        let c0_f32: Vec<f32> = (0..c_len).map(|_| rng.next_normal_f32() * 0.1).collect();
        let c0_bf16: Vec<Bf16> = c0_f32.iter().map(|&v| Bf16::from_f32(v)).collect();

        let mut d_a = GpuBuf::alloc_bf16(a_len).unwrap();
        let mut d_b = GpuBuf::alloc_bf16(b_len).unwrap();
        d_a.copy_from_bf16(&a_bf16).unwrap();
        d_b.copy_from_bf16(&b_bf16).unwrap();

        let a_op = |r: usize, c: usize| -> f64 {
            let idx = if ta { c * m + r } else { r * k + c };
            a_bf16[idx].to_f32() as f64
        };
        let b_op = |c: usize, j: usize| -> f64 {
            let idx = if tb { j * k + c } else { c * n + j };
            b_bf16[idx].to_f32() as f64
        };

        if f32out {
            let mut d_c1 = GpuBuf::alloc_f32(c_len).unwrap();
            let mut d_c2 = GpuBuf::alloc_f32(c_len).unwrap();
            d_c1.copy_from_f32(&c0_f32).unwrap();
            d_c2.copy_from_f32(&c0_f32).unwrap();
            unsafe {
                dev.gemm_bf16_f32out_raw(d_a.as_bf16_ptr(), d_b.as_bf16_ptr(), d_c1.as_f32_mut_ptr(), m as i32, n as i32, k as i32, ta, tb, 1.0, beta).unwrap();
                dev.gemm_bf16_f32out_raw(d_a.as_bf16_ptr(), d_b.as_bf16_ptr(), d_c2.as_f32_mut_ptr(), m as i32, n as i32, k as i32, ta, tb, 1.0, beta).unwrap();
            }
            let out1 = d_c1.copy_to_f32(c_len).unwrap();
            let out2 = d_c2.copy_to_f32(c_len).unwrap();
            assert_eq!(out1, out2, "non-deterministic f32out cublasLt ({m}x{n}x{k})");
            let mut diff_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for r in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += a_op(r, c) * b_op(c, j);
                    }
                    if beta != 0.0 {
                        acc += (beta as f64) * (c0_f32[r * n + j] as f64);
                    }
                    let d = (out1[r * n + j] as f64) - acc;
                    diff_sq += d * d;
                    ref_sq += acc * acc;
                }
            }
            let rel = diff_sq.sqrt() / ref_sq.sqrt().max(1e-12);
            assert!(rel < 5e-3, "skinny f32out mismatch ({m}x{n}x{k}) rel={rel}");
        } else {
            let mut d_c1 = GpuBuf::alloc_bf16(c_len).unwrap();
            let mut d_c2 = GpuBuf::alloc_bf16(c_len).unwrap();
            d_c1.copy_from_bf16(&c0_bf16).unwrap();
            d_c2.copy_from_bf16(&c0_bf16).unwrap();
            unsafe {
                dev.gemm_bf16_raw(m as i32, n as i32, k as i32, d_a.as_bf16_ptr(), ta, d_b.as_bf16_ptr(), tb, d_c1.as_bf16_mut_ptr(), 1.0, beta).unwrap();
                dev.gemm_bf16_raw(m as i32, n as i32, k as i32, d_a.as_bf16_ptr(), ta, d_b.as_bf16_ptr(), tb, d_c2.as_bf16_mut_ptr(), 1.0, beta).unwrap();
            }
            let out1 = d_c1.copy_to_bf16(c_len).unwrap();
            let out2 = d_c2.copy_to_bf16(c_len).unwrap();
            assert_eq!(out1, out2, "non-deterministic bf16 cublasLt ({m}x{n}x{k})");
            let mut diff_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for r in 0..m {
                for j in 0..n {
                    let mut acc = 0.0f64;
                    for c in 0..k {
                        acc += a_op(r, c) * b_op(c, j);
                    }
                    if beta != 0.0 {
                        acc += (beta as f64) * (c0_bf16[r * n + j].to_f32() as f64);
                    }
                    let d = (out1[r * n + j].to_f32() as f64) - acc;
                    diff_sq += d * d;
                    ref_sq += acc * acc;
                }
            }
            let rel = diff_sq.sqrt() / ref_sq.sqrt().max(1e-12);
            assert!(rel < 1e-2, "skinny bf16 mismatch ({m}x{n}x{k}) rel={rel}");
        }
    }

    // 2. Verify blk0 SA/CA/MLP-dx skip across None / Mlp / Full matches unskipped MASK_ALL bit-exact.
    let (t, h, w, ctx_len, rank, n_blocks) = (1usize, 4usize, 4usize, 4usize, 4usize, 2usize);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len).map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev)).collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&vec![Bf16::from_f32(1.0); len]).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        blocks.push(DiTBlockWeights {
            adaln_sa: rand_adaln(&mut rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(&mut rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(&mut rng, 3),
            mlp_fc1: rand_bf16(&mut rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(&mut rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        });
    }
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks,
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };
    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let target: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();

    let mut lora_all = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 99, 0.02).unwrap();
    for b in 0..n_blocks {
        for &kind in &LoraTargetKind::ALL {
            if !kind.is_mlp() {
                let p = lora_all.pair_mut(b, kind);
                let zeros = vec![0.0f32; p.out_dim * p.rank];
                p.up.copy_from_f32(&zeros).unwrap();
            }
        }
    }
    let mut ws_all = DiTTrainWorkspace::new_with_config(
        t, h, w, ctx_len, rank, n_blocks,
        GradCkptConfig { mode: GradCkptMode::None, keep_blocks: None, vram_reserve_mb: 0 },
    ).unwrap();
    let loss_all = dit.forward_train_and_backward_masked(
        &dev, &mut ws_all, &mut lora_all, LoraTargetKind::MASK_ALL, None, 1.0, &latent, &[0.5], &context, &target,
    ).unwrap();

    for ckpt_mode in [GradCkptMode::None, GradCkptMode::Mlp, GradCkptMode::Full] {
        let mut lora_mlp = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 99, 0.02).unwrap();
        let mut ws_mlp = DiTTrainWorkspace::new_with_config(
            t, h, w, ctx_len, rank, n_blocks,
            GradCkptConfig { mode: ckpt_mode, keep_blocks: None, vram_reserve_mb: 0 },
        ).unwrap();
        let loss_mlp = dit.forward_train_and_backward_masked(
            &dev, &mut ws_mlp, &mut lora_mlp, LoraTargetKind::MASK_MLP, None, 1.0, &latent, &[0.5], &context, &target,
        ).unwrap();
        assert_eq!(loss_mlp, loss_all, "loss mismatch for {ckpt_mode:?}");
        for b in 0..n_blocks {
            for k in [LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
                let pa = lora_all.pair(b, k);
                let pm = lora_mlp.pair(b, k);
                let gda = pa.grad_down.copy_to_f32(pa.rank * pa.in_dim).unwrap();
                let gdm = pm.grad_down.copy_to_f32(pm.rank * pm.in_dim).unwrap();
                let gua = pa.grad_up.copy_to_f32(pa.out_dim * pa.rank).unwrap();
                let gum = pm.grad_up.copy_to_f32(pm.out_dim * pm.rank).unwrap();
                assert_eq!(gda, gdm, "grad_down mismatch blk={b} {k:?} {ckpt_mode:?}");
                assert_eq!(gua, gum, "grad_up mismatch blk={b} {k:?} {ckpt_mode:?}");
            }
        }
    }
}

#[test]
fn test_flash_attn_bwd_1kernel_matches_cpu_f64() {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let rel_l2 = |a: &[f32], b: &[f64]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - bv;
            err_sq += d * d;
            ref_sq += bv * bv;
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    for (case_idx, (nh, sq, skv)) in [
        (2usize, 1usize, 1usize),
        (2usize, 31usize, 33usize),
        (4usize, 64usize, 64usize),
        (4usize, 65usize, 129usize),
        (4usize, 73usize, 59usize),
        (16usize, 137usize, 137usize),
        (4usize, 513usize, 513usize),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = SplitMix64::new(6100 + case_idx as u64);
        let q_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let k_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let v_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let do_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();

        let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
        let mut d_do = GpuBuf::alloc_bf16(do_bf16.len()).unwrap();
        let mut d_out = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dq_acc = GpuBuf::alloc_f32(q_bf16.len()).unwrap();
        let mut d_dq = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_dk = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_dv = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();

        d_q.copy_from_bf16(&q_bf16).unwrap();
        d_k.copy_from_bf16(&k_bf16).unwrap();
        d_v.copy_from_bf16(&v_bf16).unwrap();
        d_do.copy_from_bf16(&do_bf16).unwrap();

        unsafe {
            dev.flash_attn_fwd_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_mut_ptr(),
                d_lse.as_f32_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
            dev.flash_attn_bwd_1kernel_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_ptr(),
                d_do.as_bf16_ptr(),
                d_lse.as_f32_ptr(),
                d_dot.as_f32_mut_ptr(),
                d_dq_acc.as_f32_mut_ptr(),
                d_dq.as_bf16_mut_ptr(),
                d_dk.as_bf16_mut_ptr(),
                d_dv.as_bf16_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
        }

        let dq_gpu: Vec<f32> = d_dq.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let dk_gpu: Vec<f32> = d_dk.copy_to_bf16(k_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let dv_gpu: Vec<f32> = d_dv.copy_to_bf16(v_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();

        let mut dq_ref = vec![0.0f64; q_bf16.len()];
        let mut dk_ref = vec![0.0f64; k_bf16.len()];
        let mut dv_ref = vec![0.0f64; v_bf16.len()];

        let q_idx = |i: usize, h: usize, d: usize| (i * nh + h) * hd + d;
        let kv_idx = |j: usize, h: usize, d: usize| (j * nh + h) * hd + d;

        for h in 0..nh {
            let mut scores = vec![0.0f64; sq * skv];
            let mut probs = vec![0.0f64; sq * skv];
            let mut d_row = vec![0.0f64; sq];

            for i in 0..sq {
                let mut m = f64::NEG_INFINITY;
                for j in 0..skv {
                    let mut acc = 0.0f64;
                    for d in 0..hd {
                        acc += (q_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (k_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let s = acc * (scale as f64);
                    scores[i * skv + j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f64;
                for j in 0..skv {
                    let e = (scores[i * skv + j] - m).exp();
                    probs[i * skv + j] = e;
                    sum += e;
                }
                for j in 0..skv {
                    probs[i * skv + j] /= sum;
                }
                let mut dot = 0.0f64;
                for d in 0..hd {
                    let mut o_val = 0.0f64;
                    for j in 0..skv {
                        o_val += probs[i * skv + j] * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    dot += o_val * (do_bf16[q_idx(i, h, d)].to_f32() as f64);
                }
                d_row[i] = dot;
            }

            for i in 0..sq {
                for j in 0..skv {
                    let p = probs[i * skv + j];
                    let mut dp = 0.0f64;
                    for d in 0..hd {
                        dp += (do_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let ds = p * (dp - d_row[i]) * (scale as f64);
                    for d in 0..hd {
                        let kv_d = k_bf16[kv_idx(j, h, d)].to_f32() as f64;
                        let q_d = q_bf16[q_idx(i, h, d)].to_f32() as f64;
                        let do_d = do_bf16[q_idx(i, h, d)].to_f32() as f64;
                        dq_ref[q_idx(i, h, d)] += ds * kv_d;
                        dk_ref[kv_idx(j, h, d)] += ds * q_d;
                        dv_ref[kv_idx(j, h, d)] += p * do_d;
                    }
                }
            }
        }

        if skv == 1 {
            let ref_dq_max = dq_ref.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let ref_dk_max = dk_ref.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let abs_dq = dq_gpu.iter().zip(dq_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            let abs_dk = dk_gpu.iter().zip(dk_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            assert!(ref_dq_max < 1e-12 && ref_dk_max < 1e-12);
            assert!(abs_dq < 1e-3, "1k case {case_idx} abs_dq={abs_dq}");
            assert!(abs_dk < 1e-3, "1k case {case_idx} abs_dk={abs_dk}");
        } else {
            let err_dq = rel_l2(&dq_gpu, &dq_ref);
            let err_dk = rel_l2(&dk_gpu, &dk_ref);
            assert!(err_dq < 5e-3, "1k case {case_idx} err_dq={err_dq}");
            assert!(err_dk < 5e-3, "1k case {case_idx} err_dk={err_dk}");
        }
        let err_dv = rel_l2(&dv_gpu, &dv_ref);
        assert!(err_dv < 5e-3, "1k case {case_idx} err_dv={err_dv}");
    }

    // Verify 16-head 513x513 multi-block cyclic schedule & atomicAdd vs 2-kernel reference
    let (nh, sq, skv) = (16usize, 513usize, 513usize);
    let mut rng = SplitMix64::new(6299);
    let q_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let k_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let v_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let do_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();

    let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
    let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
    let mut d_do = GpuBuf::alloc_bf16(do_bf16.len()).unwrap();
    let mut d_out = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
    let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
    let mut d_dq_acc = GpuBuf::alloc_f32(q_bf16.len()).unwrap();
    let mut d_dq1 = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_dk1 = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
    let mut d_dv1 = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
    let mut d_dq2 = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_dk2 = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
    let mut d_dv2 = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();

    d_q.copy_from_bf16(&q_bf16).unwrap();
    d_k.copy_from_bf16(&k_bf16).unwrap();
    d_v.copy_from_bf16(&v_bf16).unwrap();
    d_do.copy_from_bf16(&do_bf16).unwrap();
    unsafe {
        dev.flash_attn_fwd_bf16_d128_raw(
            d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
            d_out.as_bf16_mut_ptr(), d_lse.as_f32_mut_ptr(),
            nh as i32, sq as i32, skv as i32, scale,
        ).unwrap();
        dev.flash_attn_bwd_1kernel_bf16_d128_raw(
            d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
            d_out.as_bf16_ptr(), d_do.as_bf16_ptr(), d_lse.as_f32_ptr(),
            d_dot.as_f32_mut_ptr(), d_dq_acc.as_f32_mut_ptr(),
            d_dq1.as_bf16_mut_ptr(), d_dk1.as_bf16_mut_ptr(), d_dv1.as_bf16_mut_ptr(),
            nh as i32, sq as i32, skv as i32, scale,
        ).unwrap();
        dev.flash_attn_bwd_bf16_d128_raw(
            d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
            d_out.as_bf16_ptr(), d_do.as_bf16_ptr(), d_lse.as_f32_ptr(),
            d_dot.as_f32_mut_ptr(),
            d_dq2.as_bf16_mut_ptr(), d_dk2.as_bf16_mut_ptr(), d_dv2.as_bf16_mut_ptr(),
            nh as i32, sq as i32, skv as i32, scale,
        ).unwrap();
    }
    let dq1: Vec<f32> = d_dq1.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
    let dk1: Vec<f32> = d_dk1.copy_to_bf16(k_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
    let dv1: Vec<f32> = d_dv1.copy_to_bf16(v_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
    let dq2: Vec<f64> = d_dq2.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32() as f64).collect();
    let dk2: Vec<f64> = d_dk2.copy_to_bf16(k_bf16.len()).unwrap().into_iter().map(|x| x.to_f32() as f64).collect();
    let dv2: Vec<f64> = d_dv2.copy_to_bf16(v_bf16.len()).unwrap().into_iter().map(|x| x.to_f32() as f64).collect();
    assert!(rel_l2(&dq1, &dq2) < 5e-3, "513x513 dq diff");
    assert!(rel_l2(&dk1, &dk2) < 5e-3, "513x513 dk diff");
    assert!(rel_l2(&dv1, &dv2) < 5e-3, "513x513 dv diff");
}

#[test]
fn test_qk_norm_rope_hd128_and_fused_qk_matches_scalar() {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(7123);
    let seq_len = 19usize;
    let n_heads = DIT_HEADS;
    let head_dim = DIT_HEAD_DIM;
    let total = seq_len * n_heads * head_dim;
    let half = seq_len * (head_dim / 2);

    let q_in: Vec<Bf16> = (0..total).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.8)).collect();
    let k_in: Vec<Bf16> = (0..total).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.8)).collect();
    let wq_in: Vec<Bf16> = (0..head_dim).map(|_| Bf16::from_f32(1.0 + rng.next_normal_f32() * 0.2)).collect();
    let wk_in: Vec<Bf16> = (0..head_dim).map(|_| Bf16::from_f32(1.0 + rng.next_normal_f32() * 0.2)).collect();
    let dq_in: Vec<Bf16> = (0..total).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let dk_in: Vec<Bf16> = (0..total).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let cos_in: Vec<f32> = (0..half).map(|i| ((i as f32) * 0.037).cos()).collect();
    let sin_in: Vec<f32> = (0..half).map(|i| ((i as f32) * 0.037).sin()).collect();

    for use_rope in [true, false] {
        for in_place in [false, true] {
            let mut d_q = GpuBuf::alloc_bf16(total).unwrap();
            let mut d_k = GpuBuf::alloc_bf16(total).unwrap();
            let mut d_wq = GpuBuf::alloc_bf16(head_dim).unwrap();
            let mut d_wk = GpuBuf::alloc_bf16(head_dim).unwrap();
            let mut d_qo_fus = GpuBuf::alloc_bf16(total).unwrap();
            let mut d_ko_fus = GpuBuf::alloc_bf16(total).unwrap();
            let mut d_q_un = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut d_k_un = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut d_wq_un = GpuBuf::alloc_bf16(head_dim + 1).unwrap();
            let mut d_wk_un = GpuBuf::alloc_bf16(head_dim + 1).unwrap();
            let mut d_qo_sc = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut d_ko_sc = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut d_cos = GpuBuf::alloc_f32(half).unwrap();
            let mut d_sin = GpuBuf::alloc_f32(half).unwrap();

            d_q.copy_from_bf16(&q_in).unwrap();
            d_k.copy_from_bf16(&k_in).unwrap();
            d_wq.copy_from_bf16(&wq_in).unwrap();
            d_wk.copy_from_bf16(&wk_in).unwrap();
            d_cos.copy_from_f32(&cos_in).unwrap();
            d_sin.copy_from_f32(&sin_in).unwrap();
            let mut q_pad = vec![Bf16::ZERO; total + 1]; q_pad[1..].copy_from_slice(&q_in);
            let mut k_pad = vec![Bf16::ZERO; total + 1]; k_pad[1..].copy_from_slice(&k_in);
            let mut wq_pad = vec![Bf16::ZERO; head_dim + 1]; wq_pad[1..].copy_from_slice(&wq_in);
            let mut wk_pad = vec![Bf16::ZERO; head_dim + 1]; wk_pad[1..].copy_from_slice(&wk_in);
            d_q_un.copy_from_bf16(&q_pad).unwrap();
            d_k_un.copy_from_bf16(&k_pad).unwrap();
            d_wq_un.copy_from_bf16(&wq_pad).unwrap();
            d_wk_un.copy_from_bf16(&wk_pad).unwrap();

            let c_ptr = if use_rope { d_cos.as_f32_ptr() } else { std::ptr::null() };
            let s_ptr = if use_rope { d_sin.as_f32_ptr() } else { std::ptr::null() };

            unsafe {
                if in_place {
                    dev.dit_qk_norm_rope3d_qk_lhd_bf16_raw(
                        d_q.as_bf16_ptr(), d_wq.as_bf16_ptr(), d_q.as_bf16_mut_ptr(),
                        d_k.as_bf16_ptr(), d_wk.as_bf16_ptr(), d_k.as_bf16_mut_ptr(),
                        c_ptr, s_ptr, seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                    ).unwrap();
                } else {
                    dev.dit_qk_norm_rope3d_qk_lhd_bf16_raw(
                        d_q.as_bf16_ptr(), d_wq.as_bf16_ptr(), d_qo_fus.as_bf16_mut_ptr(),
                        d_k.as_bf16_ptr(), d_wk.as_bf16_ptr(), d_ko_fus.as_bf16_mut_ptr(),
                        c_ptr, s_ptr, seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                    ).unwrap();
                }
                dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                    d_q_un.as_bf16_ptr().add(1), d_wq_un.as_bf16_ptr().add(1),
                    c_ptr, s_ptr, d_qo_sc.as_bf16_mut_ptr().add(1),
                    seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                ).unwrap();
                dev.dit_qk_norm_rope3d_lhd_bf16_raw(
                    d_k_un.as_bf16_ptr().add(1), d_wk_un.as_bf16_ptr().add(1),
                    c_ptr, s_ptr, d_ko_sc.as_bf16_mut_ptr().add(1),
                    seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                ).unwrap();
            }
            let q_fus = if in_place { d_q.copy_to_bf16(total).unwrap() } else { d_qo_fus.copy_to_bf16(total).unwrap() };
            let k_fus = if in_place { d_k.copy_to_bf16(total).unwrap() } else { d_ko_fus.copy_to_bf16(total).unwrap() };
            let q_sc = &d_qo_sc.copy_to_bf16(total + 1).unwrap()[1..];
            let k_sc = &d_ko_sc.copy_to_bf16(total + 1).unwrap()[1..];
            let bf16_order = |u: u16| -> i32 {
                let mag = (u & 0x7FFF) as i32;
                if (u & 0x8000) != 0 { -mag } else { mag }
            };
            for i in 0..total {
                let uf = (bf16_order(q_fus[i].0) - bf16_order(q_sc[i].0)).abs();
                let uk = (bf16_order(k_fus[i].0) - bf16_order(k_sc[i].0)).abs();
                assert!(
                    uf <= 1,
                    "fwd q ulp diff={uf} rope={use_rope} inplace={in_place} at {i}: {} vs {}",
                    q_fus[i].to_f32(),
                    q_sc[i].to_f32()
                );
                assert!(
                    uk <= 1,
                    "fwd k ulp diff={uk} rope={use_rope} inplace={in_place} at {i}: {} vs {}",
                    k_fus[i].to_f32(),
                    k_sc[i].to_f32()
                );
            }

            // Backward (also test single-tensor hd128 + fused Q+K)
            d_q.copy_from_bf16(&q_in).unwrap();
            d_k.copy_from_bf16(&k_in).unwrap();
            let mut d_dq = GpuBuf::alloc_bf16(total).unwrap();
            let mut d_dk = GpuBuf::alloc_bf16(total).unwrap();
            d_dq.copy_from_bf16(&dq_in).unwrap();
            d_dk.copy_from_bf16(&dk_in).unwrap();
            let mut d_dxq_fus = GpuBuf::alloc_bf16(total).unwrap();
            let mut d_dxk_fus = GpuBuf::alloc_bf16(total).unwrap();
            let mut d_dq_un = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut d_dk_un = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut d_dxq_sc = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut d_dxk_sc = GpuBuf::alloc_bf16(total + 1).unwrap();
            let mut dq_pad = vec![Bf16::ZERO; total + 1]; dq_pad[1..].copy_from_slice(&dq_in);
            let mut dk_pad = vec![Bf16::ZERO; total + 1]; dk_pad[1..].copy_from_slice(&dk_in);
            d_dq_un.copy_from_bf16(&dq_pad).unwrap();
            d_dk_un.copy_from_bf16(&dk_pad).unwrap();

            unsafe {
                if in_place {
                    dev.dit_qk_norm_rope3d_qk_lhd_bwd_bf16_raw(
                        d_dq.as_bf16_ptr(), d_q.as_bf16_ptr(), d_wq.as_bf16_ptr(), d_dq.as_bf16_mut_ptr(),
                        d_dk.as_bf16_ptr(), d_k.as_bf16_ptr(), d_wk.as_bf16_ptr(), d_dk.as_bf16_mut_ptr(),
                        c_ptr, s_ptr, seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                    ).unwrap();
                } else {
                    dev.dit_qk_norm_rope3d_qk_lhd_bwd_bf16_raw(
                        d_dq.as_bf16_ptr(), d_q.as_bf16_ptr(), d_wq.as_bf16_ptr(), d_dxq_fus.as_bf16_mut_ptr(),
                        d_dk.as_bf16_ptr(), d_k.as_bf16_ptr(), d_wk.as_bf16_ptr(), d_dxk_fus.as_bf16_mut_ptr(),
                        c_ptr, s_ptr, seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                    ).unwrap();
                }
                dev.dit_qk_norm_rope3d_lhd_bwd_bf16_raw(
                    d_dq_un.as_bf16_ptr().add(1), d_q_un.as_bf16_ptr().add(1),
                    d_wq_un.as_bf16_ptr().add(1), c_ptr, s_ptr, d_dxq_sc.as_bf16_mut_ptr().add(1),
                    seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                ).unwrap();
                dev.dit_qk_norm_rope3d_lhd_bwd_bf16_raw(
                    d_dk_un.as_bf16_ptr().add(1), d_k_un.as_bf16_ptr().add(1),
                    d_wk_un.as_bf16_ptr().add(1), c_ptr, s_ptr, d_dxk_sc.as_bf16_mut_ptr().add(1),
                    seq_len as i32, n_heads as i32, head_dim as i32, DIT_EPS,
                ).unwrap();
            }
            let dxq_fus = if in_place { d_dq.copy_to_bf16(total).unwrap() } else { d_dxq_fus.copy_to_bf16(total).unwrap() };
            let dxk_fus = if in_place { d_dk.copy_to_bf16(total).unwrap() } else { d_dxk_fus.copy_to_bf16(total).unwrap() };
            let dxq_sc = &d_dxq_sc.copy_to_bf16(total + 1).unwrap()[1..];
            let dxk_sc = &d_dxk_sc.copy_to_bf16(total + 1).unwrap()[1..];
            for i in 0..total {
                let uf = (bf16_order(dxq_fus[i].0) - bf16_order(dxq_sc[i].0)).abs();
                let uk = (bf16_order(dxk_fus[i].0) - bf16_order(dxk_sc[i].0)).abs();
                assert!(
                    uf <= 1,
                    "bwd dxq ulp diff={uf} rope={use_rope} inplace={in_place} at {i}: {} vs {}",
                    dxq_fus[i].to_f32(),
                    dxq_sc[i].to_f32()
                );
                assert!(
                    uk <= 1,
                    "bwd dxk ulp diff={uk} rope={use_rope} inplace={in_place} at {i}: {} vs {}",
                    dxk_fus[i].to_f32(),
                    dxk_sc[i].to_f32()
                );
            }
        }
    }
}

#[test]
fn test_layernorm_adaln_bwd_fused_gated_mul_bit_exact() {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(8345);
    let rows = 11usize;
    let tpf = 4usize;
    let t_frames = (rows + tpf - 1) / tpf;
    let dim = DIT_DIM;
    let mod_stride = 3 * dim;
    let n_row = rows * dim;

    // Include large constant offset (1000.0) with variance large enough for BF16 ULP=8 resolution
    // to prove Chan's single-pass avoids catastrophic cancellation.
    let x: Vec<Bf16> = (0..n_row)
        .map(|_| Bf16::from_f32(1000.0 + rng.next_normal_f32() * 16.0))
        .collect();
    let dy: Vec<Bf16> = (0..n_row)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25))
        .collect();
    let mod_ln: Vec<Bf16> = (0..t_frames * mod_stride)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.3))
        .collect();
    let mod_gate: Vec<Bf16> = (0..t_frames * mod_stride)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4))
        .collect();
    let acc_init: Vec<Bf16> = (0..n_row)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1))
        .collect();

    let mut d_x = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_dy = GpuBuf::alloc_bf16(n_row).unwrap();
    let mut d_ml = GpuBuf::alloc_bf16(mod_ln.len()).unwrap();
    let mut d_mg = GpuBuf::alloc_bf16(mod_gate.len()).unwrap();
    d_x.copy_from_bf16(&x).unwrap();
    d_dy.copy_from_bf16(&dy).unwrap();
    d_ml.copy_from_bf16(&mod_ln).unwrap();
    d_mg.copy_from_bf16(&mod_gate).unwrap();

    for accum in [false, true] {
        let mut d_dx_sep = GpuBuf::alloc_bf16(n_row).unwrap();
        let mut d_dsub_sep = GpuBuf::alloc_bf16(n_row).unwrap();
        let mut d_dx_fus = GpuBuf::alloc_bf16(n_row).unwrap();
        let mut d_dsub_fus = GpuBuf::alloc_bf16(n_row).unwrap();
        if accum {
            d_dx_sep.copy_from_bf16(&acc_init).unwrap();
            d_dx_fus.copy_from_bf16(&acc_init).unwrap();
        }

        unsafe {
            dev.layernorm_adaln_bwd_bf16_raw(
                d_dy.as_bf16_ptr(), d_x.as_bf16_ptr(), d_ml.as_bf16_ptr(),
                d_dx_sep.as_bf16_mut_ptr(), rows as i32, dim as i32, tpf as i32,
                mod_stride as i32, DIT_EPS, accum,
            ).unwrap();
            dev.gated_mul_bf16_raw(
                d_dx_sep.as_bf16_ptr(), d_mg.as_bf16_ptr(), d_dsub_sep.as_bf16_mut_ptr(),
                rows as i32, dim as i32, tpf as i32, mod_stride as i32, (2 * dim) as i32,
            ).unwrap();
            dev.layernorm_adaln_bwd_gated_mul_bf16_raw(
                d_dy.as_bf16_ptr(), d_x.as_bf16_ptr(), d_ml.as_bf16_ptr(), d_mg.as_bf16_ptr(),
                d_dx_fus.as_bf16_mut_ptr(), d_dsub_fus.as_bf16_mut_ptr(),
                rows as i32, dim as i32, tpf as i32, mod_stride as i32, mod_stride as i32,
                (2 * dim) as i32, DIT_EPS, accum,
            ).unwrap();
        }

        let dx_sep = d_dx_sep.copy_to_bf16(n_row).unwrap();
        let dx_fus = d_dx_fus.copy_to_bf16(n_row).unwrap();
        let dsub_sep = d_dsub_sep.copy_to_bf16(n_row).unwrap();
        let dsub_fus = d_dsub_fus.copy_to_bf16(n_row).unwrap();
        for i in 0..n_row {
            assert_eq!(dx_sep[i].0, dx_fus[i].0, "dx mismatch accum={accum} at {i}");
            assert_eq!(dsub_sep[i].0, dsub_fus[i].0, "dsub mismatch accum={accum} at {i}");
        }

        if !accum {
            // Compare Chan's single-pass bwd against CPU FP64 even with 1000.0 offset
            let mut max_err = 0.0f64;
            for r in 0..rows {
                let tf = r / tpf;
                let row_off = r * dim;
                let mod_off = tf * mod_stride;
                let mut mean = 0.0f64;
                for j in 0..dim {
                    mean += x[row_off + j].to_f32() as f64;
                }
                mean /= dim as f64;
                let mut var = 0.0f64;
                for j in 0..dim {
                    let d = (x[row_off + j].to_f32() as f64) - mean;
                    var += d * d;
                }
                let inv_std = 1.0f64 / (var / (dim as f64) + (DIT_EPS as f64)).sqrt();
                let mut c1 = 0.0f64;
                let mut c2 = 0.0f64;
                for j in 0..dim {
                    let xh = ((x[row_off + j].to_f32() as f64) - mean) * inv_std;
                    let sc = mod_ln[mod_off + dim + j].to_f32() as f64;
                    let dxh = (dy[row_off + j].to_f32() as f64) * (1.0 + sc);
                    c1 += dxh;
                    c2 += dxh * xh;
                }
                c1 /= dim as f64;
                c2 /= dim as f64;
                for j in 0..dim {
                    let xh = ((x[row_off + j].to_f32() as f64) - mean) * inv_std;
                    let sc = mod_ln[mod_off + dim + j].to_f32() as f64;
                    let dxh = (dy[row_off + j].to_f32() as f64) * (1.0 + sc);
                    let ref_dx = inv_std * (dxh - c1 - xh * c2);
                    max_err = max_err.max((dx_fus[row_off + j].to_f32() as f64 - ref_dx).abs());
                }
            }
            assert!(max_err < 1e-2, "Chan LN bwd vs FP64 max_err={max_err}");
        }
    }
}

#[test]
fn test_gelu_fast_exact_exhaustive_bf16() {
    let dev = CudaDevice::init(0).expect("cuda init");
    let mut all_finite: Vec<Bf16> = Vec::with_capacity(65536);
    for bits in 0u32..=65535u32 {
        let u = bits as u16;
        if (u & 0x7F80) != 0x7F80 {
            all_finite.push(Bf16(u));
        }
    }
    // Pad to multiple of 8 so vec8 path executes
    while all_finite.len() % 8 != 0 {
        all_finite.push(Bf16::ZERO);
    }
    let n = all_finite.len();
    let ones = vec![Bf16::from_f32(1.0); n];

    let mut d_x = GpuBuf::alloc_bf16(n).unwrap();
    let mut d_out = GpuBuf::alloc_bf16(n).unwrap();
    let mut d_dy = GpuBuf::alloc_bf16(n).unwrap();
    let mut d_dx = GpuBuf::alloc_bf16(n).unwrap();
    d_x.copy_from_bf16(&all_finite).unwrap();
    d_dy.copy_from_bf16(&ones).unwrap();

    unsafe {
        dev.gelu_bf16_raw(d_x.as_bf16_ptr(), d_out.as_bf16_mut_ptr(), n).unwrap();
        dev.gelu_bwd_bf16_raw(d_dy.as_bf16_ptr(), d_x.as_bf16_ptr(), d_dx.as_bf16_mut_ptr(), n as i64).unwrap();
    }
    let out_gpu = d_out.copy_to_bf16(n).unwrap();
    let dx_gpu = d_dx.copy_to_bf16(n).unwrap();

    let cdf_exact_f64 = |v: f64| -> f64 {
        let z = v * std::f64::consts::FRAC_1_SQRT_2;
        let ax = z.abs();
        let erfc_ax = if ax == 0.0 {
            1.0
        } else if ax <= 3.5 {
            let x2 = ax * ax;
            let mut term = ax;
            let mut sum = ax;
            for k in 1usize..=55 {
                let kf = k as f64;
                term *= -x2 / kf;
                let add = term / (2.0 * kf + 1.0);
                sum += add;
                if add.abs() < 1e-17 * sum.abs() {
                    break;
                }
            }
            1.0 - (2.0 / std::f64::consts::PI.sqrt()) * sum
        } else if ax <= 26.0 {
            // Continued fraction for erfc(ax): accurate without underflow down to BF16 range
            let mut f = 0.0f64;
            for m in (1usize..=48).rev() {
                f = (0.5 * (m as f64)) / (ax + f);
            }
            (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * (ax + f))
        } else {
            0.0
        };
        if v >= 0.0 {
            1.0 - 0.5 * erfc_ax
        } else {
            0.5 * erfc_ax
        }
    };
    let bf16_order = |u: u16| -> i32 {
        let mag = (u & 0x7FFF) as i32;
        if (u & 0x8000) != 0 { -mag } else { mag }
    };

    let mut max_fwd_ulp = 0i32;
    let mut max_bwd_ulp = 0i32;
    let inv_sqrt2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();

    for i in 0..n {
        let x = all_finite[i].to_f32() as f64;
        let cdf = cdf_exact_f64(x);
        let pdf = inv_sqrt2pi * (-0.5 * x * x).exp();
        let ref_fwd = Bf16::from_f32((x * cdf) as f32);
        let ref_bwd = Bf16::from_f32((cdf + x * pdf) as f32);

        assert!((out_gpu[i].0 & 0x7F80) != 0x7F80, "non-finite gelu fwd for x={}", all_finite[i].to_f32());
        assert!((dx_gpu[i].0 & 0x7F80) != 0x7F80, "non-finite gelu bwd for x={}", all_finite[i].to_f32());

        if ref_fwd.to_f32().abs() >= 1e-5 {
            let u_fwd = (bf16_order(out_gpu[i].0) - bf16_order(ref_fwd.0)).abs();
            assert!(
                u_fwd <= 1,
                "gelu fwd u_fwd={u_fwd} > 1 for x={}: gpu={} ref={}",
                all_finite[i].to_f32(),
                out_gpu[i].to_f32(),
                ref_fwd.to_f32()
            );
            max_fwd_ulp = max_fwd_ulp.max(u_fwd);
        } else {
            let err = (out_gpu[i].to_f32() - ref_fwd.to_f32()).abs();
            assert!(
                err < 1e-6,
                "gelu fwd tail err={err} >= 1e-6 for x={}: gpu={} ref={}",
                all_finite[i].to_f32(),
                out_gpu[i].to_f32(),
                ref_fwd.to_f32()
            );
        }
        if ref_bwd.to_f32().abs() >= 1e-5 {
            let u_bwd = (bf16_order(dx_gpu[i].0) - bf16_order(ref_bwd.0)).abs();
            assert!(
                u_bwd <= 1,
                "gelu bwd u_bwd={u_bwd} > 1 for x={}: gpu={} ref={}",
                all_finite[i].to_f32(),
                dx_gpu[i].to_f32(),
                ref_bwd.to_f32()
            );
            max_bwd_ulp = max_bwd_ulp.max(u_bwd);
        } else {
            let err = (dx_gpu[i].to_f32() - ref_bwd.to_f32()).abs();
            assert!(
                err < 1e-6,
                "gelu bwd tail err={err} >= 1e-6 for x={}: gpu={} ref={}",
                all_finite[i].to_f32(),
                dx_gpu[i].to_f32(),
                ref_bwd.to_f32()
            );
        }
    }
    assert!(max_fwd_ulp <= 1);
    assert!(max_bwd_ulp <= 1);
}

#[test]
fn test_gemm_bf16_strided_ld_matches_contiguous() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");

    let rel_l2_bf16 = |a: &[Bf16], b: &[Bf16]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av.to_f32() as f64) - (bv.to_f32() as f64);
            err_sq += d * d;
            ref_sq += (bv.to_f32() as f64) * (bv.to_f32() as f64);
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };
    let rel_l2_f32 = |a: &[f32], b: &[f32]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - (bv as f64);
            err_sq += d * d;
            ref_sq += (bv as f64) * (bv as f64);
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    // Test both 16B-aligned stride (r=32 -> 3*r=96, cuBLASLt path) and unaligned (r=4 -> 3*r=12, cublasGemmEx fallback).
    for (idx, r) in [4usize, 32usize].into_iter().enumerate() {
        let mut rng = SplitMix64::new(9100 + idx as u64);
        let m = 37usize;
        let out_dim = 64usize;
        let num_slices = 3usize;
        let ld = num_slices * r;

        let h_packed_host: Vec<Bf16> = (0..m * ld)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5))
            .collect();
        let up_host: Vec<Bf16> = (0..out_dim * r)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4))
            .collect();
        let dy_host: Vec<Bf16> = (0..m * out_dim)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.3))
            .collect();

        let mut d_h_packed = GpuBuf::alloc_bf16(m * ld).unwrap();
        let mut d_up = GpuBuf::alloc_bf16(out_dim * r).unwrap();
        let mut d_dy = GpuBuf::alloc_bf16(m * out_dim).unwrap();
        let mut d_out_contig = GpuBuf::alloc_bf16(m * out_dim).unwrap();
        let mut d_out_strided = GpuBuf::alloc_bf16(m * out_dim).unwrap();
        let mut d_dh_contig = GpuBuf::alloc_bf16(m * r).unwrap();
        let mut d_dh_packed = GpuBuf::alloc_bf16(m * ld).unwrap();
        let mut d_grad_up_contig = GpuBuf::alloc_f32(out_dim * r).unwrap();
        let mut d_grad_up_strided = GpuBuf::alloc_f32(out_dim * r).unwrap();

        d_h_packed.copy_from_bf16(&h_packed_host).unwrap();
        d_up.copy_from_bf16(&up_host).unwrap();
        d_dy.copy_from_bf16(&dy_host).unwrap();

        for s in 0..num_slices {
            let mut h_slice_host = Vec::with_capacity(m * r);
            for row in 0..m {
                let start = row * ld + s * r;
                h_slice_host.extend_from_slice(&h_packed_host[start..start + r]);
            }
            let mut d_h_contig = GpuBuf::alloc_bf16(m * r).unwrap();
            d_h_contig.copy_from_bf16(&h_slice_host).unwrap();

            let seed_grad: Vec<f32> = (0..out_dim * r)
                .map(|k| ((k % 17) as f32) * 0.01 - 0.05)
                .collect();
            d_grad_up_contig.copy_from_f32(&seed_grad).unwrap();
            d_grad_up_strided.copy_from_f32(&seed_grad).unwrap();

            unsafe {
                let h_slice_ptr = d_h_packed.as_bf16_ptr().add(s * r);
                let dh_slice_mut = d_dh_packed.as_bf16_mut_ptr().add(s * r);

                // 1) Strided A forward: y = h_slice @ up^T
                dev.gemm_bf16_raw(
                    m as i32,
                    out_dim as i32,
                    r as i32,
                    d_h_contig.as_bf16_ptr(),
                    false,
                    d_up.as_bf16_ptr(),
                    true,
                    d_out_contig.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )
                .unwrap();
                dev.gemm_bf16_strided_raw(
                    m as i32,
                    out_dim as i32,
                    r as i32,
                    h_slice_ptr,
                    ld as i32,
                    false,
                    d_up.as_bf16_ptr(),
                    r as i32,
                    true,
                    d_out_strided.as_bf16_mut_ptr(),
                    out_dim as i32,
                    1.0,
                    0.0,
                )
                .unwrap();

                // 2) Strided C backward: dh_slice = dy @ up
                dev.gemm_bf16_raw(
                    m as i32,
                    r as i32,
                    out_dim as i32,
                    d_dy.as_bf16_ptr(),
                    false,
                    d_up.as_bf16_ptr(),
                    false,
                    d_dh_contig.as_bf16_mut_ptr(),
                    1.0,
                    0.0,
                )
                .unwrap();
                dev.gemm_bf16_strided_raw(
                    m as i32,
                    r as i32,
                    out_dim as i32,
                    d_dy.as_bf16_ptr(),
                    out_dim as i32,
                    false,
                    d_up.as_bf16_ptr(),
                    r as i32,
                    false,
                    dh_slice_mut,
                    ld as i32,
                    1.0,
                    0.0,
                )
                .unwrap();

                // 3) Strided B FP32-out grad_up += dy^T @ h_slice
                dev.gemm_bf16_f32out_raw(
                    d_dy.as_bf16_ptr(),
                    d_h_contig.as_bf16_ptr(),
                    d_grad_up_contig.as_f32_mut_ptr(),
                    out_dim as i32,
                    r as i32,
                    m as i32,
                    true,
                    false,
                    0.5,
                    1.0,
                )
                .unwrap();
                dev.gemm_bf16_f32out_strided_raw(
                    d_dy.as_bf16_ptr(),
                    out_dim as i32,
                    h_slice_ptr,
                    ld as i32,
                    d_grad_up_strided.as_f32_mut_ptr(),
                    r as i32,
                    out_dim as i32,
                    r as i32,
                    m as i32,
                    true,
                    false,
                    0.5,
                    1.0,
                )
                .unwrap();
            }

            let out_c = d_out_contig.copy_to_bf16(m * out_dim).unwrap();
            let out_s = d_out_strided.copy_to_bf16(m * out_dim).unwrap();
            assert!(
                rel_l2_bf16(&out_s, &out_c) <= 1e-3,
                "strided A y mismatch r={r} slice={s}"
            );

            let dh_c = d_dh_contig.copy_to_bf16(m * r).unwrap();
            let dh_p = d_dh_packed.copy_to_bf16(m * ld).unwrap();
            let mut dh_s = Vec::with_capacity(m * r);
            for row in 0..m {
                let start = row * ld + s * r;
                dh_s.extend_from_slice(&dh_p[start..start + r]);
            }
            assert!(
                rel_l2_bf16(&dh_s, &dh_c) <= 1e-3,
                "strided C dh mismatch r={r} slice={s}"
            );

            let gu_c = d_grad_up_contig.copy_to_f32(out_dim * r).unwrap();
            let gu_s = d_grad_up_strided.copy_to_f32(out_dim * r).unwrap();
            assert!(
                rel_l2_f32(&gu_s, &gu_c) <= 1e-4,
                "strided f32out grad_up mismatch r={r} slice={s}"
            );
        }
    }
}

#[test]
fn test_lora_packed_qkv_and_h_cache_matches_unpacked() {
    use crate::lora::deltas_to_overlay;
    use crate::timestep_sampler::SplitMix64;

    struct OverrideReset;
    impl Drop for OverrideReset {
        fn drop(&mut self) {
            TEST_LORA_PACKED_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
            TEST_LORA_H_CACHE_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let _prof_guard = lock_profile_exclusive();
    let _override_guard = OverrideReset;

    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(424242);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&vec![Bf16::from_f32(1.0); len]).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let make_blk = |rng: &mut SplitMix64| -> DiTBlockWeights {
        DiTBlockWeights {
            adaln_sa: rand_adaln(rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(rng, 3),
            mlp_fc1: rand_bf16(rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        }
    };

    let n_blocks = 2usize;
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: (0..n_blocks).map(|_| make_blk(&mut rng)).collect(),
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let (t, h, w, ctx_len, rank) = (1usize, 8usize, 8usize, 8usize, 8usize);
    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5))
        .collect();
    let target: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1))
        .collect();

    let seed_nonzero_up = |dev: &CudaDevice, ls: &mut LoraSet, seed: u64| {
        let mut r = SplitMix64::new(seed);
        for b in 0..n_blocks {
            for &kind in &LoraTargetKind::ALL {
                let p = ls.pair_mut(b, kind);
                let up_vals: Vec<f32> = (0..p.out_dim * p.rank)
                    .map(|_| r.next_normal_f32() * 0.02)
                    .collect();
                p.up.copy_from_f32(&up_vals).unwrap();
            }
        }
        ls.sync_bf16_cache(dev, LoraTargetKind::MASK_ALL).unwrap();
    };

    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - (bv as f64);
            err_sq += d * d;
            ref_sq += (bv as f64) * (bv as f64);
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    // 1) Phase A (MASK_ATTN) & grad_accum=2 comparison: Unpacked (env=0) vs Packed+HCache (env=1)
    let mut lora_unpacked =
        LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 101, 0.02)
            .unwrap();
    seed_nonzero_up(&dev, &mut lora_unpacked, 202);
    let mut lora_honly =
        LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 101, 0.02)
            .unwrap();
    seed_nonzero_up(&dev, &mut lora_honly, 202);
    let mut lora_packed =
        LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 101, 0.02)
            .unwrap();
    seed_nonzero_up(&dev, &mut lora_packed, 202);

    let mut ws_unpacked =
        DiTTrainWorkspace::new_with_resolved_counts_for_test(t, h, w, ctx_len, rank, 1, 1).unwrap();
    let mut ws_honly =
        DiTTrainWorkspace::new_with_resolved_counts_for_test(t, h, w, ctx_len, rank, 1, 1).unwrap();
    let mut ws_packed =
        DiTTrainWorkspace::new_with_resolved_counts_for_test(t, h, w, ctx_len, rank, 1, 1).unwrap();

    TEST_LORA_PACKED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
    TEST_LORA_H_CACHE_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
    assert!(!lora_packed_enabled() && !lora_h_cache_enabled());
    let loss_u0 = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_unpacked,
            &mut lora_unpacked,
            LoraTargetKind::MASK_ATTN,
            None,
            0.5,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    let loss_u1 = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_unpacked,
            &mut lora_unpacked,
            LoraTargetKind::MASK_ATTN,
            None,
            0.5,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    assert!(
        ws_unpacked.lora_h_cache.is_none(),
        "H-cache must be disabled when override=1"
    );

    // 1a) H-cache-only bit-exactness check (PACKED=0, H_CACHE=1 vs PACKED=0, H_CACHE=0)
    TEST_LORA_PACKED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
    TEST_LORA_H_CACHE_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
    assert!(!lora_packed_enabled() && lora_h_cache_enabled());
    let loss_h0 = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_honly,
            &mut lora_honly,
            LoraTargetKind::MASK_ATTN,
            None,
            0.5,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    let loss_h1 = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_honly,
            &mut lora_honly,
            LoraTargetKind::MASK_ATTN,
            None,
            0.5,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    assert!(
        ws_honly.lora_h_cache.is_some(),
        "H-cache should be active on H-cache-only check"
    );
    assert_eq!(loss_h0, loss_u0, "H-cache-only loss0 not bit-exact");
    assert_eq!(loss_h1, loss_u1, "H-cache-only loss1 not bit-exact");
    for b in 0..n_blocks {
        for &kind in &LoraTargetKind::ALL {
            if (LoraTargetKind::MASK_ATTN & kind.bit()) != 0 {
                let pu = lora_unpacked.pair(b, kind);
                let ph = lora_honly.pair(b, kind);
                assert_eq!(
                    ph.grad_down.copy_to_f32(ph.rank * ph.in_dim).unwrap(),
                    pu.grad_down.copy_to_f32(pu.rank * pu.in_dim).unwrap(),
                    "H-cache-only grad_down not bit-exact blk={b} {kind:?}"
                );
                assert_eq!(
                    ph.grad_up.copy_to_f32(ph.out_dim * ph.rank).unwrap(),
                    pu.grad_up.copy_to_f32(pu.out_dim * pu.rank).unwrap(),
                    "H-cache-only grad_up not bit-exact blk={b} {kind:?}"
                );
            }
        }
    }

    // 1b) Direct single-layer bwd_sa_qkv_mode and bwd_ca_kv_mode parity (PACKED=1 vs PACKED=0)
    {
        let rows = (h / 2) * (w / 2);
        let mut arena = crate::vram::VramArena::new(32 * 1024 * 1024).unwrap();
        let d_x_sa = rand_bf16(&mut rng, rows * DIT_DIM, 0.5);
        let d_dy_q = rand_bf16(&mut rng, rows * DIT_DIM, 0.3);
        let d_dy_k = rand_bf16(&mut rng, rows * DIT_DIM, 0.3);
        let d_dy_v = rand_bf16(&mut rng, rows * DIT_DIM, 0.3);
        let mut d_dx_u = GpuBuf::alloc_bf16(rows * DIT_DIM).unwrap();
        let mut d_dx_p = GpuBuf::alloc_bf16(rows * DIT_DIM).unwrap();

        let mut sa_u =
            LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 505, 0.02)
                .unwrap();
        let mut sa_p =
            LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 505, 0.02)
                .unwrap();
        let mut up_rng = SplitMix64::new(606);
        for &kind in &[LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV] {
            let pu = sa_u.pair_mut(0, kind);
            let pp = sa_p.pair_mut(0, kind);
            let vals: Vec<f32> = (0..pu.out_dim * pu.rank)
                .map(|_| up_rng.next_normal_f32() * 0.02)
                .collect();
            pu.up.copy_from_f32(&vals).unwrap();
            pp.up.copy_from_f32(&vals).unwrap();
        }
        sa_u.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
        sa_p.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();

        let w_sa = [
            dit.blocks[0].self_attn.q_ptr(),
            dit.blocks[0].self_attn.k_ptr(),
            dit.blocks[0].self_attn.v_ptr(),
        ];
        let dy_sa = [d_dy_q.as_bf16_ptr(), d_dy_k.as_bf16_ptr(), d_dy_v.as_bf16_ptr()];

        TEST_LORA_PACKED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        TEST_LORA_H_CACHE_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        for _ in 0..2 {
            let scope = arena.scope();
            let mut m_u = TrainOrEvalMode::Train {
                trainable: &mut sa_u,
                trainable_mask: LoraTargetKind::MASK_SA_QKV,
                frozen_outer: None,
                grad_scale: 0.5,
            };
            unsafe {
                bwd_sa_qkv_mode(
                    &dev,
                    &scope,
                    0,
                    d_x_sa.as_bf16_ptr(),
                    w_sa,
                    dy_sa,
                    &mut m_u,
                    Some(d_dx_u.as_bf16_mut_ptr()),
                    rows,
                    DIT_DIM,
                    DIT_DIM,
                    None,
                    [None; 3],
                )
                .unwrap();
            }
        }

        TEST_LORA_PACKED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        for _ in 0..2 {
            let scope = arena.scope();
            let mut m_p = TrainOrEvalMode::Train {
                trainable: &mut sa_p,
                trainable_mask: LoraTargetKind::MASK_SA_QKV,
                frozen_outer: None,
                grad_scale: 0.5,
            };
            unsafe {
                bwd_sa_qkv_mode(
                    &dev,
                    &scope,
                    0,
                    d_x_sa.as_bf16_ptr(),
                    w_sa,
                    dy_sa,
                    &mut m_p,
                    Some(d_dx_p.as_bf16_mut_ptr()),
                    rows,
                    DIT_DIM,
                    DIT_DIM,
                    None,
                    [None; 3],
                )
                .unwrap();
            }
        }

        for &kind in &[LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV] {
            let pu = sa_u.pair(0, kind);
            let pp = sa_p.pair(0, kind);
            let gdu = pu.grad_down.copy_to_f32(pu.rank * pu.in_dim).unwrap();
            let gdp = pp.grad_down.copy_to_f32(pp.rank * pp.in_dim).unwrap();
            let guu = pu.grad_up.copy_to_f32(pu.out_dim * pu.rank).unwrap();
            let gup = pp.grad_up.copy_to_f32(pp.out_dim * pp.rank).unwrap();
            assert!(rel_l2(&gdp, &gdu) <= 5e-4, "single-layer bwd_sa_qkv grad_down {kind:?}");
            assert!(rel_l2(&gup, &guu) <= 5e-4, "single-layer bwd_sa_qkv grad_up {kind:?}");
        }
        let dx_u_f32: Vec<f32> = d_dx_u.copy_to_bf16(rows * DIT_DIM).unwrap().iter().map(|v| v.to_f32()).collect();
        let dx_p_f32: Vec<f32> = d_dx_p.copy_to_bf16(rows * DIT_DIM).unwrap().iter().map(|v| v.to_f32()).collect();
        let dx_rel = rel_l2(&dx_p_f32, &dx_u_f32);

        // Verify row 0 of both unpacked and packed dx directly against CPU FP64 ground truth
        let mut dx_ref_row0 = vec![0.0f64; DIT_DIM];
        let dy_bufs = [&d_dy_q, &d_dy_k, &d_dy_v];
        let sa_kinds = [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV];
        for i in 0..3 {
            let dy_row0 = dy_bufs[i].copy_to_bf16(DIT_DIM).unwrap();
            let mut w_mat = vec![Bf16::from_f32(0.0); DIT_DIM * DIT_DIM];
            unsafe {
                crate::cuda_ffi::check_rc(
                    crate::cuda_ffi::tsuki_cuda_memcpy_d2h(
                        w_mat.as_mut_ptr().cast(),
                        w_sa[i].cast(),
                        DIT_DIM * DIT_DIM * std::mem::size_of::<Bf16>(),
                    ),
                    "copy w_sa slice",
                )
                .unwrap();
            }
            let lp = sa_p.pair(0, sa_kinds[i]);
            let up_mat = lp.up_bf16.copy_to_bf16(DIT_DIM * rank).unwrap();
            let down_mat = lp.down_bf16.copy_to_bf16(rank * DIT_DIM).unwrap();

            let mut dh_row0 = vec![0.0f64; rank];
            for r in 0..rank {
                let mut acc = 0.0f64;
                for k in 0..DIT_DIM {
                    acc += (dy_row0[k].to_f32() as f64) * (up_mat[k * rank + r].to_f32() as f64);
                }
                dh_row0[r] = acc;
            }
            for c in 0..DIT_DIM {
                let mut base_acc = 0.0f64;
                for k in 0..DIT_DIM {
                    base_acc += (dy_row0[k].to_f32() as f64) * (w_mat[k * DIT_DIM + c].to_f32() as f64);
                }
                let mut lora_acc = 0.0f64;
                for r in 0..rank {
                    lora_acc += dh_row0[r] * (down_mat[r * DIT_DIM + c].to_f32() as f64);
                }
                dx_ref_row0[c] += base_acc + lora_acc;
            }
        }
        let rel_l2_f64 = |a: &[f32], b: &[f64]| -> f64 {
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (&av, &bv) in a.iter().zip(b.iter()) {
                let d = (av as f64) - bv;
                err_sq += d * d;
                ref_sq += bv * bv;
            }
            err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
        };
        let err_u_f64 = rel_l2_f64(&dx_u_f32[..DIT_DIM], &dx_ref_row0);
        let err_p_f64 = rel_l2_f64(&dx_p_f32[..DIT_DIM], &dx_ref_row0);
        assert!(
            err_p_f64 <= 4e-3,
            "single-layer bwd_sa_qkv packed dx vs FP64 err_p_f64={err_p_f64} err_u_f64={err_u_f64} dx_rel={dx_rel}"
        );
        assert!(
            err_u_f64 <= 4e-3,
            "single-layer bwd_sa_qkv unpacked dx vs FP64 err_u_f64={err_u_f64} err_p_f64={err_p_f64} dx_rel={dx_rel}"
        );
        assert!(
            dx_rel <= 5e-3,
            "single-layer bwd_sa_qkv dx_rel={dx_rel} err_p_f64={err_p_f64} err_u_f64={err_u_f64}"
        );

        // Direct single-layer bwd_ca_kv_mode parity
        let d_x_ca = rand_bf16(&mut rng, ctx_len * DIT_CTX_DIM, 0.5);
        let d_dy_ck = rand_bf16(&mut rng, ctx_len * DIT_DIM, 0.3);
        let d_dy_cv = rand_bf16(&mut rng, ctx_len * DIT_DIM, 0.3);
        let mut ca_u =
            LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 707, 0.02)
                .unwrap();
        let mut ca_p =
            LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 707, 0.02)
                .unwrap();
        let mut cup_rng = SplitMix64::new(808);
        for &kind in &[LoraTargetKind::CrossK, LoraTargetKind::CrossV] {
            let pu = ca_u.pair_mut(0, kind);
            let pp = ca_p.pair_mut(0, kind);
            let vals: Vec<f32> = (0..pu.out_dim * pu.rank)
                .map(|_| cup_rng.next_normal_f32() * 0.02)
                .collect();
            pu.up.copy_from_f32(&vals).unwrap();
            pp.up.copy_from_f32(&vals).unwrap();
        }
        ca_u.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
        ca_p.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();

        let w_ca = [
            dit.blocks[0].cross_attn.k_ptr(),
            dit.blocks[0].cross_attn.v_ptr(),
        ];
        let dy_ca = [d_dy_ck.as_bf16_ptr(), d_dy_cv.as_bf16_ptr()];

        TEST_LORA_PACKED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        for _ in 0..2 {
            let scope = arena.scope();
            let mut m_u = TrainOrEvalMode::Train {
                trainable: &mut ca_u,
                trainable_mask: LoraTargetKind::MASK_CROSS_KV,
                frozen_outer: None,
                grad_scale: 0.5,
            };
            unsafe {
                bwd_ca_kv_mode(
                    &dev,
                    &scope,
                    0,
                    d_x_ca.as_bf16_ptr(),
                    w_ca,
                    dy_ca,
                    [true, true],
                    &mut m_u,
                    ctx_len,
                    DIT_CTX_DIM,
                    DIT_DIM,
                    None,
                    [None; 2],
                )
                .unwrap();
            }
        }

        TEST_LORA_PACKED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        for _ in 0..2 {
            let scope = arena.scope();
            let mut m_p = TrainOrEvalMode::Train {
                trainable: &mut ca_p,
                trainable_mask: LoraTargetKind::MASK_CROSS_KV,
                frozen_outer: None,
                grad_scale: 0.5,
            };
            unsafe {
                bwd_ca_kv_mode(
                    &dev,
                    &scope,
                    0,
                    d_x_ca.as_bf16_ptr(),
                    w_ca,
                    dy_ca,
                    [true, true],
                    &mut m_p,
                    ctx_len,
                    DIT_CTX_DIM,
                    DIT_DIM,
                    None,
                    [None; 2],
                )
                .unwrap();
            }
        }

        for &kind in &[LoraTargetKind::CrossK, LoraTargetKind::CrossV] {
            let pu = ca_u.pair(0, kind);
            let pp = ca_p.pair(0, kind);
            let gdu = pu.grad_down.copy_to_f32(pu.rank * pu.in_dim).unwrap();
            let gdp = pp.grad_down.copy_to_f32(pp.rank * pp.in_dim).unwrap();
            let guu = pu.grad_up.copy_to_f32(pu.out_dim * pu.rank).unwrap();
            let gup = pp.grad_up.copy_to_f32(pp.out_dim * pp.rank).unwrap();
            assert!(rel_l2(&gdp, &gdu) <= 5e-4, "single-layer bwd_ca_kv grad_down {kind:?}");
            assert!(rel_l2(&gup, &guu) <= 5e-4, "single-layer bwd_ca_kv grad_up {kind:?}");
        }
    }

    TEST_LORA_PACKED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
    TEST_LORA_H_CACHE_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
    assert!(lora_packed_enabled() && lora_h_cache_enabled());
    let loss_p0 = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_packed,
            &mut lora_packed,
            LoraTargetKind::MASK_ATTN,
            None,
            0.5,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    let _loss_p1 = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_packed,
            &mut lora_packed,
            LoraTargetKind::MASK_ATTN,
            None,
            0.5,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    assert!(
        ws_packed.lora_h_cache.is_some(),
        "H-cache should be active on Full/MlpOnly ckpt"
    );
    assert!(
        (loss_u0 - loss_p0).abs() <= 1e-5,
        "Phase A loss mismatch unpacked={loss_u0} packed={loss_p0}"
    );
    for b in 0..n_blocks {
        for &kind in &LoraTargetKind::ALL {
            let pu = lora_unpacked.pair(b, kind);
            let pp = lora_packed.pair(b, kind);
            let gdu = pu.grad_down.copy_to_f32(pu.rank * pu.in_dim).unwrap();
            let gdp = pp.grad_down.copy_to_f32(pp.rank * pp.in_dim).unwrap();
            let guu = pu.grad_up.copy_to_f32(pu.out_dim * pu.rank).unwrap();
            let gup = pp.grad_up.copy_to_f32(pp.out_dim * pp.rank).unwrap();
            if (LoraTargetKind::MASK_ATTN & kind.bit()) != 0 {
                assert!(gdu.iter().any(|&v| v.abs() > 1e-7), "zero grad_down blk={b} {kind:?}");
                assert!(guu.iter().any(|&v| v.abs() > 1e-7), "zero grad_up blk={b} {kind:?}");
                let err_d = rel_l2(&gdp, &gdu);
                let err_u = rel_l2(&gup, &guu);
                assert!(err_d <= 1.5e-2, "Phase A grad_down rel_l2={err_d} blk={b} {kind:?}");
                assert!(err_u <= 1.5e-2, "Phase A grad_up rel_l2={err_u} blk={b} {kind:?}");
            } else {
                assert!(gdp.iter().all(|&v| v == 0.0));
                assert!(gup.iter().all(|&v| v == 0.0));
            }
        }
    }

    // 2) Phase B Refine (MASK_MLP + frozen_outer with SA/CA overlay): Unpacked vs Packed+HCache
    let overlay_deltas = lora_packed.extract_deltas(LoraTargetKind::MASK_ATTN).unwrap();
    let overlay = deltas_to_overlay(&overlay_deltas).unwrap();
    let mut mlp_unpacked =
        LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 303, 0.02)
            .unwrap();
    seed_nonzero_up(&dev, &mut mlp_unpacked, 404);
    let mut mlp_packed =
        LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 303, 0.02)
            .unwrap();
    seed_nonzero_up(&dev, &mut mlp_packed, 404);

    TEST_LORA_PACKED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
    TEST_LORA_H_CACHE_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
    assert!(!lora_packed_enabled() && !lora_h_cache_enabled());
    let loss_bu = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_unpacked,
            &mut mlp_unpacked,
            LoraTargetKind::MASK_MLP,
            Some((&overlay, 1.0)),
            1.0,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    assert!(ws_unpacked.lora_h_cache.is_none());

    TEST_LORA_PACKED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
    TEST_LORA_H_CACHE_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
    assert!(lora_packed_enabled() && lora_h_cache_enabled());
    let loss_bp = dit
        .forward_train_and_backward_masked(
            &dev,
            &mut ws_packed,
            &mut mlp_packed,
            LoraTargetKind::MASK_MLP,
            Some((&overlay, 1.0)),
            1.0,
            &latent,
            &[0.5],
            &context,
            &target,
        )
        .unwrap();
    assert!(ws_packed.lora_h_cache.is_some());
    assert!(
        (loss_bu - loss_bp).abs() <= 1e-5,
        "Phase B loss mismatch unpacked={loss_bu} packed={loss_bp}"
    );
    for b in 0..n_blocks {
        for k in [LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
            let pu = mlp_unpacked.pair(b, k);
            let pp = mlp_packed.pair(b, k);
            let gdu = pu.grad_down.copy_to_f32(pu.rank * pu.in_dim).unwrap();
            let gdp = pp.grad_down.copy_to_f32(pp.rank * pp.in_dim).unwrap();
            let guu = pu.grad_up.copy_to_f32(pu.out_dim * pu.rank).unwrap();
            let gup = pp.grad_up.copy_to_f32(pp.out_dim * pp.rank).unwrap();
            assert!(gdu.iter().any(|&v| v.abs() > 1e-7), "zero MLP grad_down blk={b} {k:?}");
            assert!(rel_l2(&gdp, &gdu) <= 1.5e-2, "Phase B grad_down mismatch blk={b} {k:?}");
            assert!(rel_l2(&gup, &guu) <= 1.5e-2, "Phase B grad_up mismatch blk={b} {k:?}");
        }
    }
}

#[test]
fn test_fa2_bwd_autotune_selects_and_matches_2kernel() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let (nh, sq, skv, hd) = (4usize, 512usize, 512usize, 128usize);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut rng = SplitMix64::new(7788);

    let q_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let k_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let v_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let do_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();

    let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
    let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
    let mut d_do = GpuBuf::alloc_bf16(do_bf16.len()).unwrap();
    let mut d_out = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
    let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
    let mut d_dq_acc = GpuBuf::alloc_f32(q_bf16.len()).unwrap();
    let mut d_dq_sel = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_dk_sel = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
    let mut d_dv_sel = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
    let mut d_dq_2k = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
    let mut d_dk_2k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
    let mut d_dv_2k = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();

    d_q.copy_from_bf16(&q_bf16).unwrap();
    d_k.copy_from_bf16(&k_bf16).unwrap();
    d_v.copy_from_bf16(&v_bf16).unwrap();
    d_do.copy_from_bf16(&do_bf16).unwrap();

    let selected = unsafe {
        dev.flash_attn_fwd_bf16_d128_raw(
            d_q.as_bf16_ptr(),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr(),
            d_out.as_bf16_mut_ptr(),
            d_lse.as_f32_mut_ptr(),
            nh as i32,
            sq as i32,
            skv as i32,
            scale,
        )
        .unwrap();

        let sel = dev
            .flash_attn_bwd_autotune_select(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_ptr(),
                d_do.as_bf16_ptr(),
                d_lse.as_f32_ptr(),
                d_dot.as_f32_mut_ptr(),
                d_dq_acc.as_f32_mut_ptr(),
                d_dq_sel.as_bf16_mut_ptr(),
                d_dk_sel.as_bf16_mut_ptr(),
                d_dv_sel.as_bf16_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
                true,
            )
            .unwrap();
        assert!((1..=9).contains(&sel), "unexpected autotuned mode {sel}");

        match sel {
            1 | 8 | 9 => dev
                .flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_acc.as_f32_mut_ptr(),
                    d_dq_sel.as_bf16_mut_ptr(),
                    d_dk_sel.as_bf16_mut_ptr(),
                    d_dv_sel.as_bf16_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    0,
                    0,
                    0,
                    0,
                    match sel {
                        8 => 1,
                        9 => 2,
                        _ => 0,
                    },
                )
                .unwrap(),
            3 => dev
                .flash_attn_bwd_b128_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_sel.as_bf16_mut_ptr(),
                    d_dk_sel.as_bf16_mut_ptr(),
                    d_dv_sel.as_bf16_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                )
                .unwrap(),
            4 | 5 | 6 | 7 => {
                let (dkv_var, dq_var) = match sel {
                    4 => (2, 0),
                    5 => (2, 1),
                    6 => (0, 1),
                    _ => (1, 0),
                };
                dev.flash_attn_bwd_2kernel_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_sel.as_bf16_mut_ptr(),
                    d_dk_sel.as_bf16_mut_ptr(),
                    d_dv_sel.as_bf16_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    dkv_var,
                    dq_var,
                )
                .unwrap();
            }
            _ => dev
                .flash_attn_bwd_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_sel.as_bf16_mut_ptr(),
                    d_dk_sel.as_bf16_mut_ptr(),
                    d_dv_sel.as_bf16_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                )
                .unwrap(),
        }

        dev.flash_attn_bwd_bf16_d128_raw(
            d_q.as_bf16_ptr(),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr(),
            d_out.as_bf16_ptr(),
            d_do.as_bf16_ptr(),
            d_lse.as_f32_ptr(),
            d_dot.as_f32_mut_ptr(),
            d_dq_2k.as_bf16_mut_ptr(),
            d_dk_2k.as_bf16_mut_ptr(),
            d_dv_2k.as_bf16_mut_ptr(),
            nh as i32,
            sq as i32,
            skv as i32,
            scale,
        )
        .unwrap();
        sel
    };

    let cached = dev
        .flash_attn_bwd_autotune_query(nh as i32, sq as i32, skv as i32)
        .unwrap();
    assert_eq!(cached, Some(selected), "autotune cache miss after select");

    let rel_l2_bf16 = |a: &[Bf16], b: &[Bf16]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            assert!(av.to_f32().is_finite(), "non-finite autotuned output");
            let d = (av.to_f32() as f64) - (bv.to_f32() as f64);
            err_sq += d * d;
            ref_sq += (bv.to_f32() as f64) * (bv.to_f32() as f64);
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    let err_dq = rel_l2_bf16(&d_dq_sel.copy_to_bf16(q_bf16.len()).unwrap(), &d_dq_2k.copy_to_bf16(q_bf16.len()).unwrap());
    let err_dk = rel_l2_bf16(&d_dk_sel.copy_to_bf16(k_bf16.len()).unwrap(), &d_dk_2k.copy_to_bf16(k_bf16.len()).unwrap());
    let err_dv = rel_l2_bf16(&d_dv_sel.copy_to_bf16(v_bf16.len()).unwrap(), &d_dv_2k.copy_to_bf16(v_bf16.len()).unwrap());
    assert!(err_dq <= 5e-3, "autotuned sel={selected} err_dq={err_dq}");
    assert!(err_dk <= 5e-3, "autotuned sel={selected} err_dk={err_dk}");
    assert!(err_dv <= 5e-3, "autotuned sel={selected} err_dv={err_dv}");

    // Verify inputs were never mutated
    assert_eq!(d_q.copy_to_bf16(q_bf16.len()).unwrap(), q_bf16);
    assert_eq!(d_k.copy_to_bf16(k_bf16.len()).unwrap(), k_bf16);
    assert_eq!(d_v.copy_to_bf16(v_bf16.len()).unwrap(), v_bf16);
    assert_eq!(d_do.copy_to_bf16(do_bf16.len()).unwrap(), do_bf16);
}

#[test]
fn test_fused_base_sa_qkv_matches_separate() {
    use crate::lora::deltas_to_overlay;
    use crate::timestep_sampler::SplitMix64;
    use crate::woodbury::WoodburyTargetStats;

    struct OverrideReset;
    impl Drop for OverrideReset {
        fn drop(&mut self) {
            TEST_LORA_PACKED_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
            TEST_LORA_H_CACHE_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
            TEST_BASE_QKV_FUSED_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let _prof_guard = lock_profile_exclusive();
    let _override_guard = OverrideReset;
    let dev = CudaDevice::init(0).expect("cuda init");

    let build_pair = || -> (AnimaDiT, AnimaDiT) {
        let mut rng_sep = SplitMix64::new(991100);
        let mut rng_fus = SplitMix64::new(991100);
        let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
            let v: Vec<Bf16> = (0..len)
                .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
                .collect();
            let mut b = GpuBuf::alloc_bf16(len).unwrap();
            b.copy_from_bf16(&v).unwrap();
            b
        };
        let ones_bf16 = |len: usize| -> GpuBuf {
            let mut b = GpuBuf::alloc_bf16(len).unwrap();
            b.copy_from_bf16(&vec![Bf16::from_f32(1.0); len]).unwrap();
            b
        };
        let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
            AdaLnLoraWeights {
                fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
                fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
            }
        };
        let make_blk = |rng: &mut SplitMix64, fused: bool| -> DiTBlockWeights {
            let q = rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02);
            let k = rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02);
            let v = rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02);
            let o = rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02);
            let qn = ones_bf16(DIT_DIM);
            let kn = ones_bf16(DIT_DIM);
            let sa = if fused {
                DiTAttentionWeights::from_qkv_fused(q, k, v, o, qn, kn)
            } else {
                DiTAttentionWeights::from_qkv_separate(q, k, v, o, qn, kn)
            };
            DiTBlockWeights {
                adaln_sa: rand_adaln(rng, 3),
                self_attn: sa,
                adaln_ca: rand_adaln(rng, 3),
                cross_attn: DiTAttentionWeights::from_qkv_separate(
                    rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                    rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                    rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                    rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                    ones_bf16(DIT_DIM),
                    ones_bf16(DIT_DIM),
                ),
                adaln_mlp: rand_adaln(rng, 3),
                mlp_fc1: rand_bf16(rng, DIT_MLP_DIM * DIT_DIM, 0.02),
                mlp_fc2: rand_bf16(rng, DIT_DIM * DIT_MLP_DIM, 0.02),
            }
        };
        let n_blocks = 2usize;
        let sep = AnimaDiT {
            x_embed_w: rand_bf16(&mut rng_sep, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
            t_embed_fc1: rand_bf16(&mut rng_sep, DIT_DIM * DIT_DIM, 0.02),
            t_embed_fc2: rand_bf16(&mut rng_sep, 3 * DIT_DIM * DIT_DIM, 0.02),
            t_embed_norm: ones_bf16(DIT_DIM),
            blocks: (0..n_blocks).map(|_| make_blk(&mut rng_sep, false)).collect(),
            final_adaln: rand_adaln(&mut rng_sep, 2),
            final_linear: rand_bf16(&mut rng_sep, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
        };
        let fus = AnimaDiT {
            x_embed_w: rand_bf16(&mut rng_fus, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
            t_embed_fc1: rand_bf16(&mut rng_fus, DIT_DIM * DIT_DIM, 0.02),
            t_embed_fc2: rand_bf16(&mut rng_fus, 3 * DIT_DIM * DIT_DIM, 0.02),
            t_embed_norm: ones_bf16(DIT_DIM),
            blocks: (0..n_blocks).map(|_| make_blk(&mut rng_fus, true)).collect(),
            final_adaln: rand_adaln(&mut rng_fus, 2),
            final_linear: rand_bf16(&mut rng_fus, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
        };
        (sep, fus)
    };

    let (mut dit_sep, mut dit_fus) = build_pair();
    let n_blocks = dit_sep.blocks.len();
    let (t, h, w, ctx_len, rank) = (1usize, 8usize, 8usize, 8usize, 8usize);
    let mut data_rng = SplitMix64::new(123789);
    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n).map(|_| Bf16::from_f32(data_rng.next_normal_f32() * 0.5)).collect();
    let target: Vec<f32> = (0..lat_n).map(|_| data_rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM).map(|_| Bf16::from_f32(data_rng.next_normal_f32() * 0.1)).collect();

    let seed_nonzero_up = |dev: &CudaDevice, ls: &mut LoraSet, seed: u64| {
        let mut r = SplitMix64::new(seed);
        for b in 0..n_blocks {
            for &kind in &LoraTargetKind::ALL {
                let p = ls.pair_mut(b, kind);
                let up_vals: Vec<f32> = (0..p.out_dim * p.rank).map(|_| r.next_normal_f32() * 0.02).collect();
                p.up.copy_from_f32(&up_vals).unwrap();
            }
        }
        ls.sync_bf16_cache(dev, LoraTargetKind::MASK_ALL).unwrap();
    };
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - (bv as f64);
            err_sq += d * d;
            ref_sq += (bv as f64) * (bv as f64);
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };
    let rel_l2_bf16 = |a: &[Bf16], b: &[Bf16]| -> f64 {
        let af: Vec<f32> = a.iter().map(|v| v.to_f32()).collect();
        let bf: Vec<f32> = b.iter().map(|v| v.to_f32()).collect();
        rel_l2(&af, &bf)
    };

    // 1. Phase A MASK_ATTN (grad_accum=2) for both Packed and Unpacked LoRA
    for (packed_mode, hcache_mode, tag) in [(2u8, 2u8, "packed"), (1u8, 1u8, "unpacked")] {
        let mut ws_sep = DiTTrainWorkspace::new_with_config(
            t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::Full, keep_blocks: None, vram_reserve_mb: 0 },
        ).unwrap();
        let mut ws_fus = DiTTrainWorkspace::new_with_config(
            t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::Full, keep_blocks: None, vram_reserve_mb: 0 },
        ).unwrap();
        let mut lora_sep = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 701, 0.02).unwrap();
        let mut lora_fus = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 701, 0.02).unwrap();
        seed_nonzero_up(&dev, &mut lora_sep, 702);
        seed_nonzero_up(&dev, &mut lora_fus, 702);

        TEST_LORA_PACKED_OVERRIDE.store(packed_mode, std::sync::atomic::Ordering::Relaxed);
        TEST_LORA_H_CACHE_OVERRIDE.store(hcache_mode, std::sync::atomic::Ordering::Relaxed);

        TEST_BASE_QKV_FUSED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        assert!(!base_qkv_fused_enabled());
        let l_sep0 = dit_sep.forward_train_and_backward_masked(
            &dev, &mut ws_sep, &mut lora_sep, LoraTargetKind::MASK_ATTN, None, 0.5, &latent, &[0.5], &context, &target,
        ).unwrap();
        let l_sep1 = dit_sep.forward_train_and_backward_masked(
            &dev, &mut ws_sep, &mut lora_sep, LoraTargetKind::MASK_ATTN, None, 0.5, &latent, &[0.5], &context, &target,
        ).unwrap();

        TEST_BASE_QKV_FUSED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        assert!(base_qkv_fused_enabled());
        let l_fus0 = dit_fus.forward_train_and_backward_masked(
            &dev, &mut ws_fus, &mut lora_fus, LoraTargetKind::MASK_ATTN, None, 0.5, &latent, &[0.5], &context, &target,
        ).unwrap();
        let l_fus1 = dit_fus.forward_train_and_backward_masked(
            &dev, &mut ws_fus, &mut lora_fus, LoraTargetKind::MASK_ATTN, None, 0.5, &latent, &[0.5], &context, &target,
        ).unwrap();

        assert!((l_sep0 - l_fus0).abs() <= 1e-4, "Phase A ({tag}) loss0 mismatch sep={l_sep0} fus={l_fus0}");
        assert!((l_sep1 - l_fus1).abs() <= 1e-4, "Phase A ({tag}) loss1 mismatch sep={l_sep1} fus={l_fus1}");
        let mut max_ed = 0.0f64;
        let mut max_eu = 0.0f64;
        for b in 0..n_blocks {
            for &kind in &LoraTargetKind::ALL {
                let ps = lora_sep.pair(b, kind);
                let pf = lora_fus.pair(b, kind);
                let gds = ps.grad_down.copy_to_f32(ps.rank * ps.in_dim).unwrap();
                let gdf = pf.grad_down.copy_to_f32(pf.rank * pf.in_dim).unwrap();
                let gus = ps.grad_up.copy_to_f32(ps.out_dim * ps.rank).unwrap();
                let guf = pf.grad_up.copy_to_f32(pf.out_dim * pf.rank).unwrap();
                if (LoraTargetKind::MASK_ATTN & kind.bit()) != 0 {
                    let ed = rel_l2(&gdf, &gds);
                    let eu = rel_l2(&guf, &gus);
                    max_ed = max_ed.max(ed);
                    max_eu = max_eu.max(eu);
                    assert!(ed <= 1.5e-2, "Phase A ({tag}) grad_down blk={b} {kind:?} rel_l2={ed}");
                    assert!(eu <= 1.5e-2, "Phase A ({tag}) grad_up blk={b} {kind:?} rel_l2={eu}");
                } else {
                    assert!(gdf.iter().all(|&v| v == 0.0));
                    assert!(guf.iter().all(|&v| v == 0.0));
                }
            }
        }
        eprintln!("[fused-qkv test] Phase A ({tag}): max_grad_down_rel={max_ed:.3e} max_grad_up_rel={max_eu:.3e}");
    }

    // 1b. Direct single-layer bwd_sa_qkv_fused_mode vs CPU FP64 ground truth
    {
        let rows = (h / 2) * (w / 2);
        let mut arena = crate::vram::VramArena::new(32 * 1024 * 1024).unwrap();
        let mut sl_rng = SplitMix64::new(556677);
        let rand_local = |r: &mut SplitMix64, len: usize| -> GpuBuf {
            let v: Vec<Bf16> = (0..len).map(|_| Bf16::from_f32(r.next_normal_f32() * 0.4)).collect();
            let mut b = GpuBuf::alloc_bf16(len).unwrap();
            b.copy_from_bf16(&v).unwrap();
            b
        };
        let d_x_sa = rand_local(&mut sl_rng, rows * DIT_DIM);
        let d_dy_qkv = rand_local(&mut sl_rng, rows * 3 * DIT_DIM);
        let mut d_dx_fus = GpuBuf::alloc_bf16(rows * DIT_DIM).unwrap();

        let mut sa_fus = LoraSet::new_initialized(1, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 509, 0.02).unwrap();
        let mut up_rng = SplitMix64::new(610);
        for &kind in &[LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV] {
            let p = sa_fus.pair_mut(0, kind);
            let vals: Vec<f32> = (0..p.out_dim * p.rank).map(|_| up_rng.next_normal_f32() * 0.02).collect();
            p.up.copy_from_f32(&vals).unwrap();
        }
        sa_fus.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
        let w_qkv_fused = dit_fus.blocks[0].self_attn.fused_qkv_ptr().unwrap();

        TEST_LORA_PACKED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        {
            let scope = arena.scope();
            let mut m = TrainOrEvalMode::Train {
                trainable: &mut sa_fus,
                trainable_mask: LoraTargetKind::MASK_SA_QKV,
                frozen_outer: None,
                grad_scale: 0.5,
            };
            unsafe {
                bwd_sa_qkv_fused_mode(
                    &dev,
                    &scope,
                    0,
                    d_x_sa.as_bf16_ptr(),
                    w_qkv_fused,
                    d_dy_qkv.as_bf16_ptr(),
                    &mut m,
                    Some(d_dx_fus.as_bf16_mut_ptr()),
                    rows,
                    DIT_DIM,
                    DIT_DIM,
                    None,
                    [None, None, None],
                )
                .unwrap();
            }
        }
        let dx_row0: Vec<f32> = d_dx_fus.copy_to_bf16(DIT_DIM).unwrap().iter().map(|v| v.to_f32()).collect();
        let dy_row0 = d_dy_qkv.copy_to_bf16(3 * DIT_DIM).unwrap();
        let mut w_full = vec![Bf16::from_f32(0.0); 3 * DIT_DIM * DIT_DIM];
        unsafe {
            crate::cuda_ffi::check_rc(
                crate::cuda_ffi::tsuki_cuda_memcpy_d2h(
                    w_full.as_mut_ptr().cast(),
                    w_qkv_fused.cast(),
                    w_full.len() * std::mem::size_of::<Bf16>(),
                ),
                "copy fused w_qkv",
            )
            .unwrap();
        }
        let mut dx_ref_row0 = vec![0.0f64; DIT_DIM];
        let sa_kinds = [LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV];
        for i in 0..3 {
            let dy_slice = &dy_row0[i * DIT_DIM..(i + 1) * DIT_DIM];
            let w_slice = &w_full[i * DIT_DIM * DIT_DIM..(i + 1) * DIT_DIM * DIT_DIM];
            let lp = sa_fus.pair(0, sa_kinds[i]);
            let up_mat = lp.up_bf16.copy_to_bf16(DIT_DIM * rank).unwrap();
            let down_mat = lp.down_bf16.copy_to_bf16(rank * DIT_DIM).unwrap();
            let mut dh = vec![0.0f64; rank];
            for r in 0..rank {
                let mut acc = 0.0f64;
                for k in 0..DIT_DIM {
                    acc += (dy_slice[k].to_f32() as f64) * (up_mat[k * rank + r].to_f32() as f64);
                }
                dh[r] = acc;
            }
            for c in 0..DIT_DIM {
                let mut base_acc = 0.0f64;
                for k in 0..DIT_DIM {
                    base_acc += (dy_slice[k].to_f32() as f64) * (w_slice[k * DIT_DIM + c].to_f32() as f64);
                }
                let mut lora_acc = 0.0f64;
                for r in 0..rank {
                    lora_acc += dh[r] * (down_mat[r * DIT_DIM + c].to_f32() as f64);
                }
                dx_ref_row0[c] += base_acc + lora_acc;
            }
        }
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in dx_row0.iter().zip(dx_ref_row0.iter()) {
            let d = (av as f64) - bv;
            err_sq += d * d;
            ref_sq += bv * bv;
        }
        let single_layer_fp64_rel = err_sq.sqrt() / ref_sq.sqrt().max(1e-12);
        eprintln!("[fused-qkv test] single-layer bwd_sa_qkv_fused dx vs FP64 rel={single_layer_fp64_rel:.3e}");
        assert!(single_layer_fp64_rel <= 4e-3, "single-layer bwd_sa_qkv_fused dx vs FP64 rel={single_layer_fp64_rel}");
    }

    // Build non-zero SA/CA overlay for Phase B / Woodbury / with_merged_overlay tests
    let mut ov_src = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 703, 0.05).unwrap();
    seed_nonzero_up(&dev, &mut ov_src, 704);
    let overlay_deltas = ov_src.extract_deltas(LoraTargetKind::MASK_ATTN).unwrap();
    let overlay = deltas_to_overlay(&overlay_deltas).unwrap();

    // 2a. Phase B MASK_MLP + frozen_outer (Train)
    {
        TEST_LORA_PACKED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        TEST_LORA_H_CACHE_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        let mut ws_sep = DiTTrainWorkspace::new_with_config(
            t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::Full, keep_blocks: None, vram_reserve_mb: 0 },
        ).unwrap();
        let mut ws_fus = DiTTrainWorkspace::new_with_config(
            t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::Full, keep_blocks: None, vram_reserve_mb: 0 },
        ).unwrap();
        let mut mlp_sep = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 705, 0.02).unwrap();
        let mut mlp_fus = LoraSet::new_initialized(n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 705, 0.02).unwrap();
        seed_nonzero_up(&dev, &mut mlp_sep, 706);
        seed_nonzero_up(&dev, &mut mlp_fus, 706);

        TEST_BASE_QKV_FUSED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        let l_bs = dit_sep.forward_train_and_backward_masked(
            &dev, &mut ws_sep, &mut mlp_sep, LoraTargetKind::MASK_MLP, Some((&overlay, 1.0)), 1.0, &latent, &[0.5], &context, &target,
        ).unwrap();
        TEST_BASE_QKV_FUSED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        let l_bf = dit_fus.forward_train_and_backward_masked(
            &dev, &mut ws_fus, &mut mlp_fus, LoraTargetKind::MASK_MLP, Some((&overlay, 1.0)), 1.0, &latent, &[0.5], &context, &target,
        ).unwrap();
        assert!((l_bs - l_bf).abs() <= 1e-4, "Phase B Train loss mismatch sep={l_bs} fus={l_bf}");
        let mut max_ed = 0.0f64;
        let mut max_eu = 0.0f64;
        for b in 0..n_blocks {
            for &kind in &[LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
                let ps = mlp_sep.pair(b, kind);
                let pf = mlp_fus.pair(b, kind);
                let ed = rel_l2(&pf.grad_down.copy_to_f32(pf.rank * pf.in_dim).unwrap(), &ps.grad_down.copy_to_f32(ps.rank * ps.in_dim).unwrap());
                let eu = rel_l2(&pf.grad_up.copy_to_f32(pf.out_dim * pf.rank).unwrap(), &ps.grad_up.copy_to_f32(ps.out_dim * ps.rank).unwrap());
                max_ed = max_ed.max(ed);
                max_eu = max_eu.max(eu);
                assert!(ed <= 1.5e-2, "Phase B Train grad_down blk={b} {kind:?} rel_l2={ed}");
                assert!(eu <= 1.5e-2, "Phase B Train grad_up blk={b} {kind:?} rel_l2={eu}");
            }
        }
        eprintln!("[fused-qkv test] Phase B Train: max_grad_down_rel={max_ed:.3e} max_grad_up_rel={max_eu:.3e}");
    }

    // 2b. Phase B Woodbury exact backward + frozen SA overlay
    {
        let k_sk = 4usize;
        let make_accs = || -> BTreeMap<(usize, LoraTargetKind), WoodburyTargetStats> {
            let mut m = BTreeMap::new();
            let mut qrng = SplitMix64::new(707);
            for b in 0..n_blocks {
                for &kind in &[LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
                    let (d_in, d_out) = kind.dims(DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM);
                    let qh: Vec<f32> = (0..d_in * k_sk).map(|_| qrng.next_normal_f32() * 0.05).collect();
                    m.insert((b, kind), WoodburyTargetStats::new(b, kind, qh, d_in, d_out, k_sk).unwrap());
                }
            }
            m
        };
        let mut acc_sep = make_accs();
        let mut acc_fus = make_accs();
        let mut ws_sep = DiTTrainWorkspace::new_with_config(
            t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::Full, keep_blocks: None, vram_reserve_mb: 0 },
        ).unwrap();
        let mut ws_fus = DiTTrainWorkspace::new_with_config(
            t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::Full, keep_blocks: None, vram_reserve_mb: 0 },
        ).unwrap();
        let eval_spec = LoraEvalSpec { overlay: Some((&overlay, 1.0)), ..Default::default() };

        TEST_BASE_QKV_FUSED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        let l_ws = dit_sep.forward_woodbury_exact_backward(
            &dev, &mut ws_sep, eval_spec, &latent, &[0.5], &context, &target, 1.0, &mut acc_sep,
        ).unwrap();
        TEST_BASE_QKV_FUSED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        let l_wf = dit_fus.forward_woodbury_exact_backward(
            &dev, &mut ws_fus, eval_spec, &latent, &[0.5], &context, &target, 1.0, &mut acc_fus,
        ).unwrap();
        assert!((l_ws - l_wf).abs() <= 1e-4, "Woodbury loss mismatch sep={l_ws} fus={l_wf}");
        let mut max_gd = 0.0f64;
        let mut max_rd = 0.0f64;
        for ((k, as_), (_, af)) in acc_sep.iter().zip(acc_fus.iter()) {
            let gs = as_.d_g.copy_to_f32(k_sk * k_sk).unwrap();
            let gf = af.d_g.copy_to_f32(k_sk * k_sk).unwrap();
            let rs = as_.d_r.copy_to_f32(as_.d_out * k_sk).unwrap();
            let rf = af.d_r.copy_to_f32(af.d_out * k_sk).unwrap();
            let eg = rel_l2(&gf, &gs);
            let er = rel_l2(&rf, &rs);
            max_gd = max_gd.max(eg);
            max_rd = max_rd.max(er);
            assert!(eg <= 1.5e-2, "Woodbury d_g mismatch {k:?} rel_l2={eg}");
            assert!(er <= 1.5e-2, "Woodbury d_r mismatch {k:?} rel_l2={er}");
        }
        eprintln!("[fused-qkv test] Phase B Woodbury: max_d_g_rel={max_gd:.3e} max_d_r_rel={max_rd:.3e}");
    }

    // 3 & 4. Inference forward (`run_sublayer_sa_fwd`) + `with_merged_overlay` forward & bit-exact restore
    {
        let mut ws_eval = DiTWorkspace::new_with_max_lora_rank(t, h, w, ctx_len, rank).unwrap();
        TEST_BASE_QKV_FUSED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        let vel_sep = dit_sep.forward_with_lora(
            &dev, &mut ws_eval, &latent, &[0.5], &context,
            LoraEvalSpec { overlay: Some((&overlay, 1.0)), ..Default::default() },
        ).unwrap();

        TEST_BASE_QKV_FUSED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        let base_fus_before = dit_fus.forward_with_workspace(&dev, &mut ws_eval, &latent, &[0.5], &context).unwrap();
        let vel_fus = dit_fus.forward_with_lora(
            &dev, &mut ws_eval, &latent, &[0.5], &context,
            LoraEvalSpec { overlay: Some((&overlay, 1.0)), ..Default::default() },
        ).unwrap();
        assert!(rel_l2_bf16(&vel_fus, &vel_sep) <= 1e-3, "inference run_sublayer_sa_fwd mismatch");

        TEST_BASE_QKV_FUSED_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        let merged_sep = dit_sep.with_merged_overlay(&dev, &overlay, 1.0, |d| {
            d.forward_with_workspace(&dev, &mut ws_eval, &latent, &[0.5], &context)
        }).unwrap();
        TEST_BASE_QKV_FUSED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
        let merged_fus = dit_fus.with_merged_overlay(&dev, &overlay, 1.0, |d| {
            d.forward_with_workspace(&dev, &mut ws_eval, &latent, &[0.5], &context)
        }).unwrap();
        let merged_rel = rel_l2_bf16(&merged_fus, &merged_sep);
        eprintln!("[fused-qkv test] with_merged_overlay fused vs separate rel={merged_rel:.3e}");
        assert!(merged_rel <= 1e-3, "with_merged_overlay on fused QKV mismatch rel={merged_rel}");
        let base_fus_after = dit_fus.forward_with_workspace(&dev, &mut ws_eval, &latent, &[0.5], &context).unwrap();
        assert_eq!(
            base_fus_before.iter().map(|x| x.0).collect::<Vec<_>>(),
            base_fus_after.iter().map(|x| x.0).collect::<Vec<_>>(),
            "with_merged_overlay did not restore QkvWeights::Fused bit-exactly"
        );
    }
}

#[test]
fn test_flash_attn_bwd_b128_matches_cpu_f64() {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let caps = dev.flash_attn_capability_flags().expect("fa capability flags");
    if dev.info().sm_major >= 8 {
        assert_ne!(
            caps & CudaDevice::FA_CAP_BWD_2K_B128,
            0,
            "SM >= 8.0 must support FA2 2-kernel b128 (caps=0x{caps:x})"
        );
    }
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let rel_l2 = |a: &[f32], b: &[f64]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - bv;
            err_sq += d * d;
            ref_sq += bv * bv;
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    for (case_idx, (nh, sq, skv)) in [
        (2usize, 1usize, 1usize),
        (2usize, 31usize, 33usize),
        (4usize, 64usize, 64usize),
        (4usize, 65usize, 129usize),
        (4usize, 73usize, 129usize),
        (2usize, 128usize, 128usize),
        (4usize, 257usize, 257usize),
        (4usize, 513usize, 513usize),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = SplitMix64::new(8100 + case_idx as u64);
        let q_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let k_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let v_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let do_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();

        let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
        let mut d_do = GpuBuf::alloc_bf16(do_bf16.len()).unwrap();
        let mut d_out = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dq = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_dk = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_dv = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();

        d_q.copy_from_bf16(&q_bf16).unwrap();
        d_k.copy_from_bf16(&k_bf16).unwrap();
        d_v.copy_from_bf16(&v_bf16).unwrap();
        d_do.copy_from_bf16(&do_bf16).unwrap();

        unsafe {
            dev.flash_attn_fwd_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_mut_ptr(),
                d_lse.as_f32_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
            dev.flash_attn_bwd_b128_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_ptr(),
                d_do.as_bf16_ptr(),
                d_lse.as_f32_ptr(),
                d_dot.as_f32_mut_ptr(),
                d_dq.as_bf16_mut_ptr(),
                d_dk.as_bf16_mut_ptr(),
                d_dv.as_bf16_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
        }

        let dq_gpu: Vec<f32> = d_dq.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let dk_gpu: Vec<f32> = d_dk.copy_to_bf16(k_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let dv_gpu: Vec<f32> = d_dv.copy_to_bf16(v_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();

        let mut dq_ref = vec![0.0f64; q_bf16.len()];
        let mut dk_ref = vec![0.0f64; k_bf16.len()];
        let mut dv_ref = vec![0.0f64; v_bf16.len()];

        let q_idx = |i: usize, h: usize, d: usize| (i * nh + h) * hd + d;
        let kv_idx = |j: usize, h: usize, d: usize| (j * nh + h) * hd + d;

        for h in 0..nh {
            let mut scores = vec![0.0f64; sq * skv];
            let mut probs = vec![0.0f64; sq * skv];
            let mut d_row = vec![0.0f64; sq];

            for i in 0..sq {
                let mut m = f64::NEG_INFINITY;
                for j in 0..skv {
                    let mut acc = 0.0f64;
                    for d in 0..hd {
                        acc += (q_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (k_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let s = acc * (scale as f64);
                    scores[i * skv + j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f64;
                for j in 0..skv {
                    let e = (scores[i * skv + j] - m).exp();
                    probs[i * skv + j] = e;
                    sum += e;
                }
                for j in 0..skv {
                    probs[i * skv + j] /= sum;
                }
                let mut dot = 0.0f64;
                for d in 0..hd {
                    let mut o_val = 0.0f64;
                    for j in 0..skv {
                        o_val += probs[i * skv + j] * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    dot += o_val * (do_bf16[q_idx(i, h, d)].to_f32() as f64);
                }
                d_row[i] = dot;
            }

            for i in 0..sq {
                for j in 0..skv {
                    let p = probs[i * skv + j];
                    let mut dp = 0.0f64;
                    for d in 0..hd {
                        dp += (do_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let ds = p * (dp - d_row[i]) * (scale as f64);
                    for d in 0..hd {
                        let kv_d = k_bf16[kv_idx(j, h, d)].to_f32() as f64;
                        let q_d = q_bf16[q_idx(i, h, d)].to_f32() as f64;
                        let do_d = do_bf16[q_idx(i, h, d)].to_f32() as f64;
                        dq_ref[q_idx(i, h, d)] += ds * kv_d;
                        dk_ref[kv_idx(j, h, d)] += ds * q_d;
                        dv_ref[kv_idx(j, h, d)] += p * do_d;
                    }
                }
            }
        }

        if skv == 1 {
            let ref_dq_max = dq_ref.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let ref_dk_max = dk_ref.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
            let abs_dq = dq_gpu.iter().zip(dq_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            let abs_dk = dk_gpu.iter().zip(dk_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            assert!(ref_dq_max < 1e-12 && ref_dk_max < 1e-12);
            assert!(abs_dq < 1e-3, "b128 case {case_idx} abs_dq={abs_dq}");
            assert!(abs_dk < 1e-3, "b128 case {case_idx} abs_dk={abs_dk}");
        } else {
            let err_dq = rel_l2(&dq_gpu, &dq_ref);
            let err_dk = rel_l2(&dk_gpu, &dk_ref);
            assert!(err_dq < 5e-3, "b128 case {case_idx} err_dq={err_dq}");
            assert!(err_dk < 5e-3, "b128 case {case_idx} err_dk={err_dk}");
        }
        let err_dv = rel_l2(&dv_gpu, &dv_ref);
        assert!(err_dv < 5e-3, "b128 case {case_idx} err_dv={err_dv}");

        // Check dQ-only (null dk/dv) + strided Fwd/Bwd parity against the contiguous b128 run.
        if case_idx == 6 {
            let row = nh * hd;
            let mut qkv_fwd = vec![Bf16::from_f32(0.0); skv * 3 * row];
            for j in 0..skv {
                for hd_i in 0..row {
                    qkv_fwd[j * 3 * row + row + hd_i] = k_bf16[j * row + hd_i];
                    qkv_fwd[j * 3 * row + 2 * row + hd_i] = v_bf16[j * row + hd_i];
                }
            }
            let mut d_qkv = GpuBuf::alloc_bf16(qkv_fwd.len()).unwrap();
            d_qkv.copy_from_bf16(&qkv_fwd).unwrap();
            let mut d_out_s = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
            let mut d_lse_s = GpuBuf::alloc_f32(nh * sq).unwrap();
            let mut d_dqkv = GpuBuf::alloc_bf16(sq * 3 * row).unwrap();
            unsafe {
                dev.flash_attn_fwd_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_qkv.as_bf16_ptr().add(row),
                    d_qkv.as_bf16_ptr().add(2 * row),
                    d_out_s.as_bf16_mut_ptr(),
                    d_lse_s.as_f32_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    0,
                    (3 * row) as i64,
                    (3 * row) as i64,
                )
                .unwrap();
                assert_eq!(d_out_s.copy_to_bf16(q_bf16.len()).unwrap(), d_out.copy_to_bf16(q_bf16.len()).unwrap());
                assert_eq!(d_lse_s.copy_to_f32(nh * sq).unwrap(), d_lse.copy_to_f32(nh * sq).unwrap());

                // dQ-only b128
                let mut d_dq_only = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
                dev.flash_attn_bwd_b128_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_only.as_bf16_mut_ptr(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                )
                .unwrap();
                assert_eq!(d_dq_only.copy_to_bf16(q_bf16.len()).unwrap(), d_dq.copy_to_bf16(q_bf16.len()).unwrap());

                // Strided b128 bwd
                dev.flash_attn_bwd_b128_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_qkv.as_bf16_ptr().add(2 * row),
                    d_out_s.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse_s.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dqkv.as_bf16_mut_ptr(),
                    d_dqkv.as_bf16_mut_ptr().add(row),
                    d_dqkv.as_bf16_mut_ptr().add(2 * row),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    (3 * row) as i64,
                    (3 * row) as i64,
                    (3 * row) as i64,
                    (3 * row) as i64,
                )
                .unwrap();
                let dqkv_host = d_dqkv.copy_to_bf16(sq * 3 * row).unwrap();
                let dq_cont = d_dq.copy_to_bf16(q_bf16.len()).unwrap();
                let dk_cont = d_dk.copy_to_bf16(k_bf16.len()).unwrap();
                let dv_cont = d_dv.copy_to_bf16(v_bf16.len()).unwrap();
                for j in 0..sq {
                    assert_eq!(&dqkv_host[j * 3 * row..j * 3 * row + row], &dq_cont[j * row..(j + 1) * row]);
                    assert_eq!(&dqkv_host[j * 3 * row + row..j * 3 * row + 2 * row], &dk_cont[j * row..(j + 1) * row]);
                    assert_eq!(&dqkv_host[j * 3 * row + 2 * row..j * 3 * row + 3 * row], &dv_cont[j * row..(j + 1) * row]);
                }
            }
        }
    }
}

#[test]
fn test_flash_attn_bwd_b32q64_matches_cpu_f64() {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    let rel_l2 = |a: &[f32], b: &[f64]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - bv;
            err_sq += d * d;
            ref_sq += bv * bv;
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    for (case_idx, (nh, sq, skv)) in [
        (2usize, 1usize, 1usize),
        (2usize, 31usize, 33usize),
        (4usize, 64usize, 64usize),
        (4usize, 65usize, 129usize),
        (4usize, 257usize, 65usize),
        (4usize, 257usize, 129usize),
        (4usize, 513usize, 513usize),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = SplitMix64::new(9200 + case_idx as u64);
        let q_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let k_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let v_bf16: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let do_bf16: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();

        let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
        let mut d_do = GpuBuf::alloc_bf16(do_bf16.len()).unwrap();
        let mut d_out = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dq = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_dk = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_dv = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();

        d_q.copy_from_bf16(&q_bf16).unwrap();
        d_k.copy_from_bf16(&k_bf16).unwrap();
        d_v.copy_from_bf16(&v_bf16).unwrap();
        d_do.copy_from_bf16(&do_bf16).unwrap();

        unsafe {
            dev.flash_attn_fwd_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_mut_ptr(),
                d_lse.as_f32_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
            )
            .unwrap();
            dev.flash_attn_bwd_2kernel_bf16_d128_raw(
                d_q.as_bf16_ptr(),
                d_k.as_bf16_ptr(),
                d_v.as_bf16_ptr(),
                d_out.as_bf16_ptr(),
                d_do.as_bf16_ptr(),
                d_lse.as_f32_ptr(),
                d_dot.as_f32_mut_ptr(),
                d_dq.as_bf16_mut_ptr(),
                d_dk.as_bf16_mut_ptr(),
                d_dv.as_bf16_mut_ptr(),
                nh as i32,
                sq as i32,
                skv as i32,
                scale,
                2,
                0,
            )
            .unwrap();
        }

        let dq_gpu: Vec<f32> = d_dq.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let dk_gpu: Vec<f32> = d_dk.copy_to_bf16(k_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let dv_gpu: Vec<f32> = d_dv.copy_to_bf16(v_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();

        let mut dq_ref = vec![0.0f64; q_bf16.len()];
        let mut dk_ref = vec![0.0f64; k_bf16.len()];
        let mut dv_ref = vec![0.0f64; v_bf16.len()];

        let q_idx = |i: usize, h: usize, d: usize| (i * nh + h) * hd + d;
        let kv_idx = |j: usize, h: usize, d: usize| (j * nh + h) * hd + d;

        for h in 0..nh {
            let mut scores = vec![0.0f64; sq * skv];
            let mut probs = vec![0.0f64; sq * skv];
            let mut d_row = vec![0.0f64; sq];

            for i in 0..sq {
                let mut m = f64::NEG_INFINITY;
                for j in 0..skv {
                    let mut acc = 0.0f64;
                    for d in 0..hd {
                        acc += (q_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (k_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let s = acc * (scale as f64);
                    scores[i * skv + j] = s;
                    if s > m {
                        m = s;
                    }
                }
                let mut sum = 0.0f64;
                for j in 0..skv {
                    let e = (scores[i * skv + j] - m).exp();
                    probs[i * skv + j] = e;
                    sum += e;
                }
                for j in 0..skv {
                    probs[i * skv + j] /= sum;
                }
                let mut dot = 0.0f64;
                for d in 0..hd {
                    let mut o_val = 0.0f64;
                    for j in 0..skv {
                        o_val += probs[i * skv + j] * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    dot += o_val * (do_bf16[q_idx(i, h, d)].to_f32() as f64);
                }
                d_row[i] = dot;
            }

            for i in 0..sq {
                for j in 0..skv {
                    let p = probs[i * skv + j];
                    let mut dp = 0.0f64;
                    for d in 0..hd {
                        dp += (do_bf16[q_idx(i, h, d)].to_f32() as f64)
                            * (v_bf16[kv_idx(j, h, d)].to_f32() as f64);
                    }
                    let ds = p * (dp - d_row[i]) * (scale as f64);
                    for d in 0..hd {
                        let kv_d = k_bf16[kv_idx(j, h, d)].to_f32() as f64;
                        let q_d = q_bf16[q_idx(i, h, d)].to_f32() as f64;
                        let do_d = do_bf16[q_idx(i, h, d)].to_f32() as f64;
                        dq_ref[q_idx(i, h, d)] += ds * kv_d;
                        dk_ref[kv_idx(j, h, d)] += ds * q_d;
                        dv_ref[kv_idx(j, h, d)] += p * do_d;
                    }
                }
            }
        }

        if skv == 1 {
            let abs_dq = dq_gpu.iter().zip(dq_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            let abs_dk = dk_gpu.iter().zip(dk_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            assert!(abs_dq < 1e-3, "b32q64 case {case_idx} abs_dq={abs_dq}");
            assert!(abs_dk < 1e-3, "b32q64 case {case_idx} abs_dk={abs_dk}");
        } else {
            let err_dq = rel_l2(&dq_gpu, &dq_ref);
            let err_dk = rel_l2(&dk_gpu, &dk_ref);
            assert!(err_dq < 5e-3, "b32q64 case {case_idx} err_dq={err_dq}");
            assert!(err_dk < 5e-3, "b32q64 case {case_idx} err_dk={err_dk}");
        }
        let err_dv = rel_l2(&dv_gpu, &dv_ref);
        assert!(err_dv < 5e-3, "b32q64 case {case_idx} err_dv={err_dv}");

        // Check cross-variant strided parity (dKV=b32q64, dQ=b128) on Cross-Attn rectangular shape (sq=257, skv=129).
        if case_idx == 5 {
            let row = nh * hd;
            let mut kv_packed = vec![Bf16::from_f32(0.0); skv * 2 * row];
            for j in 0..skv {
                for hd_i in 0..row {
                    kv_packed[j * 2 * row + hd_i] = k_bf16[j * row + hd_i];
                    kv_packed[j * 2 * row + row + hd_i] = v_bf16[j * row + hd_i];
                }
            }
            let mut d_kv_packed = GpuBuf::alloc_bf16(kv_packed.len()).unwrap();
            d_kv_packed.copy_from_bf16(&kv_packed).unwrap();
            let mut d_dq_b128 = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
            let mut d_dkv_out = GpuBuf::alloc_bf16(skv * 2 * row).unwrap();
            unsafe {
                dev.flash_attn_bwd_2kernel_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_kv_packed.as_bf16_ptr().add(row),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_b128.as_bf16_mut_ptr(),
                    d_dkv_out.as_bf16_mut_ptr(),
                    d_dkv_out.as_bf16_mut_ptr().add(row),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    (2 * row) as i64,
                    0,
                    (2 * row) as i64,
                    (2 * row) as i64,
                    2,
                    1,
                )
                .unwrap();
            }
            let dkv_host = d_dkv_out.copy_to_bf16(skv * 2 * row).unwrap();
            let dk_cont = d_dk.copy_to_bf16(k_bf16.len()).unwrap();
            let dv_cont = d_dv.copy_to_bf16(v_bf16.len()).unwrap();
            for j in 0..skv {
                assert_eq!(&dkv_host[j * 2 * row..j * 2 * row + row], &dk_cont[j * row..(j + 1) * row]);
                assert_eq!(&dkv_host[j * 2 * row + row..j * 2 * row + 2 * row], &dv_cont[j * row..(j + 1) * row]);
            }
            let dq_b128_f32: Vec<f32> = d_dq_b128.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect();
            let err_dq_b128 = rel_l2(&dq_b128_f32, &dq_ref);
            assert!(err_dq_b128 < 5e-3, "cross-variant dQ b128 err={err_dq_b128}");
        }
    }
}

#[test]
fn test_compute_canary_velocities_subset_matches_full() {
    use std::collections::BTreeSet;
    use crate::dataset::{CachedSample, WorkspaceCache};
    use crate::phase_b::{compute_canary_velocities, compute_canary_velocities_subset};
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let h = 16usize;
    let w = 16usize;
    let ctx_len = 8usize;
    let n_blocks = 2usize;

    let mut rng = SplitMix64::new(424242);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let v = vec![Bf16::from_f32(1.0); len];
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        blocks.push(DiTBlockWeights {
            adaln_sa: rand_adaln(&mut rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(&mut rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(&mut rng, 3),
            mlp_fc1: rand_bf16(&mut rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(&mut rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        });
    }
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks,
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let lat_n = DIT_IN_CHANNELS * h * w;
    let samples: Vec<CachedSample> = (0..3)
        .map(|i| CachedSample {
            stem: format!("c{i}"),
            width: w * 8,
            height: h * 8,
            h_lat: h,
            w_lat: w,
            latent_f32: (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect(),
            context_bf16: (0..ctx_len * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25)).collect(),
            ctx_len,
            prompt: format!("prompt {i}"),
        })
        .collect();

    let mut ws_cache = WorkspaceCache::new();
    let full = compute_canary_velocities(&dit, &dev, &mut ws_cache, &samples, None, 2026).unwrap();

    let mut req = BTreeSet::new();
    req.insert(("high".to_string(), 0usize));
    req.insert(("high".to_string(), 2usize));
    req.insert(("low".to_string(), 1usize));
    let sub = compute_canary_velocities_subset(&dit, &dev, &mut ws_cache, &samples, None, 2026, Some(&req)).unwrap();

    assert!(!sub.contains_key("mid"), "unrequested bucket 'mid' must be omitted");
    assert_eq!(sub["high"].shape, full["high"].shape);
    assert_eq!(sub["low"].shape, full["low"].shape);

    for (bucket, idx) in [("high", 0usize), ("high", 2usize), ("low", 1usize)] {
        let off = idx * lat_n;
        for j in 0..lat_n {
            assert_eq!(
                sub[bucket].data[off + j].to_bits(),
                full[bucket].data[off + j].to_bits(),
                "mismatch at ({bucket}, {idx}) elem {j}"
            );
        }
    }
    for (bucket, idx) in [("high", 1usize), ("low", 0usize), ("low", 2usize)] {
        let off = idx * lat_n;
        assert!(
            sub[bucket].data[off..off + lat_n].iter().all(|&v| v == 0.0f32),
            "unrequested slot ({bucket}, {idx}) must be all zeros"
        );
    }
}

#[test]
fn test_rf_noisy_splitmix64_gpu_matches_cpu() {
    use crate::timestep_sampler::{build_rf_noisy_sample, SplitMix64};

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");

    let n = 1031usize;
    let mut x0_rng = SplitMix64::new(77_777);
    let x0: Vec<f32> = (0..n).map(|_| x0_rng.next_normal_f32() * 0.6).collect();
    let sigma = 0.37f32;

    let mut rng_cpu = SplitMix64::new(123_456_789);
    let state0 = rng_cpu.state();
    let eps_cpu: Vec<f32> = (0..n).map(|_| rng_cpu.next_normal_f32()).collect();
    let mut rng_adv = SplitMix64::new(123_456_789);
    rng_adv.advance((2 * n) as u64);
    assert_eq!(rng_cpu.state(), rng_adv.state(), "SplitMix64::advance must match 2*n draws");

    let (xt_cpu, target_cpu) = build_rf_noisy_sample(&x0, &eps_cpu, sigma).unwrap();

    let mut d_target = GpuBuf::alloc_f32(n).unwrap();
    d_target.copy_from_f32(&x0).unwrap();
    let mut d_xt = GpuBuf::alloc_bf16(n).unwrap();
    unsafe {
        dev.rf_noisy_splitmix64_bf16_f32_raw(
            d_target.as_mut_ptr() as *mut f32,
            d_xt.as_mut_ptr() as *mut u16,
            n as i64,
            state0,
            sigma,
        )
        .unwrap();
    }

    let xt_gpu = d_xt.copy_to_bf16(n).unwrap();
    let target_gpu = d_target.copy_to_f32(n).unwrap();

    let mut max_xt_diff = 0.0f32;
    let mut max_tgt_diff = 0.0f32;
    for i in 0..n {
        let xd = (xt_gpu[i].to_f32() - xt_cpu[i].to_f32()).abs();
        let td = (target_gpu[i] - target_cpu[i]).abs();
        max_xt_diff = max_xt_diff.max(xd);
        max_tgt_diff = max_tgt_diff.max(td);
    }
    assert!(
        max_xt_diff <= 1e-4,
        "GPU SplitMix64 xt diverged from CPU build_rf_noisy_sample: max_xt_diff={max_xt_diff}"
    );
    assert!(
        max_tgt_diff <= 1e-4,
        "GPU SplitMix64 target diverged from CPU build_rf_noisy_sample: max_tgt_diff={max_tgt_diff}"
    );

    // Repeatability check: second GPU call from state0 must be bit-identical.
    let mut d_target2 = GpuBuf::alloc_f32(n).unwrap();
    d_target2.copy_from_f32(&x0).unwrap();
    let mut d_xt2 = GpuBuf::alloc_bf16(n).unwrap();
    unsafe {
        dev.rf_noisy_splitmix64_bf16_f32_raw(
            d_target2.as_mut_ptr() as *mut f32,
            d_xt2.as_mut_ptr() as *mut u16,
            n as i64,
            state0,
            sigma,
        )
        .unwrap();
    }
    let xt_gpu2 = d_xt2.copy_to_bf16(n).unwrap();
    let target_gpu2 = d_target2.copy_to_f32(n).unwrap();
    for i in 0..n {
        assert_eq!(xt_gpu[i].0, xt_gpu2[i].0, "xt repeatability mismatch at {i}");
        assert_eq!(target_gpu[i].to_bits(), target_gpu2[i].to_bits(), "target repeatability mismatch at {i}");
    }
}

#[test]
fn test_batched_zero_sum_sq_adamw_and_copy_match_single() {
    use crate::cuda_ffi::{TsukiAdamwDesc, TsukiCopyDesc, TsukiPtrLen};
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");

    let sizes = [17usize, 513usize, 2049usize];
    let max_len = *sizes.iter().max().unwrap() as i64;
    let mut rng = SplitMix64::new(987_654);

    // 1) zero_f32_batch_raw + sum_sq_f32_batch_raw
    let mut bufs: Vec<GpuBuf> = Vec::with_capacity(sizes.len());
    let mut expected_sq: Vec<f64> = Vec::with_capacity(sizes.len());
    for &sz in &sizes {
        let host: Vec<f32> = (0..sz).map(|_| rng.next_normal_f32() * 0.7).collect();
        let sq: f64 = host.iter().map(|&v| (v as f64) * (v as f64)).sum();
        expected_sq.push(sq);
        let mut b = GpuBuf::alloc_f32(sz).unwrap();
        b.copy_from_f32(&host).unwrap();
        bufs.push(b);
    }

    let ptr_descs: Vec<TsukiPtrLen> = bufs
        .iter_mut()
        .zip(sizes.iter())
        .map(|(b, &sz)| TsukiPtrLen {
            ptr: b.as_mut_ptr() as *mut std::ffi::c_void,
            len: sz as i64,
        })
        .collect();
    let mut d_ptr_descs = GpuBuf::alloc(ptr_descs.len() * std::mem::size_of::<TsukiPtrLen>()).unwrap();
    unsafe { d_ptr_descs.copy_from_pod_slice(&ptr_descs).unwrap() };

    let mut d_out_sq = GpuBuf::alloc_f64(sizes.len()).unwrap();
    unsafe {
        dev.sum_sq_f32_batch_raw(
            d_ptr_descs.as_ptr() as *const TsukiPtrLen,
            sizes.len() as i32,
            d_out_sq.as_mut_ptr() as *mut f64,
        )
        .unwrap();
    }
    let got_sq = d_out_sq.copy_to_f64(sizes.len()).unwrap();
    for (i, (&got, &exp)) in got_sq.iter().zip(expected_sq.iter()).enumerate() {
        let rel = (got - exp).abs() / exp.max(1e-12);
        assert!(rel < 1e-12, "sum_sq_f32_batch_raw[{i}] got={got} exp={exp} rel={rel}");
    }

    unsafe {
        dev.zero_f32_batch_raw(
            d_ptr_descs.as_ptr() as *const TsukiPtrLen,
            sizes.len() as i32,
            max_len,
        )
        .unwrap();
    }
    for (i, &sz) in sizes.iter().enumerate() {
        let vals = bufs[i].copy_to_f32(sz).unwrap();
        assert!(vals.iter().all(|&v| v.to_bits() == 0), "zero_f32_batch_raw[{i}] left nonzero element");
    }

    // 2) adamw_step_fused_batch_f32_raw vs single-tensor adamw_step_fused_f32_raw
    let lr_scales = [1.0f64, 0.5f64, 0.0f64];
    let (base_lr, beta1, beta2, eps, wd, bc1, bc2, clip) =
        (3e-4f64, 0.9f64, 0.99f64, 1e-8f64, 0.01f64, 0.1f64, 0.01f64, 0.75f32);

    struct OptBufs {
        w: GpuBuf,
        w_bf16: GpuBuf,
        g: GpuBuf,
        m: GpuBuf,
        v: GpuBuf,
    }
    let mut batch_bufs = Vec::with_capacity(sizes.len());
    let mut single_bufs = Vec::with_capacity(sizes.len());
    for &sz in &sizes {
        let w_init: Vec<f32> = (0..sz).map(|_| rng.next_normal_f32() * 0.2).collect();
        let w_bf16_init: Vec<Bf16> = w_init.iter().map(|&x| Bf16::from_f32(x)).collect();
        let g_init: Vec<f32> = (0..sz).map(|_| rng.next_normal_f32() * 0.5).collect();
        let m_init: Vec<f32> = (0..sz).map(|_| rng.next_normal_f32() * 0.05).collect();
        let v_init: Vec<f32> = (0..sz).map(|_| rng.next_normal_f32().abs() * 0.05 + 1e-4).collect();

        let make_set = || -> OptBufs {
            let mut w = GpuBuf::alloc_f32(sz).unwrap();
            let mut w_bf16 = GpuBuf::alloc_bf16(sz).unwrap();
            let mut g = GpuBuf::alloc_f32(sz).unwrap();
            let mut m = GpuBuf::alloc_f32(sz).unwrap();
            let mut v = GpuBuf::alloc_f32(sz).unwrap();
            w.copy_from_f32(&w_init).unwrap();
            w_bf16.copy_from_bf16(&w_bf16_init).unwrap();
            g.copy_from_f32(&g_init).unwrap();
            m.copy_from_f32(&m_init).unwrap();
            v.copy_from_f32(&v_init).unwrap();
            OptBufs { w, w_bf16, g, m, v }
        };
        batch_bufs.push(make_set());
        single_bufs.push(make_set());
    }

    let adamw_descs: Vec<TsukiAdamwDesc> = batch_bufs
        .iter_mut()
        .zip(sizes.iter().zip(lr_scales.iter()))
        .map(|(b, (&sz, &lr_s))| TsukiAdamwDesc {
            w: b.w.as_mut_ptr() as *mut f32,
            w_bf16: b.w_bf16.as_mut_ptr() as *mut u16,
            g: b.g.as_ptr() as *const f32,
            m: b.m.as_mut_ptr() as *mut f32,
            v: b.v.as_mut_ptr() as *mut f32,
            n: sz as i64,
            lr_scale: lr_s,
        })
        .collect();
    let mut d_adamw_descs = GpuBuf::alloc(adamw_descs.len() * std::mem::size_of::<TsukiAdamwDesc>()).unwrap();
    unsafe { d_adamw_descs.copy_from_pod_slice(&adamw_descs).unwrap() };

    unsafe {
        dev.adamw_step_fused_batch_f32_raw(
            d_adamw_descs.as_ptr() as *const TsukiAdamwDesc,
            sizes.len() as i32,
            max_len,
            base_lr,
            beta1,
            beta2,
            eps,
            wd,
            bc1,
            bc2,
            clip,
        )
        .unwrap();
    }
    for (i, ((sb, &sz), &lr_s)) in single_bufs
        .iter_mut()
        .zip(sizes.iter())
        .zip(lr_scales.iter())
        .enumerate()
    {
        if lr_s > 0.0 {
            unsafe {
                dev.adamw_step_fused_f32_raw(
                    sb.w.as_mut_ptr() as *mut f32,
                    sb.w_bf16.as_mut_ptr() as *mut u16,
                    sb.g.as_ptr() as *const f32,
                    sb.m.as_mut_ptr() as *mut f32,
                    sb.v.as_mut_ptr() as *mut f32,
                    sz as i64,
                    base_lr * lr_s,
                    beta1,
                    beta2,
                    eps,
                    wd,
                    bc1,
                    bc2,
                    clip,
                )
                .unwrap();
            }
        }
        let bw = batch_bufs[i].w.copy_to_f32(sz).unwrap();
        let sw = sb.w.copy_to_f32(sz).unwrap();
        let bwb = batch_bufs[i].w_bf16.copy_to_bf16(sz).unwrap();
        let swb = sb.w_bf16.copy_to_bf16(sz).unwrap();
        let bm = batch_bufs[i].m.copy_to_f32(sz).unwrap();
        let sm = sb.m.copy_to_f32(sz).unwrap();
        let bv = batch_bufs[i].v.copy_to_f32(sz).unwrap();
        let sv = sb.v.copy_to_f32(sz).unwrap();
        for j in 0..sz {
            assert_eq!(bw[j].to_bits(), sw[j].to_bits(), "adamw w mismatch tensor {i} elem {j}");
            assert_eq!(bwb[j].0, swb[j].0, "adamw w_bf16 mismatch tensor {i} elem {j}");
            assert_eq!(bm[j].to_bits(), sm[j].to_bits(), "adamw m mismatch tensor {i} elem {j}");
            assert_eq!(bv[j].to_bits(), sv[j].to_bits(), "adamw v mismatch tensor {i} elem {j}");
        }
    }

    // 3) copy_bf16_batch_raw + LoraSet packed SA/CA parity
    let copy_lens = [512usize, 515usize, 7usize];
    let copy_max = *copy_lens.iter().max().unwrap() as i64;
    let mut src_vecs = Vec::with_capacity(copy_lens.len());
    let mut src_bufs = Vec::with_capacity(copy_lens.len());
    let mut dst_bufs = Vec::with_capacity(copy_lens.len());
    for &cl in &copy_lens {
        let host: Vec<Bf16> = (0..cl).map(|_| Bf16::from_f32(rng.next_normal_f32())).collect();
        let mut s = GpuBuf::alloc_bf16(cl).unwrap();
        s.copy_from_bf16(&host).unwrap();
        let d = GpuBuf::alloc_bf16(cl).unwrap();
        src_vecs.push(host);
        src_bufs.push(s);
        dst_bufs.push(d);
    }
    let copy_descs: Vec<TsukiCopyDesc> = dst_bufs
        .iter_mut()
        .zip(src_bufs.iter())
        .zip(copy_lens.iter())
        .map(|((d, s), &cl)| TsukiCopyDesc {
            dst: d.as_mut_ptr() as *mut std::ffi::c_void,
            src: s.as_ptr() as *const std::ffi::c_void,
            n_elems: cl as i64,
        })
        .collect();
    let mut d_copy_descs = GpuBuf::alloc(copy_descs.len() * std::mem::size_of::<TsukiCopyDesc>()).unwrap();
    unsafe { d_copy_descs.copy_from_pod_slice(&copy_descs).unwrap() };
    unsafe {
        dev.copy_bf16_batch_raw(
            d_copy_descs.as_ptr() as *const TsukiCopyDesc,
            copy_lens.len() as i32,
            copy_max,
        )
        .unwrap();
    }
    for (i, &cl) in copy_lens.iter().enumerate() {
        let got = dst_bufs[i].copy_to_bf16(cl).unwrap();
        for j in 0..cl {
            assert_eq!(got[j].0, src_vecs[i][j].0, "copy_bf16_batch mismatch tensor {i} elem {j}");
        }
    }

    // Verify LoraSet::mark_trainable_bf16_synced_and_repack repacks SA QKV and CA KV down_bf16 bit-for-bit.
    let rank = 4usize;
    let mut lora = LoraSet::new_initialized(2, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 777, 0.05).unwrap();
    lora.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
    for b in 0..2 {
        for &k in &[
            LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV,
            LoraTargetKind::CrossK, LoraTargetKind::CrossV,
        ] {
            let p = lora.pair_mut(b, k);
            let n_down = p.rank * p.in_dim;
            let vals: Vec<f32> = (0..n_down).map(|_| rng.next_normal_f32() * 0.1).collect();
            p.down.copy_from_f32(&vals).unwrap();
            unsafe {
                dev.f32_to_bf16_raw(p.down.as_f32_ptr(), p.down_bf16.as_bf16_mut_ptr(), n_down).unwrap();
            }
        }
    }
    lora.mark_trainable_bf16_synced_and_repack(&dev, LoraTargetKind::MASK_ALL).unwrap();
    for b in 0..2 {
        assert!(lora.sa_qkv_packed_down(b).is_some());
        assert!(lora.ca_kv_packed_down(b).is_some());
        let sa_packed = lora.sa_qkv_down_bf16[b].copy_to_bf16(3 * rank * DIT_DIM).unwrap();
        let mut sa_off = 0usize;
        for &k in &[LoraTargetKind::SelfQ, LoraTargetKind::SelfK, LoraTargetKind::SelfV] {
            let p = lora.pair(b, k);
            let slice = p.down_bf16.copy_to_bf16(rank * p.in_dim).unwrap();
            for (j, (&g, &e)) in sa_packed[sa_off..sa_off + rank * p.in_dim].iter().zip(slice.iter()).enumerate() {
                assert_eq!(g.0, e.0, "SA packed down mismatch blk {b} {k:?} elem {j}");
            }
            sa_off += rank * p.in_dim;
        }
        let ca_packed = lora.ca_kv_down_bf16[b].copy_to_bf16(2 * rank * DIT_CTX_DIM).unwrap();
        let mut ca_off = 0usize;
        for &k in &[LoraTargetKind::CrossK, LoraTargetKind::CrossV] {
            let p = lora.pair(b, k);
            let slice = p.down_bf16.copy_to_bf16(rank * p.in_dim).unwrap();
            for (j, (&g, &e)) in ca_packed[ca_off..ca_off + rank * p.in_dim].iter().zip(slice.iter()).enumerate() {
                assert_eq!(g.0, e.0, "CA packed down mismatch blk {b} {k:?} elem {j}");
            }
            ca_off += rank * p.in_dim;
        }
    }
}

#[test]
fn test_mlp_h1_cache_matches_recompute_bit_exact() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let (t, h, w, ctx_len, rank) = (1usize, 4usize, 4usize, 4usize, 4usize);
    let mut rng = SplitMix64::new(313_313);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let v = vec![Bf16::from_f32(1.0); len];
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let make_blk = |rng: &mut SplitMix64| -> DiTBlockWeights {
        DiTBlockWeights {
            adaln_sa: rand_adaln(rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(rng, 3),
            mlp_fc1: rand_bf16(rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        }
    };
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: vec![make_blk(&mut rng), make_blk(&mut rng)],
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let target: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();

    let mut lora_cached = LoraSet::new_initialized(2, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 313, 0.02).unwrap();
    let mut lora_recompute = LoraSet::new_initialized(2, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 313, 0.02).unwrap();
    lora_cached.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
    lora_recompute.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();

    let mut ws_cached = DiTTrainWorkspace::new_with_config(
        t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::None, keep_blocks: None, vram_reserve_mb: 0 },
    ).unwrap();
    ws_cached.set_mlp_h1_cache_enabled_for_test(true);

    let mut ws_recompute = DiTTrainWorkspace::new_with_config(
        t, h, w, ctx_len, rank, 4, GradCkptConfig { mode: GradCkptMode::None, keep_blocks: None, vram_reserve_mb: 0 },
    ).unwrap();
    ws_recompute.set_mlp_h1_cache_enabled_for_test(false);

    let l_cached = dit.forward_train_and_backward_masked(
        &dev, &mut ws_cached, &mut lora_cached, LoraTargetKind::MASK_MLP, None, 1.0, &latent, &[0.42], &context, &target,
    ).unwrap();
    let l_recompute = dit.forward_train_and_backward_masked(
        &dev, &mut ws_recompute, &mut lora_recompute, LoraTargetKind::MASK_MLP, None, 1.0, &latent, &[0.42], &context, &target,
    ).unwrap();

    assert!(ws_cached.mlp_h1_cache.is_some(), "MlpH1Cache should be active when enabled");
    assert!(ws_recompute.mlp_h1_cache.is_none(), "MlpH1Cache should be disabled for recompute baseline");
    assert_eq!(l_cached.to_bits(), l_recompute.to_bits(), "loss mismatch between MlpH1Cache and recompute");

    for b in 0..2 {
        for &k in &[LoraTargetKind::MlpLayer1, LoraTargetKind::MlpLayer2] {
            let pc = lora_cached.pair(b, k);
            let pr = lora_recompute.pair(b, k);
            let gdc = pc.grad_down.copy_to_f32(pc.rank * pc.in_dim).unwrap();
            let gdr = pr.grad_down.copy_to_f32(pr.rank * pr.in_dim).unwrap();
            let guc = pc.grad_up.copy_to_f32(pc.out_dim * pc.rank).unwrap();
            let gur = pr.grad_up.copy_to_f32(pr.out_dim * pr.rank).unwrap();
            for (j, (&a, &r)) in gdc.iter().zip(gdr.iter()).enumerate() {
                assert_eq!(a.to_bits(), r.to_bits(), "grad_down mismatch blk {b} {k:?} elem {j}");
            }
            for (j, (&a, &r)) in guc.iter().zip(gur.iter()).enumerate() {
                assert_eq!(a.to_bits(), r.to_bits(), "grad_up mismatch blk {b} {k:?} elem {j}");
            }
        }
    }
}

#[test]
fn test_h_caches_reuse_vram_across_bucket_reconfigure() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_shared();
    let dev = CudaDevice::init(0).expect("cuda init");
    let (t, h0, w0, ctx0, rank) = (1usize, 6usize, 6usize, 6usize, 4usize);
    let mut rng = SplitMix64::new(424_242);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let v = vec![Bf16::from_f32(1.0); len];
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let make_blk = |rng: &mut SplitMix64| -> DiTBlockWeights {
        DiTBlockWeights {
            adaln_sa: rand_adaln(rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(rng, 3),
            mlp_fc1: rand_bf16(rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        }
    };
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: vec![make_blk(&mut rng), make_blk(&mut rng)],
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    let lat0_n = DIT_IN_CHANNELS * t * h0 * w0;
    let lat0: Vec<Bf16> = (0..lat0_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let tgt0: Vec<f32> = (0..lat0_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let ctx0_buf: Vec<Bf16> = (0..ctx0 * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();

    let mut lora_reused = LoraSet::new_initialized(2, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 424, 0.02).unwrap();
    let mut lora_fresh = LoraSet::new_initialized(2, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 424, 0.02).unwrap();
    lora_reused.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
    lora_fresh.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();

    let cfg = GradCkptConfig { mode: GradCkptMode::None, keep_blocks: None, vram_reserve_mb: 0 };
    let mut ws_reused = DiTTrainWorkspace::new_with_config(t, h0, w0, ctx0, rank, 4, cfg).unwrap();
    ws_reused.set_mlp_h1_cache_enabled_for_test(true);

    dit.forward_train_and_backward_masked(
        &dev, &mut ws_reused, &mut lora_reused, LoraTargetKind::MASK_ALL, None, 1.0, &lat0, &[0.35], &ctx0_buf, &tgt0,
    ).unwrap();

    let ptrs0 = ws_reused
        .lora_h_cache
        .as_mut()
        .and_then(|c| c.blocks[0].as_mut())
        .expect("lora_h_cache block 0 should exist")
        .ptrs();
    let sa_qkv0 = ptrs0.sa_qkv.expect("sa_qkv cached ptr");
    let ca_kv0 = ptrs0.ca_kv.expect("ca_kv cached ptr");
    let mlp1_0 = ptrs0.single_ptr(LoraTargetKind::MlpLayer1).expect("MlpLayer1 cached ptr");
    let mlp2_0 = ptrs0.single_ptr(LoraTargetKind::MlpLayer2).expect("MlpLayer2 cached ptr");
    let h1_0 = ws_reused
        .mlp_h1_cache
        .as_ref()
        .and_then(|c| c.blocks[0].as_ref())
        .expect("mlp_h1_cache block 0 should exist")
        .as_ptr();

    lora_reused.zero_grads_masked(LoraTargetKind::MASK_ALL).unwrap();
    let (h1, w1, ctx1) = (4usize, 6usize, 4usize);
    assert!(ws_reused.try_reconfigure(t, h1, w1, ctx1, rank, 4).unwrap());

    let lat1_n = DIT_IN_CHANNELS * t * h1 * w1;
    let lat1: Vec<Bf16> = (0..lat1_n).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let tgt1: Vec<f32> = (0..lat1_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let ctx1_buf: Vec<Bf16> = (0..ctx1 * DIT_CTX_DIM).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1)).collect();

    let mut ws_fresh = DiTTrainWorkspace::new_with_config(t, h1, w1, ctx1, rank, 4, cfg).unwrap();
    ws_fresh.set_mlp_h1_cache_enabled_for_test(false);

    let l_reused = dit.forward_train_and_backward_masked(
        &dev, &mut ws_reused, &mut lora_reused, LoraTargetKind::MASK_ALL, None, 1.0, &lat1, &[0.65], &ctx1_buf, &tgt1,
    ).unwrap();
    let l_fresh = dit.forward_train_and_backward_masked(
        &dev, &mut ws_fresh, &mut lora_fresh, LoraTargetKind::MASK_ALL, None, 1.0, &lat1, &[0.65], &ctx1_buf, &tgt1,
    ).unwrap();

    let ptrs1 = ws_reused
        .lora_h_cache
        .as_mut()
        .and_then(|c| c.blocks[0].as_mut())
        .expect("lora_h_cache block 0 should still exist")
        .ptrs();
    assert_eq!(ptrs1.sa_qkv, Some(sa_qkv0), "sa_qkv cache reallocated across bucket switch");
    assert_eq!(ptrs1.ca_kv, Some(ca_kv0), "ca_kv cache reallocated across bucket switch");
    assert_eq!(ptrs1.single_ptr(LoraTargetKind::MlpLayer1), Some(mlp1_0), "MlpLayer1 cache reallocated across bucket switch");
    assert_eq!(ptrs1.single_ptr(LoraTargetKind::MlpLayer2), Some(mlp2_0), "MlpLayer2 cache reallocated across bucket switch");
    let h1_1 = ws_reused
        .mlp_h1_cache
        .as_ref()
        .and_then(|c| c.blocks[0].as_ref())
        .expect("mlp_h1_cache block 0 should still exist")
        .as_ptr();
    assert_eq!(h1_1, h1_0, "mlp_h1_cache reallocated across bucket switch");

    assert_eq!(l_reused.to_bits(), l_fresh.to_bits(), "loss mismatch after bucket switch");
    for b in 0..2 {
        for &k in &LoraTargetKind::ALL {
            let pr = lora_reused.pair(b, k);
            let pf = lora_fresh.pair(b, k);
            let gdr = pr.grad_down.copy_to_f32(pr.rank * pr.in_dim).unwrap();
            let gdf = pf.grad_down.copy_to_f32(pf.rank * pf.in_dim).unwrap();
            let gur = pr.grad_up.copy_to_f32(pr.out_dim * pr.rank).unwrap();
            let guf = pf.grad_up.copy_to_f32(pf.out_dim * pf.rank).unwrap();
            for (j, (&a, &r)) in gdr.iter().zip(gdf.iter()).enumerate() {
                assert_eq!(a.to_bits(), r.to_bits(), "grad_down mismatch blk {b} {k:?} elem {j}");
            }
            for (j, (&a, &r)) in gur.iter().zip(guf.iter()).enumerate() {
                assert_eq!(a.to_bits(), r.to_bits(), "grad_up mismatch blk {b} {k:?} elem {j}");
            }
        }
    }
}

fn rel_l2_f32_vs_f64(a: &[f32], b: &[f64]) -> f64 {
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        let d = (av as f64) - bv;
        err_sq += d * d;
        ref_sq += bv * bv;
    }
    err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
}

fn cpu_fa2_fwd_bwd_f64(
    q_bf16: &[Bf16],
    k_bf16: &[Bf16],
    v_bf16: &[Bf16],
    do_bf16: &[Bf16],
    nh: usize,
    sq: usize,
    skv: usize,
    hd: usize,
    scale: f32,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut out_ref = vec![0.0f64; sq * nh * hd];
    let mut lse_ref = vec![0.0f64; nh * sq];
    let mut dq_ref = vec![0.0f64; sq * nh * hd];
    let mut dk_ref = vec![0.0f64; skv * nh * hd];
    let mut dv_ref = vec![0.0f64; skv * nh * hd];
    let idx = |row: usize, h: usize, d: usize| (row * nh + h) * hd + d;

    for h in 0..nh {
        let mut scores = vec![0.0f64; sq * skv];
        let mut probs = vec![0.0f64; sq * skv];
        let mut d_row = vec![0.0f64; sq];
        for i in 0..sq {
            let mut m = f64::NEG_INFINITY;
            for j in 0..skv {
                let mut acc = 0.0f64;
                for d in 0..hd {
                    acc += (q_bf16[idx(i, h, d)].to_f32() as f64) * (k_bf16[idx(j, h, d)].to_f32() as f64);
                }
                let s = acc * (scale as f64);
                scores[i * skv + j] = s;
                if s > m {
                    m = s;
                }
            }
            let mut sum = 0.0f64;
            for j in 0..skv {
                let e = (scores[i * skv + j] - m).exp();
                probs[i * skv + j] = e;
                sum += e;
            }
            lse_ref[h * sq + i] = m + sum.ln();
            for j in 0..skv {
                probs[i * skv + j] /= sum;
            }
            let mut dot = 0.0f64;
            for d in 0..hd {
                let mut o_val = 0.0f64;
                for j in 0..skv {
                    o_val += probs[i * skv + j] * (v_bf16[idx(j, h, d)].to_f32() as f64);
                }
                out_ref[idx(i, h, d)] = o_val;
                dot += o_val * (do_bf16[idx(i, h, d)].to_f32() as f64);
            }
            d_row[i] = dot;
        }
        for i in 0..sq {
            for j in 0..skv {
                let p = probs[i * skv + j];
                let mut dp = 0.0f64;
                for d in 0..hd {
                    dp += (do_bf16[idx(i, h, d)].to_f32() as f64) * (v_bf16[idx(j, h, d)].to_f32() as f64);
                }
                let ds = p * (dp - d_row[i]) * (scale as f64);
                for d in 0..hd {
                    let kv_d = k_bf16[idx(j, h, d)].to_f32() as f64;
                    let q_d = q_bf16[idx(i, h, d)].to_f32() as f64;
                    let do_d = do_bf16[idx(i, h, d)].to_f32() as f64;
                    dq_ref[idx(i, h, d)] += ds * kv_d;
                    dk_ref[idx(j, h, d)] += ds * q_d;
                    dv_ref[idx(j, h, d)] += p * do_d;
                }
            }
        }
    }
    (out_ref, lse_ref, dq_ref, dk_ref, dv_ref)
}

#[test]
fn test_flash_attn_fwd_b128_matches_cpu_f64() {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let caps = dev.flash_attn_capability_flags().expect("fa capability flags");
    if dev.info().sm_major >= 8 {
        assert_ne!(
            caps & CudaDevice::FA_CAP_FWD_B128,
            0,
            "SM >= 8.0 must support FA2 fwd b128 (caps=0x{caps:x})"
        );
    }
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    for (case_idx, (nh, sq, skv, strided)) in [
        (2usize, 1usize, 1usize, false),
        (2usize, 73usize, 101usize, false),
        (2usize, 192usize, 192usize, false),
        (4usize, 257usize, 137usize, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = SplitMix64::new(9100 + case_idx as u64);
        let row_elems = nh * hd;
        let q_bf16: Vec<Bf16> = (0..sq * row_elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let k_bf16: Vec<Bf16> = (0..skv * row_elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let v_bf16: Vec<Bf16> = (0..skv * row_elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let dummy_do = vec![Bf16::ZERO; sq * row_elems];

        let mut d_out = GpuBuf::alloc_bf16(sq * row_elems).unwrap();
        let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();

        if strided {
            assert_eq!(sq, skv.max(sq));
            let fused_stride = 3 * row_elems;
            let mut packed = vec![Bf16::ZERO; sq.max(skv) * fused_stride];
            for r in 0..sq {
                packed[r * fused_stride..r * fused_stride + row_elems]
                    .copy_from_slice(&q_bf16[r * row_elems..(r + 1) * row_elems]);
            }
            for r in 0..skv {
                packed[r * fused_stride + row_elems..r * fused_stride + 2 * row_elems]
                    .copy_from_slice(&k_bf16[r * row_elems..(r + 1) * row_elems]);
                packed[r * fused_stride + 2 * row_elems..r * fused_stride + 3 * row_elems]
                    .copy_from_slice(&v_bf16[r * row_elems..(r + 1) * row_elems]);
            }
            let mut d_packed = GpuBuf::alloc_bf16(packed.len()).unwrap();
            d_packed.copy_from_bf16(&packed).unwrap();
            unsafe {
                let p = d_packed.as_bf16_ptr();
                dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
                    p,
                    p.add(row_elems),
                    p.add(2 * row_elems),
                    d_out.as_bf16_mut_ptr(),
                    d_lse.as_f32_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    fused_stride as i64,
                    fused_stride as i64,
                    fused_stride as i64,
                    1,
                )
                .unwrap();
            }
        } else {
            let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
            let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
            let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
            d_q.copy_from_bf16(&q_bf16).unwrap();
            d_k.copy_from_bf16(&k_bf16).unwrap();
            d_v.copy_from_bf16(&v_bf16).unwrap();
            unsafe {
                dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_mut_ptr(),
                    d_lse.as_f32_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    0,
                    0,
                    0,
                    1,
                )
                .unwrap();
            }
        }

        let out_gpu: Vec<f32> = d_out.copy_to_bf16(sq * row_elems).unwrap().into_iter().map(|x| x.to_f32()).collect();
        let lse_gpu = d_lse.copy_to_f32(nh * sq).unwrap();
        let (out_ref, lse_ref, _, _, _) = cpu_fa2_fwd_bwd_f64(&q_bf16, &k_bf16, &v_bf16, &dummy_do, nh, sq, skv, hd, scale);
        let err_out = rel_l2_f32_vs_f64(&out_gpu, &out_ref);
        let max_lse_err = lse_gpu
            .iter()
            .zip(lse_ref.iter())
            .map(|(&a, &b)| ((a as f64) - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_out < 3e-3, "fwd b128 case {case_idx} err_out={err_out}");
        assert!(max_lse_err < 2e-3, "fwd b128 case {case_idx} max_lse_err={max_lse_err}");
    }
}

fn verify_fa2_bwd_1k_variant_matches_cpu_f64(variant: i32, seed_base: u64) {
    use crate::timestep_sampler::SplitMix64;
    let dev = CudaDevice::init(0).expect("cuda init");
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    for (case_idx, (nh, sq, skv, strided)) in [
        (2usize, 1usize, 1usize, false),
        (2usize, 31usize, 33usize, false),
        (2usize, 32usize, 128usize, false),
        (2usize, 33usize, 129usize, false),
        (2usize, 73usize, 101usize, false),
        (4usize, 192usize, 192usize, false),
        (4usize, 257usize, 137usize, true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = SplitMix64::new(seed_base + case_idx as u64);
        let row_elems = nh * hd;
        let q_bf16: Vec<Bf16> = (0..sq * row_elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let k_bf16: Vec<Bf16> = (0..skv * row_elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let v_bf16: Vec<Bf16> = (0..skv * row_elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let do_bf16: Vec<Bf16> = (0..sq * row_elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();

        let mut d_q = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_k = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
        let mut d_do = GpuBuf::alloc_bf16(do_bf16.len()).unwrap();
        let mut d_out = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
        let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dq_acc = GpuBuf::alloc_f32(q_bf16.len()).unwrap();

        d_q.copy_from_bf16(&q_bf16).unwrap();
        d_k.copy_from_bf16(&k_bf16).unwrap();
        d_do.copy_from_bf16(&do_bf16).unwrap();

        let (dq_gpu, dk_gpu, dv_gpu) = if strided {
            let v_stride = 2 * row_elems;
            let mut v_padded = vec![Bf16::ZERO; skv * v_stride];
            for r in 0..skv {
                v_padded[r * v_stride..r * v_stride + row_elems]
                    .copy_from_slice(&v_bf16[r * row_elems..(r + 1) * row_elems]);
            }
            let mut d_v_pad = GpuBuf::alloc_bf16(v_padded.len()).unwrap();
            let mut d_dq_pad = GpuBuf::alloc_bf16(sq * v_stride).unwrap();
            let mut d_dk_pad = GpuBuf::alloc_bf16(skv * v_stride).unwrap();
            let mut d_dv_pad = GpuBuf::alloc_bf16(skv * v_stride).unwrap();
            d_v_pad.copy_from_bf16(&v_padded).unwrap();
            unsafe {
                dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v_pad.as_bf16_ptr(),
                    d_out.as_bf16_mut_ptr(),
                    d_lse.as_f32_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    0,
                    0,
                    v_stride as i64,
                    0,
                )
                .unwrap();
                dev.flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v_pad.as_bf16_ptr(),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_acc.as_f32_mut_ptr(),
                    d_dq_pad.as_bf16_mut_ptr(),
                    d_dk_pad.as_bf16_mut_ptr(),
                    d_dv_pad.as_bf16_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    v_stride as i64,
                    v_stride as i64,
                    v_stride as i64,
                    v_stride as i64,
                    variant,
                )
                .unwrap();
            }
            let unpad = |buf: &GpuBuf, rows: usize| -> Vec<f32> {
                let all = buf.copy_to_bf16(rows * v_stride).unwrap();
                let mut out = Vec::with_capacity(rows * row_elems);
                for r in 0..rows {
                    for x in &all[r * v_stride..r * v_stride + row_elems] {
                        out.push(x.to_f32());
                    }
                }
                out
            };
            (unpad(&d_dq_pad, sq), unpad(&d_dk_pad, skv), unpad(&d_dv_pad, skv))
        } else {
            let mut d_v = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
            let mut d_dq = GpuBuf::alloc_bf16(q_bf16.len()).unwrap();
            let mut d_dk = GpuBuf::alloc_bf16(k_bf16.len()).unwrap();
            let mut d_dv = GpuBuf::alloc_bf16(v_bf16.len()).unwrap();
            d_v.copy_from_bf16(&v_bf16).unwrap();
            unsafe {
                dev.flash_attn_fwd_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_mut_ptr(),
                    d_lse.as_f32_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                )
                .unwrap();
                dev.flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(),
                    d_k.as_bf16_ptr(),
                    d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(),
                    d_do.as_bf16_ptr(),
                    d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(),
                    d_dq_acc.as_f32_mut_ptr(),
                    d_dq.as_bf16_mut_ptr(),
                    d_dk.as_bf16_mut_ptr(),
                    d_dv.as_bf16_mut_ptr(),
                    nh as i32,
                    sq as i32,
                    skv as i32,
                    scale,
                    0,
                    0,
                    0,
                    0,
                    variant,
                )
                .unwrap();
            }
            (
                d_dq.copy_to_bf16(q_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect(),
                d_dk.copy_to_bf16(k_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect(),
                d_dv.copy_to_bf16(v_bf16.len()).unwrap().into_iter().map(|x| x.to_f32()).collect(),
            )
        };

        let (_, _, dq_ref, dk_ref, dv_ref) =
            cpu_fa2_fwd_bwd_f64(&q_bf16, &k_bf16, &v_bf16, &do_bf16, nh, sq, skv, hd, scale);
        if skv == 1 {
            let abs_dq = dq_gpu.iter().zip(dq_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            let abs_dk = dk_gpu.iter().zip(dk_ref.iter()).map(|(&a, &b)| ((a as f64) - b).abs()).fold(0.0f64, f64::max);
            assert!(abs_dq < 1e-3, "1k var={variant} case {case_idx} abs_dq={abs_dq}");
            assert!(abs_dk < 1e-3, "1k var={variant} case {case_idx} abs_dk={abs_dk}");
        } else {
            let err_dq = rel_l2_f32_vs_f64(&dq_gpu, &dq_ref);
            let err_dk = rel_l2_f32_vs_f64(&dk_gpu, &dk_ref);
            assert!(err_dq < 5e-3, "1k var={variant} case {case_idx} err_dq={err_dq}");
            assert!(err_dk < 5e-3, "1k var={variant} case {case_idx} err_dk={err_dk}");
        }
        let err_dv = rel_l2_f32_vs_f64(&dv_gpu, &dv_ref);
        assert!(err_dv < 5e-3, "1k var={variant} case {case_idx} err_dv={err_dv}");
    }
}

#[test]
fn test_flash_attn_bwd_1k_b64q32_matches_cpu_f64() {
    verify_fa2_bwd_1k_variant_matches_cpu_f64(1, 9200);
}

#[test]
fn test_flash_attn_bwd_1k_b128q32_matches_cpu_f64() {
    let dev = CudaDevice::init(0).expect("cuda init");
    let caps = dev.flash_attn_capability_flags().expect("fa capability flags");
    if dev.info().sm_major >= 8 {
        assert_ne!(
            caps & CudaDevice::FA_CAP_BWD_1K_B128Q32,
            0,
            "SM >= 8.0 must support FA2 1-kernel b128q32 (caps=0x{caps:x})"
        );
    }
    verify_fa2_bwd_1k_variant_matches_cpu_f64(2, 9300);
}

#[test]
fn test_lora_bwd_fused_grad_up_and_dh_matches_cublas() {
    use crate::timestep_sampler::SplitMix64;
    use std::time::Instant;

    let dev = CudaDevice::init(0).expect("cuda init");
    let rank = 32usize;

    let cases = [
        ("single_partial_cta_96x64", 96usize, 64usize, 64usize, 32usize, 32usize, 0usize, 0usize, 0usize, 1.10f32, true),
        ("tail_137x2048", 137usize, 2048usize, 2048usize, 32usize, 32usize, 0usize, 0usize, 0usize, 0.37f32, true),
        ("strided_qkv_512x2048", 512usize, 2048usize, 6144usize, 96usize, 96usize, 2048usize, 32usize, 32usize, 1.25f32, true),
        ("ca_small_512x2048", 512usize, 2048usize, 2048usize, 32usize, 32usize, 0usize, 0usize, 0usize, 0.80f32, false),
        ("wrap_3952x256", 3952usize, 256usize, 256usize, 32usize, 32usize, 0usize, 0usize, 0usize, 0.60f32, false),
        ("dit_3952x2048", 3952usize, 2048usize, 2048usize, 32usize, 32usize, 0usize, 0usize, 0usize, 0.75f32, false),
        ("dit_3952x8192", 3952usize, 8192usize, 8192usize, 32usize, 32usize, 0usize, 0usize, 0usize, 0.50f32, false),
    ];

    for (ci, &(name, rows, out_dim, dy_ld, h_ld, dh_ld, dy_off, h_off, dh_off, grad_scale, check_cpu)) in
        cases.iter().enumerate()
    {
        let mut rng = SplitMix64::new(9400 + ci as u64);
        let mut dy_host = vec![Bf16::ZERO; rows * dy_ld];
        let mut h_host = vec![Bf16::ZERO; rows * h_ld];
        let up_host: Vec<Bf16> = (0..out_dim * rank)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25))
            .collect();
        let gu_init: Vec<f32> = (0..out_dim * rank)
            .map(|_| rng.next_normal_f32() * 0.15)
            .collect();

        for r in 0..rows {
            for c in 0..out_dim {
                dy_host[r * dy_ld + dy_off + c] = Bf16::from_f32(rng.next_normal_f32() * 0.5);
            }
            for c in 0..rank {
                h_host[r * h_ld + h_off + c] = Bf16::from_f32(rng.next_normal_f32() * 0.5);
            }
        }

        let mut d_dy = GpuBuf::alloc_bf16(dy_host.len()).unwrap();
        let mut d_h = GpuBuf::alloc_bf16(h_host.len()).unwrap();
        let mut d_up = GpuBuf::alloc_bf16(up_host.len()).unwrap();
        d_dy.copy_from_bf16(&dy_host).unwrap();
        d_h.copy_from_bf16(&h_host).unwrap();
        d_up.copy_from_bf16(&up_host).unwrap();

        let mut d_gu_ref = GpuBuf::alloc_f32(gu_init.len()).unwrap();
        let mut d_dh_ref = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();
        let mut d_gu_fus = GpuBuf::alloc_f32(gu_init.len()).unwrap();
        let mut d_dh_fus = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();

        // Fill target slice with non-zero sentinels to verify `dh = dy @ up` overwrites rather than accumulates,
        // while keeping strided padding at zero to catch out-of-bounds writes.
        let mut dh_sentinel = vec![Bf16::ZERO; rows * dh_ld];
        for r in 0..rows {
            for c in dh_off..dh_off + rank {
                dh_sentinel[r * dh_ld + c] = Bf16::from_f32(9.5);
            }
        }

        d_gu_ref.copy_from_f32(&gu_init).unwrap();
        d_dh_ref.copy_from_bf16(&dh_sentinel).unwrap();
        d_gu_fus.copy_from_f32(&gu_init).unwrap();
        d_dh_fus.copy_from_bf16(&dh_sentinel).unwrap();

        let grad_scale2 = grad_scale * 0.75f32;
        unsafe {
            let dy_p = d_dy.as_bf16_ptr().add(dy_off);
            let h_p = d_h.as_bf16_ptr().add(h_off);
            let up_p = d_up.as_bf16_ptr();
            let dh_ref_p = d_dh_ref.as_bf16_mut_ptr().add(dh_off);
            let dh_fus_p = d_dh_fus.as_bf16_mut_ptr().add(dh_off);

            for &gs in &[grad_scale, grad_scale2] {
                dev.gemm_bf16_f32out_strided_raw(
                    dy_p,
                    dy_ld as i32,
                    h_p,
                    h_ld as i32,
                    d_gu_ref.as_f32_mut_ptr(),
                    rank as i32,
                    out_dim as i32,
                    rank as i32,
                    rows as i32,
                    true,
                    false,
                    gs,
                    1.0,
                )
                .unwrap();
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    rank as i32,
                    out_dim as i32,
                    dy_p,
                    dy_ld as i32,
                    false,
                    up_p,
                    rank as i32,
                    false,
                    dh_ref_p,
                    dh_ld as i32,
                    1.0,
                    0.0,
                )
                .unwrap();

                dev.lora_bwd_grad_up_and_dh_bf16_r32_strided_raw(
                    dy_p,
                    dy_ld as i64,
                    h_p,
                    h_ld as i64,
                    up_p,
                    d_gu_fus.as_f32_mut_ptr(),
                    dh_fus_p,
                    dh_ld as i64,
                    rows as i32,
                    out_dim as i32,
                    gs,
                )
                .unwrap();
            }
        }
        dev.sync().unwrap();

        let gu_ref = d_gu_ref.copy_to_f32(gu_init.len()).unwrap();
        let gu_fus = d_gu_fus.copy_to_f32(gu_init.len()).unwrap();
        let dh_ref_raw = d_dh_ref.copy_to_bf16(rows * dh_ld).unwrap();
        let dh_fus_raw = d_dh_fus.copy_to_bf16(rows * dh_ld).unwrap();

        let mut dh_ref_slice = Vec::with_capacity(rows * rank);
        let mut dh_fus_slice = Vec::with_capacity(rows * rank);
        for r in 0..rows {
            for c in 0..dh_ld {
                let v_fus = dh_fus_raw[r * dh_ld + c];
                if c >= dh_off && c < dh_off + rank {
                    dh_ref_slice.push(dh_ref_raw[r * dh_ld + c].to_f32() as f64);
                    dh_fus_slice.push(v_fus.to_f32());
                } else {
                    assert_eq!(v_fus.0, 0, "{name}: strided padding corrupted at row={r} col={c}");
                }
            }
        }
        let gu_ref_f64: Vec<f64> = gu_ref.iter().map(|&x| x as f64).collect();
        let rel_gu = rel_l2_f32_vs_f64(&gu_fus, &gu_ref_f64);
        let rel_dh = rel_l2_f32_vs_f64(&dh_fus_slice, &dh_ref_slice);
        eprintln!("[lora_fused_bwd] {name}: vs_cublas(2pass) rel_gu={rel_gu:.3e} rel_dh={rel_dh:.3e}");
        assert!(rel_gu <= 3e-3, "{name}: rel_gu={rel_gu}");
        assert!(rel_dh <= 3e-3, "{name}: rel_dh={rel_dh}");

        if check_cpu {
            let mut gu_cpu: Vec<f64> = gu_init.iter().map(|&x| x as f64).collect();
            let mut dh_cpu = vec![0.0f64; rows * rank];
            let total_gs = (grad_scale as f64) + (grad_scale2 as f64);
            for r in 0..rows {
                for n in 0..out_dim {
                    let dy_v = dy_host[r * dy_ld + dy_off + n].to_f32() as f64;
                    for k in 0..rank {
                        let h_v = h_host[r * h_ld + h_off + k].to_f32() as f64;
                        let u_v = up_host[n * rank + k].to_f32() as f64;
                        gu_cpu[n * rank + k] += total_gs * dy_v * h_v;
                        dh_cpu[r * rank + k] += dy_v * u_v;
                    }
                }
            }
            let cpu_rel_gu = rel_l2_f32_vs_f64(&gu_fus, &gu_cpu);
            let cpu_rel_dh = rel_l2_f32_vs_f64(&dh_fus_slice, &dh_cpu);
            eprintln!("[lora_fused_bwd] {name}: vs_cpu_f64(2pass) rel_gu={cpu_rel_gu:.3e} rel_dh={cpu_rel_dh:.3e}");
            assert!(cpu_rel_gu <= 3e-3, "{name}: cpu_rel_gu={cpu_rel_gu}");
            assert!(cpu_rel_dh <= 3e-3, "{name}: cpu_rel_dh={cpu_rel_dh}");
        }

        if (rows >= 3952 && out_dim >= 2048) || (rows == 512 && out_dim == 2048 && dy_off == 0) {
            let warm = 3usize;
            let iters = 10usize;
            unsafe {
                let dy_p = d_dy.as_bf16_ptr().add(dy_off);
                let h_p = d_h.as_bf16_ptr().add(h_off);
                let up_p = d_up.as_bf16_ptr();
                let dh_ref_p = d_dh_ref.as_bf16_mut_ptr().add(dh_off);
                let dh_fus_p = d_dh_fus.as_bf16_mut_ptr().add(dh_off);
                for _ in 0..warm {
                    dev.gemm_bf16_f32out_strided_raw(
                        dy_p, dy_ld as i32, h_p, h_ld as i32,
                        d_gu_ref.as_f32_mut_ptr(), rank as i32,
                        out_dim as i32, rank as i32, rows as i32,
                        true, false, grad_scale, 1.0,
                    ).unwrap();
                    dev.gemm_bf16_strided_raw(
                        rows as i32, rank as i32, out_dim as i32,
                        dy_p, dy_ld as i32, false, up_p, rank as i32, false,
                        dh_ref_p, dh_ld as i32, 1.0, 0.0,
                    ).unwrap();
                    dev.lora_bwd_grad_up_and_dh_bf16_r32_strided_raw(
                        dy_p, dy_ld as i64, h_p, h_ld as i64, up_p,
                        d_gu_fus.as_f32_mut_ptr(), dh_fus_p, dh_ld as i64,
                        rows as i32, out_dim as i32, grad_scale,
                    ).unwrap();
                }
                dev.sync().unwrap();
                let t0 = Instant::now();
                for _ in 0..iters {
                    dev.gemm_bf16_f32out_strided_raw(
                        dy_p, dy_ld as i32, h_p, h_ld as i32,
                        d_gu_ref.as_f32_mut_ptr(), rank as i32,
                        out_dim as i32, rank as i32, rows as i32,
                        true, false, grad_scale, 1.0,
                    ).unwrap();
                    dev.gemm_bf16_strided_raw(
                        rows as i32, rank as i32, out_dim as i32,
                        dy_p, dy_ld as i32, false, up_p, rank as i32, false,
                        dh_ref_p, dh_ld as i32, 1.0, 0.0,
                    ).unwrap();
                }
                dev.sync().unwrap();
                let cublas_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

                let t1 = Instant::now();
                for _ in 0..iters {
                    dev.lora_bwd_grad_up_and_dh_bf16_r32_strided_raw(
                        dy_p, dy_ld as i64, h_p, h_ld as i64, up_p,
                        d_gu_fus.as_f32_mut_ptr(), dh_fus_p, dh_ld as i64,
                        rows as i32, out_dim as i32, grad_scale,
                    ).unwrap();
                }
                dev.sync().unwrap();
                let fused_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                eprintln!(
                    "[lora_fused_bwd:timing] {name}: cublas_2gemm={cublas_ms:.3}ms fused_1pass={fused_ms:.3}ms speedup={:.2}x",
                    cublas_ms / fused_ms
                );
            }
        }
    }
}

#[test]
#[ignore]
fn bench_fa2_bwd_1k_b128q32_vs_2k_realistic() {
    use crate::timestep_sampler::SplitMix64;
    use std::time::Instant;

    let dev = CudaDevice::init(0).expect("cuda init");
    let nh = 16usize;
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();

    for &(sq, skv) in &[(3952usize, 3952usize), (4032usize, 4032usize)] {
        let mut rng = SplitMix64::new(9500 + sq as u64);
        let elems = sq * nh * hd;
        let q_h: Vec<Bf16> = (0..elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let k_h: Vec<Bf16> = (0..elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let v_h: Vec<Bf16> = (0..elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let do_h: Vec<Bf16> = (0..elems).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();

        let mut d_q = GpuBuf::alloc_bf16(elems).unwrap();
        let mut d_k = GpuBuf::alloc_bf16(elems).unwrap();
        let mut d_v = GpuBuf::alloc_bf16(elems).unwrap();
        let mut d_do = GpuBuf::alloc_bf16(elems).unwrap();
        let mut d_out = GpuBuf::alloc_bf16(elems).unwrap();
        let mut d_lse = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dot = GpuBuf::alloc_f32(nh * sq).unwrap();
        let mut d_dq_acc = GpuBuf::alloc_f32(elems).unwrap();
        let mut d_dq = GpuBuf::alloc_bf16(elems).unwrap();
        let mut d_dk = GpuBuf::alloc_bf16(elems).unwrap();
        let mut d_dv = GpuBuf::alloc_bf16(elems).unwrap();
        d_q.copy_from_bf16(&q_h).unwrap();
        d_k.copy_from_bf16(&k_h).unwrap();
        d_v.copy_from_bf16(&v_h).unwrap();
        d_do.copy_from_bf16(&do_h).unwrap();

        unsafe {
            dev.flash_attn_fwd_bf16_d128_raw(
                d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
                d_out.as_bf16_mut_ptr(), d_lse.as_f32_mut_ptr(),
                nh as i32, sq as i32, skv as i32, scale,
            ).unwrap();
            let iters = 5usize;
            for _ in 0..2 {
                dev.flash_attn_bwd_2kernel_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(), d_do.as_bf16_ptr(), d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(), d_dq.as_bf16_mut_ptr(), d_dk.as_bf16_mut_ptr(),
                    d_dv.as_bf16_mut_ptr(), nh as i32, sq as i32, skv as i32, scale,
                    0, 0, 0, 0, 0, 0,
                ).unwrap();
                dev.flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(), d_do.as_bf16_ptr(), d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(), d_dq_acc.as_f32_mut_ptr(), d_dq.as_bf16_mut_ptr(),
                    d_dk.as_bf16_mut_ptr(), d_dv.as_bf16_mut_ptr(),
                    nh as i32, sq as i32, skv as i32, scale, 0, 0, 0, 0, 2,
                ).unwrap();
            }
            dev.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                dev.flash_attn_bwd_2kernel_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(), d_do.as_bf16_ptr(), d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(), d_dq.as_bf16_mut_ptr(), d_dk.as_bf16_mut_ptr(),
                    d_dv.as_bf16_mut_ptr(), nh as i32, sq as i32, skv as i32, scale,
                    0, 0, 0, 0, 0, 0,
                ).unwrap();
            }
            dev.sync().unwrap();
            let two_k_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let t1 = Instant::now();
            for _ in 0..iters {
                dev.flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
                    d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
                    d_out.as_bf16_ptr(), d_do.as_bf16_ptr(), d_lse.as_f32_ptr(),
                    d_dot.as_f32_mut_ptr(), d_dq_acc.as_f32_mut_ptr(), d_dq.as_bf16_mut_ptr(),
                    d_dk.as_bf16_mut_ptr(), d_dv.as_bf16_mut_ptr(),
                    nh as i32, sq as i32, skv as i32, scale, 0, 0, 0, 0, 2,
                ).unwrap();
            }
            dev.sync().unwrap();
            let one_k_b128_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let mode = dev.flash_attn_bwd_autotune_select_strided(
                d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
                d_out.as_bf16_ptr(), d_do.as_bf16_ptr(), d_lse.as_f32_ptr(),
                d_dot.as_f32_mut_ptr(), d_dq_acc.as_f32_mut_ptr(), d_dq.as_bf16_mut_ptr(),
                d_dk.as_bf16_mut_ptr(), d_dv.as_bf16_mut_ptr(),
                nh as i32, sq as i32, skv as i32, scale, 0, 0, 0, 0, true,
            ).unwrap();
            eprintln!(
                "[fa2_bwd:realistic_bench] (H={nh},L={sq}) 2k_b64_b64={two_k_ms:.3}ms 1k_b128q32={one_k_b128_ms:.3}ms autotune_mode={mode}"
            );
        }
    }
}

#[test]
fn test_lora_fused_bwd_integration_all_4_callsites_and_fallbacks() {
    use crate::timestep_sampler::SplitMix64;

    struct OverrideReset;
    impl Drop for OverrideReset {
        fn drop(&mut self) {
            TEST_LORA_FUSED_BWD_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
            TEST_BASE_QKV_FUSED_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
            TEST_LORA_PACKED_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
            TEST_LORA_H_CACHE_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let _prof_guard = lock_profile_exclusive();
    let _override_guard = OverrideReset;

    let dev = CudaDevice::init(0).expect("cuda init");
    let mut rng = SplitMix64::new(97001);
    let rand_bf16 = |rng: &mut SplitMix64, len: usize, std_dev: f32| -> GpuBuf {
        let v: Vec<Bf16> = (0..len)
            .map(|_| Bf16::from_f32(rng.next_normal_f32() * std_dev))
            .collect();
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&v).unwrap();
        b
    };
    let ones_bf16 = |len: usize| -> GpuBuf {
        let mut b = GpuBuf::alloc_bf16(len).unwrap();
        b.copy_from_bf16(&vec![Bf16::from_f32(1.0); len]).unwrap();
        b
    };
    let rand_adaln = |rng: &mut SplitMix64, chunks: usize| -> AdaLnLoraWeights {
        AdaLnLoraWeights {
            fc1: rand_bf16(rng, DIT_ADALN_LORA_DIM * DIT_DIM, 0.02),
            fc2: rand_bf16(rng, chunks * DIT_DIM * DIT_ADALN_LORA_DIM, 0.02),
        }
    };
    let make_blk = |rng: &mut SplitMix64| -> DiTBlockWeights {
        DiTBlockWeights {
            adaln_sa: rand_adaln(rng, 3),
            self_attn: DiTAttentionWeights::from_qkv_fused(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_ca: rand_adaln(rng, 3),
            cross_attn: DiTAttentionWeights::from_qkv_separate(
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_CTX_DIM, 0.02),
                rand_bf16(rng, DIT_DIM * DIT_DIM, 0.02),
                ones_bf16(DIT_DIM),
                ones_bf16(DIT_DIM),
            ),
            adaln_mlp: rand_adaln(rng, 3),
            mlp_fc1: rand_bf16(rng, DIT_MLP_DIM * DIT_DIM, 0.02),
            mlp_fc2: rand_bf16(rng, DIT_DIM * DIT_MLP_DIM, 0.02),
        }
    };

    let n_blocks = 2usize;
    let dit = AnimaDiT {
        x_embed_w: rand_bf16(&mut rng, DIT_DIM * DIT_PATCH_IN_DIM, 0.02),
        t_embed_fc1: rand_bf16(&mut rng, DIT_DIM * DIT_DIM, 0.02),
        t_embed_fc2: rand_bf16(&mut rng, 3 * DIT_DIM * DIT_DIM, 0.02),
        t_embed_norm: ones_bf16(DIT_DIM),
        blocks: (0..n_blocks).map(|_| make_blk(&mut rng)).collect(),
        final_adaln: rand_adaln(&mut rng, 2),
        final_linear: rand_bf16(&mut rng, DIT_PATCH_OUT_DIM * DIT_DIM, 0.02),
    };

    // rows = (24/2) * (16/2) = 96 (single partial CTA: 64 <= 96 < 128);
    // ctx_len = 72 (>= 64, multiple of 8 for fused bwd_ca_kv_mode).
    let (t, h, w, ctx_len, rank) = (1usize, 24usize, 16usize, 72usize, 32usize);
    let lat_n = DIT_IN_CHANNELS * t * h * w;
    let latent: Vec<Bf16> = (0..lat_n)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5))
        .collect();
    let target: Vec<f32> = (0..lat_n).map(|_| rng.next_normal_f32() * 0.5).collect();
    let context: Vec<Bf16> = (0..ctx_len * DIT_CTX_DIM)
        .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.1))
        .collect();

    let seed_nonzero_up = |ls: &mut LoraSet, seed: u64| {
        let mut r = SplitMix64::new(seed);
        for b in 0..n_blocks {
            for &kind in &LoraTargetKind::ALL {
                let p = ls.pair_mut(b, kind);
                let up_vals: Vec<f32> = (0..p.out_dim * p.rank)
                    .map(|_| r.next_normal_f32() * 0.02)
                    .collect();
                p.up.copy_from_f32(&up_vals).unwrap();
            }
        }
        ls.sync_bf16_cache(&dev, LoraTargetKind::MASK_ALL).unwrap();
    };

    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - (bv as f64);
            err_sq += d * d;
            ref_sq += (bv as f64) * (bv as f64);
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    TEST_LORA_PACKED_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
    TEST_LORA_H_CACHE_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);

    // Exercise both base_qkv_fused = false (bwd_sa_qkv_mode) and true (bwd_sa_qkv_fused_mode),
    // plus bwd_ca_kv_mode and linear_lora_backward across grad_accum=2,
    // comparing split1 (2), split4 (3), and autotune Auto (4) against cuBLAS Off (1).
    // Include both slim+mlp and all-fat (fat->fat fusion + H-cache) checkpoint configs.
    let ckpt_cases: &[(&str, u8, Option<(usize, usize)>)] = &[
        ("slim_mlp_unfused", 1u8, Some((1, 1))),
        ("slim_mlp_fused", 2u8, Some((1, 1))),
        ("fat2_fused", 2u8, None),
    ];
    for &(ckpt_label, base_qkv_fused_ovr, resolved_counts) in ckpt_cases {
        let make_ws = || match resolved_counts {
            Some((n_full, n_mlp)) => {
                DiTTrainWorkspace::new_with_resolved_counts_for_test(t, h, w, ctx_len, rank, n_full, n_mlp).unwrap()
            }
            None => DiTTrainWorkspace::new_with_config(
                t,
                h,
                w,
                ctx_len,
                rank,
                2,
                GradCkptConfig {
                    mode: GradCkptMode::None,
                    keep_blocks: None,
                    vram_reserve_mb: 0,
                },
            )
            .unwrap(),
        };
        TEST_BASE_QKV_FUSED_OVERRIDE.store(base_qkv_fused_ovr, std::sync::atomic::Ordering::Relaxed);
        let mut lora_off = LoraSet::new_initialized(
            n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 313, 0.02,
        ).unwrap();
        seed_nonzero_up(&mut lora_off, 414);
        let mut ws_off = make_ws();

        TEST_LORA_FUSED_BWD_OVERRIDE.store(1, std::sync::atomic::Ordering::Relaxed);
        assert!(!lora_fused_bwd_enabled());
        let l_off_0 = dit.forward_train_and_backward_masked(
            &dev, &mut ws_off, &mut lora_off, LoraTargetKind::MASK_ALL, None, 0.5, &latent, &[0.5], &context, &target,
        ).unwrap();
        let l_off_1 = dit.forward_train_and_backward_masked(
            &dev, &mut ws_off, &mut lora_off, LoraTargetKind::MASK_ALL, None, 0.5, &latent, &[0.5], &context, &target,
        ).unwrap();

        for &(fused_ovr, mode_tag) in &[(2u8, "split1"), (3u8, "split4"), (4u8, "auto")] {
            let mut lora_on = LoraSet::new_initialized(
                n_blocks, DIT_DIM, DIT_MLP_DIM, DIT_CTX_DIM, rank, rank as f32, 313, 0.02,
            ).unwrap();
            seed_nonzero_up(&mut lora_on, 414);
            let mut ws_on = make_ws();

            TEST_LORA_FUSED_BWD_OVERRIDE.store(fused_ovr, std::sync::atomic::Ordering::Relaxed);
            assert!(lora_fused_bwd_enabled());
            let l_on_0 = dit.forward_train_and_backward_masked(
                &dev, &mut ws_on, &mut lora_on, LoraTargetKind::MASK_ALL, None, 0.5, &latent, &[0.5], &context, &target,
            ).unwrap();
            let l_on_1 = dit.forward_train_and_backward_masked(
                &dev, &mut ws_on, &mut lora_on, LoraTargetKind::MASK_ALL, None, 0.5, &latent, &[0.5], &context, &target,
            ).unwrap();

            assert_eq!(l_on_0, l_off_0, "loss0 mismatch cfg={ckpt_label} mode={mode_tag} base_qkv_fused={base_qkv_fused_ovr}");
            assert_eq!(l_on_1, l_off_1, "loss1 mismatch cfg={ckpt_label} mode={mode_tag} base_qkv_fused={base_qkv_fused_ovr}");

            for b in 0..n_blocks {
                for &kind in &LoraTargetKind::ALL {
                    let po = lora_off.pair(b, kind);
                    let pf = lora_on.pair(b, kind);
                    let gu_o = po.grad_up.copy_to_f32(po.out_dim * po.rank).unwrap();
                    let gu_f = pf.grad_up.copy_to_f32(pf.out_dim * pf.rank).unwrap();
                    let gd_o = po.grad_down.copy_to_f32(po.rank * po.in_dim).unwrap();
                    let gd_f = pf.grad_down.copy_to_f32(pf.rank * pf.in_dim).unwrap();
                    let rel_gu = rel_l2(&gu_f, &gu_o);
                    let rel_gd = rel_l2(&gd_f, &gd_o);
                    assert!(
                        rel_gu <= 1e-2,
                        "cfg={ckpt_label} mode={mode_tag} base_qkv_fused={base_qkv_fused_ovr} blk={b} {kind:?}: rel_gu={rel_gu}"
                    );
                    assert!(
                        rel_gd <= 1e-2,
                        "cfg={ckpt_label} mode={mode_tag} base_qkv_fused={base_qkv_fused_ovr} blk={b} {kind:?}: rel_gd={rel_gd}"
                    );
                }
            }
        }
    }

    // Exercise fallback guard branches in lora_bwd_grad_up_and_dh_strided:
    //   1) rank != 32 (rank=16)
    //   2) rows < 64 (rows=63)
    //   3) out_dim % 64 != 0 (out_dim=96)
    //   4) h_ld & 7 != 0 (h_ld=36 with rank=32)
    //   5) misaligned 16B pointer (dy offset +1 element)
    TEST_LORA_FUSED_BWD_OVERRIDE.store(2, std::sync::atomic::Ordering::Relaxed);
    let fallback_cases = [
        ("rank_16", 96usize, 128usize, 128usize, 16usize, 16usize, 16usize, 0usize),
        ("rows_63", 63usize, 128usize, 128usize, 32usize, 32usize, 32usize, 0usize),
        ("out_dim_96", 96usize, 96usize, 96usize, 32usize, 32usize, 32usize, 0usize),
        ("h_ld_36", 96usize, 128usize, 128usize, 36usize, 32usize, 32usize, 0usize),
        ("misaligned_dy_p1", 96usize, 128usize, 129usize, 32usize, 32usize, 32usize, 1usize),
    ];
    for (ci, &(name, rows, out_dim, dy_ld, h_ld, dh_ld, rk, dy_off)) in fallback_cases.iter().enumerate() {
        let mut frng = SplitMix64::new(98000 + ci as u64);
        let dy_h: Vec<Bf16> = (0..rows * dy_ld + dy_off)
            .map(|_| Bf16::from_f32(frng.next_normal_f32() * 0.4))
            .collect();
        let h_h: Vec<Bf16> = (0..rows * h_ld)
            .map(|_| Bf16::from_f32(frng.next_normal_f32() * 0.4))
            .collect();
        let up_h: Vec<Bf16> = (0..out_dim * rk)
            .map(|_| Bf16::from_f32(frng.next_normal_f32() * 0.3))
            .collect();
        let gu_init: Vec<f32> = (0..out_dim * rk)
            .map(|_| frng.next_normal_f32() * 0.1)
            .collect();

        let mut d_dy = GpuBuf::alloc_bf16(dy_h.len()).unwrap();
        let mut d_h = GpuBuf::alloc_bf16(h_h.len()).unwrap();
        let mut d_up = GpuBuf::alloc_bf16(up_h.len()).unwrap();
        d_dy.copy_from_bf16(&dy_h).unwrap();
        d_h.copy_from_bf16(&h_h).unwrap();
        d_up.copy_from_bf16(&up_h).unwrap();

        let mut d_gu_ref = GpuBuf::alloc_f32(gu_init.len()).unwrap();
        let mut d_dh_ref = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();
        let mut d_gu_grd = GpuBuf::alloc_f32(gu_init.len()).unwrap();
        let mut d_dh_grd = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();
        d_gu_ref.copy_from_f32(&gu_init).unwrap();
        d_dh_ref.copy_from_bf16(&vec![Bf16::from_f32(-5.25); rows * dh_ld]).unwrap();
        d_gu_grd.copy_from_f32(&gu_init).unwrap();
        d_dh_grd.copy_from_bf16(&vec![Bf16::from_f32(-5.25); rows * dh_ld]).unwrap();

        let gs = 0.65f32;
        unsafe {
            let dy_p = d_dy.as_bf16_ptr().add(dy_off);
            dev.gemm_bf16_f32out_strided_raw(
                dy_p, dy_ld as i32, d_h.as_bf16_ptr(), h_ld as i32,
                d_gu_ref.as_f32_mut_ptr(), rk as i32, out_dim as i32, rk as i32, rows as i32,
                true, false, gs, 1.0,
            ).unwrap();
            dev.gemm_bf16_strided_raw(
                rows as i32, rk as i32, out_dim as i32,
                dy_p, dy_ld as i32, false, d_up.as_bf16_ptr(), rk as i32, false,
                d_dh_ref.as_bf16_mut_ptr(), dh_ld as i32, 1.0, 0.0,
            ).unwrap();
            lora_bwd_grad_up_and_dh_strided(
                &dev, dy_p, dy_ld, d_h.as_bf16_ptr(), h_ld, d_up.as_bf16_ptr(),
                d_gu_grd.as_f32_mut_ptr(), d_dh_grd.as_bf16_mut_ptr(), dh_ld,
                rows, out_dim, rk, gs,
            ).unwrap();
        }
        dev.sync().unwrap();

        assert_eq!(
            d_gu_grd.copy_to_f32(gu_init.len()).unwrap(),
            d_gu_ref.copy_to_f32(gu_init.len()).unwrap(),
            "fallback {name}: grad_up mismatch"
        );
        let dh_g: Vec<u16> = d_dh_grd.copy_to_bf16(rows * dh_ld).unwrap().iter().map(|b| b.0).collect();
        let dh_r: Vec<u16> = d_dh_ref.copy_to_bf16(rows * dh_ld).unwrap().iter().map(|b| b.0).collect();
        assert_eq!(dh_g, dh_r, "fallback {name}: dh mismatch");
    }
}

#[test]
fn test_fa2_fwd_autotune_and_alias_cache() {
    use crate::timestep_sampler::SplitMix64;

    let dev = CudaDevice::init(0).expect("cuda init");
    let (nh, sq, skv, hd) = (5usize, 257usize, 263usize, 128usize);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut rng = SplitMix64::new(99100);
    let q_h: Vec<Bf16> = (0..sq * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let k_h: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
    let v_h: Vec<Bf16> = (0..skv * nh * hd).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();

    let mut d_q = GpuBuf::alloc_bf16(q_h.len()).unwrap();
    let mut d_k = GpuBuf::alloc_bf16(k_h.len()).unwrap();
    let mut d_v = GpuBuf::alloc_bf16(v_h.len()).unwrap();
    let mut d_out_tune = GpuBuf::alloc_bf16(q_h.len()).unwrap();
    let mut d_out_b64 = GpuBuf::alloc_bf16(q_h.len()).unwrap();
    let mut d_lse_tune = GpuBuf::alloc_f32(nh * sq).unwrap();
    let mut d_lse_b64 = GpuBuf::alloc_f32(nh * sq).unwrap();
    d_q.copy_from_bf16(&q_h).unwrap();
    d_k.copy_from_bf16(&k_h).unwrap();
    d_v.copy_from_bf16(&v_h).unwrap();

    // Aliased call (out == q) must fall back to mode 1 without poisoning the autotune cache.
    unsafe {
        let alias_mode = dev.flash_attn_fwd_autotune_select_strided(
            d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
            d_q.as_bf16_mut_ptr(), d_lse_tune.as_f32_mut_ptr(),
            nh as i32, sq as i32, skv as i32, scale, 0, 0, 0, false,
        ).unwrap();
        assert_eq!(alias_mode, 1);
    }
    let cached_after_alias = dev.flash_attn_fwd_autotune_query(nh as i32, sq as i32, skv as i32).unwrap();
    assert_eq!(cached_after_alias, None, "aliased select must not cache fallback mode");

    // Reload Q (overwritten by aliased probe above) and run clean autotune selection.
    d_q.copy_from_bf16(&q_h).unwrap();
    let selected_mode = unsafe {
        dev.flash_attn_fwd_autotune_select_strided(
            d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
            d_out_tune.as_bf16_mut_ptr(), d_lse_tune.as_f32_mut_ptr(),
            nh as i32, sq as i32, skv as i32, scale, 0, 0, 0, false,
        ).unwrap()
    };
    assert!(selected_mode == 1 || selected_mode == 2, "unexpected mode {selected_mode}");
    let cached_after_clean = dev.flash_attn_fwd_autotune_query(nh as i32, sq as i32, skv as i32).unwrap();
    assert_eq!(cached_after_clean, Some(selected_mode));

    let variant = if selected_mode == 2 { 1 } else { 0 };
    unsafe {
        dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
            d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
            d_out_tune.as_bf16_mut_ptr(), d_lse_tune.as_f32_mut_ptr(),
            nh as i32, sq as i32, skv as i32, scale, 0, 0, 0, variant,
        ).unwrap();
        dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
            d_q.as_bf16_ptr(), d_k.as_bf16_ptr(), d_v.as_bf16_ptr(),
            d_out_b64.as_bf16_mut_ptr(), d_lse_b64.as_f32_mut_ptr(),
            nh as i32, sq as i32, skv as i32, scale, 0, 0, 0, 0,
        ).unwrap();
    }
    dev.sync().unwrap();
    let out_t: Vec<f32> = d_out_tune.copy_to_bf16(q_h.len()).unwrap().iter().map(|b| b.to_f32()).collect();
    let out_b64: Vec<f64> = d_out_b64.copy_to_bf16(q_h.len()).unwrap().iter().map(|b| b.to_f32() as f64).collect();
    let rel_err = rel_l2_f32_vs_f64(&out_t, &out_b64);
    assert!(rel_err <= 2e-3, "fa2 fwd selected variant rel_err={rel_err}");
}

#[test]
fn test_lora_bwd_splitn_and_autotune() {
    use crate::timestep_sampler::SplitMix64;

    let _prof_guard = lock_profile_exclusive();
    let dev = CudaDevice::init(0).expect("cuda init");
    let rk = 32usize;

    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x as f64) - (y as f64);
            err_sq += d * d;
            ref_sq += (y as f64) * (y as f64);
        }
        err_sq.sqrt() / ref_sq.sqrt().max(1e-12)
    };

    let cases: &[(usize, usize, usize, usize, usize, &[i32])] = &[
        (512, 2048, 2048 + 64, 40, 40, &[1, 2, 3, 4, 8, 16]),
        (3952, 2048, 2048, 32, 32, &[1, 2, 4, 8]),
        (96, 64, 64, 32, 32, &[1, 8]),
        (135, 192, 192, 32, 32, &[1, 4]),
    ];

    for (ci, &(rows, out_dim, dy_ld, h_ld, dh_ld, splits)) in cases.iter().enumerate() {
        let mut rng = SplitMix64::new(55000 + ci as u64);
        let dy_h: Vec<Bf16> = (0..rows * dy_ld).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();
        let h_h: Vec<Bf16> = (0..rows * h_ld).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
        let up_h: Vec<Bf16> = (0..out_dim * rk).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25)).collect();
        let gu_init: Vec<f32> = (0..out_dim * rk).map(|_| rng.next_normal_f32() * 0.1).collect();

        let mut d_dy = GpuBuf::alloc_bf16(rows * dy_ld).unwrap();
        let mut d_h = GpuBuf::alloc_bf16(rows * h_ld).unwrap();
        let mut d_up = GpuBuf::alloc_bf16(out_dim * rk).unwrap();
        let mut d_gu_ref = GpuBuf::alloc_f32(out_dim * rk).unwrap();
        let mut d_dh_ref = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();
        let mut d_gu_sp = GpuBuf::alloc_f32(out_dim * rk).unwrap();
        let mut d_dh_sp = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();

        d_dy.copy_from_bf16(&dy_h).unwrap();
        d_h.copy_from_bf16(&h_h).unwrap();
        d_up.copy_from_bf16(&up_h).unwrap();

        d_gu_ref.copy_from_f32(&gu_init).unwrap();
        d_dh_ref.copy_from_bf16(&vec![Bf16::from_f32(9.5); rows * dh_ld]).unwrap();
        let gs0 = 0.75f32;
        let gs1 = 1.25f32;
        unsafe {
            // Two passes (grad_accum=2) reference
            for gs in [gs0, gs1] {
                dev.gemm_bf16_f32out_strided_raw(
                    d_dy.as_bf16_ptr(), dy_ld as i32,
                    d_h.as_bf16_ptr(), h_ld as i32,
                    d_gu_ref.as_f32_mut_ptr(), rk as i32,
                    out_dim as i32, rk as i32, rows as i32,
                    true, false, gs, 1.0,
                ).unwrap();
                dev.gemm_bf16_strided_raw(
                    rows as i32, rk as i32, out_dim as i32,
                    d_dy.as_bf16_ptr(), dy_ld as i32, false,
                    d_up.as_bf16_ptr(), rk as i32, false,
                    d_dh_ref.as_bf16_mut_ptr(), dh_ld as i32,
                    1.0, 0.0,
                ).unwrap();
            }
        }
        dev.sync().unwrap();
        let gu_ref = d_gu_ref.copy_to_f32(out_dim * rk).unwrap();
        let dh_ref: Vec<f32> = d_dh_ref
            .copy_to_bf16(rows * dh_ld)
            .unwrap()
            .into_iter()
            .map(|b| b.to_f32())
            .collect();
        let dh_cpu_f64: Option<Vec<f64>> = if rows <= 512 {
            let mut out = vec![0.0f64; rows * rk];
            for r in 0..rows {
                for n in 0..out_dim {
                    let dy_v = dy_h[r * dy_ld + n].to_f32() as f64;
                    for c in 0..rk {
                        let up_v = up_h[n * rk + c].to_f32() as f64;
                        out[r * rk + c] += dy_v * up_v;
                    }
                }
            }
            Some(out)
        } else {
            None
        };

        for &sp in splits.iter() {
            d_gu_sp.copy_from_f32(&gu_init).unwrap();
            d_dh_sp.copy_from_bf16(&vec![Bf16::from_f32(9.5); rows * dh_ld]).unwrap();
            unsafe {
                for gs in [gs0, gs1] {
                    dev.lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided_raw(
                        d_dy.as_bf16_ptr(), dy_ld as i64,
                        d_h.as_bf16_ptr(), h_ld as i64,
                        d_up.as_bf16_ptr(),
                        d_gu_sp.as_f32_mut_ptr(),
                        d_dh_sp.as_bf16_mut_ptr(), dh_ld as i64,
                        rows as i32, out_dim as i32, gs, sp,
                    ).unwrap();
                }
            }
            dev.sync().unwrap();
            let gu_sp = d_gu_sp.copy_to_f32(out_dim * rk).unwrap();
            let dh_sp: Vec<f32> = d_dh_sp
                .copy_to_bf16(rows * dh_ld)
                .unwrap()
                .into_iter()
                .map(|b| b.to_f32())
                .collect();

            // Active columns only (padding columns beyond rank=32 must stay sentinel 9.5)
            let mut dh_sp_act = Vec::with_capacity(rows * rk);
            let mut dh_ref_act = Vec::with_capacity(rows * rk);
            for r in 0..rows {
                for c in 0..rk {
                    dh_sp_act.push(dh_sp[r * dh_ld + c]);
                    dh_ref_act.push(dh_ref[r * dh_ld + c]);
                }
                for c in rk..dh_ld {
                    assert_eq!(dh_sp[r * dh_ld + c], 9.5, "padding corrupted at ({r},{c})");
                }
            }

            let rel_gu = rel_l2(&gu_sp, &gu_ref);
            let rel_dh = rel_l2(&dh_sp_act, &dh_ref_act);
            assert!(rel_gu <= 1e-4, "shape=({rows},{out_dim}) split={sp}: rel_gu={rel_gu}");
            assert!(rel_dh <= 3.5e-3, "shape=({rows},{out_dim}) split={sp}: rel_dh={rel_dh}");
            if let Some(ref cpu_ref) = dh_cpu_f64 {
                let rel_cpu = rel_l2_f32_vs_f64(&dh_sp_act, cpu_ref);
                assert!(rel_cpu <= 2.5e-3, "shape=({rows},{out_dim}) split={sp}: rel_cpu={rel_cpu}");
            }
        }
    }

    // Verify 3+ consecutive splitn launches properly self-zero internal dh_f32_ws / tile_done_ws.
    {
        let (rows, out_dim) = (512usize, 2048usize);
        let mut rng = SplitMix64::new(56001);
        for pass in 0..3u32 {
            let dy_h: Vec<Bf16> = (0..rows * out_dim).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();
            let h_h: Vec<Bf16> = (0..rows * rk).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.5)).collect();
            let up_h: Vec<Bf16> = (0..out_dim * rk).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25)).collect();
            let mut d_dy = GpuBuf::alloc_bf16(rows * out_dim).unwrap();
            let mut d_h = GpuBuf::alloc_bf16(rows * rk).unwrap();
            let mut d_up = GpuBuf::alloc_bf16(out_dim * rk).unwrap();
            let mut d_gu_ref = GpuBuf::alloc_f32(out_dim * rk).unwrap();
            let mut d_dh_ref = GpuBuf::alloc_bf16(rows * rk).unwrap();
            let mut d_gu_sp = GpuBuf::alloc_f32(out_dim * rk).unwrap();
            let mut d_dh_sp = GpuBuf::alloc_bf16(rows * rk).unwrap();
            d_dy.copy_from_bf16(&dy_h).unwrap();
            d_h.copy_from_bf16(&h_h).unwrap();
            d_up.copy_from_bf16(&up_h).unwrap();
            d_gu_ref.copy_from_f32(&vec![0.0f32; out_dim * rk]).unwrap();
            d_gu_sp.copy_from_f32(&vec![0.0f32; out_dim * rk]).unwrap();
            unsafe {
                dev.gemm_bf16_f32out_strided_raw(
                    d_dy.as_bf16_ptr(), out_dim as i32,
                    d_h.as_bf16_ptr(), rk as i32,
                    d_gu_ref.as_f32_mut_ptr(), rk as i32,
                    out_dim as i32, rk as i32, rows as i32,
                    true, false, 1.0, 1.0,
                ).unwrap();
                dev.gemm_bf16_strided_raw(
                    rows as i32, rk as i32, out_dim as i32,
                    d_dy.as_bf16_ptr(), out_dim as i32, false,
                    d_up.as_bf16_ptr(), rk as i32, false,
                    d_dh_ref.as_bf16_mut_ptr(), rk as i32,
                    1.0, 0.0,
                ).unwrap();
                dev.lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided_raw(
                    d_dy.as_bf16_ptr(), out_dim as i64,
                    d_h.as_bf16_ptr(), rk as i64,
                    d_up.as_bf16_ptr(),
                    d_gu_sp.as_f32_mut_ptr(),
                    d_dh_sp.as_bf16_mut_ptr(), rk as i64,
                    rows as i32, out_dim as i32, 1.0, 4,
                ).unwrap();
            }
            dev.sync().unwrap();
            let dh_r: Vec<f32> = d_dh_ref.copy_to_bf16(rows * rk).unwrap().into_iter().map(|b| b.to_f32()).collect();
            let dh_s: Vec<f32> = d_dh_sp.copy_to_bf16(rows * rk).unwrap().into_iter().map(|b| b.to_f32()).collect();
            let rel_dh = rel_l2(&dh_s, &dh_r);
            assert!(rel_dh <= 3.5e-3, "consecutive pass={pass} rel_dh={rel_dh}");
        }
    }

    // Alias guard: dh == dy must return -1 without poisoning s_lora_bwd_tune_cache.
    {
        let (rows, out_dim) = (515usize, 2048usize);
        let mut rng = SplitMix64::new(56002);
        let dy_h: Vec<Bf16> = (0..rows * out_dim).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.3)).collect();
        let h_h: Vec<Bf16> = (0..rows * rk).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();
        let up_h: Vec<Bf16> = (0..out_dim * rk).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.2)).collect();
        let mut d_dy = GpuBuf::alloc_bf16(rows * out_dim).unwrap();
        let mut d_h = GpuBuf::alloc_bf16(rows * rk).unwrap();
        let mut d_up = GpuBuf::alloc_bf16(out_dim * rk).unwrap();
        let mut d_dh = GpuBuf::alloc_bf16(rows * rk).unwrap();
        d_dy.copy_from_bf16(&dy_h).unwrap();
        d_h.copy_from_bf16(&h_h).unwrap();
        d_up.copy_from_bf16(&up_h).unwrap();

        let alias_sel = unsafe {
            dev.lora_bwd_autotune_select_strided(
                d_dy.as_bf16_ptr(), out_dim as i64,
                d_h.as_bf16_ptr(), rk as i64,
                d_up.as_bf16_ptr(),
                d_dy.as_bf16_mut_ptr(), out_dim as i64,
                rows as i32, out_dim as i32, 1.0, false,
            ).unwrap()
        };
        assert_eq!(alias_sel, -1);
        assert_eq!(
            dev.lora_bwd_autotune_query(rows as i32, out_dim as i32).unwrap(),
            None,
            "aliased autotune probe must not cache fallback"
        );

        let clean_sel = unsafe {
            dev.lora_bwd_autotune_select_strided(
                d_dy.as_bf16_ptr(), out_dim as i64,
                d_h.as_bf16_ptr(), rk as i64,
                d_up.as_bf16_ptr(),
                d_dh.as_bf16_mut_ptr(), rk as i64,
                rows as i32, out_dim as i32, 1.0, true,
            ).unwrap()
        };
        assert!(clean_sel == -1 || (1..=16).contains(&clean_sel), "unexpected mode {clean_sel}");
        assert_eq!(
            dev.lora_bwd_autotune_query(rows as i32, out_dim as i32).unwrap(),
            Some(clean_sel)
        );
    }

    // Autotune select & query across Anima training shapes.
    for &(rows, out_dim) in &[(512usize, 2048usize), (3952usize, 2048usize), (3952usize, 8192usize)] {
        let mut rng = SplitMix64::new(56003 + rows as u64 + out_dim as u64);
        let dy_h: Vec<Bf16> = (0..rows * out_dim).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.3)).collect();
        let h_h: Vec<Bf16> = (0..rows * rk).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4)).collect();
        let up_h: Vec<Bf16> = (0..out_dim * rk).map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.2)).collect();
        let mut d_dy = GpuBuf::alloc_bf16(rows * out_dim).unwrap();
        let mut d_h = GpuBuf::alloc_bf16(rows * rk).unwrap();
        let mut d_up = GpuBuf::alloc_bf16(out_dim * rk).unwrap();
        let mut d_dh = GpuBuf::alloc_bf16(rows * rk).unwrap();
        d_dy.copy_from_bf16(&dy_h).unwrap();
        d_h.copy_from_bf16(&h_h).unwrap();
        d_up.copy_from_bf16(&up_h).unwrap();

        let sel = unsafe {
            dev.lora_bwd_autotune_select_strided(
                d_dy.as_bf16_ptr(), out_dim as i64,
                d_h.as_bf16_ptr(), rk as i64,
                d_up.as_bf16_ptr(),
                d_dh.as_bf16_mut_ptr(), rk as i64,
                rows as i32, out_dim as i32, 1.0, true,
            ).unwrap()
        };
        assert!(sel == -1 || (1..=16).contains(&sel), "invalid autotune mode {sel}");
        let cached = dev.lora_bwd_autotune_query(rows as i32, out_dim as i32).unwrap();
        assert_eq!(cached, Some(sel), "query mismatch for ({rows},{out_dim})");
        eprintln!("[lora_bwd_autotune] shape=({rows},{out_dim}) -> mode={sel}");
    }
}

#[test]
fn test_fa2_alignment_and_stride_guards_reject_invalid() {
    let dev = CudaDevice::init(0).expect("cuda init");
    let nh = 2usize;
    let seq = 16usize;
    let hd = 128usize;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let elems = seq * nh * hd + 16;

    let d_q = GpuBuf::alloc_bf16(elems).unwrap();
    let d_k = GpuBuf::alloc_bf16(elems).unwrap();
    let d_v = GpuBuf::alloc_bf16(elems).unwrap();
    let d_do = GpuBuf::alloc_bf16(elems).unwrap();
    let mut d_out = GpuBuf::alloc_bf16(elems).unwrap();
    let mut d_lse = GpuBuf::alloc_f32(nh * seq).unwrap();
    let mut d_dot = GpuBuf::alloc_f32(nh * seq).unwrap();
    let mut d_dq_acc = GpuBuf::alloc_f32(elems).unwrap();
    let mut d_dq = GpuBuf::alloc_bf16(elems).unwrap();
    let mut d_dk = GpuBuf::alloc_bf16(elems).unwrap();
    let mut d_dv = GpuBuf::alloc_bf16(elems).unwrap();

    unsafe {
        // Misaligned pointer for cp.async 16B load must fail cleanly with Err.
        let r_fwd_mis = dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
            d_q.as_bf16_ptr().add(1),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr(),
            d_out.as_bf16_mut_ptr(),
            d_lse.as_f32_mut_ptr(),
            nh as i32,
            seq as i32,
            seq as i32,
            scale,
            0,
            0,
            0,
            0,
        );
        assert!(r_fwd_mis.is_err(), "expected misaligned fwd q to fail");

        // Invalid non-multiple-of-8 stride and undersized stride must fail cleanly.
        let r_fwd_bad_s = dev.flash_attn_fwd_variant_strided_bf16_d128_raw(
            d_q.as_bf16_ptr(),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr(),
            d_out.as_bf16_mut_ptr(),
            d_lse.as_f32_mut_ptr(),
            nh as i32,
            seq as i32,
            seq as i32,
            scale,
            (nh * hd - 8) as i64,
            0,
            0,
            0,
        );
        assert!(r_fwd_bad_s.is_err(), "expected undersized fwd stride to fail");

        let r_2k_mis = dev.flash_attn_bwd_2kernel_strided_bf16_d128_raw(
            d_q.as_bf16_ptr(),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr().add(1),
            d_out.as_bf16_ptr(),
            d_do.as_bf16_ptr(),
            d_lse.as_f32_ptr(),
            d_dot.as_f32_mut_ptr(),
            d_dq.as_bf16_mut_ptr(),
            d_dk.as_bf16_mut_ptr(),
            d_dv.as_bf16_mut_ptr(),
            nh as i32,
            seq as i32,
            seq as i32,
            scale,
            0,
            0,
            0,
            0,
            0,
            0,
        );
        assert!(r_2k_mis.is_err(), "expected misaligned 2k bwd v to fail");

        let r_2k_stride = dev.flash_attn_bwd_2kernel_strided_bf16_d128_raw(
            d_q.as_bf16_ptr(),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr(),
            d_out.as_bf16_ptr(),
            d_do.as_bf16_ptr(),
            d_lse.as_f32_ptr(),
            d_dot.as_f32_mut_ptr(),
            d_dq.as_bf16_mut_ptr(),
            d_dk.as_bf16_mut_ptr(),
            d_dv.as_bf16_mut_ptr(),
            nh as i32,
            seq as i32,
            seq as i32,
            scale,
            (nh * hd + 4) as i64,
            0,
            0,
            0,
            0,
            0,
        );
        assert!(r_2k_stride.is_err(), "expected non-8-aligned v_row_stride to fail");

        let r_1k_mis = dev.flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
            d_q.as_bf16_ptr(),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr(),
            d_out.as_bf16_ptr(),
            d_do.as_bf16_ptr().add(2),
            d_lse.as_f32_ptr(),
            d_dot.as_f32_mut_ptr(),
            d_dq_acc.as_f32_mut_ptr(),
            d_dq.as_bf16_mut_ptr(),
            d_dk.as_bf16_mut_ptr(),
            d_dv.as_bf16_mut_ptr(),
            nh as i32,
            seq as i32,
            seq as i32,
            scale,
            0,
            0,
            0,
            0,
            2,
        );
        assert!(r_1k_mis.is_err(), "expected misaligned 1k bwd d_out to fail");

        let r_1k_dq_s = dev.flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
            d_q.as_bf16_ptr(),
            d_k.as_bf16_ptr(),
            d_v.as_bf16_ptr(),
            d_out.as_bf16_ptr(),
            d_do.as_bf16_ptr(),
            d_lse.as_f32_ptr(),
            d_dot.as_f32_mut_ptr(),
            d_dq_acc.as_f32_mut_ptr(),
            d_dq.as_bf16_mut_ptr(),
            d_dk.as_bf16_mut_ptr(),
            d_dv.as_bf16_mut_ptr(),
            nh as i32,
            seq as i32,
            seq as i32,
            scale,
            0,
            (nh * hd + 2) as i64,
            0,
            0,
            2,
        );
        assert!(r_1k_dq_s.is_err(), "expected non-4-aligned dq_row_stride to fail");
    }
}

#[test]
fn test_lora_bwd_group_qkv_and_cakv_matches_cublas_and_autotune() {
    use crate::timestep_sampler::SplitMix64;
    use std::time::Instant;

    struct FusedBwdOverrideReset;
    impl Drop for FusedBwdOverrideReset {
        fn drop(&mut self) {
            TEST_LORA_FUSED_BWD_OVERRIDE.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    let _prof_guard = lock_profile_exclusive();
    let dev = CudaDevice::init(0).expect("cuda init");
    let rk = 32usize;

    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut e = 0.0f64;
        let mut r = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - (bv as f64);
            e += d * d;
            r += (bv as f64) * (bv as f64);
        }
        e.sqrt() / r.sqrt().max(1e-12)
    };

    for (ci, &(label, g_cnt, rows, out_dim, strided_dy, grad_scale)) in [
        ("single_g1_96x64_clamp", 1usize, 96usize, 64usize, false, 0.65f32),
        ("sa_qkv_strided_137x256", 3usize, 137usize, 256usize, true, 0.75f32),
        ("ca_kv_512x2048", 2usize, 512usize, 2048usize, false, 0.80f32),
        ("sa_qkv_3952x2048", 3usize, 3952usize, 2048usize, true, 0.50f32),
        ("ca_kv_shrink_96x256", 2usize, 96usize, 256usize, false, 0.60f32),
    ]
    .iter()
    .enumerate()
    {
        let mut rng = SplitMix64::new(71000 + ci as u64);
        let dy_ld = if strided_dy { g_cnt * out_dim } else { out_dim };
        let h_ld = g_cnt * rk;
        let dh_ld = g_cnt * rk;

        let mut dy_host = vec![Bf16::ZERO; g_cnt * rows * dy_ld];
        let mut dy_single_host = vec![vec![Bf16::ZERO; rows * out_dim]; g_cnt];
        let mut h_host = vec![Bf16::ZERO; rows * h_ld];
        let mut up_hosts = vec![vec![Bf16::ZERO; out_dim * rk]; g_cnt];
        let mut gu_init = vec![vec![0.0f32; out_dim * rk]; g_cnt];

        if strided_dy {
            let mut d_dy_shared = vec![Bf16::ZERO; rows * dy_ld];
            for r in 0..rows {
                for g in 0..g_cnt {
                    for c in 0..out_dim {
                        d_dy_shared[r * dy_ld + g * out_dim + c] = Bf16::from_f32(rng.next_normal_f32() * 0.4);
                    }
                }
            }
            dy_host = d_dy_shared;
        } else {
            for g in 0..g_cnt {
                for v in &mut dy_single_host[g] {
                    *v = Bf16::from_f32(rng.next_normal_f32() * 0.4);
                }
            }
        }
        for r in 0..rows {
            for c in 0..h_ld {
                h_host[r * h_ld + c] = Bf16::from_f32(rng.next_normal_f32() * 0.4);
            }
        }
        for g in 0..g_cnt {
            for v in &mut up_hosts[g] {
                *v = Bf16::from_f32(rng.next_normal_f32() * 0.25);
            }
            for v in &mut gu_init[g] {
                *v = rng.next_normal_f32() * 0.15;
            }
        }

        let mut d_dy_bufs: Vec<GpuBuf> = Vec::new();
        let mut d_dy_shared_buf: Option<GpuBuf> = None;
        if strided_dy {
            let mut b = GpuBuf::alloc_bf16(dy_host.len()).unwrap();
            b.copy_from_bf16(&dy_host).unwrap();
            d_dy_shared_buf = Some(b);
        } else {
            for g in 0..g_cnt {
                let mut b = GpuBuf::alloc_bf16(rows * out_dim).unwrap();
                b.copy_from_bf16(&dy_single_host[g]).unwrap();
                d_dy_bufs.push(b);
            }
        }
        let mut d_h = GpuBuf::alloc_bf16(h_host.len()).unwrap();
        d_h.copy_from_bf16(&h_host).unwrap();
        let mut d_up_bufs: Vec<GpuBuf> = Vec::with_capacity(g_cnt);
        let mut d_gu_ref_bufs: Vec<GpuBuf> = Vec::with_capacity(g_cnt);
        let mut d_gu_fus_bufs: Vec<GpuBuf> = Vec::with_capacity(g_cnt);
        for g in 0..g_cnt {
            let mut bu = GpuBuf::alloc_bf16(out_dim * rk).unwrap();
            bu.copy_from_bf16(&up_hosts[g]).unwrap();
            d_up_bufs.push(bu);
            d_gu_ref_bufs.push(GpuBuf::alloc_f32(out_dim * rk).unwrap());
            d_gu_fus_bufs.push(GpuBuf::alloc_f32(out_dim * rk).unwrap());
        }
        let mut d_dh_ref = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();
        let mut d_dh_fus = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();

        let dh_sentinel: Vec<Bf16> = vec![Bf16::from_f32(-7.25); rows * dh_ld];
        for g in 0..g_cnt {
            d_gu_ref_bufs[g].copy_from_f32(&gu_init[g]).unwrap();
        }
        d_dh_ref.copy_from_bf16(&dh_sentinel).unwrap();

        let dy_ptrs: Vec<*const u16> = (0..g_cnt)
            .map(|g| unsafe {
                if let Some(sb) = &d_dy_shared_buf {
                    sb.as_bf16_ptr().add(g * out_dim)
                } else {
                    d_dy_bufs[g].as_bf16_ptr()
                }
            })
            .collect();
        let h_ptrs: Vec<*const u16> = (0..g_cnt)
            .map(|g| unsafe { d_h.as_bf16_ptr().add(g * rk) })
            .collect();
        let up_ptrs: Vec<*const u16> = d_up_bufs.iter().map(|b| b.as_bf16_ptr()).collect();
        let gu_ref_ptrs: Vec<*mut f32> = d_gu_ref_bufs.iter_mut().map(|b| b.as_f32_mut_ptr()).collect();
        let gu_fus_ptrs: Vec<*mut f32> = d_gu_fus_bufs.iter_mut().map(|b| b.as_f32_mut_ptr()).collect();
        let dh_ref_ptrs: Vec<*mut u16> = (0..g_cnt)
            .map(|g| unsafe { d_dh_ref.as_bf16_mut_ptr().add(g * rk) })
            .collect();
        let dh_fus_ptrs: Vec<*mut u16> = (0..g_cnt)
            .map(|g| unsafe { d_dh_fus.as_bf16_mut_ptr().add(g * rk) })
            .collect();

        unsafe {
            for g in 0..g_cnt {
                dev.gemm_bf16_f32out_strided_raw(
                    dy_ptrs[g],
                    dy_ld as i32,
                    h_ptrs[g],
                    h_ld as i32,
                    gu_ref_ptrs[g],
                    rk as i32,
                    out_dim as i32,
                    rk as i32,
                    rows as i32,
                    true,
                    false,
                    grad_scale,
                    1.0,
                )
                .unwrap();
                dev.gemm_bf16_strided_raw(
                    rows as i32,
                    rk as i32,
                    out_dim as i32,
                    dy_ptrs[g],
                    dy_ld as i32,
                    false,
                    up_ptrs[g],
                    rk as i32,
                    false,
                    dh_ref_ptrs[g],
                    dh_ld as i32,
                    1.0,
                    0.0,
                )
                .unwrap();
            }
        }
        dev.sync().unwrap();

        let dh_ref_host: Vec<f32> = d_dh_ref
            .copy_to_bf16(rows * dh_ld)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f32())
            .collect();
        let gu_ref_hosts: Vec<Vec<f32>> = d_gu_ref_bufs
            .iter()
            .map(|b| b.copy_to_f32(out_dim * rk).unwrap())
            .collect();

        // Check CPU f64 for first small case.
        if ci == 0 {
            let dy0_host: &[Bf16] = if strided_dy { &dy_host } else { &dy_single_host[0] };
            let mut cpu_gu = gu_init[0].clone();
            for n in 0..out_dim {
                for c in 0..rk {
                    let mut s = 0.0f64;
                    for r in 0..rows {
                        s += (dy0_host[r * dy_ld + n].to_f32() as f64)
                            * (h_host[r * h_ld + c].to_f32() as f64);
                    }
                    cpu_gu[n * rk + c] += (grad_scale as f64 * s) as f32;
                }
            }
            assert!(rel_l2(&gu_ref_hosts[0], &cpu_gu) < 1e-4);
        }

        for &sp in &[1i32, 2, 4, 8] {
            for g in 0..g_cnt {
                d_gu_fus_bufs[g].copy_from_f32(&gu_init[g]).unwrap();
            }
            d_dh_fus.copy_from_bf16(&dh_sentinel).unwrap();
            unsafe {
                dev.lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw(
                    &dy_ptrs,
                    dy_ld as i64,
                    &h_ptrs,
                    h_ld as i64,
                    &up_ptrs,
                    &gu_fus_ptrs,
                    &dh_fus_ptrs,
                    dh_ld as i64,
                    rows as i32,
                    out_dim as i32,
                    grad_scale,
                    sp,
                )
                .unwrap();
            }
            dev.sync().unwrap();

            let dh_fus_host: Vec<f32> = d_dh_fus
                .copy_to_bf16(rows * dh_ld)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f32())
                .collect();
            let dh_err = rel_l2(&dh_fus_host, &dh_ref_host);
            assert!(dh_err < 3e-3, "{label} split={sp} dh_err={dh_err}");
            for g in 0..g_cnt {
                let gu_fus = d_gu_fus_bufs[g].copy_to_f32(out_dim * rk).unwrap();
                let gu_err = rel_l2(&gu_fus, &gu_ref_hosts[g]);
                assert!(gu_err < 3e-4, "{label} split={sp} g={g} gu_err={gu_err}");
            }
        }

        // Aliasing dh[0] == h[0] must reject caching and leave existing cache entry unchanged.
        let cache_before = dev
            .lora_bwd_group_autotune_query(g_cnt as i32, rows as i32, out_dim as i32)
            .unwrap();
        let mut aliased_dh = dh_fus_ptrs.clone();
        aliased_dh[0] = h_ptrs[0] as *mut u16;
        let alias_sel = unsafe {
            dev.lora_bwd_group_autotune_select_strided(
                &dy_ptrs,
                dy_ld as i64,
                &h_ptrs,
                h_ld as i64,
                &up_ptrs,
                &aliased_dh,
                dh_ld as i64,
                rows as i32,
                out_dim as i32,
                grad_scale,
                false,
            )
            .unwrap()
        };
        assert_eq!(alias_sel, -1);
        assert_eq!(
            dev.lora_bwd_group_autotune_query(g_cnt as i32, rows as i32, out_dim as i32)
                .unwrap(),
            cache_before
        );

        let sel = unsafe {
            dev.lora_bwd_group_autotune_select_strided(
                &dy_ptrs,
                dy_ld as i64,
                &h_ptrs,
                h_ld as i64,
                &up_ptrs,
                &dh_fus_ptrs,
                dh_ld as i64,
                rows as i32,
                out_dim as i32,
                grad_scale,
                true,
            )
            .unwrap()
        };
        assert!(sel == -1 || (1..=8).contains(&sel));
        assert_eq!(
            dev.lora_bwd_group_autotune_query(g_cnt as i32, rows as i32, out_dim as i32)
                .unwrap(),
            Some(sel)
        );

        // Verify post-autotune accuracy after autotune overwrote d_dh_fus during benchmarking.
        let post_sp = sel.max(1);
        for g in 0..g_cnt {
            d_gu_fus_bufs[g].copy_from_f32(&gu_init[g]).unwrap();
        }
        d_dh_fus.copy_from_bf16(&dh_sentinel).unwrap();
        unsafe {
            dev.lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw(
                &dy_ptrs,
                dy_ld as i64,
                &h_ptrs,
                h_ld as i64,
                &up_ptrs,
                &gu_fus_ptrs,
                &dh_fus_ptrs,
                dh_ld as i64,
                rows as i32,
                out_dim as i32,
                grad_scale,
                post_sp,
            )
            .unwrap();
        }
        dev.sync().unwrap();
        let post_dh_host: Vec<f32> = d_dh_fus
            .copy_to_bf16(rows * dh_ld)
            .unwrap()
            .into_iter()
            .map(|x| x.to_f32())
            .collect();
        let post_dh_err = rel_l2(&post_dh_host, &dh_ref_host);
        assert!(post_dh_err < 3e-3, "{label} post-autotune sp={post_sp} dh_err={post_dh_err}");
        for g in 0..g_cnt {
            let post_gu = d_gu_fus_bufs[g].copy_to_f32(out_dim * rk).unwrap();
            let post_gu_err = rel_l2(&post_gu, &gu_ref_hosts[g]);
            assert!(post_gu_err < 3e-4, "{label} post-autotune sp={post_sp} g={g} gu_err={post_gu_err}");
        }

        // Quick 12-iter comparison for g_cnt >= 2 realistic shapes.
        if rows >= 512 {
            let iters = 12usize;
            for _ in 0..2 {
                unsafe {
                    for g in 0..g_cnt {
                        dev.gemm_bf16_f32out_strided_raw(
                            dy_ptrs[g], dy_ld as i32, h_ptrs[g], h_ld as i32,
                            gu_ref_ptrs[g], rk as i32, out_dim as i32, rk as i32, rows as i32,
                            true, false, grad_scale, 1.0,
                        ).unwrap();
                        dev.gemm_bf16_strided_raw(
                            rows as i32, rk as i32, out_dim as i32,
                            dy_ptrs[g], dy_ld as i32, false, up_ptrs[g], rk as i32, false,
                            dh_ref_ptrs[g], dh_ld as i32, 1.0, 0.0,
                        ).unwrap();
                    }
                }
            }
            dev.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..iters {
                unsafe {
                    for g in 0..g_cnt {
                        dev.gemm_bf16_f32out_strided_raw(
                            dy_ptrs[g], dy_ld as i32, h_ptrs[g], h_ld as i32,
                            gu_ref_ptrs[g], rk as i32, out_dim as i32, rk as i32, rows as i32,
                            true, false, grad_scale, 1.0,
                        ).unwrap();
                        dev.gemm_bf16_strided_raw(
                            rows as i32, rk as i32, out_dim as i32,
                            dy_ptrs[g], dy_ld as i32, false, up_ptrs[g], rk as i32, false,
                            dh_ref_ptrs[g], dh_ld as i32, 1.0, 0.0,
                        ).unwrap();
                    }
                }
            }
            dev.sync().unwrap();
            let cublas_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let sp = sel.max(1);
            for _ in 0..2 {
                unsafe {
                    dev.lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw(
                        &dy_ptrs, dy_ld as i64, &h_ptrs, h_ld as i64,
                        &up_ptrs, &gu_fus_ptrs, &dh_fus_ptrs, dh_ld as i64,
                        rows as i32, out_dim as i32, grad_scale, sp,
                    ).unwrap();
                }
            }
            dev.sync().unwrap();
            let t1 = Instant::now();
            for _ in 0..iters {
                unsafe {
                    dev.lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw(
                        &dy_ptrs, dy_ld as i64, &h_ptrs, h_ld as i64,
                        &up_ptrs, &gu_fus_ptrs, &dh_fus_ptrs, dh_ld as i64,
                        rows as i32, out_dim as i32, grad_scale, sp,
                    ).unwrap();
                }
            }
            dev.sync().unwrap();
            let grp_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            eprintln!("[lora_bwd_group:{label}] cublas_{g_cnt}x={cublas_ms:.3}ms group_split{sp}={grp_ms:.3}ms (autotune={sel})");
        }
    }

    // Direct tests for Rust wrapper lora_bwd_grad_up_and_dh_group_strided (ForceSplit(4)):
    // eligible (K=3, rank=32) + fallbacks (rank=16, dh[0]==dh[1] alias, +1 elem misaligned dy[0]).
    let _override_guard = FusedBwdOverrideReset;
    TEST_LORA_FUSED_BWD_OVERRIDE.store(3, std::sync::atomic::Ordering::Relaxed);
    {
        let mut wrng = SplitMix64::new(72001);
        let k_cnt = 3usize;
        let rows = 96usize;
        let out_dim = 128usize;
        let run_wrapper_case = |label: &str, rank: usize, alias_dh01: bool, misalign_dy0: bool, rng: &mut SplitMix64| {
            let dy_ld = out_dim + if misalign_dy0 { 8 } else { 0 };
            let h_ld = k_cnt * rank;
            let dh_ld = k_cnt * rank;
            let dy_off = if misalign_dy0 { 1 } else { 0 };
            let grad_scale = 0.7f32;

            let mut dy_bufs = Vec::with_capacity(k_cnt);
            let mut up_bufs = Vec::with_capacity(k_cnt);
            let mut gu_ref_bufs = Vec::with_capacity(k_cnt);
            let mut gu_tst_bufs = Vec::with_capacity(k_cnt);
            let mut gu_inits = Vec::with_capacity(k_cnt);
            for g in 0..k_cnt {
                let off = if g == 0 { dy_off } else { 0 };
                let dy_h: Vec<Bf16> = (0..rows * dy_ld + off)
                    .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4))
                    .collect();
                let mut b_dy = GpuBuf::alloc_bf16(dy_h.len()).unwrap();
                b_dy.copy_from_bf16(&dy_h).unwrap();
                dy_bufs.push(b_dy);

                let up_h: Vec<Bf16> = (0..out_dim * rank)
                    .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25))
                    .collect();
                let mut b_up = GpuBuf::alloc_bf16(up_h.len()).unwrap();
                b_up.copy_from_bf16(&up_h).unwrap();
                up_bufs.push(b_up);

                let gi: Vec<f32> = (0..out_dim * rank)
                    .map(|_| rng.next_normal_f32() * 0.1)
                    .collect();
                let mut b_gr = GpuBuf::alloc_f32(gi.len()).unwrap();
                let mut b_gt = GpuBuf::alloc_f32(gi.len()).unwrap();
                b_gr.copy_from_f32(&gi).unwrap();
                b_gt.copy_from_f32(&gi).unwrap();
                gu_inits.push(gi);
                gu_ref_bufs.push(b_gr);
                gu_tst_bufs.push(b_gt);
            }
            let h_h: Vec<Bf16> = (0..rows * h_ld)
                .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4))
                .collect();
            let mut d_h = GpuBuf::alloc_bf16(h_h.len()).unwrap();
            d_h.copy_from_bf16(&h_h).unwrap();

            let dh_init = vec![Bf16::from_f32(-3.5); rows * dh_ld];
            let mut d_dh_ref = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();
            let mut d_dh_tst = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();
            d_dh_ref.copy_from_bf16(&dh_init).unwrap();
            d_dh_tst.copy_from_bf16(&dh_init).unwrap();

            let dy_ptrs: [*const u16; 3] = std::array::from_fn(|g| unsafe {
                dy_bufs[g].as_bf16_ptr().add(if g == 0 { dy_off } else { 0 })
            });
            let h_ptrs: [*const u16; 3] = std::array::from_fn(|g| unsafe {
                d_h.as_bf16_ptr().add(g * rank)
            });
            let up_ptrs: [*const u16; 3] = std::array::from_fn(|g| up_bufs[g].as_bf16_ptr());
            let mut gu_ref_ptrs: [*mut f32; 3] = std::array::from_fn(|g| gu_ref_bufs[g].as_f32_mut_ptr());
            let gu_tst_ptrs: [*mut f32; 3] = std::array::from_fn(|g| gu_tst_bufs[g].as_f32_mut_ptr());
            let dh_ref_ptrs: [*mut u16; 3] = std::array::from_fn(|g| unsafe {
                let slot = if alias_dh01 && g == 1 { 0 } else { g };
                d_dh_ref.as_bf16_mut_ptr().add(slot * rank)
            });
            let dh_tst_ptrs: [*mut u16; 3] = std::array::from_fn(|g| unsafe {
                let slot = if alias_dh01 && g == 1 { 0 } else { g };
                d_dh_tst.as_bf16_mut_ptr().add(slot * rank)
            });

            unsafe {
                for g in 0..k_cnt {
                    dev.gemm_bf16_f32out_strided_raw(
                        dy_ptrs[g], dy_ld as i32, h_ptrs[g], h_ld as i32,
                        gu_ref_ptrs[g], rank as i32, out_dim as i32, rank as i32, rows as i32,
                        true, false, grad_scale, 1.0,
                    ).unwrap();
                    dev.gemm_bf16_strided_raw(
                        rows as i32, rank as i32, out_dim as i32,
                        dy_ptrs[g], dy_ld as i32, false, up_ptrs[g], rank as i32, false,
                        dh_ref_ptrs[g], dh_ld as i32, 1.0, 0.0,
                    ).unwrap();
                }
                lora_bwd_grad_up_and_dh_group_strided(
                    &dev,
                    dy_ptrs,
                    dy_ld,
                    h_ptrs,
                    h_ld,
                    up_ptrs,
                    gu_tst_ptrs,
                    dh_tst_ptrs,
                    dh_ld,
                    rows,
                    out_dim,
                    rank,
                    grad_scale,
                )
                .unwrap();
            }
            dev.sync().unwrap();

            let dh_r: Vec<f32> = d_dh_ref.copy_to_bf16(rows * dh_ld).unwrap().into_iter().map(|x| x.to_f32()).collect();
            let dh_t: Vec<f32> = d_dh_tst.copy_to_bf16(rows * dh_ld).unwrap().into_iter().map(|x| x.to_f32()).collect();
            let dh_err = rel_l2(&dh_t, &dh_r);
            assert!(dh_err < 3e-3, "wrapper {label} dh_err={dh_err}");
            for g in 0..k_cnt {
                let gr = gu_ref_bufs[g].copy_to_f32(out_dim * rank).unwrap();
                let gt = gu_tst_bufs[g].copy_to_f32(out_dim * rank).unwrap();
                let gu_err = rel_l2(&gt, &gr);
                assert!(gu_err < 3e-4, "wrapper {label} g={g} gu_err={gu_err}");
            }
            let _ = &mut gu_ref_ptrs;
        };

        run_wrapper_case("eligible_r32_split4", 32, false, false, &mut wrng);
        run_wrapper_case("fallback_rank16", 16, false, false, &mut wrng);
        run_wrapper_case("fallback_alias_dh01", 32, true, false, &mut wrng);
        run_wrapper_case("fallback_misaligned_dy0", 32, false, true, &mut wrng);
    }
}

#[test]
fn test_lora_bwd_splitn_concurrent_ws_growth() {
    use crate::timestep_sampler::SplitMix64;
    use std::sync::{Arc, Barrier};

    let _prof_guard = lock_profile_exclusive();
    let base_dev = CudaDevice::init(0).expect("cuda init");
    let rk = 32usize;
    let out_dim = 128usize;
    let stages: &[(usize, usize)] = &[(1, 128), (3, 1024), (3, 4608)];
    let n_threads = 4usize;

    struct ThreadCase {
        use_group: bool,
        g_cnt: usize,
        rows: usize,
        grad_scale: f32,
        dy_host: Vec<Bf16>,
        h_host: Vec<Bf16>,
        up_hosts: Vec<Vec<Bf16>>,
        gu_inits: Vec<Vec<f32>>,
        gu_refs: Vec<Vec<f32>>,
        dh_ref: Vec<f32>,
    }

    let mut per_thread_cases: Vec<Vec<ThreadCase>> = (0..n_threads).map(|_| Vec::new()).collect();
    for tid in 0..n_threads {
        let mut rng = SplitMix64::new(88000 + tid as u64 * 100);
        for (si, &(base_g, rows)) in stages.iter().enumerate() {
            let use_group = ((tid + si) % 2) == 0;
            let g_cnt = if use_group { base_g } else { 1 };
            let grad_scale = 0.5f32 + 0.05f32 * ((tid + si) as f32);
            let dy_ld = out_dim;
            let h_ld = g_cnt * rk;
            let dh_ld = g_cnt * rk;

            let dy_host: Vec<Bf16> = (0..g_cnt * rows * dy_ld)
                .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4))
                .collect();
            let h_host: Vec<Bf16> = (0..rows * h_ld)
                .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.4))
                .collect();
            let mut up_hosts = Vec::with_capacity(g_cnt);
            let mut gu_inits = Vec::with_capacity(g_cnt);
            let mut d_up_bufs = Vec::with_capacity(g_cnt);
            let mut d_gu_ref_bufs = Vec::with_capacity(g_cnt);
            for _ in 0..g_cnt {
                let u: Vec<Bf16> = (0..out_dim * rk)
                    .map(|_| Bf16::from_f32(rng.next_normal_f32() * 0.25))
                    .collect();
                let gi: Vec<f32> = (0..out_dim * rk)
                    .map(|_| rng.next_normal_f32() * 0.1)
                    .collect();
                let mut bu = GpuBuf::alloc_bf16(u.len()).unwrap();
                bu.copy_from_bf16(&u).unwrap();
                let mut bgu = GpuBuf::alloc_f32(gi.len()).unwrap();
                bgu.copy_from_f32(&gi).unwrap();
                up_hosts.push(u);
                gu_inits.push(gi);
                d_up_bufs.push(bu);
                d_gu_ref_bufs.push(bgu);
            }
            let mut d_dy = GpuBuf::alloc_bf16(dy_host.len()).unwrap();
            d_dy.copy_from_bf16(&dy_host).unwrap();
            let mut d_h = GpuBuf::alloc_bf16(h_host.len()).unwrap();
            d_h.copy_from_bf16(&h_host).unwrap();
            let mut d_dh_ref = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();

            // Precompute cuBLAS reference on the main thread so worker threads only contend on split-N ws.
            unsafe {
                for g in 0..g_cnt {
                    let dy_p = d_dy.as_bf16_ptr().add(g * rows * dy_ld);
                    let h_p = d_h.as_bf16_ptr().add(g * rk);
                    let dh_p = d_dh_ref.as_bf16_mut_ptr().add(g * rk);
                    base_dev.gemm_bf16_f32out_strided_raw(
                        dy_p, dy_ld as i32, h_p, h_ld as i32,
                        d_gu_ref_bufs[g].as_f32_mut_ptr(), rk as i32,
                        out_dim as i32, rk as i32, rows as i32,
                        true, false, grad_scale, 1.0,
                    ).unwrap();
                    base_dev.gemm_bf16_strided_raw(
                        rows as i32, rk as i32, out_dim as i32,
                        dy_p, dy_ld as i32, false,
                        d_up_bufs[g].as_bf16_ptr(), rk as i32, false,
                        dh_p, dh_ld as i32, 1.0, 0.0,
                    ).unwrap();
                }
            }
            base_dev.sync().unwrap();
            let gu_refs = d_gu_ref_bufs
                .iter()
                .map(|b| b.copy_to_f32(out_dim * rk).unwrap())
                .collect();
            let dh_ref = d_dh_ref
                .copy_to_bf16(rows * dh_ld)
                .unwrap()
                .into_iter()
                .map(|x| x.to_f32())
                .collect();

            per_thread_cases[tid].push(ThreadCase {
                use_group,
                g_cnt,
                rows,
                grad_scale,
                dy_host,
                h_host,
                up_hosts,
                gu_inits,
                gu_refs,
                dh_ref,
            });
        }
    }

    let barrier = Arc::new(Barrier::new(n_threads));
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let mut e = 0.0f64;
        let mut r = 0.0f64;
        for (&av, &bv) in a.iter().zip(b.iter()) {
            let d = (av as f64) - (bv as f64);
            e += d * d;
            r += (bv as f64) * (bv as f64);
        }
        e.sqrt() / r.sqrt().max(1e-12)
    };

    std::thread::scope(|s| {
        for (tid, cases) in per_thread_cases.into_iter().enumerate() {
            let bar = Arc::clone(&barrier);
            s.spawn(move || {
                let dev = CudaDevice::init(0).expect("worker cuda init");
                for case in &cases {
                    let g_cnt = case.g_cnt;
                    let rows = case.rows;
                    let dy_ld = out_dim;
                    let h_ld = g_cnt * rk;
                    let dh_ld = g_cnt * rk;

                    let mut d_dy = GpuBuf::alloc_bf16(case.dy_host.len()).unwrap();
                    d_dy.copy_from_bf16(&case.dy_host).unwrap();
                    let mut d_h = GpuBuf::alloc_bf16(case.h_host.len()).unwrap();
                    d_h.copy_from_bf16(&case.h_host).unwrap();
                    let mut d_up_bufs = Vec::with_capacity(g_cnt);
                    let mut d_gu_bufs = Vec::with_capacity(g_cnt);
                    for g in 0..g_cnt {
                        let mut bu = GpuBuf::alloc_bf16(out_dim * rk).unwrap();
                        bu.copy_from_bf16(&case.up_hosts[g]).unwrap();
                        let mut bg = GpuBuf::alloc_f32(out_dim * rk).unwrap();
                        bg.copy_from_f32(&case.gu_inits[g]).unwrap();
                        d_up_bufs.push(bu);
                        d_gu_bufs.push(bg);
                    }
                    let mut d_dh = GpuBuf::alloc_bf16(rows * dh_ld).unwrap();

                    let dy_ptrs: Vec<*const u16> = (0..g_cnt)
                        .map(|g| unsafe { d_dy.as_bf16_ptr().add(g * rows * dy_ld) })
                        .collect();
                    let h_ptrs: Vec<*const u16> = (0..g_cnt)
                        .map(|g| unsafe { d_h.as_bf16_ptr().add(g * rk) })
                        .collect();
                    let up_ptrs: Vec<*const u16> = d_up_bufs.iter().map(|b| b.as_bf16_ptr()).collect();
                    let gu_ptrs: Vec<*mut f32> = d_gu_bufs.iter_mut().map(|b| b.as_f32_mut_ptr()).collect();
                    let dh_ptrs: Vec<*mut u16> = (0..g_cnt)
                        .map(|g| unsafe { d_dh.as_bf16_mut_ptr().add(g * rk) })
                        .collect();

                    bar.wait();
                    unsafe {
                        if case.use_group {
                            dev.lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw(
                                &dy_ptrs, dy_ld as i64, &h_ptrs, h_ld as i64,
                                &up_ptrs, &gu_ptrs, &dh_ptrs, dh_ld as i64,
                                rows as i32, out_dim as i32, case.grad_scale, 2,
                            ).unwrap();
                        } else {
                            dev.lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided_raw(
                                dy_ptrs[0], dy_ld as i64, h_ptrs[0], h_ld as i64,
                                up_ptrs[0], gu_ptrs[0], dh_ptrs[0], dh_ld as i64,
                                rows as i32, out_dim as i32, case.grad_scale, 2,
                            ).unwrap();
                        }
                    }
                    dev.sync().unwrap();

                    let dh_got: Vec<f32> = d_dh
                        .copy_to_bf16(rows * dh_ld)
                        .unwrap()
                        .into_iter()
                        .map(|x| x.to_f32())
                        .collect();
                    let dh_err = rel_l2(&dh_got, &case.dh_ref);
                    assert!(
                        dh_err < 3e-3,
                        "concurrent tid={tid} group={} g={g_cnt} rows={rows} dh_err={dh_err}",
                        case.use_group
                    );
                    for g in 0..g_cnt {
                        let gu_got = d_gu_bufs[g].copy_to_f32(out_dim * rk).unwrap();
                        let gu_err = rel_l2(&gu_got, &case.gu_refs[g]);
                        assert!(
                            gu_err < 3e-4,
                            "concurrent tid={tid} group={} g={g_cnt} rows={rows} g_idx={g} gu_err={gu_err}",
                            case.use_group
                        );
                    }
                }
            });
        }
    });
}


