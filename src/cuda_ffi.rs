//! Safe Rust FFI bindings to `kernels/tsuki_cuda.cu` (CUDA Runtime + cuBLAS/cuBLASLt).

use std::ffi::{c_void, CStr};
use std::marker::PhantomData;
use std::os::raw::c_char;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

#[repr(C)]
#[derive(Copy, Clone)]
struct RawDeviceInfo {
    device_id: i32,
    sm_major: i32,
    sm_minor: i32,
    has_bf16: i32,
    has_fp8_tc: i32,
    multi_processor_count: i32,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    name: [c_char; 256],
}

impl Default for RawDeviceInfo {
    fn default() -> Self {
        Self {
            device_id: 0,
            sm_major: 0,
            sm_minor: 0,
            has_bf16: 0,
            has_fp8_tc: 0,
            multi_processor_count: 0,
            total_vram_bytes: 0,
            free_vram_bytes: 0,
            name: [0; 256],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct TsukiPtrLen {
    pub ptr: *mut c_void,
    pub len: i64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct TsukiAdamwDesc {
    pub w: *mut f32,
    pub w_bf16: *mut u16,
    pub g: *const f32,
    pub m: *mut f32,
    pub v: *mut f32,
    pub n: i64,
    pub lr_scale: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct TsukiCopyDesc {
    pub dst: *mut c_void,
    pub src: *const c_void,
    pub n_elems: i64,
}

extern "C" {
    fn tsuki_cuda_init(device_id: i32, out_info: *mut RawDeviceInfo) -> i32;
    fn tsuki_cuda_set_debug_sync(enabled: i32);
    fn tsuki_profile_set_enabled(enabled: i32) -> i32;
    fn tsuki_profile_is_enabled() -> i32;
    fn tsuki_profile_reset();
    fn tsuki_profile_begin(cat: i32) -> i32;
    fn tsuki_profile_end() -> i32;
    fn tsuki_profile_flush_pass() -> i32;
    fn tsuki_profile_get_stats(
        totals_ms_12: *mut f64,
        counts_12: *mut u64,
        out_passes: *mut u64,
        out_dropped: *mut u64,
    ) -> i32;
    fn tsuki_cuda_shutdown();
    fn tsuki_cuda_last_error_str() -> *const c_char;
    pub(crate) fn tsuki_cuda_malloc(bytes: usize) -> *mut c_void;
    pub(crate) fn tsuki_cuda_free(ptr: *mut c_void) -> i32;
    pub(crate) fn tsuki_cuda_memset(ptr: *mut c_void, val: i32, bytes: usize) -> i32;
    pub(crate) fn tsuki_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub(crate) fn tsuki_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub(crate) fn tsuki_cuda_memcpy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn tsuki_cuda_mem_info(free_bytes: *mut u64, total_bytes: *mut u64) -> i32;
    fn tsuki_cuda_sync() -> i32;
    fn tsuki_gemm_bf16(
        m: i32,
        n: i32,
        k: i32,
        a: *const u16,
        trans_a: i32,
        b: *const u16,
        trans_b: i32,
        c: *mut u16,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn tsuki_gemm_bf16_strided(
        m: i32,
        n: i32,
        k: i32,
        a: *const u16,
        a_ld: i32,
        trans_a: i32,
        b: *const u16,
        b_ld: i32,
        trans_b: i32,
        c: *mut u16,
        c_ld: i32,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn tsuki_f32_to_bf16(src: *const f32, dst: *mut u16, n: i64) -> i32;
    fn tsuki_bf16_to_f32(src: *const u16, dst: *mut f32, n: i64) -> i32;
    fn tsuki_embedding_lookup_bf16(
        table: *const u16,
        ids: *const i32,
        out: *mut u16,
        seq_len: i32,
        dim: i32,
    ) -> i32;
    fn tsuki_rmsnorm_bf16(
        x: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_rope_1d_split_half_bf16(
        x: *const u16,
        out: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        theta: f32,
    ) -> i32;
    fn tsuki_sdpa_bf16(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        mask_k: *const u8,
        lq: i32,
        lk: i32,
        n_heads_q: i32,
        n_heads_kv: i32,
        head_dim: i32,
        causal: i32,
    ) -> i32;
    fn tsuki_swiglu_bf16(gate: *const u16, up: *const u16, out: *mut u16, n: i64) -> i32;
    fn tsuki_gelu_bf16(x: *const u16, out: *mut u16, n: i64) -> i32;
    fn tsuki_add_inplace_bf16(dst: *mut u16, src: *const u16, n: i64) -> i32;
    fn tsuki_add_bias_bf16(x: *mut u16, bias: *const u16, rows: i32, dim: i32) -> i32;
    fn tsuki_mask_zero_bf16(x: *mut u16, mask: *const u8, seq_len: i32, dim: i32) -> i32;
    fn tsuki_vae_rmsnorm_bf16(
        x: *const u16,
        gamma: *const u16,
        out: *mut u16,
        rows: i32,
        dim: i32,
        apply_silu: i32,
    ) -> i32;
    fn tsuki_im2col_nhwc_bf16(
        x: *const u16,
        col: *mut u16,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        h_out: i32,
        w_out: i32,
        y_start: i32,
        y_count: i32,
        stride: i32,
        pad_top: i32,
        pad_left: i32,
    ) -> i32;
    fn tsuki_split_qkv_bf16(
        qkv: *const u16,
        q: *mut u16,
        k: *mut u16,
        v: *mut u16,
        rows: i32,
        dim: i32,
    ) -> i32;
    fn tsuki_softmax_rows_bf16(x: *mut u16, rows: i32, cols: i32) -> i32;
    fn tsuki_wan21_normalize_latent_bf16(
        mu_nhwc: *const u16,
        out_nchw: *mut u16,
        h: i32,
        w: i32,
        in_channels: i32,
    ) -> i32;
    fn tsuki_gemm_strided_batched_bf16(
        m: i32,
        n: i32,
        k: i32,
        a: *const u16,
        trans_a: i32,
        stride_a: i64,
        b: *const u16,
        trans_b: i32,
        stride_b: i64,
        c: *mut u16,
        stride_c: i64,
        batch_count: i32,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn tsuki_silu_bf16(x: *const u16, out: *mut u16, n: i64) -> i32;
    fn tsuki_dit_patchify_bf16(
        latent: *const u16,
        patches: *mut u16,
        t_frames: i32,
        h: i32,
        w: i32,
    ) -> i32;
    fn tsuki_dit_unpatchify_bf16(
        tokens: *const u16,
        out: *mut u16,
        t_frames: i32,
        h: i32,
        w: i32,
    ) -> i32;
    fn tsuki_layernorm_adaln_bf16(
        x: *const u16,
        mod_ptr: *const u16,
        out: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_gated_residual_add_bf16(
        x: *mut u16,
        sub: *const u16,
        mod_ptr: *const u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        gate_offset: i32,
    ) -> i32;
    fn tsuki_gated_residual_add_out_bf16(
        x_in: *const u16,
        sub: *const u16,
        mod_ptr: *const u16,
        x_out: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        gate_offset: i32,
    ) -> i32;
    fn tsuki_gated_residual_add_layernorm_adaln_bf16(
        x_in: *const u16,
        sub: *const u16,
        mod_gate: *const u16,
        mod_ln: *const u16,
        x_out: *mut u16,
        norm_out: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_gate_stride: i32,
        gate_offset: i32,
        mod_ln_stride: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_dit_qk_norm_rope3d_lhd_bf16(
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        out_lhd: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16(
        q_lhd: *const u16,
        q_norm_weight: *const u16,
        q_out_lhd: *mut u16,
        k_lhd: *const u16,
        k_norm_weight: *const u16,
        k_out_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
        in_row_stride: i64,
        out_row_stride: i64,
    ) -> i32;
    fn tsuki_dit_qk_norm_rope3d_qk_lhd_bf16(
        q_lhd: *const u16,
        q_norm_weight: *const u16,
        q_out_lhd: *mut u16,
        k_lhd: *const u16,
        k_norm_weight: *const u16,
        k_out_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_dit_qk_norm_rope3d_transpose_bf16(
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        out_hld: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_transpose_lhd_to_hld_bf16(
        src: *const u16,
        dst: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    ) -> i32;
    fn tsuki_transpose_hld_to_lhd_bf16(
        src: *const u16,
        dst: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    ) -> i32;
    fn tsuki_gemm_f32(
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn tsuki_gemm_bf16_f32out(
        a: *const u16,
        b: *const u16,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn tsuki_gemm_bf16_f32out_strided(
        a: *const u16,
        a_ld: i32,
        b: *const u16,
        b_ld: i32,
        c: *mut f32,
        c_ld: i32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn tsuki_gemm_strided_batched_bf16_f32out(
        a: *const u16,
        b: *const u16,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: i32,
        trans_b: i32,
        stride_a: i64,
        stride_b: i64,
        stride_c: i64,
        batch_count: i32,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn tsuki_add_f32_to_bf16(src: *const f32, dst: *mut u16, scale: f32, n: i64) -> i32;
    fn tsuki_scale_f32(buf: *mut f32, scale: f32, n: i64) -> i32;
    fn tsuki_add_split_f32_2way(src: *const f32, dst0: *mut f32, dst1: *mut f32, n_each: i64) -> i32;
    fn tsuki_add_split_f32_3way(
        src: *const f32,
        dst0: *mut f32,
        dst1: *mut f32,
        dst2: *mut f32,
        n_each: i64,
    ) -> i32;
    fn tsuki_mse_loss_bwd_bf16(
        pred: *const u16,
        target: *const f32,
        grad_pred: *mut u16,
        partial_buf: *mut f32,
        partial_cap: i32,
        loss_out: *mut f32,
        n: i64,
    ) -> i32;
    fn tsuki_dit_unpatchify_bwd_bf16(
        d_out: *const u16,
        d_tokens: *mut u16,
        t_frames: i32,
        h: i32,
        w: i32,
    ) -> i32;
    fn tsuki_layernorm_adaln_bwd_bf16(
        d_out: *const u16,
        x: *const u16,
        mod_ptr: *const u16,
        d_x: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        eps: f32,
        accum: i32,
    ) -> i32;
    fn tsuki_layernorm_adaln_bwd_gated_mul_bf16(
        d_out: *const u16,
        x: *const u16,
        mod_ln: *const u16,
        mod_gate: *const u16,
        d_x: *mut u16,
        d_sub_next: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_ln_stride: i32,
        mod_gate_stride: i32,
        gate_offset: i32,
        eps: f32,
        accum: i32,
    ) -> i32;
    fn tsuki_gated_mul_bf16(
        dx: *const u16,
        mod_ptr: *const u16,
        d_sub: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        gate_offset: i32,
    ) -> i32;
    fn tsuki_gelu_bwd_bf16(d_out: *const u16, x: *const u16, d_x: *mut u16, n: i64) -> i32;
    fn tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16(
        d_out_lhd: *const u16,
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        d_x_lhd: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16(
        d_out_q_lhd: *const u16,
        x_q_lhd: *const u16,
        q_norm_weight: *const u16,
        d_x_q_lhd: *mut u16,
        d_out_k_lhd: *const u16,
        x_k_lhd: *const u16,
        k_norm_weight: *const u16,
        d_x_k_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
        dout_row_stride: i64,
        x_row_stride: i64,
        dx_row_stride: i64,
    ) -> i32;
    fn tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_bf16(
        d_out_q_lhd: *const u16,
        x_q_lhd: *const u16,
        q_norm_weight: *const u16,
        d_x_q_lhd: *mut u16,
        d_out_k_lhd: *const u16,
        x_k_lhd: *const u16,
        k_norm_weight: *const u16,
        d_x_k_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_dit_qk_norm_rope3d_transpose_bwd_bf16(
        d_out_hld: *const u16,
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        d_x_lhd: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> i32;
    fn tsuki_sdpa_bwd_row_dot_bf16(
        out_hld: *const u16,
        d_out_hld: *const u16,
        d_dot_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        q_offset: i32,
        q_rows: i32,
        head_dim: i32,
    ) -> i32;
    fn tsuki_sdpa_bwd_ds_bf16(
        p_bf16: *const u16,
        dp_f32: *const f32,
        d_dot_f32: *const f32,
        ds_bf16: *mut u16,
        n_heads: i32,
        q_rows: i32,
        k_len: i32,
        scale: f32,
    ) -> i32;
    fn tsuki_sum_sq_f32_partial(
        x: *const f32,
        partial_out: *mut f32,
        n: i64,
        partial_cap: i32,
        out_blocks: *mut i32,
    ) -> i32;
    fn tsuki_gather_rows_bf16_to_f32(
        src: *const u16,
        dst: *mut f32,
        n_src_rows: i64,
        n_dst_rows: i64,
        cols: i64,
    ) -> i32;
    fn tsuki_fill_gaussian_sketch_f32(out: *mut f32, n: i64, seed: u64, scale: f32) -> i32;
    fn tsuki_adamw_step_f32(
        w: *mut f32,
        g: *const f32,
        m: *mut f32,
        v: *mut f32,
        n: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
    ) -> i32;
    fn tsuki_adamw_step_fused_f32(
        w: *mut f32,
        w_bf16: *mut u16,
        g: *const f32,
        m: *mut f32,
        v: *mut f32,
        n: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
        grad_clip_scale: f32,
    ) -> i32;
    fn tsuki_rf_noisy_splitmix64_bf16_f32(
        target_inout: *mut f32,
        xt_out: *mut u16,
        n: i64,
        rng_state0: u64,
        sigma: f32,
    ) -> i32;
    fn tsuki_zero_f32_batch(descs: *const TsukiPtrLen, count: i32, max_len: i64) -> i32;
    fn tsuki_sum_sq_f32_batch(descs: *const TsukiPtrLen, count: i32, out_sq: *mut f64) -> i32;
    fn tsuki_adamw_step_fused_batch_f32(
        descs: *const TsukiAdamwDesc,
        count: i32,
        max_len: i64,
        base_lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
        grad_clip_scale: f32,
    ) -> i32;
    fn tsuki_copy_bf16_batch(descs: *const TsukiCopyDesc, count: i32, max_len: i64) -> i32;
    fn tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided(
        dy: *const u16,
        dy_ld: i64,
        h: *const u16,
        h_ld: i64,
        up: *const u16,
        grad_up: *mut f32,
        dh: *mut u16,
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
    ) -> i32;
    fn tsuki_lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided(
        dy: *const u16,
        dy_ld: i64,
        h: *const u16,
        h_ld: i64,
        up: *const u16,
        grad_up: *mut f32,
        dh: *mut u16,
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        split_n: i32,
    ) -> i32;
    fn tsuki_lora_bwd_autotune_query(
        rows: i32,
        out_dim: i32,
        out_cached: *mut i32,
    ) -> i32;
    fn tsuki_lora_bwd_autotune_select_strided(
        dy: *const u16,
        dy_ld: i64,
        h: *const u16,
        h_ld: i64,
        up: *const u16,
        dh: *mut u16,
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        verbose: i32,
        out_mode: *mut i32,
    ) -> i32;
    fn tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided(
        dy_ptrs: *const *const u16,
        dy_ld: i64,
        h_ptrs: *const *const u16,
        h_ld: i64,
        up_ptrs: *const *const u16,
        grad_up_ptrs: *const *mut f32,
        dh_ptrs: *const *mut u16,
        dh_ld: i64,
        group_count: i32,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        split_n: i32,
    ) -> i32;
    fn tsuki_lora_bwd_group_autotune_query(
        group_count: i32,
        rows: i32,
        out_dim: i32,
        out_cached: *mut i32,
    ) -> i32;
    fn tsuki_lora_bwd_group_autotune_select_strided(
        dy_ptrs: *const *const u16,
        dy_ld: i64,
        h_ptrs: *const *const u16,
        h_ld: i64,
        up_ptrs: *const *const u16,
        dh_ptrs: *const *mut u16,
        dh_ld: i64,
        group_count: i32,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        verbose: i32,
        out_mode: *mut i32,
    ) -> i32;
    fn tsuki_muon_momentum_f32(
        g: *const f32,
        mom: *mut f32,
        u_out: *mut f32,
        n: i64,
        momentum: f64,
        nesterov: i32,
    ) -> i32;
    fn tsuki_normuon_mean_sq_f32(
        u: *const f32,
        v_mean: *mut f32,
        rows: i32,
        cols: i32,
        use_row: i32,
    ) -> i32;
    fn tsuki_scale_axis_f32(
        u: *mut f32,
        scales: *const f32,
        rows: i32,
        cols: i32,
        use_row: i32,
    ) -> i32;
    fn tsuki_muon_apply_update_f32(
        w: *mut f32,
        ortho: *const f32,
        n: i64,
        eff_lr: f64,
        scale: f64,
        wd: f64,
        cautious_wd: i32,
    ) -> i32;
    fn tsuki_normuon_ema_scale_f32(
        v_mean: *const f32,
        v_state: *mut f32,
        scales_out: *mut f32,
        applied_flag_out: *mut i32,
        expected_v: i32,
        beta2: f64,
        eps: f64,
    ) -> i32;
    fn tsuki_renorm_frob_from_partials_f32(
        buf: *mut f32,
        partials: *const f32,
        num_partials: i32,
        n: i64,
        target_norm: f64,
        eps: f64,
        apply_flag: *const i32,
    ) -> i32;
    fn tsuki_flash_attn_fwd_variant_strided_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
        variant: i32,
    ) -> i32;
    fn tsuki_flash_attn_capability_flags(out_flags: *mut i32) -> i32;
    fn tsuki_flash_attn_fwd_autotune_query(
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        out_cached: *mut i32,
    ) -> i32;
    fn tsuki_flash_attn_fwd_autotune_select_strided(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
        verbose: i32,
        out_mode: *mut i32,
    ) -> i32;
    fn tsuki_flash_attn_fwd_strided_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
    ) -> i32;
    fn tsuki_flash_attn_fwd_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_2kernel_strided_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
        dkv_variant: i32,
        dq_variant: i32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_strided_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
    ) -> i32;
    fn tsuki_flash_attn_bwd_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_b128_strided_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
    ) -> i32;
    fn tsuki_flash_attn_bwd_b128_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
        variant: i32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_1kernel_strided_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
    ) -> i32;
    fn tsuki_flash_attn_bwd_1kernel_bf16_d128(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_autotune_query(
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        out_cached: *mut i32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_autotune_select_strided(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
        verbose: i32,
        out_mode: *mut i32,
    ) -> i32;
    fn tsuki_flash_attn_bwd_autotune_select(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        verbose: i32,
        out_mode: *mut i32,
    ) -> i32;
}

static INIT_LOCK: Mutex<()> = Mutex::new(());
static PROFILE_ENABLED: AtomicBool = AtomicBool::new(false);

pub const PROFILE_NUM_CATS: usize = 12;

#[repr(i32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ProfileCat {
    BaseGemm = 0,
    LoraGemm = 1,
    LoraCast = 2,
    Fa2Fwd = 3,
    Fa2Bwd = 4,
    LayerNormAdaln = 5,
    QkNormRope = 6,
    Gelu = 7,
    GatedElem = 8,
    D2dCopy = 9,
    AdalnMod = 10,
    Other = 11,
}

impl ProfileCat {
    pub const ALL: [ProfileCat; PROFILE_NUM_CATS] = [
        Self::BaseGemm,
        Self::LoraGemm,
        Self::LoraCast,
        Self::Fa2Fwd,
        Self::Fa2Bwd,
        Self::LayerNormAdaln,
        Self::QkNormRope,
        Self::Gelu,
        Self::GatedElem,
        Self::D2dCopy,
        Self::AdalnMod,
        Self::Other,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::BaseGemm => "BaseGemm",
            Self::LoraGemm => "LoraGemm",
            Self::LoraCast => "LoraCast",
            Self::Fa2Fwd => "Fa2Fwd",
            Self::Fa2Bwd => "Fa2Bwd",
            Self::LayerNormAdaln => "LayerNormAdaln",
            Self::QkNormRope => "QkNormRope",
            Self::Gelu => "Gelu",
            Self::GatedElem => "GatedElem",
            Self::D2dCopy => "D2dCopy",
            Self::AdalnMod => "AdalnMod",
            Self::Other => "Other",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ProfileStats {
    pub totals_ms: [f64; PROFILE_NUM_CATS],
    pub counts: [u64; PROFILE_NUM_CATS],
    pub passes: u64,
    pub dropped_spans: u64,
}

impl ProfileStats {
    pub fn total_ms(&self) -> f64 {
        self.totals_ms.iter().sum()
    }

    pub fn format_summary(&self, label: &str) -> String {
        let total = self.total_ms();
        let passes = self.passes.max(1) as f64;
        let mut out = format!(
            "[profile:{label}] passes={} total_gpu_ms={total:.2} ms/pass={:.2} dropped={}\n",
            self.passes,
            total / passes,
            self.dropped_spans
        );
        let mut rows: Vec<(ProfileCat, f64, u64)> = ProfileCat::ALL
            .iter()
            .copied()
            .map(|c| {
                let idx = c as usize;
                (c, self.totals_ms[idx], self.counts[idx])
            })
            .filter(|(_, ms, cnt)| *ms > 0.0 || *cnt > 0)
            .collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (cat, ms, cnt) in rows {
            let pct = if total > 0.0 { 100.0 * ms / total } else { 0.0 };
            let ms_per_pass = ms / passes;
            let calls_per_pass = (cnt as f64) / passes;
            out.push_str(&format!(
                "  {:<15} {:8.2} ms/pass ({:5.1}%)  total={:9.2} ms  calls/pass={:6.1}\n",
                cat.name(),
                ms_per_pass,
                pct,
                ms,
                calls_per_pass
            ));
        }
        out
    }
}

/// Zero-overhead RAII CUDA Event span guard when `TSUKI_PROFILE` / `--profile` is disabled.
pub struct ProfileScope {
    active: bool,
}

impl ProfileScope {
    #[inline]
    pub fn enter(cat: ProfileCat) -> Self {
        if !PROFILE_ENABLED.load(Ordering::Acquire) {
            return Self { active: false };
        }
        let rc = unsafe { tsuki_profile_begin(cat as i32) };
        Self { active: rc == 0 }
    }
}

impl Drop for ProfileScope {
    #[inline]
    fn drop(&mut self) {
        if self.active {
            unsafe {
                let _ = tsuki_profile_end();
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device_id: i32,
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub has_bf16: bool,
    pub has_fp8_tc: bool,
    pub multi_processor_count: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
}

pub(crate) fn last_error_message() -> String {
    unsafe {
        let ptr = tsuki_cuda_last_error_str();
        if ptr.is_null() {
            "unknown CUDA error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

pub(crate) fn check_rc(rc: i32, ctx: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{ctx} failed (rc={rc}): {}", last_error_message()))
    }
}

pub struct CudaDevice {
    info: DeviceInfo,
    _not_send_sync: PhantomData<*mut ()>,
}

impl CudaDevice {
    pub fn init(device_id: i32) -> Result<Self, String> {
        let _guard = INIT_LOCK.lock().map_err(|_| "CUDA init mutex poisoned")?;
        let mut raw = RawDeviceInfo::default();
        let rc = unsafe { tsuki_cuda_init(device_id, &mut raw) };
        check_rc(rc, "tsuki_cuda_init")?;
        PROFILE_ENABLED.store(unsafe { tsuki_profile_is_enabled() != 0 }, Ordering::Release);
        let name = unsafe {
            CStr::from_ptr(raw.name.as_ptr())
                .to_string_lossy()
                .trim()
                .to_string()
        };
        Ok(Self {
            info: DeviceInfo {
                device_id: raw.device_id,
                name,
                sm_major: raw.sm_major,
                sm_minor: raw.sm_minor,
                has_bf16: raw.has_bf16 != 0,
                has_fp8_tc: raw.has_fp8_tc != 0,
                multi_processor_count: raw.multi_processor_count,
                total_vram_bytes: raw.total_vram_bytes,
                free_vram_bytes: raw.free_vram_bytes,
            },
            _not_send_sync: PhantomData,
        })
    }

    pub fn set_debug_sync(&self, enabled: bool) {
        unsafe { tsuki_cuda_set_debug_sync(if enabled { 1 } else { 0 }) };
    }

    pub fn profile_set_enabled(&self, enabled: bool) -> Result<(), String> {
        let _guard = INIT_LOCK.lock().map_err(|_| "CUDA init mutex poisoned")?;
        let rc = unsafe { tsuki_profile_set_enabled(if enabled { 1 } else { 0 }) };
        check_rc(rc, "tsuki_profile_set_enabled")?;
        PROFILE_ENABLED.store(enabled, Ordering::Release);
        Ok(())
    }

    pub fn profile_is_enabled(&self) -> bool {
        PROFILE_ENABLED.load(Ordering::Acquire)
    }

    pub fn profile_reset(&self) {
        unsafe { tsuki_profile_reset() };
    }

    pub fn profile_flush_pass(&self) -> Result<(), String> {
        if !self.profile_is_enabled() {
            return Ok(());
        }
        let rc = unsafe { tsuki_profile_flush_pass() };
        check_rc(rc, "tsuki_profile_flush_pass")
    }

    pub fn profile_stats(&self) -> Result<ProfileStats, String> {
        let mut stats = ProfileStats::default();
        let rc = unsafe {
            tsuki_profile_get_stats(
                stats.totals_ms.as_mut_ptr(),
                stats.counts.as_mut_ptr(),
                &mut stats.passes,
                &mut stats.dropped_spans,
            )
        };
        check_rc(rc, "tsuki_profile_get_stats")?;
        Ok(stats)
    }

    /// Shuts down cuBLAS/cuBLASLt handles. Must be called on the CUDA owner thread after all GPU resources drop.
    pub fn shutdown() -> Result<(), String> {
        let _guard = INIT_LOCK.lock().map_err(|_| "CUDA init mutex poisoned")?;
        unsafe { tsuki_cuda_shutdown() };
        Ok(())
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn mem_info(&self) -> Result<(u64, u64), String> {
        Self::mem_info_current()
    }

    pub(crate) fn mem_info_current() -> Result<(u64, u64), String> {
        let mut free_b = 0u64;
        let mut total_b = 0u64;
        let rc = unsafe { tsuki_cuda_mem_info(&mut free_b, &mut total_b) };
        check_rc(rc, "tsuki_cuda_mem_info")?;
        Ok((free_b, total_b))
    }

    pub fn sync(&self) -> Result<(), String> {
        let rc = unsafe { tsuki_cuda_sync() };
        check_rc(rc, "tsuki_cuda_sync")
    }

    /// Row-major `C[m, n] = alpha * op(A) @ op(B) + beta * C[m, n]` in BF16 (FP32 accumulation).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_raw(
        &self,
        m: i32,
        n: i32,
        k: i32,
        a: *const u16,
        trans_a: bool,
        b: *const u16,
        trans_b: bool,
        c: *mut u16,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gemm_bf16(
            m,
            n,
            k,
            a,
            if trans_a { 1 } else { 0 },
            b,
            if trans_b { 1 } else { 0 },
            c,
            alpha,
            beta,
        );
        check_rc(rc, "tsuki_gemm_bf16")
    }

    /// Row-major strided `C[m, n] = alpha * op(A) @ op(B) + beta * C[m, n]` in BF16 (FP32 accumulation).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_strided_raw(
        &self,
        m: i32,
        n: i32,
        k: i32,
        a: *const u16,
        a_ld: i32,
        trans_a: bool,
        b: *const u16,
        b_ld: i32,
        trans_b: bool,
        c: *mut u16,
        c_ld: i32,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gemm_bf16_strided(
            m,
            n,
            k,
            a,
            a_ld,
            if trans_a { 1 } else { 0 },
            b,
            b_ld,
            if trans_b { 1 } else { 0 },
            c,
            c_ld,
            alpha,
            beta,
        );
        check_rc(rc, "tsuki_gemm_bf16_strided")
    }

    pub unsafe fn f32_to_bf16_raw(&self, src: *const f32, dst: *mut u16, n: usize) -> Result<(), String> {
        let rc = tsuki_f32_to_bf16(src, dst, n as i64);
        check_rc(rc, "tsuki_f32_to_bf16")
    }

    pub unsafe fn bf16_to_f32_raw(&self, src: *const u16, dst: *mut f32, n: usize) -> Result<(), String> {
        let rc = tsuki_bf16_to_f32(src, dst, n as i64);
        check_rc(rc, "tsuki_bf16_to_f32")
    }

    pub unsafe fn embedding_lookup_bf16_raw(
        &self,
        table: *const u16,
        ids: *const i32,
        out: *mut u16,
        seq_len: i32,
        dim: i32,
    ) -> Result<(), String> {
        let rc = tsuki_embedding_lookup_bf16(table, ids, out, seq_len, dim);
        check_rc(rc, "tsuki_embedding_lookup_bf16")
    }

    pub unsafe fn rmsnorm_bf16_raw(
        &self,
        x: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_rmsnorm_bf16(x, weight, out, rows, dim, eps);
        check_rc(rc, "tsuki_rmsnorm_bf16")
    }

    pub unsafe fn rope_1d_split_half_bf16_raw(
        &self,
        x: *const u16,
        out: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        theta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_rope_1d_split_half_bf16(x, out, seq_len, n_heads, head_dim, theta);
        check_rc(rc, "tsuki_rope_1d_split_half_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sdpa_bf16_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        mask_k: *const u8,
        lq: i32,
        lk: i32,
        n_heads_q: i32,
        n_heads_kv: i32,
        head_dim: i32,
        causal: bool,
    ) -> Result<(), String> {
        let rc = tsuki_sdpa_bf16(
            q,
            k,
            v,
            out,
            mask_k,
            lq,
            lk,
            n_heads_q,
            n_heads_kv,
            head_dim,
            if causal { 1 } else { 0 },
        );
        check_rc(rc, "tsuki_sdpa_bf16")
    }

    pub unsafe fn swiglu_bf16_raw(
        &self,
        gate: *const u16,
        up: *const u16,
        out: *mut u16,
        n: usize,
    ) -> Result<(), String> {
        let rc = tsuki_swiglu_bf16(gate, up, out, n as i64);
        check_rc(rc, "tsuki_swiglu_bf16")
    }

    pub unsafe fn gelu_bf16_raw(&self, x: *const u16, out: *mut u16, n: usize) -> Result<(), String> {
        let rc = tsuki_gelu_bf16(x, out, n as i64);
        check_rc(rc, "tsuki_gelu_bf16")
    }

    pub unsafe fn add_inplace_bf16_raw(
        &self,
        dst: *mut u16,
        src: *const u16,
        n: usize,
    ) -> Result<(), String> {
        let rc = tsuki_add_inplace_bf16(dst, src, n as i64);
        check_rc(rc, "tsuki_add_inplace_bf16")
    }

    pub unsafe fn add_bias_bf16_raw(
        &self,
        x: *mut u16,
        bias: *const u16,
        rows: i32,
        dim: i32,
    ) -> Result<(), String> {
        let rc = tsuki_add_bias_bf16(x, bias, rows, dim);
        check_rc(rc, "tsuki_add_bias_bf16")
    }

    pub unsafe fn mask_zero_bf16_raw(
        &self,
        x: *mut u16,
        mask: *const u8,
        seq_len: i32,
        dim: i32,
    ) -> Result<(), String> {
        let rc = tsuki_mask_zero_bf16(x, mask, seq_len, dim);
        check_rc(rc, "tsuki_mask_zero_bf16")
    }

    pub unsafe fn vae_rmsnorm_bf16_raw(
        &self,
        x: *const u16,
        gamma: *const u16,
        out: *mut u16,
        rows: i32,
        dim: i32,
        apply_silu: bool,
    ) -> Result<(), String> {
        let rc = tsuki_vae_rmsnorm_bf16(x, gamma, out, rows, dim, if apply_silu { 1 } else { 0 });
        check_rc(rc, "tsuki_vae_rmsnorm_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn im2col_nhwc_bf16_raw(
        &self,
        x: *const u16,
        col: *mut u16,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        h_out: i32,
        w_out: i32,
        y_start: i32,
        y_count: i32,
        stride: i32,
        pad_top: i32,
        pad_left: i32,
    ) -> Result<(), String> {
        let rc = tsuki_im2col_nhwc_bf16(
            x, col, h_in, w_in, c_in, h_out, w_out, y_start, y_count, stride, pad_top, pad_left,
        );
        check_rc(rc, "tsuki_im2col_nhwc_bf16")
    }

    pub unsafe fn split_qkv_bf16_raw(
        &self,
        qkv: *const u16,
        q: *mut u16,
        k: *mut u16,
        v: *mut u16,
        rows: i32,
        dim: i32,
    ) -> Result<(), String> {
        let rc = tsuki_split_qkv_bf16(qkv, q, k, v, rows, dim);
        check_rc(rc, "tsuki_split_qkv_bf16")
    }

    pub unsafe fn softmax_rows_bf16_raw(
        &self,
        x: *mut u16,
        rows: i32,
        cols: i32,
    ) -> Result<(), String> {
        let rc = tsuki_softmax_rows_bf16(x, rows, cols);
        check_rc(rc, "tsuki_softmax_rows_bf16")
    }

    pub unsafe fn wan21_normalize_latent_bf16_raw(
        &self,
        mu_nhwc: *const u16,
        out_nchw: *mut u16,
        h: i32,
        w: i32,
        in_channels: i32,
    ) -> Result<(), String> {
        let rc = tsuki_wan21_normalize_latent_bf16(mu_nhwc, out_nchw, h, w, in_channels);
        check_rc(rc, "tsuki_wan21_normalize_latent_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_strided_batched_bf16_raw(
        &self,
        m: i32,
        n: i32,
        k: i32,
        a: *const u16,
        trans_a: bool,
        stride_a: i64,
        b: *const u16,
        trans_b: bool,
        stride_b: i64,
        c: *mut u16,
        stride_c: i64,
        batch_count: i32,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gemm_strided_batched_bf16(
            m,
            n,
            k,
            a,
            if trans_a { 1 } else { 0 },
            stride_a,
            b,
            if trans_b { 1 } else { 0 },
            stride_b,
            c,
            stride_c,
            batch_count,
            alpha,
            beta,
        );
        check_rc(rc, "tsuki_gemm_strided_batched_bf16")
    }

    pub unsafe fn silu_bf16_raw(&self, x: *const u16, out: *mut u16, n: usize) -> Result<(), String> {
        let rc = tsuki_silu_bf16(x, out, n as i64);
        check_rc(rc, "tsuki_silu_bf16")
    }

    pub unsafe fn dit_patchify_bf16_raw(
        &self,
        latent: *const u16,
        patches: *mut u16,
        t_frames: i32,
        h: i32,
        w: i32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_patchify_bf16(latent, patches, t_frames, h, w);
        check_rc(rc, "tsuki_dit_patchify_bf16")
    }

    pub unsafe fn dit_unpatchify_bf16_raw(
        &self,
        tokens: *const u16,
        out: *mut u16,
        t_frames: i32,
        h: i32,
        w: i32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_unpatchify_bf16(tokens, out, t_frames, h, w);
        check_rc(rc, "tsuki_dit_unpatchify_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn layernorm_adaln_bf16_raw(
        &self,
        x: *const u16,
        mod_ptr: *const u16,
        out: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_layernorm_adaln_bf16(
            x,
            mod_ptr,
            out,
            rows,
            dim,
            tokens_per_frame,
            mod_stride,
            eps,
        );
        check_rc(rc, "tsuki_layernorm_adaln_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gated_residual_add_bf16_raw(
        &self,
        x: *mut u16,
        sub: *const u16,
        mod_ptr: *const u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        gate_offset: i32,
    ) -> Result<(), String> {
        let rc = tsuki_gated_residual_add_bf16(
            x,
            sub,
            mod_ptr,
            rows,
            dim,
            tokens_per_frame,
            mod_stride,
            gate_offset,
        );
        check_rc(rc, "tsuki_gated_residual_add_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gated_residual_add_out_bf16_raw(
        &self,
        x_in: *const u16,
        sub: *const u16,
        mod_ptr: *const u16,
        x_out: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        gate_offset: i32,
    ) -> Result<(), String> {
        let rc = tsuki_gated_residual_add_out_bf16(
            x_in,
            sub,
            mod_ptr,
            x_out,
            rows,
            dim,
            tokens_per_frame,
            mod_stride,
            gate_offset,
        );
        check_rc(rc, "tsuki_gated_residual_add_out_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gated_residual_add_layernorm_adaln_bf16_raw(
        &self,
        x_in: *const u16,
        sub: *const u16,
        mod_gate: *const u16,
        mod_ln: *const u16,
        x_out: *mut u16,
        norm_out: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_gate_stride: i32,
        gate_offset: i32,
        mod_ln_stride: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gated_residual_add_layernorm_adaln_bf16(
            x_in,
            sub,
            mod_gate,
            mod_ln,
            x_out,
            norm_out,
            rows,
            dim,
            tokens_per_frame,
            mod_gate_stride,
            gate_offset,
            mod_ln_stride,
            eps,
        );
        check_rc(rc, "tsuki_gated_residual_add_layernorm_adaln_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_qk_norm_rope3d_lhd_bf16_raw(
        &self,
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        out_lhd: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_lhd_bf16(
            x_lhd,
            norm_weight,
            rope_cos,
            rope_sin,
            out_lhd,
            seq_len,
            n_heads,
            head_dim,
            eps,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_lhd_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_qk_norm_rope3d_qk_lhd_strided_bf16_raw(
        &self,
        q_lhd: *const u16,
        q_norm_weight: *const u16,
        q_out_lhd: *mut u16,
        k_lhd: *const u16,
        k_norm_weight: *const u16,
        k_out_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
        in_row_stride: i64,
        out_row_stride: i64,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16(
            q_lhd,
            q_norm_weight,
            q_out_lhd,
            k_lhd,
            k_norm_weight,
            k_out_lhd,
            rope_cos,
            rope_sin,
            seq_len,
            n_heads,
            head_dim,
            eps,
            in_row_stride,
            out_row_stride,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_qk_norm_rope3d_qk_lhd_bf16_raw(
        &self,
        q_lhd: *const u16,
        q_norm_weight: *const u16,
        q_out_lhd: *mut u16,
        k_lhd: *const u16,
        k_norm_weight: *const u16,
        k_out_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_qk_lhd_bf16(
            q_lhd,
            q_norm_weight,
            q_out_lhd,
            k_lhd,
            k_norm_weight,
            k_out_lhd,
            rope_cos,
            rope_sin,
            seq_len,
            n_heads,
            head_dim,
            eps,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_qk_lhd_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_qk_norm_rope3d_transpose_bf16_raw(
        &self,
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        out_hld: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_transpose_bf16(
            x_lhd,
            norm_weight,
            rope_cos,
            rope_sin,
            out_hld,
            seq_len,
            n_heads,
            head_dim,
            eps,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_transpose_bf16")
    }

    pub unsafe fn transpose_lhd_to_hld_bf16_raw(
        &self,
        src: *const u16,
        dst: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    ) -> Result<(), String> {
        let rc = tsuki_transpose_lhd_to_hld_bf16(src, dst, seq_len, n_heads, head_dim);
        check_rc(rc, "tsuki_transpose_lhd_to_hld_bf16")
    }

    pub unsafe fn transpose_hld_to_lhd_bf16_raw(
        &self,
        src: *const u16,
        dst: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
    ) -> Result<(), String> {
        let rc = tsuki_transpose_hld_to_lhd_bf16(src, dst, seq_len, n_heads, head_dim);
        check_rc(rc, "tsuki_transpose_hld_to_lhd_bf16")
    }

    pub unsafe fn gemm_f32_raw(
        &self,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gemm_f32(
            a,
            b,
            c,
            m,
            n,
            k,
            if trans_a { 1 } else { 0 },
            if trans_b { 1 } else { 0 },
            alpha,
            beta,
        );
        check_rc(rc, "tsuki_gemm_f32")
    }

    pub unsafe fn gemm_bf16_f32out_raw(
        &self,
        a: *const u16,
        b: *const u16,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gemm_bf16_f32out(
            a,
            b,
            c,
            m,
            n,
            k,
            if trans_a { 1 } else { 0 },
            if trans_b { 1 } else { 0 },
            alpha,
            beta,
        );
        check_rc(rc, "tsuki_gemm_bf16_f32out")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_f32out_strided_raw(
        &self,
        a: *const u16,
        a_ld: i32,
        b: *const u16,
        b_ld: i32,
        c: *mut f32,
        c_ld: i32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gemm_bf16_f32out_strided(
            a,
            a_ld,
            b,
            b_ld,
            c,
            c_ld,
            m,
            n,
            k,
            if trans_a { 1 } else { 0 },
            if trans_b { 1 } else { 0 },
            alpha,
            beta,
        );
        check_rc(rc, "tsuki_gemm_bf16_f32out_strided")
    }

    /// Computes `grad_up += grad_scale * dy^T @ h` (FP32) and `dh = dy @ up` (BF16) in 1 fused pass for `rank == 32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_bwd_grad_up_and_dh_bf16_r32_strided_raw(
        &self,
        dy: *const u16,
        dy_ld: i64,
        h: *const u16,
        h_ld: i64,
        up: *const u16,
        grad_up: *mut f32,
        dh: *mut u16,
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided(
            dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, grad_scale,
        );
        check_rc(rc, "tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided")
    }

    /// Computes `grad_up += grad_scale * dy^T @ h` (FP32) and `dh = dy @ up` (BF16) for `rank == 32` using a 2D `split_n` grid.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided_raw(
        &self,
        dy: *const u16,
        dy_ld: i64,
        h: *const u16,
        h_ld: i64,
        up: *const u16,
        grad_up: *mut f32,
        dh: *mut u16,
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        split_n: i32,
    ) -> Result<(), String> {
        let rc = tsuki_lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided(
            dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, grad_scale, split_n,
        );
        check_rc(rc, "tsuki_lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided")
    }

    /// Queries cached LoRA backward autotune decision (`Some(-1)` = cuBLAS, `Some(split_n >= 1)` = fused split-N, `None` = uncached).
    pub fn lora_bwd_autotune_query(
        &self,
        rows: i32,
        out_dim: i32,
    ) -> Result<Option<i32>, String> {
        let mut cached: i32 = 0;
        let rc = unsafe { tsuki_lora_bwd_autotune_query(rows, out_dim, &mut cached) };
        check_rc(rc, "tsuki_lora_bwd_autotune_query")?;
        Ok(if cached == 0 { None } else { Some(cached) })
    }

    /// Benchmarks cuBLAS 2-GEMM vs fused split-N candidates for `(rows, out_dim)` and returns `-1` (cuBLAS) or `split_n >= 1`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_bwd_autotune_select_strided(
        &self,
        dy: *const u16,
        dy_ld: i64,
        h: *const u16,
        h_ld: i64,
        up: *const u16,
        dh: *mut u16,
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        verbose: bool,
    ) -> Result<i32, String> {
        let mut mode: i32 = -1;
        let rc = tsuki_lora_bwd_autotune_select_strided(
            dy,
            dy_ld,
            h,
            h_ld,
            up,
            dh,
            dh_ld,
            rows,
            out_dim,
            grad_scale,
            if verbose { 1 } else { 0 },
            &mut mode,
        );
        check_rc(rc, "tsuki_lora_bwd_autotune_select_strided")?;
        Ok(mode)
    }

    /// Launches grouped 1-pass `grad_up += grad_scale * dy^T @ h` and `dh = dy @ up` across `group_count` (`1..=3`) projections in a single kernel.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw(
        &self,
        dy_ptrs: &[*const u16],
        dy_ld: i64,
        h_ptrs: &[*const u16],
        h_ld: i64,
        up_ptrs: &[*const u16],
        grad_up_ptrs: &[*mut f32],
        dh_ptrs: &[*mut u16],
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        split_n: i32,
    ) -> Result<(), String> {
        let g = dy_ptrs.len();
        if g == 0
            || g > 3
            || h_ptrs.len() != g
            || up_ptrs.len() != g
            || grad_up_ptrs.len() != g
            || dh_ptrs.len() != g
        {
            return Err("lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided_raw: mismatched or unsupported group count".to_string());
        }
        let rc = tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided(
            dy_ptrs.as_ptr(),
            dy_ld,
            h_ptrs.as_ptr(),
            h_ld,
            up_ptrs.as_ptr(),
            grad_up_ptrs.as_ptr(),
            dh_ptrs.as_ptr(),
            dh_ld,
            g as i32,
            rows,
            out_dim,
            grad_scale,
            split_n,
        );
        check_rc(rc, "tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided")
    }

    pub fn lora_bwd_group_autotune_query(
        &self,
        group_count: i32,
        rows: i32,
        out_dim: i32,
    ) -> Result<Option<i32>, String> {
        let mut cached: i32 = 0;
        let rc = unsafe { tsuki_lora_bwd_group_autotune_query(group_count, rows, out_dim, &mut cached) };
        check_rc(rc, "tsuki_lora_bwd_group_autotune_query")?;
        Ok(if cached == 0 { None } else { Some(cached) })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lora_bwd_group_autotune_select_strided(
        &self,
        dy_ptrs: &[*const u16],
        dy_ld: i64,
        h_ptrs: &[*const u16],
        h_ld: i64,
        up_ptrs: &[*const u16],
        dh_ptrs: &[*mut u16],
        dh_ld: i64,
        rows: i32,
        out_dim: i32,
        grad_scale: f32,
        verbose: bool,
    ) -> Result<i32, String> {
        let g = dy_ptrs.len();
        if g == 0 || g > 3 || h_ptrs.len() != g || up_ptrs.len() != g || dh_ptrs.len() != g {
            return Err("lora_bwd_group_autotune_select_strided: mismatched or unsupported group count".to_string());
        }
        let mut mode: i32 = -1;
        let rc = tsuki_lora_bwd_group_autotune_select_strided(
            dy_ptrs.as_ptr(),
            dy_ld,
            h_ptrs.as_ptr(),
            h_ld,
            up_ptrs.as_ptr(),
            dh_ptrs.as_ptr(),
            dh_ld,
            g as i32,
            rows,
            out_dim,
            grad_scale,
            if verbose { 1 } else { 0 },
            &mut mode,
        );
        check_rc(rc, "tsuki_lora_bwd_group_autotune_select_strided")?;
        Ok(mode)
    }

    pub unsafe fn gemm_strided_batched_bf16_f32out_raw(
        &self,
        a: *const u16,
        b: *const u16,
        c: *mut f32,
        m: i32,
        n: i32,
        k: i32,
        trans_a: bool,
        trans_b: bool,
        stride_a: i64,
        stride_b: i64,
        stride_c: i64,
        batch_count: i32,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        let rc = tsuki_gemm_strided_batched_bf16_f32out(
            a,
            b,
            c,
            m,
            n,
            k,
            if trans_a { 1 } else { 0 },
            if trans_b { 1 } else { 0 },
            stride_a,
            stride_b,
            stride_c,
            batch_count,
            alpha,
            beta,
        );
        check_rc(rc, "tsuki_gemm_strided_batched_bf16_f32out")
    }

    pub unsafe fn add_f32_to_bf16_raw(
        &self,
        src: *const f32,
        dst: *mut u16,
        scale: f32,
        n: i64,
    ) -> Result<(), String> {
        let rc = tsuki_add_f32_to_bf16(src, dst, scale, n);
        check_rc(rc, "tsuki_add_f32_to_bf16")
    }

    pub unsafe fn scale_f32_raw(&self, buf: *mut f32, scale: f32, n: i64) -> Result<(), String> {
        let rc = tsuki_scale_f32(buf, scale, n);
        check_rc(rc, "tsuki_scale_f32")
    }

    pub unsafe fn add_split_f32_2way_raw(
        &self,
        src: *const f32,
        dst0: *mut f32,
        dst1: *mut f32,
        n_each: i64,
    ) -> Result<(), String> {
        let rc = tsuki_add_split_f32_2way(src, dst0, dst1, n_each);
        check_rc(rc, "tsuki_add_split_f32_2way")
    }

    pub unsafe fn add_split_f32_3way_raw(
        &self,
        src: *const f32,
        dst0: *mut f32,
        dst1: *mut f32,
        dst2: *mut f32,
        n_each: i64,
    ) -> Result<(), String> {
        let rc = tsuki_add_split_f32_3way(src, dst0, dst1, dst2, n_each);
        check_rc(rc, "tsuki_add_split_f32_3way")
    }

    pub unsafe fn mse_loss_bwd_bf16_raw(
        &self,
        pred: *const u16,
        target: *const f32,
        grad_pred: *mut u16,
        partial_buf: *mut f32,
        partial_cap: i32,
        loss_out: *mut f32,
        n: i64,
    ) -> Result<(), String> {
        let rc = tsuki_mse_loss_bwd_bf16(pred, target, grad_pred, partial_buf, partial_cap, loss_out, n);
        check_rc(rc, "tsuki_mse_loss_bwd_bf16")
    }

    pub unsafe fn dit_unpatchify_bwd_bf16_raw(
        &self,
        d_out: *const u16,
        d_tokens: *mut u16,
        t_frames: i32,
        h: i32,
        w: i32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_unpatchify_bwd_bf16(d_out, d_tokens, t_frames, h, w);
        check_rc(rc, "tsuki_dit_unpatchify_bwd_bf16")
    }

    pub unsafe fn layernorm_adaln_bwd_bf16_raw(
        &self,
        d_out: *const u16,
        x: *const u16,
        mod_ptr: *const u16,
        d_x: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        eps: f32,
        accum: bool,
    ) -> Result<(), String> {
        let rc = tsuki_layernorm_adaln_bwd_bf16(
            d_out,
            x,
            mod_ptr,
            d_x,
            rows,
            dim,
            tokens_per_frame,
            mod_stride,
            eps,
            if accum { 1 } else { 0 },
        );
        check_rc(rc, "tsuki_layernorm_adaln_bwd_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn layernorm_adaln_bwd_gated_mul_bf16_raw(
        &self,
        d_out: *const u16,
        x: *const u16,
        mod_ln: *const u16,
        mod_gate: *const u16,
        d_x: *mut u16,
        d_sub_next: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_ln_stride: i32,
        mod_gate_stride: i32,
        gate_offset: i32,
        eps: f32,
        accum: bool,
    ) -> Result<(), String> {
        let rc = tsuki_layernorm_adaln_bwd_gated_mul_bf16(
            d_out,
            x,
            mod_ln,
            mod_gate,
            d_x,
            d_sub_next,
            rows,
            dim,
            tokens_per_frame,
            mod_ln_stride,
            mod_gate_stride,
            gate_offset,
            eps,
            if accum { 1 } else { 0 },
        );
        check_rc(rc, "tsuki_layernorm_adaln_bwd_gated_mul_bf16")
    }

    pub unsafe fn gated_mul_bf16_raw(
        &self,
        dx: *const u16,
        mod_ptr: *const u16,
        d_sub: *mut u16,
        rows: i32,
        dim: i32,
        tokens_per_frame: i32,
        mod_stride: i32,
        gate_offset: i32,
    ) -> Result<(), String> {
        let rc = tsuki_gated_mul_bf16(dx, mod_ptr, d_sub, rows, dim, tokens_per_frame, mod_stride, gate_offset);
        check_rc(rc, "tsuki_gated_mul_bf16")
    }

    pub unsafe fn gelu_bwd_bf16_raw(
        &self,
        d_out: *const u16,
        x: *const u16,
        d_x: *mut u16,
        n: i64,
    ) -> Result<(), String> {
        let rc = tsuki_gelu_bwd_bf16(d_out, x, d_x, n);
        check_rc(rc, "tsuki_gelu_bwd_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_qk_norm_rope3d_lhd_bwd_bf16_raw(
        &self,
        d_out_lhd: *const u16,
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        d_x_lhd: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16(
            d_out_lhd,
            x_lhd,
            norm_weight,
            rope_cos,
            rope_sin,
            d_x_lhd,
            seq_len,
            n_heads,
            head_dim,
            eps,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16_raw(
        &self,
        d_out_q_lhd: *const u16,
        x_q_lhd: *const u16,
        q_norm_weight: *const u16,
        d_x_q_lhd: *mut u16,
        d_out_k_lhd: *const u16,
        x_k_lhd: *const u16,
        k_norm_weight: *const u16,
        d_x_k_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
        dout_row_stride: i64,
        x_row_stride: i64,
        dx_row_stride: i64,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16(
            d_out_q_lhd,
            x_q_lhd,
            q_norm_weight,
            d_x_q_lhd,
            d_out_k_lhd,
            x_k_lhd,
            k_norm_weight,
            d_x_k_lhd,
            rope_cos,
            rope_sin,
            seq_len,
            n_heads,
            head_dim,
            eps,
            dout_row_stride,
            x_row_stride,
            dx_row_stride,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dit_qk_norm_rope3d_qk_lhd_bwd_bf16_raw(
        &self,
        d_out_q_lhd: *const u16,
        x_q_lhd: *const u16,
        q_norm_weight: *const u16,
        d_x_q_lhd: *mut u16,
        d_out_k_lhd: *const u16,
        x_k_lhd: *const u16,
        k_norm_weight: *const u16,
        d_x_k_lhd: *mut u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_bf16(
            d_out_q_lhd,
            x_q_lhd,
            q_norm_weight,
            d_x_q_lhd,
            d_out_k_lhd,
            x_k_lhd,
            k_norm_weight,
            d_x_k_lhd,
            rope_cos,
            rope_sin,
            seq_len,
            n_heads,
            head_dim,
            eps,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_bf16")
    }

    pub unsafe fn dit_qk_norm_rope3d_transpose_bwd_bf16_raw(
        &self,
        d_out_hld: *const u16,
        x_lhd: *const u16,
        norm_weight: *const u16,
        rope_cos: *const f32,
        rope_sin: *const f32,
        d_x_lhd: *mut u16,
        seq_len: i32,
        n_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<(), String> {
        let rc = tsuki_dit_qk_norm_rope3d_transpose_bwd_bf16(
            d_out_hld,
            x_lhd,
            norm_weight,
            rope_cos,
            rope_sin,
            d_x_lhd,
            seq_len,
            n_heads,
            head_dim,
            eps,
        );
        check_rc(rc, "tsuki_dit_qk_norm_rope3d_transpose_bwd_bf16")
    }

    pub unsafe fn sdpa_bwd_row_dot_bf16_raw(
        &self,
        out_hld: *const u16,
        d_out_hld: *const u16,
        d_dot_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        q_offset: i32,
        q_rows: i32,
        head_dim: i32,
    ) -> Result<(), String> {
        let rc = tsuki_sdpa_bwd_row_dot_bf16(
            out_hld, d_out_hld, d_dot_out, n_heads, seq_q, q_offset, q_rows, head_dim,
        );
        check_rc(rc, "tsuki_sdpa_bwd_row_dot_bf16")
    }

    pub unsafe fn sdpa_bwd_ds_bf16_raw(
        &self,
        p_bf16: *const u16,
        dp_f32: *const f32,
        d_dot_f32: *const f32,
        ds_bf16: *mut u16,
        n_heads: i32,
        q_rows: i32,
        k_len: i32,
        scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_sdpa_bwd_ds_bf16(p_bf16, dp_f32, d_dot_f32, ds_bf16, n_heads, q_rows, k_len, scale);
        check_rc(rc, "tsuki_sdpa_bwd_ds_bf16")
    }

    pub unsafe fn sum_sq_f32_partial_raw(
        &self,
        x: *const f32,
        partial_out: *mut f32,
        n: i64,
        partial_cap: i32,
    ) -> Result<usize, String> {
        let mut out_blocks: i32 = 0;
        let rc = tsuki_sum_sq_f32_partial(x, partial_out, n, partial_cap, &mut out_blocks);
        check_rc(rc, "tsuki_sum_sq_f32_partial")?;
        Ok(out_blocks.max(0) as usize)
    }

    pub unsafe fn gather_rows_bf16_to_f32_raw(
        &self,
        src: *const u16,
        dst: *mut f32,
        n_src_rows: i64,
        n_dst_rows: i64,
        cols: i64,
    ) -> Result<(), String> {
        let rc = tsuki_gather_rows_bf16_to_f32(src, dst, n_src_rows, n_dst_rows, cols);
        check_rc(rc, "tsuki_gather_rows_bf16_to_f32")
    }

    pub unsafe fn fill_gaussian_sketch_f32_raw(
        &self,
        out: *mut f32,
        n: i64,
        seed: u64,
        scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_fill_gaussian_sketch_f32(out, n, seed, scale);
        check_rc(rc, "tsuki_fill_gaussian_sketch_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn adamw_step_f32_raw(
        &self,
        w: *mut f32,
        g: *const f32,
        m: *mut f32,
        v: *mut f32,
        n: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
    ) -> Result<(), String> {
        let rc = tsuki_adamw_step_f32(w, g, m, v, n, lr, beta1, beta2, eps, wd, bc1, bc2);
        check_rc(rc, "tsuki_adamw_step_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn adamw_step_fused_f32_raw(
        &self,
        w: *mut f32,
        w_bf16: *mut u16,
        g: *const f32,
        m: *mut f32,
        v: *mut f32,
        n: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
        grad_clip_scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_adamw_step_fused_f32(
            w, w_bf16, g, m, v, n, lr, beta1, beta2, eps, wd, bc1, bc2, grad_clip_scale,
        );
        check_rc(rc, "tsuki_adamw_step_fused_f32")
    }

    pub unsafe fn muon_momentum_f32_raw(
        &self,
        g: *const f32,
        mom: *mut f32,
        u_out: *mut f32,
        n: i64,
        momentum: f64,
        nesterov: bool,
    ) -> Result<(), String> {
        let rc = tsuki_muon_momentum_f32(g, mom, u_out, n, momentum, if nesterov { 1 } else { 0 });
        check_rc(rc, "tsuki_muon_momentum_f32")
    }

    pub unsafe fn normuon_mean_sq_f32_raw(
        &self,
        u: *const f32,
        v_mean: *mut f32,
        rows: i32,
        cols: i32,
        use_row: bool,
    ) -> Result<(), String> {
        let rc = tsuki_normuon_mean_sq_f32(u, v_mean, rows, cols, if use_row { 1 } else { 0 });
        check_rc(rc, "tsuki_normuon_mean_sq_f32")
    }

    pub unsafe fn scale_axis_f32_raw(
        &self,
        u: *mut f32,
        scales: *const f32,
        rows: i32,
        cols: i32,
        use_row: bool,
    ) -> Result<(), String> {
        let rc = tsuki_scale_axis_f32(u, scales, rows, cols, if use_row { 1 } else { 0 });
        check_rc(rc, "tsuki_scale_axis_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn muon_apply_update_f32_raw(
        &self,
        w: *mut f32,
        ortho: *const f32,
        n: i64,
        eff_lr: f64,
        scale: f64,
        wd: f64,
        cautious_wd: bool,
    ) -> Result<(), String> {
        let rc = tsuki_muon_apply_update_f32(
            w,
            ortho,
            n,
            eff_lr,
            scale,
            wd,
            if cautious_wd { 1 } else { 0 },
        );
        check_rc(rc, "tsuki_muon_apply_update_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn normuon_ema_scale_f32_raw(
        &self,
        v_mean: *const f32,
        v_state: *mut f32,
        scales_out: *mut f32,
        applied_flag_out: *mut i32,
        expected_v: i32,
        beta2: f64,
        eps: f64,
    ) -> Result<(), String> {
        let rc = tsuki_normuon_ema_scale_f32(
            v_mean,
            v_state,
            scales_out,
            applied_flag_out,
            expected_v,
            beta2,
            eps,
        );
        check_rc(rc, "tsuki_normuon_ema_scale_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn renorm_frob_from_partials_f32_raw(
        &self,
        buf: *mut f32,
        partials: *const f32,
        num_partials: i32,
        n: i64,
        target_norm: f64,
        eps: f64,
        apply_flag: *const i32,
    ) -> Result<(), String> {
        let rc = tsuki_renorm_frob_from_partials_f32(
            buf,
            partials,
            num_partials,
            n,
            target_norm,
            eps,
            apply_flag,
        );
        check_rc(rc, "tsuki_renorm_frob_from_partials_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_fwd_variant_strided_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
        variant: i32,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_fwd_variant_strided_bf16_d128(
            q,
            k,
            v,
            out,
            lse_out,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            q_row_stride,
            k_row_stride,
            v_row_stride,
            variant,
        );
        check_rc(rc, "tsuki_flash_attn_fwd_variant_strided_bf16_d128")
    }

    pub const FA_CAP_BWD_2K_B128: u32 = 1;
    pub const FA_CAP_BWD_2K_B32Q64: u32 = 2;
    pub const FA_CAP_FWD_B128: u32 = 4;
    pub const FA_CAP_BWD_1K_B128Q32: u32 = 8;

    pub fn flash_attn_capability_flags(&self) -> Result<u32, String> {
        let mut flags: i32 = 0;
        let rc = unsafe { tsuki_flash_attn_capability_flags(&mut flags) };
        check_rc(rc, "tsuki_flash_attn_capability_flags")?;
        Ok(flags as u32)
    }

    pub fn flash_attn_fwd_autotune_query(
        &self,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
    ) -> Result<Option<u8>, String> {
        let mut cached: i32 = 0;
        let rc = unsafe { tsuki_flash_attn_fwd_autotune_query(n_heads, seq_q, seq_kv, &mut cached) };
        check_rc(rc, "tsuki_flash_attn_fwd_autotune_query")?;
        Ok(match cached {
            1..=2 => Some(cached as u8),
            _ => None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_fwd_autotune_select_strided(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
        verbose: bool,
    ) -> Result<u8, String> {
        let mut mode: i32 = 1;
        let rc = tsuki_flash_attn_fwd_autotune_select_strided(
            q,
            k,
            v,
            out,
            lse_out,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            q_row_stride,
            k_row_stride,
            v_row_stride,
            if verbose { 1 } else { 0 },
            &mut mode,
        );
        check_rc(rc, "tsuki_flash_attn_fwd_autotune_select_strided")?;
        Ok(mode as u8)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_fwd_strided_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        q_row_stride: i64,
        k_row_stride: i64,
        v_row_stride: i64,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_fwd_strided_bf16_d128(
            q,
            k,
            v,
            out,
            lse_out,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            q_row_stride,
            k_row_stride,
            v_row_stride,
        );
        check_rc(rc, "tsuki_flash_attn_fwd_strided_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_fwd_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *mut u16,
        lse_out: *mut f32,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_fwd_bf16_d128(q, k, v, out, lse_out, n_heads, seq_q, seq_kv, scale);
        check_rc(rc, "tsuki_flash_attn_fwd_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_2kernel_strided_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
        dkv_variant: i32,
        dq_variant: i32,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_2kernel_strided_bf16_d128(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            v_row_stride,
            dq_row_stride,
            dk_row_stride,
            dv_row_stride,
            dkv_variant,
            dq_variant,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_2kernel_strided_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_2kernel_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        dkv_variant: i32,
        dq_variant: i32,
    ) -> Result<(), String> {
        self.flash_attn_bwd_2kernel_strided_bf16_d128_raw(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            0,
            0,
            0,
            0,
            dkv_variant,
            dq_variant,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_strided_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_strided_bf16_d128(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            v_row_stride,
            dq_row_stride,
            dk_row_stride,
            dv_row_stride,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_strided_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_bf16_d128(
            q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv, n_heads, seq_q, seq_kv, scale,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_b128_strided_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_b128_strided_bf16_d128(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            v_row_stride,
            dq_row_stride,
            dk_row_stride,
            dv_row_stride,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_b128_strided_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_b128_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_b128_bf16_d128(
            q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv, n_heads, seq_q, seq_kv, scale,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_b128_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_1kernel_variant_strided_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
        variant: i32,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq_accum_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            v_row_stride,
            dq_row_stride,
            dk_row_stride,
            dv_row_stride,
            variant,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_1kernel_strided_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_1kernel_strided_bf16_d128(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq_accum_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            v_row_stride,
            dq_row_stride,
            dk_row_stride,
            dv_row_stride,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_1kernel_strided_bf16_d128")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_1kernel_bf16_d128_raw(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_flash_attn_bwd_1kernel_bf16_d128(
            q, k, v, out, d_out, lse, d_dot_tmp, dq_accum_tmp, dq, dk, dv, n_heads, seq_q, seq_kv,
            scale,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_1kernel_bf16_d128")
    }

    pub unsafe fn rf_noisy_splitmix64_bf16_f32_raw(
        &self,
        target_inout: *mut f32,
        xt_out: *mut u16,
        n: i64,
        rng_state0: u64,
        sigma: f32,
    ) -> Result<(), String> {
        let rc = tsuki_rf_noisy_splitmix64_bf16_f32(target_inout, xt_out, n, rng_state0, sigma);
        check_rc(rc, "tsuki_rf_noisy_splitmix64_bf16_f32")
    }

    pub unsafe fn zero_f32_batch_raw(
        &self,
        descs: *const TsukiPtrLen,
        count: i32,
        max_len: i64,
    ) -> Result<(), String> {
        let rc = tsuki_zero_f32_batch(descs, count, max_len);
        check_rc(rc, "tsuki_zero_f32_batch")
    }

    pub unsafe fn sum_sq_f32_batch_raw(
        &self,
        descs: *const TsukiPtrLen,
        count: i32,
        out_sq: *mut f64,
    ) -> Result<(), String> {
        let rc = tsuki_sum_sq_f32_batch(descs, count, out_sq);
        check_rc(rc, "tsuki_sum_sq_f32_batch")
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn adamw_step_fused_batch_f32_raw(
        &self,
        descs: *const TsukiAdamwDesc,
        count: i32,
        max_len: i64,
        base_lr: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
        wd: f64,
        bc1: f64,
        bc2: f64,
        grad_clip_scale: f32,
    ) -> Result<(), String> {
        let rc = tsuki_adamw_step_fused_batch_f32(
            descs,
            count,
            max_len,
            base_lr,
            beta1,
            beta2,
            eps,
            wd,
            bc1,
            bc2,
            grad_clip_scale,
        );
        check_rc(rc, "tsuki_adamw_step_fused_batch_f32")
    }

    pub unsafe fn copy_bf16_batch_raw(
        &self,
        descs: *const TsukiCopyDesc,
        count: i32,
        max_len: i64,
    ) -> Result<(), String> {
        let rc = tsuki_copy_bf16_batch(descs, count, max_len);
        check_rc(rc, "tsuki_copy_bf16_batch")
    }

    /// Queries the per-shape FA2 backward autotuner cache:
    /// `None` = uncached, `Some(1 | 8 | 9)` = 1-kernel variants, `Some(2..=7)` = 2-kernel `(dKV, dQ)` pairs.
    pub fn flash_attn_bwd_autotune_query(
        &self,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
    ) -> Result<Option<u8>, String> {
        let mut cached: i32 = 0;
        let rc = unsafe { tsuki_flash_attn_bwd_autotune_query(n_heads, seq_q, seq_kv, &mut cached) };
        check_rc(rc, "tsuki_flash_attn_bwd_autotune_query")?;
        Ok(match cached {
            1..=9 => Some(cached as u8),
            _ => None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_autotune_select_strided(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        v_row_stride: i64,
        dq_row_stride: i64,
        dk_row_stride: i64,
        dv_row_stride: i64,
        verbose: bool,
    ) -> Result<u8, String> {
        let mut mode: i32 = 2;
        let rc = tsuki_flash_attn_bwd_autotune_select_strided(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq_accum_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            v_row_stride,
            dq_row_stride,
            dk_row_stride,
            dv_row_stride,
            if verbose { 1 } else { 0 },
            &mut mode,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_autotune_select_strided")?;
        Ok(mode as u8)
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_attn_bwd_autotune_select(
        &self,
        q: *const u16,
        k: *const u16,
        v: *const u16,
        out: *const u16,
        d_out: *const u16,
        lse: *const f32,
        d_dot_tmp: *mut f32,
        dq_accum_tmp: *mut f32,
        dq: *mut u16,
        dk: *mut u16,
        dv: *mut u16,
        n_heads: i32,
        seq_q: i32,
        seq_kv: i32,
        scale: f32,
        verbose: bool,
    ) -> Result<u8, String> {
        let mut mode: i32 = 2;
        let rc = tsuki_flash_attn_bwd_autotune_select(
            q,
            k,
            v,
            out,
            d_out,
            lse,
            d_dot_tmp,
            dq_accum_tmp,
            dq,
            dk,
            dv,
            n_heads,
            seq_q,
            seq_kv,
            scale,
            if verbose { 1 } else { 0 },
            &mut mode,
        );
        check_rc(rc, "tsuki_flash_attn_bwd_autotune_select")?;
        Ok(mode as u8)
    }
}
