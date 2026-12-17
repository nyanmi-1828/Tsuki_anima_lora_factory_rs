#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

struct TsukiDeviceInfo {
    int32_t device_id;
    int32_t sm_major;
    int32_t sm_minor;
    int32_t has_bf16;
    int32_t has_fp8_tc;
    int32_t multi_processor_count;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    char name[256];
};

static cublasHandle_t s_cublas = nullptr;
static cublasLtHandle_t s_cublas_lt = nullptr;
static void* s_cublas_ws = nullptr;
static constexpr size_t kCublasWorkspaceBytes = 32ull * 1024ull * 1024ull;
static int32_t s_active_device = -1;
static std::atomic<int32_t> s_fa_smem_configured_dev{-1};
static std::atomic<int32_t> s_lora_bwd_smem_configured_dev{-1};
static bool s_fa_b128_supported = false;
static bool s_fa_b32q64_supported = false;
static bool s_fa_fwd_b128_supported = false;
static bool s_fa_1k_b128q32_supported = false;
static int32_t s_sync_debug = 0;
static constexpr int32_t kGemmBackendCublas = 0;
static constexpr int32_t kGemmBackendLtHeuristic = 1;
static constexpr int32_t kGemmBackendLtAutotune = 2;
static int32_t s_gemm_backend = kGemmBackendCublas;
static int32_t s_gemm_autotune_verbose = 0;
static thread_local char s_last_error[512] = "ok";

struct LtGemmKey {
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t a_ld;
    int32_t b_ld;
    int32_t c_ld;
    uint8_t trans_a;
    uint8_t trans_b;
    uint8_t out_is_f32;
    uint8_t beta_nz;

    bool operator==(const LtGemmKey& o) const {
        return m == o.m && n == o.n && k == o.k
            && a_ld == o.a_ld && b_ld == o.b_ld && c_ld == o.c_ld
            && trans_a == o.trans_a && trans_b == o.trans_b
            && out_is_f32 == o.out_is_f32 && beta_nz == o.beta_nz;
    }
};

struct LtGemmKeyHash {
    size_t operator()(const LtGemmKey& key) const {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(key.m)) * 0x9e3779b97f4a7c15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.n)) * 0xbf58476d1ce4e5b9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.k)) * 0x94d049bb133111ebull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.a_ld)) * 0xd6e8feb86659fd93ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.b_ld)) * 0xa5a3564e27f8862dull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.c_ld)) * 0x9e3779b97f4a7c15ull;
        uint64_t flags = (static_cast<uint64_t>(key.trans_a) << 0)
            | (static_cast<uint64_t>(key.trans_b) << 1)
            | (static_cast<uint64_t>(key.out_is_f32) << 2)
            | (static_cast<uint64_t>(key.beta_nz) << 3);
        h ^= flags * 0x517cc1b727220a95ull;
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= (h >> 27);
        return static_cast<size_t>(h);
    }
};

struct Fa2BwdTuneKey {
    int32_t device_id;
    int32_t n_heads;
    int32_t seq_q;
    int32_t seq_kv;

    bool operator==(const Fa2BwdTuneKey& o) const {
        return device_id == o.device_id
            && n_heads == o.n_heads
            && seq_q == o.seq_q
            && seq_kv == o.seq_kv;
    }
};

struct Fa2BwdTuneKeyHash {
    size_t operator()(const Fa2BwdTuneKey& key) const {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(key.device_id)) * 0x9e3779b97f4a7c15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.n_heads)) * 0xbf58476d1ce4e5b9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.seq_q)) * 0x94d049bb133111ebull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.seq_kv)) * 0xd6e8feb86659fd93ull;
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= (h >> 27);
        return static_cast<size_t>(h);
    }
};

static std::mutex s_fa2_bwd_tune_mu;
// Value encoding: 0 = uncached, 1 = 1k_b64q64, 2..7 = 2kernel variants, 8 = 1k_b64q32, 9 = 1k_b128q32
static std::unordered_map<Fa2BwdTuneKey, int32_t, Fa2BwdTuneKeyHash> s_fa2_bwd_tune_cache;

static void fa2_bwd_tune_cache_clear() {
    std::lock_guard<std::mutex> lk(s_fa2_bwd_tune_mu);
    s_fa2_bwd_tune_cache.clear();
}

static std::mutex s_fa2_fwd_tune_mu;
// Value encoding: 0 = uncached, 1 = b64 (Bq=64, Bkv=64), 2 = b128 (Bq=128, Bkv=64)
static std::unordered_map<Fa2BwdTuneKey, int32_t, Fa2BwdTuneKeyHash> s_fa2_fwd_tune_cache;

static void fa2_fwd_tune_cache_clear() {
    std::lock_guard<std::mutex> lk(s_fa2_fwd_tune_mu);
    s_fa2_fwd_tune_cache.clear();
}

struct LoraBwdTuneKey {
    int32_t device_id;
    int32_t rows;
    int32_t out_dim;

    bool operator==(const LoraBwdTuneKey& o) const {
        return device_id == o.device_id
            && rows == o.rows
            && out_dim == o.out_dim;
    }
};

struct LoraBwdTuneKeyHash {
    size_t operator()(const LoraBwdTuneKey& key) const {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(key.device_id)) * 0x9e3779b97f4a7c15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.rows)) * 0xbf58476d1ce4e5b9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.out_dim)) * 0x94d049bb133111ebull;
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= (h >> 27);
        return static_cast<size_t>(h);
    }
};

static std::mutex s_lora_bwd_tune_mu;
// Value encoding: 0 = uncached, -1 = cuBLAS 2-GEMM, >= 1 = fused split_n
static std::unordered_map<LoraBwdTuneKey, int32_t, LoraBwdTuneKeyHash> s_lora_bwd_tune_cache;

static void lora_bwd_tune_cache_clear() {
    std::lock_guard<std::mutex> lk(s_lora_bwd_tune_mu);
    s_lora_bwd_tune_cache.clear();
}

struct LoraBwdGroupTuneKey {
    int32_t device_id;
    int32_t group_count;
    int32_t rows;
    int32_t out_dim;

    bool operator==(const LoraBwdGroupTuneKey& o) const {
        return device_id == o.device_id
            && group_count == o.group_count
            && rows == o.rows
            && out_dim == o.out_dim;
    }
};

struct LoraBwdGroupTuneKeyHash {
    size_t operator()(const LoraBwdGroupTuneKey& key) const {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(key.device_id)) * 0x9e3779b97f4a7c15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.group_count)) * 0xd6e8feb86659fd93ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.rows)) * 0xbf58476d1ce4e5b9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.out_dim)) * 0x94d049bb133111ebull;
        h ^= (h >> 30);
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= (h >> 27);
        return static_cast<size_t>(h);
    }
};

static std::mutex s_lora_bwd_group_tune_mu;
static std::unordered_map<LoraBwdGroupTuneKey, int32_t, LoraBwdGroupTuneKeyHash> s_lora_bwd_group_tune_cache;

static void lora_bwd_group_tune_cache_clear() {
    std::lock_guard<std::mutex> lk(s_lora_bwd_group_tune_mu);
    s_lora_bwd_group_tune_cache.clear();
}

static std::mutex s_lora_splitn_ws_mu;
static float* s_lora_dh_f32_ws = nullptr;
static int32_t s_lora_dh_f32_ws_rows = 0;
static int32_t* s_lora_tile_done_ws = nullptr;
static int32_t s_lora_tile_done_ws_blks = 0;

static void lora_splitn_ws_free_locked() {
    if (s_lora_dh_f32_ws != nullptr || s_lora_tile_done_ws != nullptr) {
        cudaStreamSynchronize(nullptr);
    }
    if (s_lora_dh_f32_ws != nullptr) {
        cudaFree(s_lora_dh_f32_ws);
        s_lora_dh_f32_ws = nullptr;
    }
    s_lora_dh_f32_ws_rows = 0;
    if (s_lora_tile_done_ws != nullptr) {
        cudaFree(s_lora_tile_done_ws);
        s_lora_tile_done_ws = nullptr;
    }
    s_lora_tile_done_ws_blks = 0;
}

struct LtGemmPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr;
    cublasLtMatrixLayout_t b_layout = nullptr;
    cublasLtMatrixLayout_t c_layout = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool has_algo = false;

    void destroy() {
        if (c_layout != nullptr) {
            cublasLtMatrixLayoutDestroy(c_layout);
            c_layout = nullptr;
        }
        if (b_layout != nullptr) {
            cublasLtMatrixLayoutDestroy(b_layout);
            b_layout = nullptr;
        }
        if (a_layout != nullptr) {
            cublasLtMatrixLayoutDestroy(a_layout);
            a_layout = nullptr;
        }
        if (op_desc != nullptr) {
            cublasLtMatmulDescDestroy(op_desc);
            op_desc = nullptr;
        }
        has_algo = false;
    }

    ~LtGemmPlan() {
        destroy();
    }
};

static std::mutex s_lt_mu;
static std::unordered_map<LtGemmKey, std::unique_ptr<LtGemmPlan>, LtGemmKeyHash> s_lt_plan_cache;

static void lt_cache_clear() {
    std::lock_guard<std::mutex> lk(s_lt_mu);
    s_lt_plan_cache.clear();
}

static constexpr int32_t kProfNumCats = 12;
static constexpr int32_t kProfMaxSpans = 16384;
static constexpr int32_t kProfChunkSpans = 512;
static std::atomic<int32_t> s_prof_enabled{0};
static std::mutex s_prof_mu;
static cudaEvent_t s_prof_starts[kProfMaxSpans] = {};
static cudaEvent_t s_prof_ends[kProfMaxSpans] = {};
static int32_t s_prof_span_cats[kProfMaxSpans] = {};
static int32_t s_prof_pool_allocated = 0;
static int32_t s_prof_span_count = 0;
static int32_t s_prof_depth = 0;
static int32_t s_prof_active_idx = -1;
static uint64_t s_prof_dropped = 0;
static double s_prof_totals_ms[kProfNumCats] = {};
static uint64_t s_prof_counts[kProfNumCats] = {};
static uint64_t s_prof_passes = 0;

static void set_error_str(const char* msg) {
    if (!msg) {
        std::snprintf(s_last_error, sizeof(s_last_error), "unknown error");
        return;
    }
    std::snprintf(s_last_error, sizeof(s_last_error), "%s", msg);
}

static int32_t check_cuda(cudaError_t err, const char* ctx) {
    if (err == cudaSuccess) {
        return 0;
    }
    std::snprintf(s_last_error, sizeof(s_last_error), "%s: %s", ctx, cudaGetErrorString(err));
    (void)cudaGetLastError();
    return static_cast<int32_t>(err);
}

static int32_t check_kernel(const char* ctx) {
    int32_t rc = check_cuda(cudaGetLastError(), ctx);
    if (rc == 0 && s_sync_debug != 0) {
        rc = check_cuda(cudaDeviceSynchronize(), ctx);
    }
    return rc;
}

static int32_t check_cublas(cublasStatus_t st, const char* ctx) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::snprintf(s_last_error, sizeof(s_last_error), "%s: cublasStatus=%d", ctx, static_cast<int>(st));
        return 10000 + static_cast<int32_t>(st);
    }
    if (s_sync_debug != 0) {
        return check_cuda(cudaDeviceSynchronize(), ctx);
    }
    return 0;
}

static int32_t prof_ensure_span(int32_t needed_count) {
    if (needed_count <= s_prof_pool_allocated) return 0;
    int32_t target = ((needed_count + kProfChunkSpans - 1) / kProfChunkSpans) * kProfChunkSpans;
    if (target > kProfMaxSpans) target = kProfMaxSpans;
    for (int32_t i = s_prof_pool_allocated; i < target; ++i) {
        int32_t rc = check_cuda(cudaEventCreate(&s_prof_starts[i]), "cudaEventCreate(prof_start)");
        if (rc != 0) return rc;
        rc = check_cuda(cudaEventCreate(&s_prof_ends[i]), "cudaEventCreate(prof_end)");
        if (rc != 0) {
            cudaEventDestroy(s_prof_starts[i]);
            s_prof_starts[i] = nullptr;
            return rc;
        }
        s_prof_pool_allocated = i + 1;
    }
    return 0;
}

static void prof_destroy_pool(void) {
    std::lock_guard<std::mutex> lk(s_prof_mu);
    for (int32_t i = 0; i < s_prof_pool_allocated; ++i) {
        if (s_prof_starts[i] != nullptr) {
            cudaEventDestroy(s_prof_starts[i]);
            s_prof_starts[i] = nullptr;
        }
        if (s_prof_ends[i] != nullptr) {
            cudaEventDestroy(s_prof_ends[i]);
            s_prof_ends[i] = nullptr;
        }
    }
    s_prof_pool_allocated = 0;
    s_prof_span_count = 0;
    s_prof_depth = 0;
    s_prof_active_idx = -1;
}

static __host__ __device__ __forceinline__ bool tsuki_is_aligned16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

static __host__ __device__ __forceinline__ bool tsuki_is_aligned8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

static __host__ __device__ __forceinline__ bool tsuki_is_aligned4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

__device__ __forceinline__ uint32_t tsuki_pack_bf16x2_f32(float lo, float hi) {
    uint32_t u0 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo)));
    uint32_t u1 = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi)));
    return u0 | (u1 << 16);
}

__device__ __forceinline__ float tsuki_bf16_u16_to_f32(uint16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v));
}

__device__ __forceinline__ void tsuki_unpack_bf16x8(const uint4 u, float* out) {
    out[0] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.x & 0xFFFFu)));
    out[1] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.x >> 16)));
    out[2] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.y & 0xFFFFu)));
    out[3] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.y >> 16)));
    out[4] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.z & 0xFFFFu)));
    out[5] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.z >> 16)));
    out[6] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.w & 0xFFFFu)));
    out[7] = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(u.w >> 16)));
}

__device__ __forceinline__ uint4 tsuki_pack_bf16x8_f32(const float* v) {
    return make_uint4(
        tsuki_pack_bf16x2_f32(v[0], v[1]),
        tsuki_pack_bf16x2_f32(v[2], v[3]),
        tsuki_pack_bf16x2_f32(v[4], v[5]),
        tsuki_pack_bf16x2_f32(v[6], v[7])
    );
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

__global__ void k_f32_to_bf16_vec8(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n8) {
    const float4* sv4 = reinterpret_cast<const float4*>(src);
    uint4* dv4 = reinterpret_cast<uint4*>(dst);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n8; i += stride) {
        float4 a = sv4[i * 2];
        float4 b = sv4[i * 2 + 1];
        float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        dv4[i] = tsuki_pack_bf16x8_f32(v);
    }
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = __bfloat162float(src[i]);
    }
}

static int32_t tsuki_cublas_gemm_bf16_fallback(
    int32_t m,
    int32_t n,
    int32_t k,
    const uint16_t* a,
    int32_t a_ld,
    int32_t trans_a,
    const uint16_t* b,
    int32_t b_ld,
    int32_t trans_b,
    void* c,
    int32_t c_ld,
    bool out_is_f32,
    float alpha,
    float beta
) {
    cublasOperation_t op_a = (trans_a != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = (trans_b != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t lda = a_ld;
    int32_t ldb = b_ld;
    int32_t ldc = c_ld;

    cublasStatus_t st = cublasGemmEx(
        s_cublas,
        op_b,
        op_a,
        n,
        m,
        k,
        &alpha,
        b,
        CUDA_R_16BF,
        ldb,
        a,
        CUDA_R_16BF,
        lda,
        &beta,
        c,
        out_is_f32 ? CUDA_R_32F : CUDA_R_16BF,
        ldc,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return check_cublas(st, out_is_f32 ? "cublasGemmEx(BF16->F32)" : "cublasGemmEx(BF16)");
}

static std::unique_ptr<LtGemmPlan> tsuki_build_lt_plan(
    const LtGemmKey& key,
    const uint16_t* a,
    const uint16_t* b,
    float alpha,
    float beta
) {
    auto plan = std::make_unique<LtGemmPlan>();
    cublasOperation_t op_a_lt = (key.trans_b != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b_lt = (key.trans_a != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t lt_m = key.n;
    int32_t lt_n = key.m;
    int32_t lt_k = key.k;
    int64_t lda_lt = static_cast<int64_t>(key.b_ld);
    int64_t ldb_lt = static_cast<int64_t>(key.a_ld);
    int64_t ldc_lt = static_cast<int64_t>(key.c_ld);

    if (cublasLtMatmulDescCreate(&plan->op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return plan;
    }
    if (cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a_lt, sizeof(op_a_lt)) != CUBLAS_STATUS_SUCCESS) {
        plan->destroy();
        return plan;
    }
    if (cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b_lt, sizeof(op_b_lt)) != CUBLAS_STATUS_SUCCESS) {
        plan->destroy();
        return plan;
    }
    uint64_t a_rows = static_cast<uint64_t>((op_a_lt == CUBLAS_OP_N) ? lt_m : lt_k);
    uint64_t a_cols = static_cast<uint64_t>((op_a_lt == CUBLAS_OP_N) ? lt_k : lt_m);
    uint64_t b_rows = static_cast<uint64_t>((op_b_lt == CUBLAS_OP_N) ? lt_k : lt_n);
    uint64_t b_cols = static_cast<uint64_t>((op_b_lt == CUBLAS_OP_N) ? lt_n : lt_k);
    cudaDataType_t c_dtype = (key.out_is_f32 != 0) ? CUDA_R_32F : CUDA_R_16BF;

    if (cublasLtMatrixLayoutCreate(&plan->a_layout, CUDA_R_16BF, a_rows, a_cols, lda_lt) != CUBLAS_STATUS_SUCCESS
        || cublasLtMatrixLayoutCreate(&plan->b_layout, CUDA_R_16BF, b_rows, b_cols, ldb_lt) != CUBLAS_STATUS_SUCCESS
        || cublasLtMatrixLayoutCreate(&plan->c_layout, c_dtype, static_cast<uint64_t>(lt_m), static_cast<uint64_t>(lt_n), ldc_lt) != CUBLAS_STATUS_SUCCESS) {
        plan->destroy();
        return plan;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        plan->destroy();
        return plan;
    }
    size_t ws_avail = (s_cublas_ws != nullptr) ? kCublasWorkspaceBytes : 0;
    uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_avail, sizeof(ws_avail));
    (void)cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));

    cublasLtMatmulHeuristicResult_t heur_results[32]{};
    int returned_count = 0;
    cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
        s_cublas_lt,
        plan->op_desc,
        plan->a_layout,
        plan->b_layout,
        plan->c_layout,
        plan->c_layout,
        pref,
        32,
        heur_results,
        &returned_count
    );
    cublasLtMatmulPreferenceDestroy(pref);

    if (hst != CUBLAS_STATUS_SUCCESS || returned_count <= 0) {
        plan->destroy();
        return plan;
    }

    std::vector<cublasLtMatmulAlgo_t> candidates;
    candidates.reserve(20);
    for (int i = 0; i < returned_count && candidates.size() < 16; ++i) {
        if (heur_results[i].state == CUBLAS_STATUS_SUCCESS && heur_results[i].workspaceSize <= ws_avail) {
            candidates.push_back(heur_results[i].algo);
        }
    }
    if (candidates.empty()) {
        plan->destroy();
        return plan;
    }

    // For skinny reductions (e.g. LoRA grad_up/grad_down over large L), probe deterministic Split-K variants.
    if (key.k >= 512 && (key.m <= 64 || key.n <= 64)) {
        const int32_t splitk_Choices[3] = {2, 4, 8};
        for (int32_t sk : splitk_Choices) {
            cublasLtMatmulAlgo_t sk_algo = candidates[0];
            uint32_t sk_red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
            if (cublasLtMatmulAlgoConfigSetAttribute(&sk_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) == CUBLAS_STATUS_SUCCESS
                && cublasLtMatmulAlgoConfigSetAttribute(&sk_algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &sk_red, sizeof(sk_red)) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(
                        s_cublas_lt,
                        plan->op_desc,
                        plan->a_layout,
                        plan->b_layout,
                        plan->c_layout,
                        plan->c_layout,
                        &sk_algo,
                        &chk
                    ) == CUBLAS_STATUS_SUCCESS
                    && chk.state == CUBLAS_STATUS_SUCCESS
                    && chk.workspaceSize <= ws_avail) {
                    candidates.push_back(sk_algo);
                }
            }
        }
    }

    size_t best_idx = 0;
    int64_t flops_proxy = static_cast<int64_t>(key.m) * static_cast<int64_t>(key.n) * static_cast<int64_t>(key.k);
    if (s_gemm_backend == kGemmBackendLtAutotune && candidates.size() > 1 && flops_proxy >= 65536) {
        size_t elem_bytes = (key.out_is_f32 != 0) ? sizeof(float) : sizeof(uint16_t);
        size_t c_bytes = static_cast<size_t>(key.m) * static_cast<size_t>(key.c_ld) * elem_bytes;
        void* c_bench = nullptr;
        if (cudaMalloc(&c_bench, c_bytes) == cudaSuccess && c_bench != nullptr) {
            if (cudaMemset(c_bench, 0, c_bytes) == cudaSuccess) {
                cudaEvent_t ev_s = nullptr;
                cudaEvent_t ev_e = nullptr;
                if (cudaEventCreate(&ev_s) == cudaSuccess && cudaEventCreate(&ev_e) == cudaSuccess) {
                    float best_ms = 1e30f;
                    float heur0_ms = -1.0f;
                    for (size_t ci = 0; ci < candidates.size(); ++ci) {
                        cublasStatus_t w_st = cublasLtMatmul(
                            s_cublas_lt,
                            plan->op_desc,
                            &alpha,
                            b,
                            plan->a_layout,
                            a,
                            plan->b_layout,
                            &beta,
                            c_bench,
                            plan->c_layout,
                            c_bench,
                            plan->c_layout,
                            &candidates[ci],
                            s_cublas_ws,
                            ws_avail,
                            nullptr
                        );
                        if (w_st != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaEventRecord(ev_s, nullptr) != cudaSuccess) break;
                        bool ok = true;
                        for (int r = 0; r < 3; ++r) {
                            if (cublasLtMatmul(
                                    s_cublas_lt,
                                    plan->op_desc,
                                    &alpha,
                                    b,
                                    plan->a_layout,
                                    a,
                                    plan->b_layout,
                                    &beta,
                                    c_bench,
                                    plan->c_layout,
                                    c_bench,
                                    plan->c_layout,
                                    &candidates[ci],
                                    s_cublas_ws,
                                    ws_avail,
                                    nullptr
                                ) != CUBLAS_STATUS_SUCCESS) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) continue;
                        if (cudaEventRecord(ev_e, nullptr) != cudaSuccess) break;
                        if (cudaEventSynchronize(ev_e) != cudaSuccess) break;
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, ev_s, ev_e) != cudaSuccess) continue;
                        ms /= 3.0f;
                        if (ci == 0) heur0_ms = ms;
                        if (ms < best_ms) {
                            best_ms = ms;
                            best_idx = ci;
                        }
                    }
                    if (s_gemm_autotune_verbose != 0 && best_ms < 1e29f) {
                        std::fprintf(
                            stderr,
                            "[lt-autotune] m=%d n=%d k=%d ta=%u tb=%u f32=%u beta=%u best=%zu/%zu heur0=%.4fms best=%.4fms\n",
                            key.m, key.n, key.k,
                            static_cast<unsigned>(key.trans_a),
                            static_cast<unsigned>(key.trans_b),
                            static_cast<unsigned>(key.out_is_f32),
                            static_cast<unsigned>(key.beta_nz),
                            best_idx, candidates.size(), heur0_ms, best_ms
                        );
                    }
                }
                if (ev_s != nullptr) cudaEventDestroy(ev_s);
                if (ev_e != nullptr) cudaEventDestroy(ev_e);
            }
            cudaFree(c_bench);
        } else {
            (void)cudaGetLastError();
        }
    }

    plan->algo = candidates[best_idx];
    plan->has_algo = true;
    return plan;
}

static int32_t tsuki_lt_gemm_bf16_impl(
    int32_t m,
    int32_t n,
    int32_t k,
    const uint16_t* a,
    int32_t a_ld,
    int32_t trans_a,
    const uint16_t* b,
    int32_t b_ld,
    int32_t trans_b,
    void* c,
    int32_t c_ld,
    bool out_is_f32,
    float alpha,
    float beta
) {
    int32_t min_a_ld = (trans_a != 0) ? m : k;
    int32_t min_b_ld = (trans_b != 0) ? k : n;
    int32_t min_c_ld = n;
    if (a_ld < min_a_ld || b_ld < min_b_ld || c_ld < min_c_ld) {
        set_error_str("tsuki_lt_gemm_bf16_impl leading dimension smaller than matrix extent");
        return -3;
    }
    size_t c_elem_b = out_is_f32 ? sizeof(float) : sizeof(uint16_t);
    bool aligned_16 = (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) | reinterpret_cast<uintptr_t>(c)) & 15u) == 0u)
        && (((static_cast<size_t>(a_ld) * sizeof(uint16_t)) & 15u) == 0u)
        && (((static_cast<size_t>(b_ld) * sizeof(uint16_t)) & 15u) == 0u)
        && (((static_cast<size_t>(c_ld) * c_elem_b) & 15u) == 0u);
    if (s_gemm_backend == kGemmBackendCublas || s_cublas_lt == nullptr || !aligned_16) {
        return tsuki_cublas_gemm_bf16_fallback(m, n, k, a, a_ld, trans_a, b, b_ld, trans_b, c, c_ld, out_is_f32, alpha, beta);
    }

    LtGemmKey key{
        m,
        n,
        k,
        a_ld,
        b_ld,
        c_ld,
        static_cast<uint8_t>(trans_a != 0 ? 1 : 0),
        static_cast<uint8_t>(trans_b != 0 ? 1 : 0),
        static_cast<uint8_t>(out_is_f32 ? 1 : 0),
        static_cast<uint8_t>(beta != 0.0f ? 1 : 0),
    };

    std::lock_guard<std::mutex> lk(s_lt_mu);
    const LtGemmPlan* plan = nullptr;
    auto it = s_lt_plan_cache.find(key);
    if (it != s_lt_plan_cache.end()) {
        plan = it->second.get();
    } else {
        auto built = tsuki_build_lt_plan(key, a, b, alpha, beta);
        auto res = s_lt_plan_cache.emplace(key, std::move(built));
        plan = res.first->second.get();
    }

    if (plan == nullptr || !plan->has_algo) {
        return tsuki_cublas_gemm_bf16_fallback(m, n, k, a, a_ld, trans_a, b, b_ld, trans_b, c, c_ld, out_is_f32, alpha, beta);
    }

    size_t ws_avail = (s_cublas_ws != nullptr) ? kCublasWorkspaceBytes : 0;
    cublasStatus_t st = cublasLtMatmul(
        s_cublas_lt,
        plan->op_desc,
        &alpha,
        b,
        plan->a_layout,
        a,
        plan->b_layout,
        &beta,
        c,
        plan->c_layout,
        c,
        plan->c_layout,
        &plan->algo,
        s_cublas_ws,
        ws_avail,
        nullptr
    );
    return check_cublas(st, out_is_f32 ? "cublasLtMatmul(BF16->F32)" : "cublasLtMatmul(BF16)");
}

extern "C" {

const char* tsuki_cuda_last_error_str(void) {
    if (s_last_error[0] != '\0' && std::strcmp(s_last_error, "ok") != 0) {
        return s_last_error;
    }
    cudaError_t pending = cudaPeekAtLastError();
    if (pending != cudaSuccess) {
        return cudaGetErrorString(pending);
    }
    return s_last_error;
}

int32_t tsuki_cuda_init(int32_t device_id, TsukiDeviceInfo* out_info) {
    int dev_count = 0;
    int32_t rc = check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
    if (rc != 0) return rc;
    if (device_id < 0 || device_id >= dev_count) {
        std::snprintf(s_last_error, sizeof(s_last_error), "invalid device_id=%d (count=%d)", device_id, dev_count);
        return -1;
    }

    if (s_active_device != -1 && s_active_device != device_id) {
        set_error_str("Call tsuki_cuda_shutdown before switching CUDA device");
        return -1;
    }

    rc = check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
    if (rc != 0) return rc;
    rc = check_cuda(cudaFree(nullptr), "cudaFree(0)");
    if (rc != 0) return rc;

    const bool first_init = (s_active_device < 0);
    if (first_init) {
        const char* env_sync = std::getenv("TSUKI_CUDA_SYNC");
        s_sync_debug = (env_sync != nullptr && (std::strcmp(env_sync, "1") == 0 || std::strcmp(env_sync, "true") == 0)) ? 1 : 0;
        const char* env_backend = std::getenv("TSUKI_GEMM_BACKEND");
        if (env_backend != nullptr && (std::strcmp(env_backend, "lt") == 0 || std::strcmp(env_backend, "lt_autotune") == 0)) {
            s_gemm_backend = kGemmBackendLtAutotune;
        } else if (env_backend != nullptr && std::strcmp(env_backend, "lt_heuristic") == 0) {
            s_gemm_backend = kGemmBackendLtHeuristic;
        } else {
            s_gemm_backend = kGemmBackendCublas;
        }
        const char* env_verbose = std::getenv("TSUKI_GEMM_AUTOTUNE_VERBOSE");
        s_gemm_autotune_verbose = (env_verbose != nullptr && (std::strcmp(env_verbose, "1") == 0 || std::strcmp(env_verbose, "true") == 0)) ? 1 : 0;
        const char* env_prof = std::getenv("TSUKI_PROFILE");
        int32_t env_prof_on = (env_prof != nullptr && (std::strcmp(env_prof, "1") == 0 || std::strcmp(env_prof, "true") == 0)) ? 1 : 0;
        std::lock_guard<std::mutex> lk(s_prof_mu);
        s_prof_enabled.store(env_prof_on, std::memory_order_release);
        if (env_prof_on != 0 && s_prof_pool_allocated == 0) {
            rc = prof_ensure_span(kProfChunkSpans);
            if (rc != 0) return rc;
        }
    }

    if (s_cublas == nullptr) {
        rc = check_cublas(cublasCreate(&s_cublas), "cublasCreate");
        if (rc != 0) return rc;
        rc = check_cublas(cublasSetMathMode(s_cublas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
        if (rc != 0) return rc;
    }
    if (s_cublas_ws == nullptr) {
        rc = check_cuda(cudaMalloc(&s_cublas_ws, kCublasWorkspaceBytes), "cudaMalloc(cublas_ws)");
        if (rc != 0) return rc;
        rc = check_cublas(cublasSetWorkspace(s_cublas, s_cublas_ws, kCublasWorkspaceBytes), "cublasSetWorkspace");
        if (rc != 0) return rc;
    }
    if (s_cublas_lt == nullptr) {
        rc = check_cublas(cublasLtCreate(&s_cublas_lt), "cublasLtCreate");
        if (rc != 0) return rc;
    }
    s_active_device = device_id;

    if (out_info != nullptr) {
        std::memset(out_info, 0, sizeof(TsukiDeviceInfo));
        cudaDeviceProp prop{};
        rc = check_cuda(cudaGetDeviceProperties(&prop, device_id), "cudaGetDeviceProperties");
        if (rc != 0) return rc;
        size_t free_b = 0;
        size_t total_b = 0;
        rc = check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        if (rc != 0) return rc;

        out_info->device_id = device_id;
        out_info->sm_major = prop.major;
        out_info->sm_minor = prop.minor;
        out_info->has_bf16 = (prop.major >= 8) ? 1 : 0;
        out_info->has_fp8_tc = (prop.major > 8 || (prop.major == 8 && prop.minor >= 9)) ? 1 : 0;
        out_info->multi_processor_count = prop.multiProcessorCount;
        out_info->total_vram_bytes = static_cast<uint64_t>(total_b);
        out_info->free_vram_bytes = static_cast<uint64_t>(free_b);
        std::snprintf(out_info->name, sizeof(out_info->name), "%s", prop.name);
    }

    set_error_str("ok");
    return 0;
}

void tsuki_cuda_set_debug_sync(int32_t enabled) {
    s_sync_debug = (enabled != 0) ? 1 : 0;
}

int32_t tsuki_profile_set_enabled(int32_t enabled) {
    std::lock_guard<std::mutex> lk(s_prof_mu);
    int32_t en = (enabled != 0) ? 1 : 0;
    s_prof_enabled.store(en, std::memory_order_release);
    if (en == 0) {
        s_prof_span_count = 0;
        s_prof_depth = 0;
        s_prof_active_idx = -1;
    } else if (s_active_device >= 0 && s_prof_pool_allocated == 0) {
        return prof_ensure_span(kProfChunkSpans);
    }
    return 0;
}

int32_t tsuki_profile_is_enabled(void) {
    return s_prof_enabled.load(std::memory_order_acquire);
}

void tsuki_profile_reset(void) {
    std::lock_guard<std::mutex> lk(s_prof_mu);
    for (int32_t c = 0; c < kProfNumCats; ++c) {
        s_prof_totals_ms[c] = 0.0;
        s_prof_counts[c] = 0;
    }
    s_prof_passes = 0;
    s_prof_dropped = 0;
    s_prof_span_count = 0;
    s_prof_depth = 0;
    s_prof_active_idx = -1;
}

int32_t tsuki_profile_begin(int32_t cat) {
    if (s_prof_enabled.load(std::memory_order_acquire) == 0) return 0;
    if (cat < 0 || cat >= kProfNumCats) {
        set_error_str("tsuki_profile_begin category out of range");
        return -3;
    }
    std::lock_guard<std::mutex> lk(s_prof_mu);
    if (s_prof_enabled.load(std::memory_order_relaxed) == 0) return 0;
    if (s_prof_depth > 0) {
        ++s_prof_depth;
        return 0;
    }
    if (s_prof_span_count >= kProfMaxSpans) {
        ++s_prof_dropped;
        s_prof_active_idx = -1;
        ++s_prof_depth;
        return 0;
    }
    int32_t rc = prof_ensure_span(s_prof_span_count + 1);
    if (rc != 0) return rc;
    int32_t idx = s_prof_span_count;
    rc = check_cuda(cudaEventRecord(s_prof_starts[idx], nullptr), "cudaEventRecord(prof_start)");
    if (rc != 0) return rc;
    s_prof_span_cats[idx] = cat;
    s_prof_active_idx = idx;
    ++s_prof_span_count;
    ++s_prof_depth;
    return 0;
}

int32_t tsuki_profile_end(void) {
    if (s_prof_enabled.load(std::memory_order_acquire) == 0) return 0;
    std::lock_guard<std::mutex> lk(s_prof_mu);
    if (s_prof_depth <= 0) return 0;
    --s_prof_depth;
    if (s_prof_depth == 0 && s_prof_active_idx >= 0) {
        int32_t idx = s_prof_active_idx;
        s_prof_active_idx = -1;
        return check_cuda(cudaEventRecord(s_prof_ends[idx], nullptr), "cudaEventRecord(prof_end)");
    }
    return 0;
}

int32_t tsuki_profile_flush_pass(void) {
    if (s_prof_enabled.load(std::memory_order_acquire) == 0) return 0;
    std::lock_guard<std::mutex> lk(s_prof_mu);
    int32_t valid_count = s_prof_span_count;
    if (s_prof_active_idx >= 0) {
        // Unclosed outermost span (e.g. after early error): drop it rather than querying unrecorded end event.
        if (valid_count > s_prof_active_idx) {
            valid_count = s_prof_active_idx;
        }
        s_prof_active_idx = -1;
        s_prof_depth = 0;
    }
    if (valid_count > 0) {
        int32_t rc = check_cuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(profile_flush)");
        if (rc != 0) return rc;
        for (int32_t i = 0; i < valid_count; ++i) {
            float ms = 0.0f;
            rc = check_cuda(cudaEventElapsedTime(&ms, s_prof_starts[i], s_prof_ends[i]), "cudaEventElapsedTime(prof)");
            if (rc != 0) return rc;
            int32_t cat = s_prof_span_cats[i];
            if (cat >= 0 && cat < kProfNumCats) {
                s_prof_totals_ms[cat] += static_cast<double>(ms);
                s_prof_counts[cat] += 1;
            }
        }
        ++s_prof_passes;
    }
    s_prof_span_count = 0;
    s_prof_depth = 0;
    s_prof_active_idx = -1;
    return 0;
}

int32_t tsuki_profile_get_stats(
    double* totals_ms_12,
    uint64_t* counts_12,
    uint64_t* out_passes,
    uint64_t* out_dropped
) {
    std::lock_guard<std::mutex> lk(s_prof_mu);
    if (totals_ms_12 != nullptr) {
        for (int32_t c = 0; c < kProfNumCats; ++c) totals_ms_12[c] = s_prof_totals_ms[c];
    }
    if (counts_12 != nullptr) {
        for (int32_t c = 0; c < kProfNumCats; ++c) counts_12[c] = s_prof_counts[c];
    }
    if (out_passes != nullptr) *out_passes = s_prof_passes;
    if (out_dropped != nullptr) *out_dropped = s_prof_dropped;
    return 0;
}

void tsuki_cuda_shutdown(void) {
    prof_destroy_pool();
    lt_cache_clear();
    fa2_bwd_tune_cache_clear();
    fa2_fwd_tune_cache_clear();
    lora_bwd_tune_cache_clear();
    lora_bwd_group_tune_cache_clear();
    {
        std::lock_guard<std::mutex> lk(s_lora_splitn_ws_mu);
        lora_splitn_ws_free_locked();
    }
    if (s_cublas_lt != nullptr) {
        cublasLtDestroy(s_cublas_lt);
        s_cublas_lt = nullptr;
    }
    if (s_cublas != nullptr) {
        cublasSetWorkspace(s_cublas, nullptr, 0);
        cublasDestroy(s_cublas);
        s_cublas = nullptr;
    }
    if (s_cublas_ws != nullptr) {
        cudaFree(s_cublas_ws);
        s_cublas_ws = nullptr;
    }
    s_active_device = -1;
    s_fa_smem_configured_dev.store(-1, std::memory_order_relaxed);
    s_lora_bwd_smem_configured_dev.store(-1, std::memory_order_relaxed);
    s_fa_b128_supported = false;
    s_fa_b32q64_supported = false;
    s_fa_fwd_b128_supported = false;
    s_fa_1k_b128q32_supported = false;
}

void* tsuki_cuda_malloc(size_t bytes) {
    if (bytes == 0) bytes = 1;
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        check_cuda(err, "cudaMalloc");
        return nullptr;
    }
    return ptr;
}

int32_t tsuki_cuda_free(void* ptr) {
    if (ptr == nullptr) return 0;
    return check_cuda(cudaFree(ptr), "cudaFree");
}

int32_t tsuki_cuda_memset(void* ptr, int32_t val, size_t bytes) {
    if (bytes == 0) return 0;
    return check_cuda(cudaMemset(ptr, val, bytes), "cudaMemset");
}

int32_t tsuki_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return check_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpyH2D");
}

int32_t tsuki_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return check_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpyD2H");
}

int32_t tsuki_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    return check_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice), "cudaMemcpyD2D");
}

int32_t tsuki_cuda_mem_info(uint64_t* free_bytes, uint64_t* total_bytes) {
    if (s_active_device < 0) {
        set_error_str("tsuki_cuda_mem_info: CUDA device not initialized");
        return -1;
    }
    int32_t rc = check_cuda(cudaSetDevice(s_active_device), "cudaSetDevice(mem_info)");
    if (rc != 0) return rc;
    size_t free_b = 0;
    size_t total_b = 0;
    rc = check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (rc != 0) return rc;
    if (free_bytes) *free_bytes = static_cast<uint64_t>(free_b);
    if (total_bytes) *total_bytes = static_cast<uint64_t>(total_b);
    return 0;
}

int32_t tsuki_cuda_sync(void) {
    return check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

// Row-major: C[m, n] = alpha * op(A) @ op(B) + beta * C[m, n]
// Implemented via column-major identity: C^T[n, m] = op(B)^T @ op(A)^T.
int32_t tsuki_gemm_bf16(
    int32_t m,
    int32_t n,
    int32_t k,
    const uint16_t* a,
    int32_t trans_a,
    const uint16_t* b,
    int32_t trans_b,
    uint16_t* c,
    float alpha,
    float beta
) {
    if (s_cublas == nullptr) {
        set_error_str("tsuki_gemm_bf16 called before tsuki_cuda_init");
        return -2;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        set_error_str("tsuki_gemm_bf16 requires m, n, k > 0");
        return -3;
    }
    int32_t a_ld = (trans_a != 0) ? m : k;
    int32_t b_ld = (trans_b != 0) ? k : n;
    return tsuki_lt_gemm_bf16_impl(m, n, k, a, a_ld, trans_a, b, b_ld, trans_b, c, n, false, alpha, beta);
}

int32_t tsuki_gemm_bf16_strided(
    int32_t m,
    int32_t n,
    int32_t k,
    const uint16_t* a,
    int32_t a_ld,
    int32_t trans_a,
    const uint16_t* b,
    int32_t b_ld,
    int32_t trans_b,
    uint16_t* c,
    int32_t c_ld,
    float alpha,
    float beta
) {
    if (s_cublas == nullptr) {
        set_error_str("tsuki_gemm_bf16_strided called before tsuki_cuda_init");
        return -2;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        set_error_str("tsuki_gemm_bf16_strided requires m, n, k > 0");
        return -3;
    }
    return tsuki_lt_gemm_bf16_impl(m, n, k, a, a_ld, trans_a, b, b_ld, trans_b, c, c_ld, false, alpha, beta);
}

int32_t tsuki_f32_to_bf16(const float* src, uint16_t* dst, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    if ((n & 7) == 0 && tsuki_is_aligned16(src) && tsuki_is_aligned16(dst)) {
        int64_t n8 = n >> 3;
        int64_t raw_blocks = (n8 + threads - 1) / threads;
        int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
        k_f32_to_bf16_vec8<<<blocks, threads>>>(src, dst, n8);
        return check_kernel("k_f32_to_bf16_vec8");
    }
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_f32_to_bf16<<<blocks, threads>>>(src, reinterpret_cast<__nv_bfloat16*>(dst), n);
    return check_kernel("k_f32_to_bf16");
}

int32_t tsuki_bf16_to_f32(const uint16_t* src, float* dst, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_bf16_to_f32<<<blocks, threads>>>(reinterpret_cast<const __nv_bfloat16*>(src), dst, n);
    return check_kernel("k_bf16_to_f32");
}

}  // extern "C"

__global__ void k_embedding_lookup_bf16(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out,
    int32_t seq_len,
    int32_t dim
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(seq_len) * dim;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t pos = idx; pos < total; pos += stride) {
        int32_t t = static_cast<int32_t>(pos / dim);
        int32_t d = static_cast<int32_t>(pos - static_cast<int64_t>(t) * dim);
        int32_t row = ids[t];
        out[pos] = table[static_cast<int64_t>(row) * dim + d];
    }
}

__global__ void k_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* out,
    int32_t rows,
    int32_t dim,
    float eps
) {
    __shared__ float s_sum[32];
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * dim;
    __nv_bfloat16* orow = out + static_cast<int64_t>(r) * dim;

    float local_sq = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = __bfloat162float(xr[j]);
        local_sq += v * v;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) {
        s_sum[warp] = local_sq;
    }
    __syncthreads();

    if (warp == 0) {
        int num_warps = (blockDim.x + 31) >> 5;
        float val = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) {
            s_sum[0] = rsqrtf(val / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = s_sum[0];
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = __bfloat162float(xr[j]) * inv_rms * __bfloat162float(weight[j]);
        orow[j] = __float2bfloat16_rn(v);
    }
}

__global__ void k_rope_1d_split_half_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float theta
) {
    int32_t half = head_dim >> 1;
    int64_t total_pairs = static_cast<int64_t>(seq_len) * n_heads * half;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    double log_theta = log(static_cast<double>(theta));

    for (int64_t p = idx; p < total_pairs; p += stride) {
        int32_t d = static_cast<int32_t>(p % half);
        int64_t tmp = p / half;
        int32_t h = static_cast<int32_t>(tmp % n_heads);
        int32_t t = static_cast<int32_t>(tmp / n_heads);

        double inv_freq = exp(-log_theta * (2.0 * static_cast<double>(d) / static_cast<double>(head_dim)));
        double angle = static_cast<double>(t) * inv_freq;
        float c = static_cast<float>(cos(angle));
        float s = static_cast<float>(sin(angle));

        int64_t base = (static_cast<int64_t>(t) * n_heads + h) * head_dim;
        float x0 = __bfloat162float(x[base + d]);
        float x1 = __bfloat162float(x[base + d + half]);

        out[base + d] = __float2bfloat16_rn(x0 * c - x1 * s);
        out[base + d + half] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
}

// One block per (q_head, q_idx); blockDim.x == 128 supports head_dim <= 128 cleanly.
__global__ void k_sdpa_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ mask_k,
    int32_t lq,
    int32_t lk,
    int32_t n_heads_q,
    int32_t n_heads_kv,
    int32_t head_dim,
    int32_t causal
) {
    __shared__ float s_dot[8];
    __shared__ float s_score;
    int32_t q_idx = static_cast<int32_t>(blockIdx.x);
    int32_t q_head = static_cast<int32_t>(blockIdx.y);
    if (q_idx >= lq || q_head >= n_heads_q) return;

    int32_t d = static_cast<int32_t>(threadIdx.x);
    int32_t group_sz = n_heads_q / n_heads_kv;
    int32_t kv_head = q_head / group_sz;
    float scale = rsqrtf(static_cast<float>(head_dim));

    float q_val = (d < head_dim)
        ? __bfloat162float(q[(static_cast<int64_t>(q_idx) * n_heads_q + q_head) * head_dim + d])
        : 0.0f;

    float m_prev = -1.0e30f;
    float l_prev = 0.0f;
    float acc = 0.0f;

    int32_t k_limit = causal ? min(lk, q_idx + 1) : lk;
    int lane = d & 31;
    int warp = d >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    for (int32_t j = 0; j < k_limit; ++j) {
        if (mask_k != nullptr && mask_k[j] == 0) {
            continue;
        }
        int64_t kv_base = (static_cast<int64_t>(j) * n_heads_kv + kv_head) * head_dim;
        float k_val = (d < head_dim) ? __bfloat162float(k[kv_base + d]) : 0.0f;
        float partial = q_val * k_val;

        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xFFFFFFFFu, partial, off);
        }
        if (lane == 0) {
            s_dot[warp] = partial;
        }
        __syncthreads();

        if (warp == 0) {
            float tot = (lane < num_warps) ? s_dot[lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
            }
            if (lane == 0) {
                s_score = tot * scale;
            }
        }
        __syncthreads();

        float score = s_score;
        float m_new = fmaxf(m_prev, score);
        float alpha = (l_prev > 0.0f) ? expf(m_prev - m_new) : 0.0f;
        float p = expf(score - m_new);
        float v_val = (d < head_dim) ? __bfloat162float(v[kv_base + d]) : 0.0f;

        acc = acc * alpha + p * v_val;
        l_prev = l_prev * alpha + p;
        m_prev = m_new;
    }

    if (d < head_dim) {
        float res = (l_prev > 0.0f) ? (acc / l_prev) : 0.0f;
        out[(static_cast<int64_t>(q_idx) * n_heads_q + q_head) * head_dim + d] =
            __float2bfloat16_rn(res);
    }
}

__global__ void k_swiglu_bf16(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float silu = g / (1.0f + expf(-g));
        out[i] = __float2bfloat16_rn(silu * u);
    }
}

// (BF16 pack/unpack helpers moved earlier in file)

__device__ __forceinline__ void tsuki_gelu_cdf_exp(float v, float& out_cdf, float& out_e) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    constexpr float kNegHalfLog2E = -0.7213475204444817f;  // -0.5 * log2(e)
    float ax = fabsf(v) * kInvSqrt2;
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float e = exp2f(kNegHalfLog2E * (v * v));
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erfc_ax = e * poly;
    out_cdf = (v >= 0.0f) ? (1.0f - 0.5f * erfc_ax) : (0.5f * erfc_ax);
    out_e = e;
}

__device__ __forceinline__ float tsuki_gelu_f32(float v) {
    float cdf, e;
    tsuki_gelu_cdf_exp(v, cdf, e);
    return v * cdf;
}

__device__ __forceinline__ float tsuki_gelu_bwd_f32(float dy, float v) {
    constexpr float kInvSqrt2Pi = 0.39894228040143267794f;
    float cdf, e;
    tsuki_gelu_cdf_exp(v, cdf, e);
    float pdf = kInvSqrt2Pi * e;
    return dy * (cdf + v * pdf);
}

__global__ void k_gelu_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        out[i] = __float2bfloat16_rn(tsuki_gelu_f32(__bfloat162float(x[i])));
    }
}

__global__ void k_gelu_bf16_vec8(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int64_t n8
) {
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint4* ov = reinterpret_cast<uint4*>(out);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n8; i += stride) {
        float vals[8];
        tsuki_unpack_bf16x8(xv[i], vals);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = tsuki_gelu_f32(vals[k]);
        }
        ov[i] = tsuki_pack_bf16x8_f32(vals);
    }
}

__global__ void k_silu_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        float v = __bfloat162float(x[i]);
        out[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
    }
}

__global__ void k_add_inplace_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

__global__ void k_add_bias_bf16(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int32_t rows,
    int32_t dim
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(rows) * dim;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int32_t col = static_cast<int32_t>(i % dim);
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(bias[col]));
    }
}

__global__ void k_mask_zero_bf16(
    __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ mask,
    int32_t seq_len,
    int32_t dim
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(seq_len) * dim;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int32_t t = static_cast<int32_t>(i / dim);
        if (mask[t] == 0) {
            x[i] = __float2bfloat16_rn(0.0f);
        }
    }
}

extern "C" {

int32_t tsuki_embedding_lookup_bf16(
    const uint16_t* table,
    const int32_t* ids,
    uint16_t* out,
    int32_t seq_len,
    int32_t dim
) {
    int64_t total = static_cast<int64_t>(seq_len) * dim;
    if (total <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_embedding_lookup_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(table),
        ids,
        reinterpret_cast<__nv_bfloat16*>(out),
        seq_len,
        dim
    );
    return check_kernel("k_embedding_lookup_bf16");
}

int32_t tsuki_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t* out,
    int32_t rows,
    int32_t dim,
    float eps
) {
    if (rows <= 0 || dim <= 0) return 0;
    const int threads = 256;
    k_rmsnorm_bf16<<<rows, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(weight),
        reinterpret_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        eps
    );
    return check_kernel("k_rmsnorm_bf16");
}

int32_t tsuki_rope_1d_split_half_bf16(
    const uint16_t* x,
    uint16_t* out,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float theta
) {
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) {
        set_error_str("tsuki_rope_1d_split_half_bf16 requires positive seq_len/n_heads and positive even head_dim");
        return -3;
    }
    int64_t total_pairs = static_cast<int64_t>(seq_len) * n_heads * (head_dim >> 1);
    const int threads = 256;
    int64_t raw_blocks = (total_pairs + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_rope_1d_split_half_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(out),
        seq_len,
        n_heads,
        head_dim,
        theta
    );
    return check_kernel("k_rope_1d_split_half_bf16");
}

int32_t tsuki_sdpa_bf16(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    uint16_t* out,
    const uint8_t* mask_k,
    int32_t lq,
    int32_t lk,
    int32_t n_heads_q,
    int32_t n_heads_kv,
    int32_t head_dim,
    int32_t causal
) {
    if (lq <= 0 || lk <= 0 || n_heads_q <= 0 || n_heads_kv <= 0 || head_dim <= 0) {
        set_error_str("tsuki_sdpa_bf16 requires positive lq, lk, n_heads_q, n_heads_kv, head_dim");
        return -3;
    }
    if ((n_heads_q % n_heads_kv) != 0) {
        set_error_str("tsuki_sdpa_bf16 requires n_heads_q divisible by n_heads_kv");
        return -3;
    }
    if ((head_dim & 1) != 0 || head_dim > 128) {
        set_error_str("tsuki_sdpa_bf16 supports even head_dim in [2, 128]");
        return -3;
    }
    dim3 grid(static_cast<unsigned int>(lq), static_cast<unsigned int>(n_heads_q), 1);
    const int threads = 128;
    k_sdpa_bf16<<<grid, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(q),
        reinterpret_cast<const __nv_bfloat16*>(k),
        reinterpret_cast<const __nv_bfloat16*>(v),
        reinterpret_cast<__nv_bfloat16*>(out),
        mask_k,
        lq,
        lk,
        n_heads_q,
        n_heads_kv,
        head_dim,
        causal
    );
    return check_kernel("k_sdpa_bf16");
}

int32_t tsuki_swiglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_swiglu_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate),
        reinterpret_cast<const __nv_bfloat16*>(up),
        reinterpret_cast<__nv_bfloat16*>(out),
        n
    );
    return check_kernel("k_swiglu_bf16");
}

int32_t tsuki_gelu_bf16(const uint16_t* x, uint16_t* out, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    if ((n & 7) == 0 && tsuki_is_aligned16(x) && tsuki_is_aligned16(out)) {
        int64_t n8 = n >> 3;
        int64_t raw_blocks = (n8 + threads - 1) / threads;
        int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
        k_gelu_bf16_vec8<<<blocks, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_bfloat16*>(out),
            n8
        );
        return check_kernel("k_gelu_bf16_vec8");
    }
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_gelu_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(out),
        n
    );
    return check_kernel("k_gelu_bf16");
}

int32_t tsuki_add_inplace_bf16(uint16_t* dst, const uint16_t* src, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_add_inplace_bf16<<<blocks, threads>>>(
        reinterpret_cast<__nv_bfloat16*>(dst),
        reinterpret_cast<const __nv_bfloat16*>(src),
        n
    );
    return check_kernel("k_add_inplace_bf16");
}

int32_t tsuki_add_bias_bf16(uint16_t* x, const uint16_t* bias, int32_t rows, int32_t dim) {
    int64_t total = static_cast<int64_t>(rows) * dim;
    if (total <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_add_bias_bf16<<<blocks, threads>>>(
        reinterpret_cast<__nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(bias),
        rows,
        dim
    );
    return check_kernel("k_add_bias_bf16");
}

int32_t tsuki_mask_zero_bf16(uint16_t* x, const uint8_t* mask, int32_t seq_len, int32_t dim) {
    int64_t total = static_cast<int64_t>(seq_len) * dim;
    if (total <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_mask_zero_bf16<<<blocks, threads>>>(
        reinterpret_cast<__nv_bfloat16*>(x),
        mask,
        seq_len,
        dim
    );
    return check_kernel("k_mask_zero_bf16");
}

}  // extern "C"

__global__ void k_vae_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int32_t rows,
    int32_t dim,
    int32_t apply_silu
) {
    __shared__ float s_sum[32];
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * dim;
    __nv_bfloat16* orow = out + static_cast<int64_t>(r) * dim;

    float local_sq = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = __bfloat162float(xr[j]);
        local_sq += v * v;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) {
        s_sum[warp] = local_sq;
    }
    __syncthreads();

    if (warp == 0) {
        int num_warps = (blockDim.x + 31) >> 5;
        float val = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) {
            // Matches torch.nn.functional.normalize(x, p=2, dim=-1, eps=1e-12) * sqrt(dim) in BF16 (compiled with --use_fast_math)
            float denom = fmaxf(sqrtf(val), 1e-12f);
            s_sum[0] = sqrtf(static_cast<float>(dim)) / denom;
        }
    }
    __syncthreads();

    float scale = s_sum[0];
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = __bfloat162float(xr[j]) * scale * __bfloat162float(gamma[j]);
        if (apply_silu != 0) {
            v = v / (1.0f + expf(-v));
        }
        orow[j] = __float2bfloat16_rn(v);
    }
}

__global__ void k_im2col_nhwc_bf16(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ col,
    int32_t h_in,
    int32_t w_in,
    int32_t c_in,
    int32_t w_out,
    int32_t y_start,
    int32_t y_count,
    int32_t stride,
    int32_t pad_top,
    int32_t pad_left
) {
    int64_t k_dim = static_cast<int64_t>(9) * c_in;
    int64_t total = static_cast<int64_t>(y_count) * w_out * k_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t gstride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t p = idx; p < total; p += gstride) {
        int32_t c = static_cast<int32_t>(p % c_in);
        int64_t tmp = p / c_in;
        int32_t kk = static_cast<int32_t>(tmp % 9);
        int64_t px = tmp / 9;
        int32_t x_out = static_cast<int32_t>(px % w_out);
        int32_t y_rel = static_cast<int32_t>(px / w_out);
        int32_t y_out = y_start + y_rel;

        int32_t kh = kk / 3;
        int32_t kw = kk - kh * 3;
        int32_t iy = y_out * stride + kh - pad_top;
        int32_t ix = x_out * stride + kw - pad_left;

        if (iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
            col[p] = x[(static_cast<int64_t>(iy) * w_in + ix) * c_in + c];
        } else {
            col[p] = __float2bfloat16_rn(0.0f);
        }
    }
}

__global__ void k_split_qkv_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    int32_t rows,
    int32_t dim
) {
    int64_t total = static_cast<int64_t>(rows) * dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    int64_t row_stride = static_cast<int64_t>(3) * dim;

    for (int64_t p = idx; p < total; p += stride) {
        int32_t r = static_cast<int32_t>(p / dim);
        int32_t c = static_cast<int32_t>(p - static_cast<int64_t>(r) * dim);
        int64_t src_base = static_cast<int64_t>(r) * row_stride + c;
        q[p] = qkv[src_base];
        k[p] = qkv[src_base + dim];
        v[p] = qkv[src_base + 2 * dim];
    }
}

__global__ void k_softmax_rows_bf16(
    __nv_bfloat16* __restrict__ x,
    int32_t rows,
    int32_t cols
) {
    __shared__ float s_buf[32];
    __shared__ float s_scalar;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows || cols <= 0) return;

    __nv_bfloat16* row = x + static_cast<int64_t>(r) * cols;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    // Pass 1: max
    float local_max = -1.0e30f;
    for (int32_t j = threadIdx.x; j < cols; j += blockDim.x) {
        local_max = fmaxf(local_max, __bfloat162float(row[j]));
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFFu, local_max, off));
    }
    if (lane == 0) {
        s_buf[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < num_warps) ? s_buf[lane] : -1.0e30f;
        for (int off = 16; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_down_sync(0xFFFFFFFFu, m, off));
        }
        if (lane == 0) {
            s_scalar = m;
        }
    }
    __syncthreads();
    float row_max = s_scalar;
    __syncthreads();

    // Pass 2: sum(exp(x - max))
    float local_sum = 0.0f;
    for (int32_t j = threadIdx.x; j < cols; j += blockDim.x) {
        local_sum += expf(__bfloat162float(row[j]) - row_max);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0) {
        s_buf[warp] = local_sum;
    }
    __syncthreads();
    if (warp == 0) {
        float s = (lane < num_warps) ? s_buf[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            s += __shfl_down_sync(0xFFFFFFFFu, s, off);
        }
        if (lane == 0) {
            if (isnan(s)) {
                s_scalar = s;
            } else if (s > 0.0f) {
                s_scalar = 1.0f / s;
            } else {
                s_scalar = 0.0f;
            }
        }
    }
    __syncthreads();
    float inv_sum = s_scalar;
    __syncthreads();

    // Pass 3: normalize
    for (int32_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float p = expf(__bfloat162float(row[j]) - row_max) * inv_sum;
        row[j] = __float2bfloat16_rn(p);
    }
}

__constant__ float c_wan21_mean[16] = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f, -0.1745f, 0.9653f, -0.1517f, 1.5508f,
     0.4134f, -0.0715f, 0.5517f, -0.3632f, -0.1922f, -0.9497f, 0.2503f, -0.2921f
};

__constant__ float c_wan21_std[16] = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f
};

__global__ void k_wan21_normalize_latent_bf16(
    const __nv_bfloat16* __restrict__ mu_nhwc,
    __nv_bfloat16* __restrict__ out_nchw,
    int32_t h,
    int32_t w,
    int32_t in_channels
) {
    int64_t hw = static_cast<int64_t>(h) * w;
    int64_t total = static_cast<int64_t>(16) * hw;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    for (int64_t p = idx; p < total; p += stride) {
        int32_t c = static_cast<int32_t>(p / hw);
        int64_t spatial = p - static_cast<int64_t>(c) * hw;
        float val = __bfloat162float(mu_nhwc[spatial * in_channels + c]);
        float norm = (val - c_wan21_mean[c]) / c_wan21_std[c];
        out_nchw[p] = __float2bfloat16_rn(norm);
    }
}

extern "C" {

int32_t tsuki_vae_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* gamma,
    uint16_t* out,
    int32_t rows,
    int32_t dim,
    int32_t apply_silu
) {
    if (rows <= 0 || dim <= 0) return 0;
    const int threads = 256;
    k_vae_rmsnorm_bf16<<<rows, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(gamma),
        reinterpret_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        apply_silu
    );
    return check_kernel("k_vae_rmsnorm_bf16");
}

int32_t tsuki_im2col_nhwc_bf16(
    const uint16_t* x,
    uint16_t* col,
    int32_t h_in,
    int32_t w_in,
    int32_t c_in,
    int32_t h_out,
    int32_t w_out,
    int32_t y_start,
    int32_t y_count,
    int32_t stride,
    int32_t pad_top,
    int32_t pad_left
) {
    (void)h_out;
    int64_t total = static_cast<int64_t>(y_count) * w_out * 9 * c_in;
    if (total <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_im2col_nhwc_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(col),
        h_in,
        w_in,
        c_in,
        w_out,
        y_start,
        y_count,
        stride,
        pad_top,
        pad_left
    );
    return check_kernel("k_im2col_nhwc_bf16");
}

int32_t tsuki_split_qkv_bf16(
    const uint16_t* qkv,
    uint16_t* q,
    uint16_t* k,
    uint16_t* v,
    int32_t rows,
    int32_t dim
) {
    int64_t total = static_cast<int64_t>(rows) * dim;
    if (total <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_split_qkv_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv),
        reinterpret_cast<__nv_bfloat16*>(q),
        reinterpret_cast<__nv_bfloat16*>(k),
        reinterpret_cast<__nv_bfloat16*>(v),
        rows,
        dim
    );
    return check_kernel("k_split_qkv_bf16");
}

int32_t tsuki_softmax_rows_bf16(uint16_t* x, int32_t rows, int32_t cols) {
    if (rows <= 0 || cols <= 0) return 0;
    const int threads = 256;
    k_softmax_rows_bf16<<<rows, threads>>>(reinterpret_cast<__nv_bfloat16*>(x), rows, cols);
    return check_kernel("k_softmax_rows_bf16");
}

int32_t tsuki_wan21_normalize_latent_bf16(
    const uint16_t* mu_nhwc,
    uint16_t* out_nchw,
    int32_t h,
    int32_t w,
    int32_t in_channels
) {
    int64_t total = static_cast<int64_t>(16) * h * w;
    if (total <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_wan21_normalize_latent_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(mu_nhwc),
        reinterpret_cast<__nv_bfloat16*>(out_nchw),
        h,
        w,
        in_channels
    );
    return check_kernel("k_wan21_normalize_latent_bf16");
}

}  // extern "C"

// === Milestone 2: Anima DiT kernels & batched Tensor Core SDPA ===

__global__ void k_dit_patchify_bf16(
    const __nv_bfloat16* __restrict__ latent,
    __nv_bfloat16* __restrict__ patches,
    int32_t t_frames,
    int32_t h,
    int32_t w
) {
    int32_t hp = h >> 1;
    int32_t wp = w >> 1;
    int64_t n_tok = static_cast<int64_t>(t_frames) * hp * wp;
    int64_t total = n_tok * 68;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t f = static_cast<int32_t>(p % 68);
        int64_t tok = p / 68;
        int32_t c = f >> 2;
        if (c == 16) {
            patches[p] = __float2bfloat16_rn(0.0f);
            continue;
        }
        int32_t rem = f & 3;
        int32_t dy = rem >> 1;
        int32_t dx = rem & 1;

        int32_t px = static_cast<int32_t>(tok % wp);
        int64_t tmp = tok / wp;
        int32_t py = static_cast<int32_t>(tmp % hp);
        int32_t tf = static_cast<int32_t>(tmp / hp);

        int64_t src_idx = (((static_cast<int64_t>(c) * t_frames + tf) * h + (py * 2 + dy)) * w) + (px * 2 + dx);
        patches[p] = latent[src_idx];
    }
}

__global__ void k_dit_unpatchify_bf16(
    const __nv_bfloat16* __restrict__ tokens,
    __nv_bfloat16* __restrict__ out,
    int32_t t_frames,
    int32_t h,
    int32_t w
) {
    int32_t hp = h >> 1;
    int32_t wp = w >> 1;
    int64_t total = static_cast<int64_t>(16) * t_frames * h * w;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t x = static_cast<int32_t>(p % w);
        int64_t tmp = p / w;
        int32_t y = static_cast<int32_t>(tmp % h);
        tmp /= h;
        int32_t tf = static_cast<int32_t>(tmp % t_frames);
        int32_t c = static_cast<int32_t>(tmp / t_frames);

        int32_t py = y >> 1;
        int32_t dy = y & 1;
        int32_t px = x >> 1;
        int32_t dx = x & 1;

        int64_t tok = (static_cast<int64_t>(tf) * hp + py) * wp + px;
        int32_t f = ((dy * 2 + dx) * 16) + c;
        out[p] = tokens[tok * 64 + f];
    }
}

__global__ void k_layernorm_adaln_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    float eps
) {
    __shared__ float s_sum[32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * dim;
    __nv_bfloat16* orow = out + static_cast<int64_t>(r) * dim;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    float local_sum = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        local_sum += __bfloat162float(xr[j]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0) s_sum[warp] = local_sum;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) s_mean = val / static_cast<float>(dim);
    }
    __syncthreads();

    float mean = s_mean;
    float local_var = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float d = __bfloat162float(xr[j]) - mean;
        local_var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_var += __shfl_down_sync(0xFFFFFFFFu, local_var, off);
    }
    if (lane == 0) s_sum[warp] = local_var;
    __syncthreads();

    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        }
        if (lane == 0) s_inv_std = rsqrtf(val / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    int32_t tf = r / tokens_per_frame;
    const __nv_bfloat16* mt = mod + static_cast<int64_t>(tf) * mod_stride;

    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        // LayerNorm(x) rounded to BF16 then FP32 affine (1 + scale) + shift
        float norm_bf = __bfloat162float(__float2bfloat16_rn((__bfloat162float(xr[j]) - mean) * inv_std));
        float shift = __bfloat162float(mt[j]);
        float scale = __bfloat162float(mt[dim + j]);
        float val = norm_bf * (1.0f + scale) + shift;
        orow[j] = __float2bfloat16_rn(val);
    }
}

__device__ __forceinline__ void tsuki_ln_fwd_sum_stats_256(
    const float xv[8],
    bool active,
    int32_t dim,
    float eps,
    float* s_sum,
    float& out_mean,
    float& out_inv_std
) {
    int32_t t = static_cast<int32_t>(threadIdx.x);
    int32_t lane = t & 31;
    int32_t warp = t >> 5;
    float inv_dim = 1.0f / static_cast<float>(dim);

    float local_sum = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            local_sum += xv[k];
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    if (lane == 0) s_sum[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_sum[8] = val * inv_dim;
    }
    __syncthreads();
    float mean = s_sum[8];

    float local_var = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float d = xv[k] - mean;
            local_var += d * d;
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_var += __shfl_down_sync(0xFFFFFFFFu, local_var, off);
    if (lane == 0) s_sum[warp] = local_var;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_sum[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_sum[9] = rsqrtf(val * inv_dim + eps);
    }
    __syncthreads();
    out_mean = mean;
    out_inv_std = s_sum[9];
}

__global__ void k_layernorm_adaln_bf16_vec8(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    float eps
) {
    __shared__ float s_sum[10];

    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    int32_t dim8 = dim >> 3;
    int32_t t = static_cast<int32_t>(threadIdx.x);
    bool active = (t < dim8);
    const uint4* xr8 = reinterpret_cast<const uint4*>(x) + static_cast<int64_t>(r) * dim8;
    uint4* orow8 = reinterpret_cast<uint4*>(out) + static_cast<int64_t>(r) * dim8;

    float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        tsuki_unpack_bf16x8(xr8[t], xv);
    }
    float mean = 0.0f, inv_std = 1.0f;
    tsuki_ln_fwd_sum_stats_256(xv, active, dim, eps, s_sum, mean, inv_std);

    if (!active) return;
    int32_t tf = (r < tokens_per_frame) ? 0 : (r / tokens_per_frame);
    const uint4* mt8 = reinterpret_cast<const uint4*>(mod) + static_cast<int64_t>(tf) * (mod_stride >> 3);
    float sh[8];
    float sc[8];
    tsuki_unpack_bf16x8(mt8[t], sh);
    tsuki_unpack_bf16x8(mt8[dim8 + t], sc);
    float ov[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float norm_bf = __bfloat162float(__float2bfloat16_rn((xv[k] - mean) * inv_std));
        ov[k] = norm_bf * (1.0f + sc[k]) + sh[k];
    }
    orow8[t] = tsuki_pack_bf16x8_f32(ov);
}

__global__ void k_gated_residual_add_out_bf16(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* x_out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    int32_t gate_offset
) {
    int64_t total = static_cast<int64_t>(rows) * dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t col = static_cast<int32_t>(p % dim);
        int32_t row = static_cast<int32_t>(p / dim);
        int32_t tf = (row < tokens_per_frame) ? 0 : (row / tokens_per_frame);
        float gate = __bfloat162float(mod[static_cast<int64_t>(tf) * mod_stride + gate_offset + col]);
        float res = __bfloat162float(x_in[p]) + gate * __bfloat162float(sub[p]);
        x_out[p] = __float2bfloat16_rn(res);
    }
}

__global__ void k_gated_residual_add_out_bf16_vec8(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* x_out,
    int32_t rows,
    int32_t dim8,
    int32_t tokens_per_frame,
    int32_t mod8_stride,
    int32_t gate8_offset
) {
    int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) return;
    int32_t tf = (row < tokens_per_frame) ? 0 : (row / tokens_per_frame);
    int64_t row_off = static_cast<int64_t>(row) * dim8;
    const uint4* xi8 = reinterpret_cast<const uint4*>(x_in) + row_off;
    const uint4* sub8 = reinterpret_cast<const uint4*>(sub) + row_off;
    const uint4* gate8 = reinterpret_cast<const uint4*>(mod) + static_cast<int64_t>(tf) * mod8_stride + gate8_offset;
    uint4* xo8 = reinterpret_cast<uint4*>(x_out) + row_off;

    for (int32_t c8 = static_cast<int32_t>(threadIdx.x); c8 < dim8; c8 += static_cast<int32_t>(blockDim.x)) {
        float xv[8], sv[8], gv[8], ov[8];
        tsuki_unpack_bf16x8(xi8[c8], xv);
        tsuki_unpack_bf16x8(sub8[c8], sv);
        tsuki_unpack_bf16x8(gate8[c8], gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov[k] = xv[k] + gv[k] * sv[k];
        }
        xo8[c8] = tsuki_pack_bf16x8_f32(ov);
    }
}

__global__ void k_gated_residual_add_layernorm_adaln_bf16_scalar(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ mod_gate,
    const __nv_bfloat16* __restrict__ mod_ln,
    __nv_bfloat16* x_out,
    __nv_bfloat16* __restrict__ norm_out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_gate_stride,
    int32_t gate_offset,
    int32_t mod_ln_stride,
    float eps
) {
    __shared__ float s_sum[32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    int32_t tf = (r < tokens_per_frame) ? 0 : (r / tokens_per_frame);
    int64_t row_off = static_cast<int64_t>(r) * dim;
    const __nv_bfloat16* xin_r = x_in + row_off;
    const __nv_bfloat16* sub_r = sub + row_off;
    const __nv_bfloat16* mg = mod_gate + static_cast<int64_t>(tf) * mod_gate_stride + gate_offset;
    const __nv_bfloat16* mln = mod_ln + static_cast<int64_t>(tf) * mod_ln_stride;
    __nv_bfloat16* xout_r = x_out + row_off;
    __nv_bfloat16* nout_r = norm_out + row_off;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    float local_sum = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        __nv_bfloat16 xres_bf = __float2bfloat16_rn(__bfloat162float(xin_r[j]) + __bfloat162float(mg[j]) * __bfloat162float(sub_r[j]));
        xout_r[j] = xres_bf;
        local_sum += __bfloat162float(xres_bf);
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    if (lane == 0) s_sum[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_mean = val / static_cast<float>(dim);
    }
    __syncthreads();

    float mean = s_mean;
    float local_var = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float d = __bfloat162float(xout_r[j]) - mean;
        local_var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) local_var += __shfl_down_sync(0xFFFFFFFFu, local_var, off);
    if (lane == 0) s_sum[warp] = local_var;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_inv_std = rsqrtf(val / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float norm_bf = __bfloat162float(__float2bfloat16_rn((__bfloat162float(xout_r[j]) - mean) * inv_std));
        float shift = __bfloat162float(mln[j]);
        float scale = __bfloat162float(mln[dim + j]);
        nout_r[j] = __float2bfloat16_rn(norm_bf * (1.0f + scale) + shift);
    }
}

__global__ void k_gated_residual_add_layernorm_adaln_bf16_vec8(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ mod_gate,
    const __nv_bfloat16* __restrict__ mod_ln,
    __nv_bfloat16* x_out,
    __nv_bfloat16* __restrict__ norm_out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_gate_stride,
    int32_t gate_offset,
    int32_t mod_ln_stride,
    float eps
) {
    __shared__ float s_sum[10];

    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    int32_t dim8 = dim >> 3;
    int32_t t = static_cast<int32_t>(threadIdx.x);
    bool active = (t < dim8);
    int32_t tf = (r < tokens_per_frame) ? 0 : (r / tokens_per_frame);
    int64_t row_off8 = static_cast<int64_t>(r) * dim8;

    const uint4* xin8 = reinterpret_cast<const uint4*>(x_in) + row_off8;
    const uint4* sub8 = reinterpret_cast<const uint4*>(sub) + row_off8;
    const uint4* gate8 = reinterpret_cast<const uint4*>(mod_gate) + static_cast<int64_t>(tf) * (mod_gate_stride >> 3) + (gate_offset >> 3);
    const uint4* mln8 = reinterpret_cast<const uint4*>(mod_ln) + static_cast<int64_t>(tf) * (mod_ln_stride >> 3);
    uint4* xout8 = reinterpret_cast<uint4*>(x_out) + row_off8;
    uint4* nout8 = reinterpret_cast<uint4*>(norm_out) + row_off8;

    float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        float xi[8], sv[8], gv[8], res[8];
        tsuki_unpack_bf16x8(xin8[t], xi);
        tsuki_unpack_bf16x8(sub8[t], sv);
        tsuki_unpack_bf16x8(gate8[t], gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            res[k] = xi[k] + gv[k] * sv[k];
        }
        uint4 xout_packed = tsuki_pack_bf16x8_f32(res);
        xout8[t] = xout_packed;
        tsuki_unpack_bf16x8(xout_packed, xv);
    }

    float mean = 0.0f, inv_std = 1.0f;
    tsuki_ln_fwd_sum_stats_256(xv, active, dim, eps, s_sum, mean, inv_std);

    if (!active) return;
    float sh[8], sc[8], ov[8];
    tsuki_unpack_bf16x8(mln8[t], sh);
    tsuki_unpack_bf16x8(mln8[dim8 + t], sc);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float norm_bf = __bfloat162float(__float2bfloat16_rn((xv[k] - mean) * inv_std));
        ov[k] = norm_bf * (1.0f + sc[k]) + sh[k];
    }
    nout8[t] = tsuki_pack_bf16x8_f32(ov);
}

// blockIdx.x = tok in [0..seq_len), blockIdx.y = head in [0..n_heads), blockDim.x = 128
// Non-restrict pointers allow safe in-place execution (x_lhd == out_lhd).
__global__ void k_dit_qk_norm_rope3d_lhd_bf16(
    const __nv_bfloat16* x_lhd,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* out_lhd,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_inv_rms;
    __shared__ float s_norm[128];

    int32_t tok = static_cast<int32_t>(blockIdx.x);
    int32_t head = static_cast<int32_t>(blockIdx.y);
    int32_t d = static_cast<int32_t>(threadIdx.x);
    if (tok >= seq_len || head >= n_heads) return;

    int64_t lhd_idx = (static_cast<int64_t>(tok) * n_heads + head) * head_dim + d;
    float v = 0.0f;
    if (d < head_dim) {
        v = __bfloat162float(x_lhd[lhd_idx]);
    }
    float sq = v * v;
    int lane = d & 31;
    int warp = d >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) s_inv_rms = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (d < head_dim) {
        s_norm[d] = (v * s_inv_rms) * __bfloat162float(norm_weight[d]);
    }
    __syncthreads();

    if (d < head_dim) {
        float out_val = s_norm[d];
        if (rope_cos != nullptr && rope_sin != nullptr) {
            int32_t half = head_dim >> 1;
            int32_t d_pair = (d < half) ? d : (d - half);
            float c = rope_cos[static_cast<int64_t>(tok) * half + d_pair];
            float s = rope_sin[static_cast<int64_t>(tok) * half + d_pair];
            float partner = (d < half) ? -s_norm[d + half] : s_norm[d - half];
            out_val = out_val * c + partner * s;
        }
        out_lhd[lhd_idx] = __float2bfloat16_rn(out_val);
    }
}

__device__ __forceinline__ void tsuki_unpack_bf16x2_u32(uint32_t p, float& lo, float& hi) {
    lo = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(p & 0xFFFFu)));
    hi = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(p >> 16)));
}

template <bool FUSED_QK>
__device__ __forceinline__ void tsuki_qk_norm_rope_hd128_tensor(
    const uint16_t* x_lhd,
    const uint16_t* __restrict__ w,
    uint16_t* out_lhd,
    int32_t tok,
    int32_t n_heads,
    int32_t warp,
    int32_t lane,
    bool has_rope,
    float c0,
    float c1,
    float s0,
    float s1,
    float eps,
    int64_t in_row_stride,
    int64_t out_row_stride
) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w);
    float w0, w1, w2, w3;
    tsuki_unpack_bf16x2_u32(w32[lane], w0, w1);
    tsuki_unpack_bf16x2_u32(w32[32 + lane], w2, w3);

    const int64_t default_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t in_stride32 = ((in_row_stride > 0) ? in_row_stride : default_stride) >> 1;
    const int64_t out_stride32 = ((out_row_stride > 0) ? out_row_stride : default_stride) >> 1;
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_lhd) + static_cast<int64_t>(tok) * in_stride32;
    uint32_t* o32 = reinterpret_cast<uint32_t*>(out_lhd) + static_cast<int64_t>(tok) * out_stride32;
    (void)FUSED_QK;

    for (int32_t head = warp; head < n_heads; head += 8) {
        int64_t h_off = static_cast<int64_t>(head) * 64 + lane;
        float v0, v1, v2, v3;
        tsuki_unpack_bf16x2_u32(x32[h_off], v0, v1);
        tsuki_unpack_bf16x2_u32(x32[h_off + 32], v2, v3);

        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        float inv_rms = rsqrtf(sq * 0.0078125f + eps);

        float n0 = (v0 * inv_rms) * w0;
        float n1 = (v1 * inv_rms) * w1;
        float n2 = (v2 * inv_rms) * w2;
        float n3 = (v3 * inv_rms) * w3;

        float o0 = n0, o1 = n1, o2 = n2, o3 = n3;
        if (has_rope) {
            o0 = n0 * c0 - n2 * s0;
            o1 = n1 * c1 - n3 * s1;
            o2 = n2 * c0 + n0 * s0;
            o3 = n3 * c1 + n1 * s1;
        }
        o32[h_off] = tsuki_pack_bf16x2_f32(o0, o1);
        o32[h_off + 32] = tsuki_pack_bf16x2_f32(o2, o3);
    }
}

// Warp-per-head QK-Norm + 3D RoPE forward for head_dim=128 (0 SMEM, 0 syncthreads, uint32 BF16x2 vectorized)
// Grid: (seq_len), Block: 256 (8 warps)
__global__ void k_dit_qk_norm_rope3d_lhd_bf16_hd128(
    const uint16_t* x_lhd,
    const uint16_t* __restrict__ norm_weight,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint16_t* out_lhd,
    int32_t seq_len,
    int32_t n_heads,
    float eps
) {
    int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= seq_len) return;
    int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    bool has_rope = (rope_cos != nullptr && rope_sin != nullptr);
    float c0 = 1.0f, c1 = 1.0f, s0 = 0.0f, s1 = 0.0f;
    if (has_rope) {
        int64_t r_off = static_cast<int64_t>(tok) * 32 + lane;
        float2 c2 = reinterpret_cast<const float2*>(rope_cos)[r_off];
        float2 s2 = reinterpret_cast<const float2*>(rope_sin)[r_off];
        c0 = c2.x;
        c1 = c2.y;
        s0 = s2.x;
        s1 = s2.y;
    }
    tsuki_qk_norm_rope_hd128_tensor<false>(
        x_lhd, norm_weight, out_lhd, tok, n_heads, warp, lane, has_rope, c0, c1, s0, s1, eps, 0, 0
    );
}

// Fused Self-Attention Q+K QK-Norm + 3D RoPE forward for head_dim=128 (loads RoPE cos/sin once for both Q and K)
// Grid: (seq_len), Block: 256 (8 warps)
__global__ void k_dit_qk_norm_rope3d_qk_lhd_bf16_hd128(
    const uint16_t* q_lhd,
    const uint16_t* __restrict__ q_norm_weight,
    uint16_t* q_out_lhd,
    const uint16_t* k_lhd,
    const uint16_t* __restrict__ k_norm_weight,
    uint16_t* k_out_lhd,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int32_t seq_len,
    int32_t n_heads,
    float eps,
    int64_t in_row_stride,
    int64_t out_row_stride
) {
    int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= seq_len) return;
    int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    bool has_rope = (rope_cos != nullptr && rope_sin != nullptr);
    float c0 = 1.0f, c1 = 1.0f, s0 = 0.0f, s1 = 0.0f;
    if (has_rope) {
        int64_t r_off = static_cast<int64_t>(tok) * 32 + lane;
        float2 c2 = reinterpret_cast<const float2*>(rope_cos)[r_off];
        float2 s2 = reinterpret_cast<const float2*>(rope_sin)[r_off];
        c0 = c2.x;
        c1 = c2.y;
        s0 = s2.x;
        s1 = s2.y;
    }
    tsuki_qk_norm_rope_hd128_tensor<true>(
        q_lhd, q_norm_weight, q_out_lhd, tok, n_heads, warp, lane, has_rope, c0, c1, s0, s1, eps,
        in_row_stride, out_row_stride
    );
    tsuki_qk_norm_rope_hd128_tensor<true>(
        k_lhd, k_norm_weight, k_out_lhd, tok, n_heads, warp, lane, has_rope, c0, c1, s0, s1, eps,
        in_row_stride, out_row_stride
    );
}

// blockIdx.x = tok in [0..seq_len), blockIdx.y = head in [0..n_heads), blockDim.x = 128
__global__ void k_dit_qk_norm_rope3d_transpose_bf16(
    const __nv_bfloat16* __restrict__ x_lhd,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ out_hld,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_inv_rms;
    __shared__ float s_norm[128];

    int32_t tok = static_cast<int32_t>(blockIdx.x);
    int32_t head = static_cast<int32_t>(blockIdx.y);
    int32_t d = static_cast<int32_t>(threadIdx.x);
    if (tok >= seq_len || head >= n_heads) return;

    float v = 0.0f;
    if (d < head_dim) {
        int64_t in_idx = (static_cast<int64_t>(tok) * n_heads + head) * head_dim + d;
        v = __bfloat162float(x_lhd[in_idx]);
    }
    float sq = v * v;
    int lane = d & 31;
    int warp = d >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) s_inv_rms = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    if (d < head_dim) {
        float normed_bf = __bfloat162float(__float2bfloat16_rn(v * s_inv_rms)) * __bfloat162float(norm_weight[d]);
        s_norm[d] = __bfloat162float(__float2bfloat16_rn(normed_bf));
    }
    __syncthreads();

    if (d < head_dim) {
        float out_val = s_norm[d];
        if (rope_cos != nullptr && rope_sin != nullptr) {
            int32_t half = head_dim >> 1;
            int32_t d_pair = (d < half) ? d : (d - half);
            float c = __bfloat162float(__float2bfloat16_rn(rope_cos[static_cast<int64_t>(tok) * half + d_pair]));
            float s = __bfloat162float(__float2bfloat16_rn(rope_sin[static_cast<int64_t>(tok) * half + d_pair]));
            float partner = (d < half) ? -s_norm[d + half] : s_norm[d - half];
            out_val = out_val * c + partner * s;
        }
        int64_t out_idx = (static_cast<int64_t>(head) * seq_len + tok) * head_dim + d;
        out_hld[out_idx] = __float2bfloat16_rn(out_val);
    }
}

__global__ void k_transpose_lhd_to_hld_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim
) {
    int64_t total = static_cast<int64_t>(seq_len) * n_heads * head_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t d = static_cast<int32_t>(p % head_dim);
        int64_t tmp = p / head_dim;
        int32_t h = static_cast<int32_t>(tmp % n_heads);
        int32_t l = static_cast<int32_t>(tmp / n_heads);
        dst[(static_cast<int64_t>(h) * seq_len + l) * head_dim + d] = src[p];
    }
}

__global__ void k_transpose_hld_to_lhd_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim
) {
    int64_t total = static_cast<int64_t>(seq_len) * n_heads * head_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t d = static_cast<int32_t>(p % head_dim);
        int64_t tmp = p / head_dim;
        int32_t l = static_cast<int32_t>(tmp % seq_len);
        int32_t h = static_cast<int32_t>(tmp / seq_len);
        dst[(static_cast<int64_t>(l) * n_heads + h) * head_dim + d] = src[p];
    }
}

// ---------- M3.1 Training / Backward & FP32 Kernels (C++ linkage) ----------

__global__ void k_add_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    float scale,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + scale * src[i]);
    }
}

__global__ void k_scale_f32(float* __restrict__ buf, float scale, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        buf[i] *= scale;
    }
}

__global__ void k_add_split_f32_2way(
    const float* __restrict__ src,
    float* __restrict__ dst0,
    float* __restrict__ dst1,
    int64_t n_each
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n_each; i += stride) {
        dst0[i] += src[i];
        dst1[i] += src[n_each + i];
    }
}

__global__ void k_add_split_f32_2way_vec4(
    const float* __restrict__ src,
    float* __restrict__ dst0,
    float* __restrict__ dst1,
    int64_t n4_each
) {
    const float4* s0 = reinterpret_cast<const float4*>(src);
    const float4* s1 = reinterpret_cast<const float4*>(src) + n4_each;
    float4* d0 = reinterpret_cast<float4*>(dst0);
    float4* d1 = reinterpret_cast<float4*>(dst1);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n4_each; i += stride) {
        float4 a0 = d0[i];
        float4 b0 = s0[i];
        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
        d0[i] = a0;

        float4 a1 = d1[i];
        float4 b1 = s1[i];
        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
        d1[i] = a1;
    }
}

__global__ void k_add_split_f32_3way(
    const float* __restrict__ src,
    float* __restrict__ dst0,
    float* __restrict__ dst1,
    float* __restrict__ dst2,
    int64_t n_each
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n_each; i += stride) {
        dst0[i] += src[i];
        dst1[i] += src[n_each + i];
        dst2[i] += src[2 * n_each + i];
    }
}

__global__ void k_add_split_f32_3way_vec4(
    const float* __restrict__ src,
    float* __restrict__ dst0,
    float* __restrict__ dst1,
    float* __restrict__ dst2,
    int64_t n4_each
) {
    const float4* s0 = reinterpret_cast<const float4*>(src);
    const float4* s1 = reinterpret_cast<const float4*>(src) + n4_each;
    const float4* s2 = reinterpret_cast<const float4*>(src) + 2 * n4_each;
    float4* d0 = reinterpret_cast<float4*>(dst0);
    float4* d1 = reinterpret_cast<float4*>(dst1);
    float4* d2 = reinterpret_cast<float4*>(dst2);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n4_each; i += stride) {
        float4 a0 = d0[i];
        float4 b0 = s0[i];
        a0.x += b0.x; a0.y += b0.y; a0.z += b0.z; a0.w += b0.w;
        d0[i] = a0;

        float4 a1 = d1[i];
        float4 b1 = s1[i];
        a1.x += b1.x; a1.y += b1.y; a1.z += b1.z; a1.w += b1.w;
        d1[i] = a1;

        float4 a2 = d2[i];
        float4 b2 = s2[i];
        a2.x += b2.x; a2.y += b2.y; a2.z += b2.z; a2.w += b2.w;
        d2[i] = a2;
    }
}

__global__ void k_mse_loss_bwd_bf16(
    const __nv_bfloat16* pred,
    const float* __restrict__ target,
    __nv_bfloat16* grad_pred,
    float* __restrict__ partial_sq_out,
    int64_t n
) {
    __shared__ float s_sum[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    float grad_scale = 2.0f / static_cast<float>(n);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    float local_sq = 0.0f;
    for (int64_t i = idx; i < n; i += stride) {
        float diff = __bfloat162float(pred[i]) - target[i];
        local_sq += diff * diff;
        grad_pred[i] = __float2bfloat16_rn(grad_scale * diff);
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) s_sum[warp] = local_sq;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0 && partial_sq_out != nullptr) {
            partial_sq_out[blockIdx.x] = tot;
        }
    }
}

__global__ void k_mse_finalize_f32(
    const float* __restrict__ partial_sq,
    int32_t count,
    double inv_n,
    float* __restrict__ loss_out
) {
    __shared__ double s_sum[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    double local = 0.0;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < count; i += static_cast<int32_t>(blockDim.x)) {
        local += static_cast<double>(partial_sq[i]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local += __shfl_down_sync(0xFFFFFFFFu, local, off);
    }
    if (lane == 0) s_sum[warp] = local;
    __syncthreads();

    if (warp == 0) {
        double tot = (lane < num_warps) ? s_sum[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0 && loss_out != nullptr) {
            loss_out[0] = static_cast<float>(tot * inv_n);
        }
    }
}

__global__ void k_dit_unpatchify_bwd_bf16(
    const __nv_bfloat16* __restrict__ d_out,
    __nv_bfloat16* __restrict__ d_tokens,
    int32_t t_frames,
    int32_t h,
    int32_t w
) {
    int32_t hp = h >> 1;
    int32_t wp = w >> 1;
    int64_t total = static_cast<int64_t>(16) * t_frames * h * w;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t x = static_cast<int32_t>(p % w);
        int64_t tmp = p / w;
        int32_t y = static_cast<int32_t>(tmp % h);
        tmp /= h;
        int32_t tf = static_cast<int32_t>(tmp % t_frames);
        int32_t c = static_cast<int32_t>(tmp / t_frames);

        int32_t py = y >> 1;
        int32_t dy = y & 1;
        int32_t px = x >> 1;
        int32_t dx = x & 1;

        int64_t tok = (static_cast<int64_t>(tf) * hp + py) * wp + px;
        int32_t f = ((dy * 2 + dx) * 16) + c;
        d_tokens[tok * 64 + f] = d_out[p];
    }
}

__global__ void k_layernorm_adaln_bwd_bf16(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* __restrict__ d_x,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    float eps,
    int32_t accum
) {
    __shared__ float s_sum1[32];
    __shared__ float s_sum2[32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    __shared__ float s_c1;
    __shared__ float s_c2;

    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * dim;
    const __nv_bfloat16* dyr = d_out + static_cast<int64_t>(r) * dim;
    __nv_bfloat16* dxr = d_x + static_cast<int64_t>(r) * dim;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    float local_sum = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        local_sum += __bfloat162float(xr[j]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0) s_sum1[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum1[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_mean = val / static_cast<float>(dim);
    }
    __syncthreads();

    float mean = s_mean;
    float local_var = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float d = __bfloat162float(xr[j]) - mean;
        local_var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_var += __shfl_down_sync(0xFFFFFFFFu, local_var, off);
    }
    if (lane == 0) s_sum1[warp] = local_var;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum1[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_inv_std = rsqrtf(val / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    int32_t tf = r / tokens_per_frame;
    const __nv_bfloat16* mt = mod + static_cast<int64_t>(tf) * mod_stride;

    float local_dxh = 0.0f;
    float local_dxh_xh = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float xh = (__bfloat162float(xr[j]) - mean) * inv_std;
        float scale = __bfloat162float(mt[dim + j]);
        float dxh = __bfloat162float(dyr[j]) * (1.0f + scale);
        local_dxh += dxh;
        local_dxh_xh += dxh * xh;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_dxh += __shfl_down_sync(0xFFFFFFFFu, local_dxh, off);
        local_dxh_xh += __shfl_down_sync(0xFFFFFFFFu, local_dxh_xh, off);
    }
    if (lane == 0) {
        s_sum1[warp] = local_dxh;
        s_sum2[warp] = local_dxh_xh;
    }
    __syncthreads();
    if (warp == 0) {
        float v1 = (lane < num_warps) ? s_sum1[lane] : 0.0f;
        float v2 = (lane < num_warps) ? s_sum2[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
            v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
        }
        if (lane == 0) {
            s_c1 = v1 / static_cast<float>(dim);
            s_c2 = v2 / static_cast<float>(dim);
        }
    }
    __syncthreads();

    float c1 = s_c1;
    float c2 = s_c2;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float xh = (__bfloat162float(xr[j]) - mean) * inv_std;
        float scale = __bfloat162float(mt[dim + j]);
        float dxh = __bfloat162float(dyr[j]) * (1.0f + scale);
        float dx_norm = inv_std * (dxh - c1 - xh * c2);
        float out_val = accum ? (__bfloat162float(dxr[j]) + dx_norm) : dx_norm;
        dxr[j] = __float2bfloat16_rn(out_val);
    }
}

__device__ __forceinline__ void tsuki_ln_bwd_sum_stats_256(
    const float xv[8],
    const float dxh[8],
    bool active,
    int32_t dim,
    float eps,
    float* s_sum1,
    float* s_sum2,
    float& out_mean,
    float& out_inv_std,
    float& out_c1,
    float& out_c2
) {
    int32_t t = static_cast<int32_t>(threadIdx.x);
    int32_t lane = t & 31;
    int32_t warp = t >> 5;
    float inv_dim = 1.0f / static_cast<float>(dim);

    float local_sum = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) local_sum += xv[k];
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    if (lane == 0) s_sum1[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_sum1[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_sum2[8] = val * inv_dim;
    }
    __syncthreads();
    float mean = s_sum2[8];

    float local_var = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float d = xv[k] - mean;
            local_var += d * d;
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_var += __shfl_down_sync(0xFFFFFFFFu, local_var, off);
    if (lane == 0) s_sum1[warp] = local_var;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < 8) ? s_sum1[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_sum2[9] = rsqrtf(val * inv_dim + eps);
    }
    __syncthreads();
    float inv_std = s_sum2[9];

    float local_dxh = 0.0f;
    float local_dxh_xh = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float xh = (xv[k] - mean) * inv_std;
            local_dxh += dxh[k];
            local_dxh_xh += dxh[k] * xh;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_dxh += __shfl_down_sync(0xFFFFFFFFu, local_dxh, off);
        local_dxh_xh += __shfl_down_sync(0xFFFFFFFFu, local_dxh_xh, off);
    }
    if (lane == 0) {
        s_sum1[warp] = local_dxh;
        s_sum2[warp] = local_dxh_xh;
    }
    __syncthreads();
    if (warp == 0) {
        float v1 = (lane < 8) ? s_sum1[lane] : 0.0f;
        float v2 = (lane < 8) ? s_sum2[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
            v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
        }
        if (lane == 0) {
            s_sum1[8] = v1 * inv_dim;
            s_sum1[9] = v2 * inv_dim;
        }
    }
    __syncthreads();
    out_mean = mean;
    out_inv_std = inv_std;
    out_c1 = s_sum1[8];
    out_c2 = s_sum1[9];
}

__global__ void k_layernorm_adaln_bwd_bf16_vec8(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* __restrict__ d_x,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    float eps,
    int32_t accum
) {
    __shared__ float s_sum1[10];
    __shared__ float s_sum2[10];

    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    int32_t dim8 = dim >> 3;
    int32_t t = static_cast<int32_t>(threadIdx.x);
    bool active = (t < dim8);
    int64_t row_off8 = static_cast<int64_t>(r) * dim8;
    const uint4* xr8 = reinterpret_cast<const uint4*>(x) + row_off8;
    const uint4* dyr8 = reinterpret_cast<const uint4*>(d_out) + row_off8;
    uint4* dxr8 = reinterpret_cast<uint4*>(d_x) + row_off8;
    int32_t tf = (r < tokens_per_frame) ? 0 : (r / tokens_per_frame);
    const uint4* mt8 = reinterpret_cast<const uint4*>(mod) + static_cast<int64_t>(tf) * (mod_stride >> 3);

    float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float dxh[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        float dyv[8], scv[8];
        tsuki_unpack_bf16x8(xr8[t], xv);
        tsuki_unpack_bf16x8(dyr8[t], dyv);
        tsuki_unpack_bf16x8(mt8[dim8 + t], scv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dxh[k] = dyv[k] * (1.0f + scv[k]);
        }
    }

    float mean = 0.0f, inv_std = 1.0f, c1 = 0.0f, c2 = 0.0f;
    tsuki_ln_bwd_sum_stats_256(xv, dxh, active, dim, eps, s_sum1, s_sum2, mean, inv_std, c1, c2);

    if (!active) return;
    float accv[8];
    if (accum) {
        tsuki_unpack_bf16x8(dxr8[t], accv);
    }
    float ov[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float xh = (xv[k] - mean) * inv_std;
        float dx_norm = inv_std * (dxh[k] - c1 - xh * c2);
        ov[k] = accum ? (accv[k] + dx_norm) : dx_norm;
    }
    dxr8[t] = tsuki_pack_bf16x8_f32(ov);
}

__global__ void k_layernorm_adaln_bwd_gated_mul_bf16_vec8(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ mod_ln,
    const __nv_bfloat16* __restrict__ mod_gate,
    __nv_bfloat16* __restrict__ d_x,
    __nv_bfloat16* __restrict__ d_sub_next,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_ln_stride,
    int32_t mod_gate_stride,
    int32_t gate_offset,
    float eps,
    int32_t accum
) {
    __shared__ float s_sum1[10];
    __shared__ float s_sum2[10];

    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    int32_t dim8 = dim >> 3;
    int32_t t = static_cast<int32_t>(threadIdx.x);
    bool active = (t < dim8);
    int64_t row_off8 = static_cast<int64_t>(r) * dim8;
    const uint4* xr8 = reinterpret_cast<const uint4*>(x) + row_off8;
    const uint4* dyr8 = reinterpret_cast<const uint4*>(d_out) + row_off8;
    uint4* dxr8 = reinterpret_cast<uint4*>(d_x) + row_off8;
    uint4* dsub8 = reinterpret_cast<uint4*>(d_sub_next) + row_off8;
    int32_t tf = (r < tokens_per_frame) ? 0 : (r / tokens_per_frame);
    const uint4* mt8 = reinterpret_cast<const uint4*>(mod_ln) + static_cast<int64_t>(tf) * (mod_ln_stride >> 3);
    const uint4* mg8 = reinterpret_cast<const uint4*>(mod_gate) + static_cast<int64_t>(tf) * (mod_gate_stride >> 3) + (gate_offset >> 3);

    float xv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float dxh[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        float dyv[8], scv[8];
        tsuki_unpack_bf16x8(xr8[t], xv);
        tsuki_unpack_bf16x8(dyr8[t], dyv);
        tsuki_unpack_bf16x8(mt8[dim8 + t], scv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dxh[k] = dyv[k] * (1.0f + scv[k]);
        }
    }

    float mean = 0.0f, inv_std = 1.0f, c1 = 0.0f, c2 = 0.0f;
    tsuki_ln_bwd_sum_stats_256(xv, dxh, active, dim, eps, s_sum1, s_sum2, mean, inv_std, c1, c2);

    if (!active) return;
    float accv[8];
    if (accum) {
        tsuki_unpack_bf16x8(dxr8[t], accv);
    }
    float ov[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float xh = (xv[k] - mean) * inv_std;
        float dx_norm = inv_std * (dxh[k] - c1 - xh * c2);
        ov[k] = accum ? (accv[k] + dx_norm) : dx_norm;
    }
    uint4 dx_packed = tsuki_pack_bf16x8_f32(ov);
    dxr8[t] = dx_packed;

    float dx_bf[8], gv[8], dsub_v[8];
    tsuki_unpack_bf16x8(dx_packed, dx_bf);
    tsuki_unpack_bf16x8(mg8[t], gv);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dsub_v[k] = dx_bf[k] * gv[k];
    }
    dsub8[t] = tsuki_pack_bf16x8_f32(dsub_v);
}

__global__ void k_layernorm_adaln_bwd_gated_mul_bf16_scalar(
    const __nv_bfloat16* __restrict__ d_out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ mod_ln,
    const __nv_bfloat16* __restrict__ mod_gate,
    __nv_bfloat16* __restrict__ d_x,
    __nv_bfloat16* __restrict__ d_sub_next,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_ln_stride,
    int32_t mod_gate_stride,
    int32_t gate_offset,
    float eps,
    int32_t accum
) {
    __shared__ float s_sum1[32];
    __shared__ float s_sum2[32];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    __shared__ float s_c1;
    __shared__ float s_c2;

    int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) return;

    const __nv_bfloat16* xr = x + static_cast<int64_t>(r) * dim;
    const __nv_bfloat16* dyr = d_out + static_cast<int64_t>(r) * dim;
    __nv_bfloat16* dxr = d_x + static_cast<int64_t>(r) * dim;
    __nv_bfloat16* dsubr = d_sub_next + static_cast<int64_t>(r) * dim;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    float local_sum = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        local_sum += __bfloat162float(xr[j]);
    }
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    if (lane == 0) s_sum1[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum1[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_mean = val / static_cast<float>(dim);
    }
    __syncthreads();

    float mean = s_mean;
    float local_var = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float d = __bfloat162float(xr[j]) - mean;
        local_var += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) local_var += __shfl_down_sync(0xFFFFFFFFu, local_var, off);
    if (lane == 0) s_sum1[warp] = local_var;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < num_warps) ? s_sum1[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) s_inv_std = rsqrtf(val / static_cast<float>(dim) + eps);
    }
    __syncthreads();

    float inv_std = s_inv_std;
    int32_t tf = (r < tokens_per_frame) ? 0 : (r / tokens_per_frame);
    const __nv_bfloat16* mt = mod_ln + static_cast<int64_t>(tf) * mod_ln_stride;
    const __nv_bfloat16* mg = mod_gate + static_cast<int64_t>(tf) * mod_gate_stride + gate_offset;

    float local_dxh = 0.0f;
    float local_dxh_xh = 0.0f;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float xh = (__bfloat162float(xr[j]) - mean) * inv_std;
        float scale = __bfloat162float(mt[dim + j]);
        float dxh = __bfloat162float(dyr[j]) * (1.0f + scale);
        local_dxh += dxh;
        local_dxh_xh += dxh * xh;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_dxh += __shfl_down_sync(0xFFFFFFFFu, local_dxh, off);
        local_dxh_xh += __shfl_down_sync(0xFFFFFFFFu, local_dxh_xh, off);
    }
    if (lane == 0) {
        s_sum1[warp] = local_dxh;
        s_sum2[warp] = local_dxh_xh;
    }
    __syncthreads();
    if (warp == 0) {
        float v1 = (lane < num_warps) ? s_sum1[lane] : 0.0f;
        float v2 = (lane < num_warps) ? s_sum2[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
            v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
        }
        if (lane == 0) {
            s_c1 = v1 / static_cast<float>(dim);
            s_c2 = v2 / static_cast<float>(dim);
        }
    }
    __syncthreads();

    float c1 = s_c1;
    float c2 = s_c2;
    for (int32_t j = threadIdx.x; j < dim; j += blockDim.x) {
        float xh = (__bfloat162float(xr[j]) - mean) * inv_std;
        float scale = __bfloat162float(mt[dim + j]);
        float dxh = __bfloat162float(dyr[j]) * (1.0f + scale);
        float dx_norm = inv_std * (dxh - c1 - xh * c2);
        float out_val = accum ? (__bfloat162float(dxr[j]) + dx_norm) : dx_norm;
        __nv_bfloat16 dx_bf = __float2bfloat16_rn(out_val);
        dxr[j] = dx_bf;
        dsubr[j] = __float2bfloat16_rn(__bfloat162float(dx_bf) * __bfloat162float(mg[j]));
    }
}

__global__ void k_gated_mul_bf16(
    const __nv_bfloat16* __restrict__ dx,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* __restrict__ d_sub,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    int32_t gate_offset
) {
    int64_t total = static_cast<int64_t>(rows) * dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t col = static_cast<int32_t>(p % dim);
        int32_t row = static_cast<int32_t>(p / dim);
        int32_t tf = (row < tokens_per_frame) ? 0 : (row / tokens_per_frame);
        float gate = __bfloat162float(mod[static_cast<int64_t>(tf) * mod_stride + gate_offset + col]);
        d_sub[p] = __float2bfloat16_rn(__bfloat162float(dx[p]) * gate);
    }
}

__global__ void k_gated_mul_bf16_vec8(
    const __nv_bfloat16* __restrict__ dx,
    const __nv_bfloat16* __restrict__ mod,
    __nv_bfloat16* __restrict__ d_sub,
    int32_t rows,
    int32_t dim8,
    int32_t tokens_per_frame,
    int32_t mod8_stride,
    int32_t gate8_offset
) {
    int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= rows) return;
    int32_t tf = (row < tokens_per_frame) ? 0 : (row / tokens_per_frame);
    int64_t row_off = static_cast<int64_t>(row) * dim8;
    const uint4* dx8 = reinterpret_cast<const uint4*>(dx) + row_off;
    const uint4* gate8 = reinterpret_cast<const uint4*>(mod) + static_cast<int64_t>(tf) * mod8_stride + gate8_offset;
    uint4* dsub8 = reinterpret_cast<uint4*>(d_sub) + row_off;

    for (int32_t c8 = static_cast<int32_t>(threadIdx.x); c8 < dim8; c8 += static_cast<int32_t>(blockDim.x)) {
        float dxv[8], gv[8], ov[8];
        tsuki_unpack_bf16x8(dx8[c8], dxv);
        tsuki_unpack_bf16x8(gate8[c8], gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov[k] = dxv[k] * gv[k];
        }
        dsub8[c8] = tsuki_pack_bf16x8_f32(ov);
    }
}

__global__ void k_gelu_bwd_bf16(
    const __nv_bfloat16* d_out,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* d_x,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        d_x[i] = __float2bfloat16_rn(tsuki_gelu_bwd_f32(__bfloat162float(d_out[i]), __bfloat162float(x[i])));
    }
}

__global__ void k_gelu_bwd_bf16_vec8(
    const __nv_bfloat16* d_out,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* d_x,
    int64_t n8
) {
    const uint4* dov = reinterpret_cast<const uint4*>(d_out);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint4* dxv = reinterpret_cast<uint4*>(d_x);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n8; i += stride) {
        float vv[8], dyv[8], ov[8];
        tsuki_unpack_bf16x8(xv[i], vv);
        tsuki_unpack_bf16x8(dov[i], dyv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov[k] = tsuki_gelu_bwd_f32(dyv[k], vv[k]);
        }
        dxv[i] = tsuki_pack_bf16x8_f32(ov);
    }
}

// Non-restrict d_out_lhd / d_x_lhd allow safe in-place backward (d_out_lhd == d_x_lhd).
__global__ void k_dit_qk_norm_rope3d_lhd_bwd_bf16(
    const __nv_bfloat16* d_out_lhd,
    const __nv_bfloat16* __restrict__ x_lhd,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* d_x_lhd,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_dot[8];
    __shared__ float s_dout[128];
    __shared__ float s_inv_rms;
    __shared__ float s_coeff;

    int32_t tok = static_cast<int32_t>(blockIdx.x);
    int32_t head = static_cast<int32_t>(blockIdx.y);
    int32_t d = static_cast<int32_t>(threadIdx.x);
    if (tok >= seq_len || head >= n_heads) return;

    int64_t lhd_idx = (static_cast<int64_t>(tok) * n_heads + head) * head_dim + d;
    float v = 0.0f;
    if (d < head_dim) {
        v = __bfloat162float(x_lhd[lhd_idx]);
        s_dout[d] = __bfloat162float(d_out_lhd[lhd_idx]);
    }
    float sq = v * v;
    int lane = d & 31;
    int warp = d >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_inv_rms = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    float g = 0.0f;
    float y_rms = 0.0f;
    if (d < head_dim) {
        float d_norm = s_dout[d];
        if (rope_cos != nullptr && rope_sin != nullptr) {
            int32_t half = head_dim >> 1;
            int32_t d_pair = (d < half) ? d : (d - half);
            float c = __bfloat162float(__float2bfloat16_rn(rope_cos[static_cast<int64_t>(tok) * half + d_pair]));
            float s = __bfloat162float(__float2bfloat16_rn(rope_sin[static_cast<int64_t>(tok) * half + d_pair]));
            float partner_dout = (d < half) ? s_dout[d + half] : -s_dout[d - half];
            d_norm = d_norm * c + partner_dout * s;
        }
        g = d_norm * __bfloat162float(norm_weight[d]);
        y_rms = v * s_inv_rms;
    }

    float g_y = g * y_rms;
    for (int off = 16; off > 0; off >>= 1) g_y += __shfl_down_sync(0xFFFFFFFFu, g_y, off);
    if (lane == 0) s_dot[warp] = g_y;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < num_warps) ? s_dot[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_coeff = tot / static_cast<float>(head_dim);
    }
    __syncthreads();

    if (d < head_dim) {
        float dx = s_inv_rms * (g - y_rms * s_coeff);
        d_x_lhd[lhd_idx] = __float2bfloat16_rn(dx);
    }
}

__device__ __forceinline__ void tsuki_qk_norm_rope_bwd_hd128_tensor(
    const uint16_t* d_out_lhd,
    const uint16_t* __restrict__ x_lhd,
    const uint16_t* __restrict__ w,
    uint16_t* d_x_lhd,
    int32_t tok,
    int32_t n_heads,
    int32_t warp,
    int32_t lane,
    bool has_rope,
    float c0,
    float c1,
    float s0,
    float s1,
    float eps,
    int64_t dout_row_stride,
    int64_t x_row_stride,
    int64_t dx_row_stride
) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w);
    float w0, w1, w2, w3;
    tsuki_unpack_bf16x2_u32(w32[lane], w0, w1);
    tsuki_unpack_bf16x2_u32(w32[32 + lane], w2, w3);

    const int64_t default_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t do_stride32 = ((dout_row_stride > 0) ? dout_row_stride : default_stride) >> 1;
    const int64_t x_stride32 = ((x_row_stride > 0) ? x_row_stride : default_stride) >> 1;
    const int64_t dx_stride32 = ((dx_row_stride > 0) ? dx_row_stride : default_stride) >> 1;
    const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_lhd) + static_cast<int64_t>(tok) * x_stride32;
    const uint32_t* do32 = reinterpret_cast<const uint32_t*>(d_out_lhd) + static_cast<int64_t>(tok) * do_stride32;
    uint32_t* dx32 = reinterpret_cast<uint32_t*>(d_x_lhd) + static_cast<int64_t>(tok) * dx_stride32;

    for (int32_t head = warp; head < n_heads; head += 8) {
        int64_t h_off = static_cast<int64_t>(head) * 64 + lane;
        float v0, v1, v2, v3;
        float do0, do1, do2, do3;
        tsuki_unpack_bf16x2_u32(x32[h_off], v0, v1);
        tsuki_unpack_bf16x2_u32(x32[h_off + 32], v2, v3);
        tsuki_unpack_bf16x2_u32(do32[h_off], do0, do1);
        tsuki_unpack_bf16x2_u32(do32[h_off + 32], do2, do3);

        float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        float inv_rms = rsqrtf(sq * 0.0078125f + eps);

        float dn0 = do0, dn1 = do1, dn2 = do2, dn3 = do3;
        if (has_rope) {
            dn0 = do0 * c0 + do2 * s0;
            dn1 = do1 * c1 + do3 * s1;
            dn2 = do2 * c0 - do0 * s0;
            dn3 = do3 * c1 - do1 * s1;
        }
        float g0 = dn0 * w0;
        float g1 = dn1 * w1;
        float g2 = dn2 * w2;
        float g3 = dn3 * w3;
        float y0 = v0 * inv_rms;
        float y1 = v1 * inv_rms;
        float y2 = v2 * inv_rms;
        float y3 = v3 * inv_rms;

        float dot = g0 * y0 + g1 * y1 + g2 * y2 + g3 * y3;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        float coeff = dot * 0.0078125f;

        float dx0 = inv_rms * (g0 - y0 * coeff);
        float dx1 = inv_rms * (g1 - y1 * coeff);
        float dx2 = inv_rms * (g2 - y2 * coeff);
        float dx3 = inv_rms * (g3 - y3 * coeff);
        dx32[h_off] = tsuki_pack_bf16x2_f32(dx0, dx1);
        dx32[h_off + 32] = tsuki_pack_bf16x2_f32(dx2, dx3);
    }
}

// Warp-per-head QK-Norm + 3D RoPE backward for head_dim=128 (0 SMEM, 0 syncthreads, uint32 BF16x2 vectorized)
// Grid: (seq_len), Block: 256 (8 warps)
__global__ void k_dit_qk_norm_rope3d_lhd_bwd_bf16_hd128(
    const uint16_t* d_out_lhd,
    const uint16_t* __restrict__ x_lhd,
    const uint16_t* __restrict__ norm_weight,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    uint16_t* d_x_lhd,
    int32_t seq_len,
    int32_t n_heads,
    float eps
) {
    int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= seq_len) return;
    int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    bool has_rope = (rope_cos != nullptr && rope_sin != nullptr);
    float c0 = 1.0f, c1 = 1.0f, s0 = 0.0f, s1 = 0.0f;
    if (has_rope) {
        int64_t r_off = static_cast<int64_t>(tok) * 32 + lane;
        float2 c2 = reinterpret_cast<const float2*>(rope_cos)[r_off];
        float2 s2 = reinterpret_cast<const float2*>(rope_sin)[r_off];
        c0 = __bfloat162float(__float2bfloat16_rn(c2.x));
        c1 = __bfloat162float(__float2bfloat16_rn(c2.y));
        s0 = __bfloat162float(__float2bfloat16_rn(s2.x));
        s1 = __bfloat162float(__float2bfloat16_rn(s2.y));
    }
    tsuki_qk_norm_rope_bwd_hd128_tensor(
        d_out_lhd, x_lhd, norm_weight, d_x_lhd, tok, n_heads, warp, lane, has_rope, c0, c1, s0, s1, eps, 0, 0, 0
    );
}

// Fused Self-Attention Q+K QK-Norm + 3D RoPE backward for head_dim=128
// Grid: (seq_len), Block: 256 (8 warps)
__global__ void k_dit_qk_norm_rope3d_qk_lhd_bwd_bf16_hd128(
    const uint16_t* d_out_q_lhd,
    const uint16_t* __restrict__ x_q_lhd,
    const uint16_t* __restrict__ q_norm_weight,
    uint16_t* d_x_q_lhd,
    const uint16_t* d_out_k_lhd,
    const uint16_t* __restrict__ x_k_lhd,
    const uint16_t* __restrict__ k_norm_weight,
    uint16_t* d_x_k_lhd,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    int32_t seq_len,
    int32_t n_heads,
    float eps,
    int64_t dout_row_stride,
    int64_t x_row_stride,
    int64_t dx_row_stride
) {
    int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= seq_len) return;
    int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

    bool has_rope = (rope_cos != nullptr && rope_sin != nullptr);
    float c0 = 1.0f, c1 = 1.0f, s0 = 0.0f, s1 = 0.0f;
    if (has_rope) {
        int64_t r_off = static_cast<int64_t>(tok) * 32 + lane;
        float2 c2 = reinterpret_cast<const float2*>(rope_cos)[r_off];
        float2 s2 = reinterpret_cast<const float2*>(rope_sin)[r_off];
        c0 = __bfloat162float(__float2bfloat16_rn(c2.x));
        c1 = __bfloat162float(__float2bfloat16_rn(c2.y));
        s0 = __bfloat162float(__float2bfloat16_rn(s2.x));
        s1 = __bfloat162float(__float2bfloat16_rn(s2.y));
    }
    tsuki_qk_norm_rope_bwd_hd128_tensor(
        d_out_q_lhd, x_q_lhd, q_norm_weight, d_x_q_lhd, tok, n_heads, warp, lane, has_rope, c0, c1, s0, s1, eps,
        dout_row_stride, x_row_stride, dx_row_stride
    );
    tsuki_qk_norm_rope_bwd_hd128_tensor(
        d_out_k_lhd, x_k_lhd, k_norm_weight, d_x_k_lhd, tok, n_heads, warp, lane, has_rope, c0, c1, s0, s1, eps,
        dout_row_stride, x_row_stride, dx_row_stride
    );
}

__global__ void k_dit_qk_norm_rope3d_transpose_bwd_bf16(
    const __nv_bfloat16* __restrict__ d_out_hld,
    const __nv_bfloat16* __restrict__ x_lhd,
    const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    __nv_bfloat16* __restrict__ d_x_lhd,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    __shared__ float s_sum[8];
    __shared__ float s_dot[8];
    __shared__ float s_dout[128];
    __shared__ float s_inv_rms;
    __shared__ float s_coeff;

    int32_t tok = static_cast<int32_t>(blockIdx.x);
    int32_t head = static_cast<int32_t>(blockIdx.y);
    int32_t d = static_cast<int32_t>(threadIdx.x);
    if (tok >= seq_len || head >= n_heads) return;

    float v = 0.0f;
    if (d < head_dim) {
        int64_t in_idx = (static_cast<int64_t>(tok) * n_heads + head) * head_dim + d;
        v = __bfloat162float(x_lhd[in_idx]);
        int64_t out_idx = (static_cast<int64_t>(head) * seq_len + tok) * head_dim + d;
        s_dout[d] = __bfloat162float(d_out_hld[out_idx]);
    }
    float sq = v * v;
    int lane = d & 31;
    int warp = d >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_sum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_inv_rms = rsqrtf(tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    float g = 0.0f;
    float y_rms = 0.0f;
    if (d < head_dim) {
        float d_norm = s_dout[d];
        if (rope_cos != nullptr && rope_sin != nullptr) {
            int32_t half = head_dim >> 1;
            int32_t d_pair = (d < half) ? d : (d - half);
            float c = __bfloat162float(__float2bfloat16_rn(rope_cos[static_cast<int64_t>(tok) * half + d_pair]));
            float s = __bfloat162float(__float2bfloat16_rn(rope_sin[static_cast<int64_t>(tok) * half + d_pair]));
            float partner_dout = (d < half) ? s_dout[d + half] : -s_dout[d - half];
            d_norm = d_norm * c + partner_dout * s;
        }
        g = d_norm * __bfloat162float(norm_weight[d]);
        y_rms = v * s_inv_rms;
    }

    float g_y = g * y_rms;
    for (int off = 16; off > 0; off >>= 1) g_y += __shfl_down_sync(0xFFFFFFFFu, g_y, off);
    if (lane == 0) s_dot[warp] = g_y;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < num_warps) ? s_dot[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) s_coeff = tot / static_cast<float>(head_dim);
    }
    __syncthreads();

    if (d < head_dim) {
        float dx = s_inv_rms * (g - y_rms * s_coeff);
        int64_t in_idx = (static_cast<int64_t>(tok) * n_heads + head) * head_dim + d;
        d_x_lhd[in_idx] = __float2bfloat16_rn(dx);
    }
}

__global__ void k_sdpa_bwd_row_dot_bf16(
    const __nv_bfloat16* __restrict__ out_hld,
    const __nv_bfloat16* __restrict__ d_out_hld,
    float* __restrict__ d_dot_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t q_offset,
    int32_t q_rows,
    int32_t head_dim
) {
    __shared__ float s_sum[4];
    int32_t r = static_cast<int32_t>(blockIdx.x);
    int32_t h = static_cast<int32_t>(blockIdx.y);
    int32_t d = static_cast<int32_t>(threadIdx.x);
    if (r >= q_rows || h >= n_heads) return;

    float prod = 0.0f;
    if (d < head_dim) {
        int64_t idx = (static_cast<int64_t>(h) * seq_q + (q_offset + r)) * head_dim + d;
        prod = __bfloat162float(out_hld[idx]) * __bfloat162float(d_out_hld[idx]);
    }
    int lane = d & 31;
    int warp = d >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    for (int off = 16; off > 0; off >>= 1) prod += __shfl_down_sync(0xFFFFFFFFu, prod, off);
    if (lane == 0) s_sum[warp] = prod;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < num_warps) ? s_sum[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) d_dot_out[static_cast<int64_t>(h) * q_rows + r] = tot;
    }
}

__global__ void k_sum_sq_f32_partial(
    const float* __restrict__ x,
    float* __restrict__ partial_out,
    int64_t n
) {
    __shared__ double s_sum[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    double local_sq = 0.0;
    for (int64_t i = idx; i < n; i += stride) {
        double v = static_cast<double>(x[i]);
        local_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) s_sum[warp] = local_sq;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < num_warps) ? s_sum[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            partial_out[blockIdx.x] = static_cast<float>(tot);
        }
    }
}

__global__ void k_gather_rows_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int64_t n_src_rows,
    int64_t n_dst_rows,
    int64_t cols
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = n_dst_rows * cols;
    if (idx >= total) return;
    int64_t dst_row = idx / cols;
    int64_t col = idx - dst_row * cols;
    int64_t src_row = (n_dst_rows <= 1 || n_dst_rows >= n_src_rows)
        ? dst_row
        : (dst_row * (n_src_rows - 1)) / (n_dst_rows - 1);
    dst[idx] = __bfloat162float(src[src_row * cols + col]);
}

__global__ void k_sdpa_bwd_ds_bf16(
    const __nv_bfloat16* p_bf16,
    const float* __restrict__ dp_f32,
    const float* __restrict__ d_dot_f32,
    __nv_bfloat16* ds_bf16,
    int32_t n_heads,
    int32_t q_rows,
    int32_t k_len,
    float scale
) {
    int64_t total = static_cast<int64_t>(n_heads) * q_rows * k_len;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    int64_t row_stride = static_cast<int64_t>(k_len);
    for (int64_t p = idx; p < total; p += stride) {
        int64_t hr = p / row_stride;
        float prob = __bfloat162float(p_bf16[p]);
        float dp = dp_f32[p];
        float d_val = d_dot_f32[hr];
        ds_bf16[p] = __float2bfloat16_rn(prob * (dp - d_val) * scale);
    }
}

__device__ __forceinline__ uint64_t tsuki_splitmix64_dev(uint64_t& x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__global__ void k_fill_gaussian_sketch_f32(
    float* __restrict__ out,
    int64_t n,
    uint64_t seed,
    float scale
) {
    int64_t pairs = (n + 1) >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    constexpr double kInvTwoPow53 = 1.0 / 9007199254740992.0;
    constexpr double kTwoPi = 6.28318530717958647692;
    for (int64_t p = idx; p < pairs; p += stride) {
        uint64_t st = seed + (static_cast<uint64_t>(p) * 2ULL) * 0x9E3779B97F4A7C15ULL;
        uint64_t r1 = tsuki_splitmix64_dev(st);
        uint64_t r2 = tsuki_splitmix64_dev(st);
        double u1 = (static_cast<double>(r1 >> 11) + 1.0) * kInvTwoPow53;
        double u2 = static_cast<double>(r2 >> 11) * kInvTwoPow53;
        double mag = sqrt(-2.0 * log(u1));
        double s, c;
        sincos(kTwoPi * u2, &s, &c);
        double sc = static_cast<double>(scale);
        int64_t base = p << 1;
        out[base] = static_cast<float>(mag * c * sc);
        if (base + 1 < n) {
            out[base + 1] = static_cast<float>(mag * s * sc);
        }
    }
}

__global__ void k_adamw_step_f32(
    float* __restrict__ w,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t n,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double bc1,
    double bc2
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    double one_m_b1 = 1.0 - beta1;
    double one_m_b2 = 1.0 - beta2;
    double decay = 1.0 - lr * wd;
    for (int64_t i = idx; i < n; i += stride) {
        double gv = static_cast<double>(g[i]);
        double m_new = beta1 * static_cast<double>(m[i]) + one_m_b1 * gv;
        double v_new = beta2 * static_cast<double>(v[i]) + one_m_b2 * (gv * gv);
        m[i] = static_cast<float>(m_new);
        v[i] = static_cast<float>(v_new);
        double m_hat = m_new / bc1;
        double v_hat = v_new / bc2;
        double w_val = static_cast<double>(w[i]) * decay;
        w[i] = static_cast<float>(w_val - lr * m_hat / (sqrt(v_hat) + eps));
    }
}

__global__ void k_adamw_step_fused_f32(
    float* __restrict__ w,
    uint16_t* __restrict__ w_bf16,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t n,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double bc1,
    double bc2,
    float grad_clip_scale
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    double one_m_b1 = 1.0 - beta1;
    double one_m_b2 = 1.0 - beta2;
    double decay = 1.0 - lr * wd;
    bool do_scale = (grad_clip_scale != 1.0f);
    __nv_bfloat16* w_bf16_typed = reinterpret_cast<__nv_bfloat16*>(w_bf16);
    for (int64_t i = idx; i < n; i += stride) {
        float gf = do_scale ? (g[i] * grad_clip_scale) : g[i];
        double gv = static_cast<double>(gf);
        double m_new = beta1 * static_cast<double>(m[i]) + one_m_b1 * gv;
        double v_new = beta2 * static_cast<double>(v[i]) + one_m_b2 * (gv * gv);
        m[i] = static_cast<float>(m_new);
        v[i] = static_cast<float>(v_new);
        double m_hat = m_new / bc1;
        double v_hat = v_new / bc2;
        double w_val = static_cast<double>(w[i]) * decay;
        float w_out = static_cast<float>(w_val - lr * m_hat / (sqrt(v_hat) + eps));
        w[i] = w_out;
        if (w_bf16_typed != nullptr) {
            w_bf16_typed[i] = __float2bfloat16_rn(w_out);
        }
    }
}

__global__ void k_muon_momentum_f32(
    const float* __restrict__ g,
    float* __restrict__ mom,
    float* __restrict__ u_out,
    int64_t n,
    double momentum,
    int32_t nesterov
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    double one_m_m = 1.0 - momentum;
    for (int64_t i = idx; i < n; i += stride) {
        double gv = static_cast<double>(g[i]);
        double buf_new = momentum * static_cast<double>(mom[i]) + one_m_m * gv;
        mom[i] = static_cast<float>(buf_new);
        double uv = nesterov ? (one_m_m * gv + momentum * buf_new) : buf_new;
        u_out[i] = static_cast<float>(uv);
    }
}

__global__ void k_normuon_mean_sq_f32(
    const float* __restrict__ u,
    float* __restrict__ v_mean,
    int32_t rows,
    int32_t cols,
    int32_t use_row
) {
    int64_t len = static_cast<int64_t>(use_row ? rows : cols);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < len; i += stride) {
        double sum = 0.0;
        if (use_row) {
            int64_t row_off = static_cast<int64_t>(i) * cols;
            for (int32_t c = 0; c < cols; ++c) {
                double val = static_cast<double>(u[row_off + c]);
                sum += val * val;
            }
            v_mean[i] = static_cast<float>(sum / static_cast<double>(cols > 0 ? cols : 1));
        } else {
            for (int32_t r = 0; r < rows; ++r) {
                double val = static_cast<double>(u[static_cast<int64_t>(r) * cols + i]);
                sum += val * val;
            }
            v_mean[i] = static_cast<float>(sum / static_cast<double>(rows > 0 ? rows : 1));
        }
    }
}

__global__ void k_scale_axis_f32(
    float* __restrict__ u,
    const float* __restrict__ scales,
    int32_t rows,
    int32_t cols,
    int32_t use_row
) {
    int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < total; p += stride) {
        int32_t axis_i = use_row ? static_cast<int32_t>(p / cols) : static_cast<int32_t>(p % cols);
        u[p] = static_cast<float>(static_cast<double>(u[p]) * static_cast<double>(scales[axis_i]));
    }
}

__global__ void k_normuon_ema_scale_f32(
    const float* __restrict__ v_mean,
    float* __restrict__ v_state,
    float* __restrict__ scales_out,
    int32_t* __restrict__ applied_flag_out,
    int32_t expected_v,
    double beta2,
    double eps
) {
    __shared__ double s_vn[8];
    __shared__ double s_vnew[8];
    __shared__ double s_vn_tot;
    __shared__ double s_vnew_tot;
    __shared__ int32_t s_any_nonfinite;

    if (threadIdx.x == 0) {
        s_any_nonfinite = 0;
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    double local_vn = 0.0;
    double local_vnew = 0.0;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < expected_v; i += static_cast<int32_t>(blockDim.x)) {
        double vm = static_cast<double>(v_mean[i]);
        double vs = static_cast<double>(v_state[i]);
        double updated = beta2 * vs + (1.0 - beta2) * vm;
        float v_new_f32 = static_cast<float>(updated);
        if (!isfinite(vm) || !isfinite(vs) || !isfinite(updated) || !isfinite(v_new_f32)) {
            atomicOr(&s_any_nonfinite, 1);
            continue;
        }
        double vc = fmax(static_cast<double>(v_new_f32), eps);
        local_vn += vm;
        local_vnew += vm / vc;
    }

    for (int off = 16; off > 0; off >>= 1) {
        local_vn += __shfl_down_sync(0xFFFFFFFFu, local_vn, off);
        local_vnew += __shfl_down_sync(0xFFFFFFFFu, local_vnew, off);
    }
    if (lane == 0) {
        s_vn[warp] = local_vn;
        s_vnew[warp] = local_vnew;
    }
    __syncthreads();

    if (warp == 0) {
        double vn_val = (lane < num_warps) ? s_vn[lane] : 0.0;
        double vnew_val = (lane < num_warps) ? s_vnew[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            vn_val += __shfl_down_sync(0xFFFFFFFFu, vn_val, off);
            vnew_val += __shfl_down_sync(0xFFFFFFFFu, vnew_val, off);
        }
        if (lane == 0) {
            s_vn_tot = vn_val;
            s_vnew_tot = vnew_val;
            bool ok_finite = (s_any_nonfinite == 0) && isfinite(vn_val) && isfinite(vnew_val);
            if (!ok_finite) {
                s_any_nonfinite = 1;
            }
            if (applied_flag_out != nullptr) {
                if (!ok_finite) {
                    *applied_flag_out = -1;
                } else {
                    *applied_flag_out = (vn_val > 1e-14 && vnew_val > 1e-14) ? 1 : 0;
                }
            }
        }
    }
    __syncthreads();

    if (s_any_nonfinite != 0) {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < expected_v; i += static_cast<int32_t>(blockDim.x)) {
            scales_out[i] = 1.0f;
        }
        return;
    }

    double vn = s_vn_tot;
    double vnew = s_vnew_tot;
    int32_t applied = (vn > 1e-14 && vnew > 1e-14) ? 1 : 0;
    double norm_factor = applied ? sqrt(vn / fmax(vnew, 1e-14)) : 1.0;

    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < expected_v; i += static_cast<int32_t>(blockDim.x)) {
        float v_new_f32 = static_cast<float>(beta2 * static_cast<double>(v_state[i]) + (1.0 - beta2) * static_cast<double>(v_mean[i]));
        v_state[i] = v_new_f32;
        if (applied) {
            double vc = fmax(static_cast<double>(v_new_f32), eps);
            scales_out[i] = static_cast<float>((1.0 / sqrt(vc)) * norm_factor);
        } else {
            scales_out[i] = 1.0f;
        }
    }
}

__global__ void k_renorm_frob_from_partials_f32(
    float* __restrict__ buf,
    const float* __restrict__ partials,
    int32_t num_partials,
    int64_t n,
    double target_norm,
    double eps,
    const int32_t* __restrict__ apply_flag
) {
    if (apply_flag != nullptr && *apply_flag <= 0) {
        return;
    }
    __shared__ double s_sq[8];
    __shared__ float s_scale;
    __shared__ int32_t s_skip_nonfinite;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;

    double local_sq = 0.0;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < num_partials; i += static_cast<int32_t>(blockDim.x)) {
        local_sq += static_cast<double>(partials[i]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) s_sq[warp] = local_sq;
    __syncthreads();

    if (warp == 0) {
        double tot = (lane < num_warps) ? s_sq[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            if (!isfinite(tot) || !isfinite(target_norm)) {
                s_skip_nonfinite = 1;
                s_scale = 1.0f;
            } else {
                s_skip_nonfinite = 0;
                double norm = (tot > 0.0) ? sqrt(tot) : 0.0;
                s_scale = (norm > eps) ? static_cast<float>(target_norm / norm) : 0.0f;
            }
        }
    }
    __syncthreads();

    if (s_skip_nonfinite != 0) {
        return;
    }

    float scale = s_scale;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t p = idx; p < n; p += stride) {
        buf[p] = (scale == 0.0f) ? 0.0f : (buf[p] * scale);
    }
}

__global__ void k_muon_apply_update_f32(
    float* __restrict__ w,
    const float* __restrict__ ortho,
    int64_t n,
    double eff_lr,
    double scale,
    double wd,
    int32_t cautious_wd
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        double u_val = static_cast<double>(ortho[i]);
        double w_val = static_cast<double>(w[i]);
        if (wd > 0.0) {
            if (cautious_wd != 0) {
                double decay = ((u_val * w_val) > 0.0) ? (wd * w_val) : 0.0;
                w[i] = static_cast<float>(w_val - eff_lr * (u_val * scale + decay));
            } else {
                w[i] = static_cast<float>(w_val * (1.0 - eff_lr * wd) - eff_lr * scale * u_val);
            }
        } else {
            w[i] = static_cast<float>(w_val - eff_lr * scale * u_val);
        }
    }
}

// (moved tsuki_pack_bf16x2_f32 / tsuki_bf16_u16_to_f32 above)

__device__ __forceinline__ uint32_t tsuki_smem_load_u32(const uint16_t* p) {
    uint32_t out;
    std::memcpy(&out, p, sizeof(uint32_t));
    return out;
}

__device__ __forceinline__ uint32_t tsuki_pack_bf16_u16x2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ void tsuki_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#elif defined(__CUDA_ARCH__)
#error "tsuki_cuda.cu FlashAttention-2 requires CUDA compute capability >= SM 8.0"
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
#endif
}

__device__ __forceinline__ void tsuki_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#elif defined(__CUDA_ARCH__)
#error "tsuki_cuda.cu FlashAttention-2 requires CUDA compute capability >= SM 8.0"
#else
    (void)smem_ptr;
    r0 = 0; r1 = 0; r2 = 0; r3 = 0;
#endif
}

__device__ __forceinline__ void tsuki_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#elif defined(__CUDA_ARCH__)
#error "tsuki_cuda.cu FlashAttention-2 requires CUDA compute capability >= SM 8.0"
#else
    (void)smem_ptr;
    r0 = 0; r1 = 0; r2 = 0; r3 = 0;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int32_t tsuki_fa_swizzle_col(int32_t row, int32_t col_elem) {
    return col_elem ^ ((row & 7) << 3);
}

__device__ __forceinline__ int32_t tsuki_fa_swizzle_col64(int32_t row, int32_t col_elem) {
    return col_elem ^ ((row & 7) << 3);
}

__device__ __forceinline__ int32_t tsuki_fa_swizzle_col32(int32_t row, int32_t col_elem) {
    return col_elem ^ (((row >> 1) & 3) << 3);
}

__device__ __forceinline__ int32_t tsuki_fa_dq_swizzle_f32(int32_t row, int32_t col_elem) {
    return col_elem ^ ((row & 3) << 3);
}

__device__ __forceinline__ void tsuki_cp_async_cg_16(
    void* smem_ptr,
    const void* valid_gmem_ptr,
    int32_t src_bytes
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(valid_gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void tsuki_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tsuki_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#else
__device__ __forceinline__ int32_t tsuki_fa_swizzle_col(int32_t row, int32_t col_elem) {
    return col_elem ^ ((row & 7) << 3);
}

__device__ __forceinline__ int32_t tsuki_fa_swizzle_col64(int32_t row, int32_t col_elem) {
    return col_elem ^ ((row & 7) << 3);
}

__device__ __forceinline__ int32_t tsuki_fa_swizzle_col32(int32_t row, int32_t col_elem) {
    return col_elem ^ (((row >> 1) & 3) << 3);
}

__device__ __forceinline__ int32_t tsuki_fa_dq_swizzle_f32(int32_t row, int32_t col_elem) {
    return col_elem ^ ((row & 3) << 3);
}

__device__ __forceinline__ void tsuki_cp_async_cg_16(void*, const void*, int32_t) {}
__device__ __forceinline__ void tsuki_cp_async_commit() {}
template <int N>
__device__ __forceinline__ void tsuki_cp_async_wait() {}
#endif

template <int32_t ROWS, int32_t THREADS = 128>
__device__ __forceinline__ void tsuki_cp_async_bf16_tile_128_lhd_swizzled(
    const uint16_t* __restrict__ g_head,
    int64_t row_stride,
    int32_t row_base,
    int32_t seq_len,
    uint16_t (*smem)[128]
) {
    constexpr int32_t kVecsTotal = ROWS * 16;  // 128 / 8 = 16 uint4 per row
#pragma unroll
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < kVecsTotal; i += THREADS) {
        int32_t lr = i >> 4;
        int32_t c8 = (i & 15) << 3;
        int32_t phys_c8 = tsuki_fa_swizzle_col(lr, c8);
        int32_t gr = row_base + lr;
        bool valid = (gr < seq_len);
        const void* g_ptr = valid
            ? static_cast<const void*>(&g_head[static_cast<int64_t>(gr) * row_stride + c8])
            : static_cast<const void*>(g_head);
        tsuki_cp_async_cg_16(&smem[lr][phys_c8], g_ptr, valid ? 16 : 0);
    }
}

// Fused FlashAttention-2 Forward (head_dim=128, BF16 native [L, H, D], Br=64 Bc=64, XOR swizzle + cp.async)
// Grid: (ceil(seq_q / 64), n_heads), Block: 128 (4 warps x 16 Q rows), DynSmem: 48 KiB -> 2 blocks/SM
// `k_row_stride` / `v_row_stride` default to n_heads * 128 when <= 0 (for zero-copy fused SA-QKV).
__global__ __launch_bounds__(128, 2) void k_flash_attn_fwd_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    float* __restrict__ lse_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float scale_log2 = scale * kLog2E;

    const int32_t q_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t q_blk_base = q_blk * 64;
    if (q_blk_base >= seq_q) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sQ = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sK = sQ + 64;
    Tile128* sV = sK + 64;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_q = (q_row_stride > 0) ? q_row_stride : row_stride;
    const int64_t rs_k = (k_row_stride > 0) ? k_row_stride : row_stride;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    uint16_t* out_head = out + head_col_off;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(q_head, rs_q, q_blk_base, seq_q, sQ);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(k_head, rs_k, 0, seq_kv, sK);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t q_w_base = warp * 16;

    float o[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        o[j][0] = 0.0f;
        o[j][1] = 0.0f;
        o[j][2] = 0.0f;
        o[j][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int32_t ld_a_row = q_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    for (int32_t kv_base = 0; kv_base < seq_kv; kv_base += 64) {
        const bool has_next = (kv_base + 64 < seq_kv);
        tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(v_head, rs_v, kv_base, seq_kv, sV);
        tsuki_cp_async_commit();

        // S = Q_w @ K_64^T  [16, 64] = 8 tiles of [16, 8]
        float s[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            s[jt][0] = 0.0f;
            s[jt][1] = 0.0f;
            s[jt][2] = 0.0f;
            s[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t a0, a1, a2, a3;
            tsuki_ldmatrix_x4(a0, a1, a2, a3, &sQ[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                int32_t k_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    b0_0, b1_0, b0_1, b1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    s[jt][0], s[jt][1], s[jt][2], s[jt][3],
                    a0, a1, a2, a3, b0_0, b1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    s[jt + 1][0], s[jt + 1][1], s[jt + 1][2], s[jt + 1][3],
                    a0, a1, a2, a3, b0_1, b1_1
                );
            }
        }

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
        if (kv_base + 64 <= seq_kv) {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                s[jt][0] *= scale_log2;
                s[jt][1] *= scale_log2;
                s[jt][2] *= scale_log2;
                s[jt][3] *= scale_log2;
                m0_blk = fmaxf(m0_blk, fmaxf(s[jt][0], s[jt][1]));
                m1_blk = fmaxf(m1_blk, fmaxf(s[jt][2], s[jt][3]));
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                int32_t c0 = kv_base + jt * 8 + tid * 2;
                int32_t c1 = c0 + 1;
                s[jt][0] = (c0 < seq_kv) ? (s[jt][0] * scale_log2) : -INFINITY;
                s[jt][1] = (c1 < seq_kv) ? (s[jt][1] * scale_log2) : -INFINITY;
                s[jt][2] = (c0 < seq_kv) ? (s[jt][2] * scale_log2) : -INFINITY;
                s[jt][3] = (c1 < seq_kv) ? (s[jt][3] * scale_log2) : -INFINITY;
                m0_blk = fmaxf(m0_blk, fmaxf(s[jt][0], s[jt][1]));
                m1_blk = fmaxf(m1_blk, fmaxf(s[jt][2], s[jt][3]));
            }
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffff, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffff, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffff, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffff, m1_blk, 2));

        float m_new0 = fmaxf(m0, m0_blk);
        float m_new1 = fmaxf(m1, m1_blk);
        float alpha0 = (l0 > 0.0f && m_new0 > -INFINITY) ? exp2f(m0 - m_new0) : 0.0f;
        float alpha1 = (l1 > 0.0f && m_new1 > -INFINITY) ? exp2f(m1 - m_new1) : 0.0f;

        float l0_blk = 0.0f;
        float l1_blk = 0.0f;
        if (kv_base + 64 <= seq_kv) {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                float p0 = exp2f(s[jt][0] - m_new0);
                float p1 = exp2f(s[jt][1] - m_new0);
                float p2 = exp2f(s[jt][2] - m_new1);
                float p3 = exp2f(s[jt][3] - m_new1);
                s[jt][0] = p0;
                s[jt][1] = p1;
                s[jt][2] = p2;
                s[jt][3] = p3;
                l0_blk += p0 + p1;
                l1_blk += p2 + p3;
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                float p0 = (s[jt][0] > -INFINITY && m_new0 > -INFINITY) ? exp2f(s[jt][0] - m_new0) : 0.0f;
                float p1 = (s[jt][1] > -INFINITY && m_new0 > -INFINITY) ? exp2f(s[jt][1] - m_new0) : 0.0f;
                float p2 = (s[jt][2] > -INFINITY && m_new1 > -INFINITY) ? exp2f(s[jt][2] - m_new1) : 0.0f;
                float p3 = (s[jt][3] > -INFINITY && m_new1 > -INFINITY) ? exp2f(s[jt][3] - m_new1) : 0.0f;
                s[jt][0] = p0;
                s[jt][1] = p1;
                s[jt][2] = p2;
                s[jt][3] = p3;
                l0_blk += p0 + p1;
                l1_blk += p2 + p3;
            }
        }
        l0_blk += __shfl_xor_sync(0xffffffff, l0_blk, 1);
        l0_blk += __shfl_xor_sync(0xffffffff, l0_blk, 2);
        l1_blk += __shfl_xor_sync(0xffffffff, l1_blk, 1);
        l1_blk += __shfl_xor_sync(0xffffffff, l1_blk, 2);

#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
            o[j][0] *= alpha0;
            o[j][1] *= alpha0;
            o[j][2] *= alpha1;
            o[j][3] *= alpha1;
        }
        m0 = m_new0;
        m1 = m_new1;
        l0 = l0 * alpha0 + l0_blk;
        l1 = l1 * alpha1 + l1_blk;

        tsuki_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(k_head, rs_k, kv_base + 64, seq_kv, sK);
            tsuki_cp_async_commit();
        }

        // O += P @ V over 4 k-steps (k=0..15, 16..31, 32..47, 48..63)
#pragma unroll
        for (int32_t k_half = 0; k_half < 4; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t v_row = k_half * 16 + ld_trans_row_off;
            uint32_t pa0 = tsuki_pack_bf16x2_f32(s[t0][0], s[t0][1]);
            uint32_t pa1 = tsuki_pack_bf16x2_f32(s[t0][2], s[t0][3]);
            uint32_t pa2 = tsuki_pack_bf16x2_f32(s[t1][0], s[t1][1]);
            uint32_t pa3 = tsuki_pack_bf16x2_f32(s[t1][2], s[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                tsuki_ldmatrix_x4_trans(
                    b0_0, b1_0, b0_1, b1_1,
                    &sV[v_row][tsuki_fa_swizzle_col(v_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    o[j][0], o[j][1], o[j][2], o[j][3],
                    pa0, pa1, pa2, pa3, b0_0, b1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    o[j + 1][0], o[j + 1][1], o[j + 1][2], o[j + 1][3],
                    pa0, pa1, pa2, pa3, b0_1, b1_1
                );
            }
        }
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
        }
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int32_t q_row0 = q_blk_base + q_w_base + gid;
    const int32_t q_row1 = q_blk_base + q_w_base + gid + 8;

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (q_row0 < seq_q) {
            *reinterpret_cast<uint32_t*>(&out_head[static_cast<int64_t>(q_row0) * row_stride + col0]) =
                tsuki_pack_bf16x2_f32(o[j][0] * inv_l0, o[j][1] * inv_l0);
        }
        if (q_row1 < seq_q) {
            *reinterpret_cast<uint32_t*>(&out_head[static_cast<int64_t>(q_row1) * row_stride + col0]) =
                tsuki_pack_bf16x2_f32(o[j][2] * inv_l1, o[j][3] * inv_l1);
        }
    }

    if (lse_out != nullptr && tid == 0) {
        int64_t lse_off = static_cast<int64_t>(head) * seq_q;
        if (q_row0 < seq_q) {
            lse_out[lse_off + q_row0] = (l0 > 0.0f) ? (m0 * kLn2 + logf(l0)) : -INFINITY;
        }
        if (q_row1 < seq_q) {
            lse_out[lse_off + q_row1] = (l1 > 0.0f) ? (m1 * kLn2 + logf(l1)) : -INFINITY;
        }
    }
}

// Fused FlashAttention-2 Forward Bq=128 (head_dim=128, BF16 native [L, H, D], Br=128 Bc=64, 8 warps, DynSmem: 64 KiB)
// Grid: (ceil(seq_q / 128), n_heads), Block: 256 (8 warps x 16 Q rows)
__global__ __launch_bounds__(256, 1) void k_flash_attn_fwd_b128_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    uint16_t* __restrict__ out,
    float* __restrict__ lse_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float scale_log2 = scale * kLog2E;

    const int32_t q_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t q_blk_base = q_blk * 128;
    if (q_blk_base >= seq_q) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sQ = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sK = sQ + 128;
    Tile128* sV = sK + 64;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_q = (q_row_stride > 0) ? q_row_stride : row_stride;
    const int64_t rs_k = (k_row_stride > 0) ? k_row_stride : row_stride;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    uint16_t* out_head = out + head_col_off;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<128, 256>(q_head, rs_q, q_blk_base, seq_q, sQ);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(k_head, rs_k, 0, seq_kv, sK);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t q_w_base = warp * 16;

    float o[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int32_t ld_a_row = q_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    for (int32_t kv_base = 0; kv_base < seq_kv; kv_base += 64) {
        const bool has_next = (kv_base + 64 < seq_kv);
        tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(v_head, rs_v, kv_base, seq_kv, sV);
        tsuki_cp_async_commit();

        float s[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            s[jt][0] = 0.0f; s[jt][1] = 0.0f; s[jt][2] = 0.0f; s[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t a0, a1, a2, a3;
            tsuki_ldmatrix_x4(a0, a1, a2, a3, &sQ[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                int32_t k_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    b0_0, b1_0, b0_1, b1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(s[jt][0], s[jt][1], s[jt][2], s[jt][3], a0, a1, a2, a3, b0_0, b1_0);
                tsuki_mma_m16n8k16_bf16_f32(s[jt + 1][0], s[jt + 1][1], s[jt + 1][2], s[jt + 1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
        }

        float m0_blk = -INFINITY;
        float m1_blk = -INFINITY;
        if (kv_base + 64 <= seq_kv) {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                s[jt][0] *= scale_log2;
                s[jt][1] *= scale_log2;
                s[jt][2] *= scale_log2;
                s[jt][3] *= scale_log2;
                m0_blk = fmaxf(m0_blk, fmaxf(s[jt][0], s[jt][1]));
                m1_blk = fmaxf(m1_blk, fmaxf(s[jt][2], s[jt][3]));
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                int32_t c0 = kv_base + jt * 8 + tid * 2;
                int32_t c1 = c0 + 1;
                s[jt][0] = (c0 < seq_kv) ? (s[jt][0] * scale_log2) : -INFINITY;
                s[jt][1] = (c1 < seq_kv) ? (s[jt][1] * scale_log2) : -INFINITY;
                s[jt][2] = (c0 < seq_kv) ? (s[jt][2] * scale_log2) : -INFINITY;
                s[jt][3] = (c1 < seq_kv) ? (s[jt][3] * scale_log2) : -INFINITY;
                m0_blk = fmaxf(m0_blk, fmaxf(s[jt][0], s[jt][1]));
                m1_blk = fmaxf(m1_blk, fmaxf(s[jt][2], s[jt][3]));
            }
        }
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffff, m0_blk, 1));
        m0_blk = fmaxf(m0_blk, __shfl_xor_sync(0xffffffff, m0_blk, 2));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffff, m1_blk, 1));
        m1_blk = fmaxf(m1_blk, __shfl_xor_sync(0xffffffff, m1_blk, 2));

        float m_new0 = fmaxf(m0, m0_blk);
        float m_new1 = fmaxf(m1, m1_blk);
        float alpha0 = (l0 > 0.0f && m_new0 > -INFINITY) ? exp2f(m0 - m_new0) : 0.0f;
        float alpha1 = (l1 > 0.0f && m_new1 > -INFINITY) ? exp2f(m1 - m_new1) : 0.0f;

        float l0_blk = 0.0f;
        float l1_blk = 0.0f;
        if (kv_base + 64 <= seq_kv) {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                float p0 = exp2f(s[jt][0] - m_new0);
                float p1 = exp2f(s[jt][1] - m_new0);
                float p2 = exp2f(s[jt][2] - m_new1);
                float p3 = exp2f(s[jt][3] - m_new1);
                s[jt][0] = p0; s[jt][1] = p1; s[jt][2] = p2; s[jt][3] = p3;
                l0_blk += p0 + p1;
                l1_blk += p2 + p3;
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                float p0 = (s[jt][0] > -INFINITY && m_new0 > -INFINITY) ? exp2f(s[jt][0] - m_new0) : 0.0f;
                float p1 = (s[jt][1] > -INFINITY && m_new0 > -INFINITY) ? exp2f(s[jt][1] - m_new0) : 0.0f;
                float p2 = (s[jt][2] > -INFINITY && m_new1 > -INFINITY) ? exp2f(s[jt][2] - m_new1) : 0.0f;
                float p3 = (s[jt][3] > -INFINITY && m_new1 > -INFINITY) ? exp2f(s[jt][3] - m_new1) : 0.0f;
                s[jt][0] = p0; s[jt][1] = p1; s[jt][2] = p2; s[jt][3] = p3;
                l0_blk += p0 + p1;
                l1_blk += p2 + p3;
            }
        }
        l0_blk += __shfl_xor_sync(0xffffffff, l0_blk, 1);
        l0_blk += __shfl_xor_sync(0xffffffff, l0_blk, 2);
        l1_blk += __shfl_xor_sync(0xffffffff, l1_blk, 1);
        l1_blk += __shfl_xor_sync(0xffffffff, l1_blk, 2);

#pragma unroll
        for (int32_t j = 0; j < 16; ++j) {
            o[j][0] *= alpha0;
            o[j][1] *= alpha0;
            o[j][2] *= alpha1;
            o[j][3] *= alpha1;
        }
        m0 = m_new0;
        m1 = m_new1;
        l0 = l0 * alpha0 + l0_blk;
        l1 = l1 * alpha1 + l1_blk;

        tsuki_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(k_head, rs_k, kv_base + 64, seq_kv, sK);
            tsuki_cp_async_commit();
        }

#pragma unroll
        for (int32_t k_half = 0; k_half < 4; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t v_row = k_half * 16 + ld_trans_row_off;
            uint32_t pa0 = tsuki_pack_bf16x2_f32(s[t0][0], s[t0][1]);
            uint32_t pa1 = tsuki_pack_bf16x2_f32(s[t0][2], s[t0][3]);
            uint32_t pa2 = tsuki_pack_bf16x2_f32(s[t1][0], s[t1][1]);
            uint32_t pa3 = tsuki_pack_bf16x2_f32(s[t1][2], s[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                tsuki_ldmatrix_x4_trans(
                    b0_0, b1_0, b0_1, b1_1,
                    &sV[v_row][tsuki_fa_swizzle_col(v_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, b0_0, b1_0);
                tsuki_mma_m16n8k16_bf16_f32(o[j + 1][0], o[j + 1][1], o[j + 1][2], o[j + 1][3], pa0, pa1, pa2, pa3, b0_1, b1_1);
            }
        }
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
        }
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int32_t q_row0 = q_blk_base + q_w_base + gid;
    const int32_t q_row1 = q_blk_base + q_w_base + gid + 8;

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (q_row0 < seq_q) {
            *reinterpret_cast<uint32_t*>(&out_head[static_cast<int64_t>(q_row0) * row_stride + col0]) =
                tsuki_pack_bf16x2_f32(o[j][0] * inv_l0, o[j][1] * inv_l0);
        }
        if (q_row1 < seq_q) {
            *reinterpret_cast<uint32_t*>(&out_head[static_cast<int64_t>(q_row1) * row_stride + col0]) =
                tsuki_pack_bf16x2_f32(o[j][2] * inv_l1, o[j][3] * inv_l1);
        }
    }

    if (lse_out != nullptr && tid == 0) {
        int64_t lse_off = static_cast<int64_t>(head) * seq_q;
        if (q_row0 < seq_q) {
            lse_out[lse_off + q_row0] = (l0 > 0.0f) ? (m0 * kLn2 + logf(l0)) : -INFINITY;
        }
        if (q_row1 < seq_q) {
            lse_out[lse_off + q_row1] = (l1 > 0.0f) ? (m1 * kLn2 + logf(l1)) : -INFINITY;
        }
    }
}

// Compute D[h, q] = sum_d O[q, h, d] * dO[q, h, d] from native [L, H, D]
// Optionally zeros dq_accum_to_zero[q, h, :] in the same pass to eliminate a separate memset.
// Grid: (ceil(seq_q / 4), n_heads), Block: 128 (4 warps x 1 row/warp, uint2 vectorized, 0 SMEM)
__global__ void k_flash_attn_bwd_prep_d_f32(
    const uint16_t* __restrict__ out,
    const uint16_t* __restrict__ d_out,
    float* __restrict__ d_dot,
    float* __restrict__ dq_accum_to_zero,
    int32_t n_heads,
    int32_t seq_q
) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t q = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (q >= seq_q || h >= n_heads) return;

    const int64_t base = (static_cast<int64_t>(q) * n_heads + h) * 128 + lane * 4;
    if (dq_accum_to_zero != nullptr) {
        const int64_t hld_base = (static_cast<int64_t>(h) * seq_q + q) * 128 + lane * 4;
        if (tsuki_is_aligned16(dq_accum_to_zero)) {
            *reinterpret_cast<float4*>(&dq_accum_to_zero[hld_base]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            dq_accum_to_zero[hld_base] = 0.0f;
            dq_accum_to_zero[hld_base + 1] = 0.0f;
            dq_accum_to_zero[hld_base + 2] = 0.0f;
            dq_accum_to_zero[hld_base + 3] = 0.0f;
        }
    }
    const uint2 o4 = *reinterpret_cast<const uint2*>(&out[base]);
    const uint2 do4 = *reinterpret_cast<const uint2*>(&d_out[base]);

    float prod = 0.0f;
    prod += tsuki_bf16_u16_to_f32(static_cast<uint16_t>(o4.x & 0xffffu))
        * tsuki_bf16_u16_to_f32(static_cast<uint16_t>(do4.x & 0xffffu));
    prod += tsuki_bf16_u16_to_f32(static_cast<uint16_t>(o4.x >> 16))
        * tsuki_bf16_u16_to_f32(static_cast<uint16_t>(do4.x >> 16));
    prod += tsuki_bf16_u16_to_f32(static_cast<uint16_t>(o4.y & 0xffffu))
        * tsuki_bf16_u16_to_f32(static_cast<uint16_t>(do4.y & 0xffffu));
    prod += tsuki_bf16_u16_to_f32(static_cast<uint16_t>(o4.y >> 16))
        * tsuki_bf16_u16_to_f32(static_cast<uint16_t>(do4.y >> 16));

    prod += __shfl_xor_sync(0xffffffff, prod, 16);
    prod += __shfl_xor_sync(0xffffffff, prod, 8);
    prod += __shfl_xor_sync(0xffffffff, prod, 4);
    prod += __shfl_xor_sync(0xffffffff, prod, 2);
    prod += __shfl_xor_sync(0xffffffff, prod, 1);

    if (lane == 0) {
        d_dot[static_cast<int64_t>(h) * seq_q + q] = prod;
    }
}

// Fused FlashAttention-2 Backward dK/dV (head_dim=128, zero atomics, native [L,H,D], Bkv=64 Bq=32 XOR swizzle + cp.async)
// Grid: (ceil(seq_kv / 64), n_heads), Block: 128 (4 warps x 16 KV rows), DynSmem: 48.25 KiB -> 2 blocks/SM
__global__ __launch_bounds__(128, 2) void k_flash_attn_bwd_dkv_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    uint16_t* __restrict__ dk,
    uint16_t* __restrict__ dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2E;

    const int32_t kv_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t kv_blk_base = kv_blk * 64;
    if (kv_blk_base >= seq_kv) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sK = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sV = sK + 64;
    Tile128* sQ = sV + 64;
    Tile128* sDO = sQ + 32;
    float* sNegLSE = reinterpret_cast<float*>(sDO + 32);
    float* sD = sNegLSE + 32;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t rs_dk = (dk_row_stride > 0) ? dk_row_stride : row_stride;
    const int64_t rs_dv = (dv_row_stride > 0) ? dv_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const int64_t lse_head_off = static_cast<int64_t>(head) * seq_q;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* do_head = d_out + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    uint16_t* dk_head = dk + head_col_off;
    uint16_t* dv_head = dv + head_col_off;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(k_head, row_stride, kv_blk_base, seq_kv, sK);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(v_head, rs_v, kv_blk_base, seq_kv, sV);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(do_head, row_stride, 0, seq_q, sDO);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(q_head, row_stride, 0, seq_q, sQ);
    tsuki_cp_async_commit();
    if (threadIdx.x < 32) {
        int32_t qr = static_cast<int32_t>(threadIdx.x);
        if (qr < seq_q) {
            float lse_val = lse[lse_head_off + qr];
            sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
            sD[threadIdx.x] = d_dot[lse_head_off + qr];
        } else {
            sNegLSE[threadIdx.x] = -INFINITY;
            sD[threadIdx.x] = 0.0f;
        }
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t kv_w_base = warp * 16;
    const int32_t kv_local0 = kv_w_base + gid;
    const int32_t kv_local1 = kv_w_base + gid + 8;
    const int32_t kv_row0 = kv_blk_base + kv_local0;
    const int32_t kv_row1 = kv_blk_base + kv_local1;

    const int32_t ld_a_row = kv_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    float dk_acc[16][4];
    float dv_acc[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        dk_acc[j][0] = 0.0f; dk_acc[j][1] = 0.0f; dk_acc[j][2] = 0.0f; dk_acc[j][3] = 0.0f;
        dv_acc[j][0] = 0.0f; dv_acc[j][1] = 0.0f; dv_acc[j][2] = 0.0f; dv_acc[j][3] = 0.0f;
    }

    for (int32_t q_base = 0; q_base < seq_q; q_base += 32) {
        const bool has_next = (q_base + 32 < seq_q);
        const bool full_tile = (q_base + 32 <= seq_q) && (kv_blk_base + 64 <= seq_kv);

        // Step 1: dP^T = V_w @ dO_32^T [16, 32] (only reads sV and sDO while sQ/sLSE/sD load settles)
        float dpt[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            dpt[jt][0] = 0.0f; dpt[jt][1] = 0.0f; dpt[jt][2] = 0.0f; dpt[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t va0, va1, va2, va3;
            tsuki_ldmatrix_x4(va0, va1, va2, va3, &sV[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                int32_t do_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt][0], dpt[jt][1], dpt[jt][2], dpt[jt][3], va0, va1, va2, va3, dob0_0, dob1_0);
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt + 1][0], dpt[jt + 1][1], dpt[jt + 1][2], dpt[jt + 1][3], va0, va1, va2, va3, dob0_1, dob1_1);
            }
        }

        // Step 2: wait for sQ(q_base) & sLSE/sD
        tsuki_cp_async_wait<0>();
        __syncthreads();

        // Step 3: S^T = K_w @ Q_32^T [16, 32], then transform st->pt and dpt->dst in place
        float st[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            st[jt][0] = 0.0f; st[jt][1] = 0.0f; st[jt][2] = 0.0f; st[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t ka0, ka1, ka2, ka3;
            tsuki_ldmatrix_x4(ka0, ka1, ka2, ka3, &sK[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                int32_t q_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(st[jt][0], st[jt][1], st[jt][2], st[jt][3], ka0, ka1, ka2, ka3, qb0_0, qb1_0);
                tsuki_mma_m16n8k16_bf16_f32(st[jt + 1][0], st[jt + 1][1], st[jt + 1][2], st[jt + 1][3], ka0, ka1, ka2, ka3, qb0_1, qb1_1);
            }
        }

        if (full_tile) {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                float p0 = exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0));
                float p1 = exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1));
                float p2 = exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0));
                float p3 = exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1));
                st[jt][0] = p0; st[jt][1] = p1; st[jt][2] = p2; st[jt][3] = p3;
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0);
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1);
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0);
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1);
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                bool v0 = (q_base + qc0 < seq_q) && (kv_row0 < seq_kv) && (nl0 > -INFINITY);
                bool v1 = (q_base + qc1 < seq_q) && (kv_row0 < seq_kv) && (nl1 > -INFINITY);
                bool v2 = (q_base + qc0 < seq_q) && (kv_row1 < seq_kv) && (nl0 > -INFINITY);
                bool v3 = (q_base + qc1 < seq_q) && (kv_row1 < seq_kv) && (nl1 > -INFINITY);
                float p0 = v0 ? exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0)) : 0.0f;
                float p1 = v1 ? exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1)) : 0.0f;
                float p2 = v2 ? exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0)) : 0.0f;
                float p3 = v3 ? exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1)) : 0.0f;
                st[jt][0] = p0; st[jt][1] = p1; st[jt][2] = p2; st[jt][3] = p3;
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0);
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1);
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0);
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1);
            }
        }

        // Step 4: dV += P^T @ dO_32
#pragma unroll
        for (int32_t k_half = 0; k_half < 2; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t do_row = k_half * 16 + ld_trans_row_off;
            uint32_t p_a0 = tsuki_pack_bf16x2_f32(st[t0][0], st[t0][1]);
            uint32_t p_a1 = tsuki_pack_bf16x2_f32(st[t0][2], st[t0][3]);
            uint32_t p_a2 = tsuki_pack_bf16x2_f32(st[t1][0], st[t1][1]);
            uint32_t p_a3 = tsuki_pack_bf16x2_f32(st[t1][2], st[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                tsuki_ldmatrix_x4_trans(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j][0], dv_acc[j][1], dv_acc[j][2], dv_acc[j][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_0, dob1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j + 1][0], dv_acc[j + 1][1], dv_acc[j + 1][2], dv_acc[j + 1][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_1, dob1_1
                );
            }
        }

        // Step 5 & 6: all warps done reading sDO(q_base); overlap next sDO load with dK GEMM
        if (has_next) {
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(do_head, row_stride, q_base + 32, seq_q, sDO);
            tsuki_cp_async_commit();
        }

        // Step 7: dK += dS^T @ Q_32
#pragma unroll
        for (int32_t k_half = 0; k_half < 2; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t q_row = k_half * 16 + ld_trans_row_off;
            uint32_t ds_a0 = tsuki_pack_bf16x2_f32(dpt[t0][0], dpt[t0][1]);
            uint32_t ds_a1 = tsuki_pack_bf16x2_f32(dpt[t0][2], dpt[t0][3]);
            uint32_t ds_a2 = tsuki_pack_bf16x2_f32(dpt[t1][0], dpt[t1][1]);
            uint32_t ds_a3 = tsuki_pack_bf16x2_f32(dpt[t1][2], dpt[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                tsuki_ldmatrix_x4_trans(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j][0], dk_acc[j][1], dk_acc[j][2], dk_acc[j][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_0, qb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j + 1][0], dk_acc[j + 1][1], dk_acc[j + 1][2], dk_acc[j + 1][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_1, qb1_1
                );
            }
        }

        // Step 8 & 9: wait sDO(next), ensure all warps done with sQ/sLSE/sD, launch sQ(next) & populate sLSE/sD
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(q_head, row_stride, q_base + 32, seq_q, sQ);
            tsuki_cp_async_commit();
            if (threadIdx.x < 32) {
                int32_t qr = q_base + 32 + static_cast<int32_t>(threadIdx.x);
                if (qr < seq_q) {
                    float lse_val = lse[lse_head_off + qr];
                    sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
                    sD[threadIdx.x] = d_dot[lse_head_off + qr];
                } else {
                    sNegLSE[threadIdx.x] = -INFINITY;
                    sD[threadIdx.x] = 0.0f;
                }
            }
        }
    }

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (kv_row0 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row0) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][0] * scale, dk_acc[j][1] * scale);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row0) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][0], dv_acc[j][1]);
        }
        if (kv_row1 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row1) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][2] * scale, dk_acc[j][3] * scale);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row1) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][2], dv_acc[j][3]);
        }
    }
}

// Fused FlashAttention-2 Backward dQ (head_dim=128, zero atomics, native [L,H,D], Bq=64 Bkv=32 XOR swizzle + cp.async)
// Grid: (ceil(seq_q / 64), n_heads), Block: 128 (4 warps x 16 Q rows), DynSmem: 48 KiB -> 2 blocks/SM
__global__ __launch_bounds__(128, 2) void k_flash_attn_bwd_dq_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    uint16_t* __restrict__ dq,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2E;

    const int32_t q_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t q_blk_base = q_blk * 64;
    if (q_blk_base >= seq_q) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sQ = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sDO = sQ + 64;
    Tile128* sK = sDO + 64;
    Tile128* sV = sK + 32;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t rs_dq = (dq_row_stride > 0) ? dq_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const int64_t lse_head_off = static_cast<int64_t>(head) * seq_q;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* do_head = d_out + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    uint16_t* dq_head = dq + head_col_off;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(q_head, row_stride, q_blk_base, seq_q, sQ);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64>(do_head, row_stride, q_blk_base, seq_q, sDO);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(v_head, rs_v, 0, seq_kv, sV);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(k_head, row_stride, 0, seq_kv, sK);
    tsuki_cp_async_commit();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t q_w_base = warp * 16;
    const int32_t q_row0 = q_blk_base + q_w_base + gid;
    const int32_t q_row1 = q_blk_base + q_w_base + gid + 8;

    const int32_t ld_a_row = q_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    const float raw_lse0 = (q_row0 < seq_q) ? lse[lse_head_off + q_row0] : -INFINITY;
    const float raw_lse1 = (q_row1 < seq_q) ? lse[lse_head_off + q_row1] : -INFINITY;
    const float neg_lse0_log2 = (raw_lse0 > -INFINITY) ? (-raw_lse0 * kLog2E) : -INFINITY;
    const float neg_lse1_log2 = (raw_lse1 > -INFINITY) ? (-raw_lse1 * kLog2E) : -INFINITY;
    const float dv0 = (q_row0 < seq_q) ? d_dot[lse_head_off + q_row0] : 0.0f;
    const float dv1 = (q_row1 < seq_q) ? d_dot[lse_head_off + q_row1] : 0.0f;

    float dq_acc[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        dq_acc[j][0] = 0.0f; dq_acc[j][1] = 0.0f; dq_acc[j][2] = 0.0f; dq_acc[j][3] = 0.0f;
    }

    for (int32_t kv_base = 0; kv_base < seq_kv; kv_base += 32) {
        const bool has_next = (kv_base + 32 < seq_kv);
        const bool full_tile = (kv_base + 32 <= seq_kv) && (q_blk_base + 64 <= seq_q);

        // Step 1: dP = dO_w @ V_32^T [16, 32] (only reads sDO and sV while sK loads)
        float dp[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            dp[jt][0] = 0.0f; dp[jt][1] = 0.0f; dp[jt][2] = 0.0f; dp[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t doa0, doa1, doa2, doa3;
            tsuki_ldmatrix_x4(doa0, doa1, doa2, doa3, &sDO[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                int32_t v_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &sV[v_row][tsuki_fa_swizzle_col(v_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dp[jt][0], dp[jt][1], dp[jt][2], dp[jt][3], doa0, doa1, doa2, doa3, vb0_0, vb1_0);
                tsuki_mma_m16n8k16_bf16_f32(dp[jt + 1][0], dp[jt + 1][1], dp[jt + 1][2], dp[jt + 1][3], doa0, doa1, doa2, doa3, vb0_1, vb1_1);
            }
        }

        // Step 2 & 3: sK(kv_base) arrives & all warps done reading sV(kv_base); prefetch next sV
        tsuki_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(v_head, rs_v, kv_base + 32, seq_kv, sV);
            tsuki_cp_async_commit();
        }

        // Step 4: S = Q_w @ K_32^T [16, 32], then compute dS in place inside dp
        float s[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            s[jt][0] = 0.0f; s[jt][1] = 0.0f; s[jt][2] = 0.0f; s[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t qa0, qa1, qa2, qa3;
            tsuki_ldmatrix_x4(qa0, qa1, qa2, qa3, &sQ[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                int32_t k_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(s[jt][0], s[jt][1], s[jt][2], s[jt][3], qa0, qa1, qa2, qa3, kb0_0, kb1_0);
                tsuki_mma_m16n8k16_bf16_f32(s[jt + 1][0], s[jt + 1][1], s[jt + 1][2], s[jt + 1][3], qa0, qa1, qa2, qa3, kb0_1, kb1_1);
            }
        }

        if (full_tile) {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                float p0 = exp2f(__fmaf_rn(s[jt][0], scale_log2, neg_lse0_log2));
                float p1 = exp2f(__fmaf_rn(s[jt][1], scale_log2, neg_lse0_log2));
                float p2 = exp2f(__fmaf_rn(s[jt][2], scale_log2, neg_lse1_log2));
                float p3 = exp2f(__fmaf_rn(s[jt][3], scale_log2, neg_lse1_log2));
                dp[jt][0] = p0 * (dp[jt][0] - dv0);
                dp[jt][1] = p1 * (dp[jt][1] - dv0);
                dp[jt][2] = p2 * (dp[jt][2] - dv1);
                dp[jt][3] = p3 * (dp[jt][3] - dv1);
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t kvc0 = kv_base + jt * 8 + tid * 2;
                int32_t kvc1 = kvc0 + 1;
                bool v0 = (q_row0 < seq_q) && (kvc0 < seq_kv) && (neg_lse0_log2 > -INFINITY);
                bool v1 = (q_row0 < seq_q) && (kvc1 < seq_kv) && (neg_lse0_log2 > -INFINITY);
                bool v2 = (q_row1 < seq_q) && (kvc0 < seq_kv) && (neg_lse1_log2 > -INFINITY);
                bool v3 = (q_row1 < seq_q) && (kvc1 < seq_kv) && (neg_lse1_log2 > -INFINITY);
                float p0 = v0 ? exp2f(__fmaf_rn(s[jt][0], scale_log2, neg_lse0_log2)) : 0.0f;
                float p1 = v1 ? exp2f(__fmaf_rn(s[jt][1], scale_log2, neg_lse0_log2)) : 0.0f;
                float p2 = v2 ? exp2f(__fmaf_rn(s[jt][2], scale_log2, neg_lse1_log2)) : 0.0f;
                float p3 = v3 ? exp2f(__fmaf_rn(s[jt][3], scale_log2, neg_lse1_log2)) : 0.0f;
                dp[jt][0] = p0 * (dp[jt][0] - dv0);
                dp[jt][1] = p1 * (dp[jt][1] - dv0);
                dp[jt][2] = p2 * (dp[jt][2] - dv1);
                dp[jt][3] = p3 * (dp[jt][3] - dv1);
            }
        }

        // Step 5: dQ += dS @ K_32
#pragma unroll
        for (int32_t k_half = 0; k_half < 2; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t k_row = k_half * 16 + ld_trans_row_off;
            uint32_t ds_a0 = tsuki_pack_bf16x2_f32(dp[t0][0], dp[t0][1]);
            uint32_t ds_a1 = tsuki_pack_bf16x2_f32(dp[t0][2], dp[t0][3]);
            uint32_t ds_a2 = tsuki_pack_bf16x2_f32(dp[t1][0], dp[t1][1]);
            uint32_t ds_a3 = tsuki_pack_bf16x2_f32(dp[t1][2], dp[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                tsuki_ldmatrix_x4_trans(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dq_acc[j][0], dq_acc[j][1], dq_acc[j][2], dq_acc[j][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, kb0_0, kb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dq_acc[j + 1][0], dq_acc[j + 1][1], dq_acc[j + 1][2], dq_acc[j + 1][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, kb0_1, kb1_1
                );
            }
        }

        // Step 6 & 7: wait sV(next), ensure all warps done reading sK(kv_base), launch sK(next)
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<32>(k_head, row_stride, kv_base + 32, seq_kv, sK);
            tsuki_cp_async_commit();
        }
    }

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (q_row0 < seq_q) {
            *reinterpret_cast<uint32_t*>(&dq_head[static_cast<int64_t>(q_row0) * rs_dq + col0]) =
                tsuki_pack_bf16x2_f32(dq_acc[j][0] * scale, dq_acc[j][1] * scale);
        }
        if (q_row1 < seq_q) {
            *reinterpret_cast<uint32_t*>(&dq_head[static_cast<int64_t>(q_row1) * rs_dq + col0]) =
                tsuki_pack_bf16x2_f32(dq_acc[j][2] * scale, dq_acc[j][3] * scale);
        }
    }
}

// 8-Warp Large-Tile FlashAttention-2 Backward dK/dV (head_dim=128, zero atomics, Bkv=128 Bq=64)
// Grid: (ceil(seq_kv / 128), n_heads), Block: 256 (8 warps x 16 KV rows), DynSmem: 98,816 B
__global__ __launch_bounds__(256, 1) void k_flash_attn_bwd_dkv_b128_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    uint16_t* __restrict__ dk,
    uint16_t* __restrict__ dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2E;

    const int32_t kv_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t kv_blk_base = kv_blk * 128;
    if (kv_blk_base >= seq_kv) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sK = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sV = sK + 128;
    Tile128* sQ = sV + 128;
    Tile128* sDO = sQ + 64;
    float* sNegLSE = reinterpret_cast<float*>(sDO + 64);
    float* sD = sNegLSE + 64;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t rs_dk = (dk_row_stride > 0) ? dk_row_stride : row_stride;
    const int64_t rs_dv = (dv_row_stride > 0) ? dv_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const int64_t lse_head_off = static_cast<int64_t>(head) * seq_q;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* do_head = d_out + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    uint16_t* dk_head = dk + head_col_off;
    uint16_t* dv_head = dv + head_col_off;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<128, 256>(k_head, row_stride, kv_blk_base, seq_kv, sK);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<128, 256>(v_head, rs_v, kv_blk_base, seq_kv, sV);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(do_head, row_stride, 0, seq_q, sDO);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(q_head, row_stride, 0, seq_q, sQ);
    tsuki_cp_async_commit();
    if (threadIdx.x < 64) {
        int32_t qr = static_cast<int32_t>(threadIdx.x);
        if (qr < seq_q) {
            float lse_val = lse[lse_head_off + qr];
            sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
            sD[threadIdx.x] = d_dot[lse_head_off + qr];
        } else {
            sNegLSE[threadIdx.x] = -INFINITY;
            sD[threadIdx.x] = 0.0f;
        }
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t kv_w_base = warp * 16;
    const int32_t kv_local0 = kv_w_base + gid;
    const int32_t kv_local1 = kv_w_base + gid + 8;
    const int32_t kv_row0 = kv_blk_base + kv_local0;
    const int32_t kv_row1 = kv_blk_base + kv_local1;

    const int32_t ld_a_row = kv_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    float dk_acc[16][4];
    float dv_acc[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        dk_acc[j][0] = 0.0f; dk_acc[j][1] = 0.0f; dk_acc[j][2] = 0.0f; dk_acc[j][3] = 0.0f;
        dv_acc[j][0] = 0.0f; dv_acc[j][1] = 0.0f; dv_acc[j][2] = 0.0f; dv_acc[j][3] = 0.0f;
    }

    for (int32_t q_base = 0; q_base < seq_q; q_base += 64) {
        const bool has_next = (q_base + 64 < seq_q);
        const bool full_tile = (q_base + 64 <= seq_q) && (kv_blk_base + 128 <= seq_kv);

        // Step 1: dP^T = V_w @ dO_64^T [16, 64]
        float dpt[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            dpt[jt][0] = 0.0f; dpt[jt][1] = 0.0f; dpt[jt][2] = 0.0f; dpt[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t va0, va1, va2, va3;
            tsuki_ldmatrix_x4(va0, va1, va2, va3, &sV[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                int32_t do_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt][0], dpt[jt][1], dpt[jt][2], dpt[jt][3], va0, va1, va2, va3, dob0_0, dob1_0);
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt + 1][0], dpt[jt + 1][1], dpt[jt + 1][2], dpt[jt + 1][3], va0, va1, va2, va3, dob0_1, dob1_1);
            }
        }

        // Step 2: wait sQ(q_base) & sNegLSE/sD
        tsuki_cp_async_wait<0>();
        __syncthreads();

        // Step 3: S^T = K_w @ Q_64^T [16, 64]
        float st[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            st[jt][0] = 0.0f; st[jt][1] = 0.0f; st[jt][2] = 0.0f; st[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t ka0, ka1, ka2, ka3;
            tsuki_ldmatrix_x4(ka0, ka1, ka2, ka3, &sK[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                int32_t q_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(st[jt][0], st[jt][1], st[jt][2], st[jt][3], ka0, ka1, ka2, ka3, qb0_0, qb1_0);
                tsuki_mma_m16n8k16_bf16_f32(st[jt + 1][0], st[jt + 1][1], st[jt + 1][2], st[jt + 1][3], ka0, ka1, ka2, ka3, qb0_1, qb1_1);
            }
        }

        if (full_tile) {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                float p0 = exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0));
                float p1 = exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1));
                float p2 = exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0));
                float p3 = exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1));
                st[jt][0] = p0; st[jt][1] = p1; st[jt][2] = p2; st[jt][3] = p3;
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0);
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1);
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0);
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1);
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                bool v0 = (q_base + qc0 < seq_q) && (kv_row0 < seq_kv) && (nl0 > -INFINITY);
                bool v1 = (q_base + qc1 < seq_q) && (kv_row0 < seq_kv) && (nl1 > -INFINITY);
                bool v2 = (q_base + qc0 < seq_q) && (kv_row1 < seq_kv) && (nl0 > -INFINITY);
                bool v3 = (q_base + qc1 < seq_q) && (kv_row1 < seq_kv) && (nl1 > -INFINITY);
                float p0 = v0 ? exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0)) : 0.0f;
                float p1 = v1 ? exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1)) : 0.0f;
                float p2 = v2 ? exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0)) : 0.0f;
                float p3 = v3 ? exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1)) : 0.0f;
                st[jt][0] = p0; st[jt][1] = p1; st[jt][2] = p2; st[jt][3] = p3;
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0);
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1);
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0);
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1);
            }
        }

        // Step 4: dV += P^T @ dO_64 (pack st in-place to save registers)
#pragma unroll
        for (int32_t k_half = 0; k_half < 4; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t do_row = k_half * 16 + ld_trans_row_off;
            uint32_t p_a0 = tsuki_pack_bf16x2_f32(st[t0][0], st[t0][1]);
            uint32_t p_a1 = tsuki_pack_bf16x2_f32(st[t0][2], st[t0][3]);
            uint32_t p_a2 = tsuki_pack_bf16x2_f32(st[t1][0], st[t1][1]);
            uint32_t p_a3 = tsuki_pack_bf16x2_f32(st[t1][2], st[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                tsuki_ldmatrix_x4_trans(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j][0], dv_acc[j][1], dv_acc[j][2], dv_acc[j][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_0, dob1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j + 1][0], dv_acc[j + 1][1], dv_acc[j + 1][2], dv_acc[j + 1][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_1, dob1_1
                );
            }
        }

        // Step 5 & 6: overlap next sDO load with dK GEMM
        if (has_next) {
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(do_head, row_stride, q_base + 64, seq_q, sDO);
            tsuki_cp_async_commit();
        }

        // Step 7: dK += dS^T @ Q_64 (pack dpt in-place to save registers)
#pragma unroll
        for (int32_t k_half = 0; k_half < 4; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t q_row = k_half * 16 + ld_trans_row_off;
            uint32_t ds_a0 = tsuki_pack_bf16x2_f32(dpt[t0][0], dpt[t0][1]);
            uint32_t ds_a1 = tsuki_pack_bf16x2_f32(dpt[t0][2], dpt[t0][3]);
            uint32_t ds_a2 = tsuki_pack_bf16x2_f32(dpt[t1][0], dpt[t1][1]);
            uint32_t ds_a3 = tsuki_pack_bf16x2_f32(dpt[t1][2], dpt[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                tsuki_ldmatrix_x4_trans(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j][0], dk_acc[j][1], dk_acc[j][2], dk_acc[j][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_0, qb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j + 1][0], dk_acc[j + 1][1], dk_acc[j + 1][2], dk_acc[j + 1][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_1, qb1_1
                );
            }
        }

        // Step 8 & 9: wait sDO(next), ensure all warps done with sQ/sNegLSE/sD, launch sQ(next)
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(q_head, row_stride, q_base + 64, seq_q, sQ);
            tsuki_cp_async_commit();
            if (threadIdx.x < 64) {
                int32_t qr = q_base + 64 + static_cast<int32_t>(threadIdx.x);
                if (qr < seq_q) {
                    float lse_val = lse[lse_head_off + qr];
                    sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
                    sD[threadIdx.x] = d_dot[lse_head_off + qr];
                } else {
                    sNegLSE[threadIdx.x] = -INFINITY;
                    sD[threadIdx.x] = 0.0f;
                }
            }
        }
    }

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (kv_row0 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row0) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][0] * scale, dk_acc[j][1] * scale);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row0) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][0], dv_acc[j][1]);
        }
        if (kv_row1 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row1) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][2] * scale, dk_acc[j][3] * scale);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row1) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][2], dv_acc[j][3]);
        }
    }
}

// 8-Warp Large-Tile FlashAttention-2 Backward dQ (head_dim=128, zero atomics, Bq=128 Bkv=64)
// Grid: (ceil(seq_q / 128), n_heads), Block: 256 (8 warps x 16 Q rows), DynSmem: 98,304 B
__global__ __launch_bounds__(256, 1) void k_flash_attn_bwd_dq_b128_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    uint16_t* __restrict__ dq,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2E;

    const int32_t q_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t q_blk_base = q_blk * 128;
    if (q_blk_base >= seq_q) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sQ = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sDO = sQ + 128;
    Tile128* sK = sDO + 128;
    Tile128* sV = sK + 64;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t rs_dq = (dq_row_stride > 0) ? dq_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const int64_t lse_head_off = static_cast<int64_t>(head) * seq_q;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* do_head = d_out + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    uint16_t* dq_head = dq + head_col_off;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<128, 256>(q_head, row_stride, q_blk_base, seq_q, sQ);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<128, 256>(do_head, row_stride, q_blk_base, seq_q, sDO);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(v_head, rs_v, 0, seq_kv, sV);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(k_head, row_stride, 0, seq_kv, sK);
    tsuki_cp_async_commit();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t q_w_base = warp * 16;
    const int32_t q_row0 = q_blk_base + q_w_base + gid;
    const int32_t q_row1 = q_blk_base + q_w_base + gid + 8;

    const int32_t ld_a_row = q_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    const float raw_lse0 = (q_row0 < seq_q) ? lse[lse_head_off + q_row0] : -INFINITY;
    const float raw_lse1 = (q_row1 < seq_q) ? lse[lse_head_off + q_row1] : -INFINITY;
    const float neg_lse0_log2 = (raw_lse0 > -INFINITY) ? (-raw_lse0 * kLog2E) : -INFINITY;
    const float neg_lse1_log2 = (raw_lse1 > -INFINITY) ? (-raw_lse1 * kLog2E) : -INFINITY;
    const float dv0 = (q_row0 < seq_q) ? d_dot[lse_head_off + q_row0] : 0.0f;
    const float dv1 = (q_row1 < seq_q) ? d_dot[lse_head_off + q_row1] : 0.0f;

    float dq_acc[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        dq_acc[j][0] = 0.0f; dq_acc[j][1] = 0.0f; dq_acc[j][2] = 0.0f; dq_acc[j][3] = 0.0f;
    }

    for (int32_t kv_base = 0; kv_base < seq_kv; kv_base += 64) {
        const bool has_next = (kv_base + 64 < seq_kv);
        const bool full_tile = (kv_base + 64 <= seq_kv) && (q_blk_base + 128 <= seq_q);

        // Step 1: dP = dO_w @ V_64^T [16, 64]
        float dp[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            dp[jt][0] = 0.0f; dp[jt][1] = 0.0f; dp[jt][2] = 0.0f; dp[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t doa0, doa1, doa2, doa3;
            tsuki_ldmatrix_x4(doa0, doa1, doa2, doa3, &sDO[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                int32_t v_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    vb0_0, vb1_0, vb0_1, vb1_1,
                    &sV[v_row][tsuki_fa_swizzle_col(v_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dp[jt][0], dp[jt][1], dp[jt][2], dp[jt][3], doa0, doa1, doa2, doa3, vb0_0, vb1_0);
                tsuki_mma_m16n8k16_bf16_f32(dp[jt + 1][0], dp[jt + 1][1], dp[jt + 1][2], dp[jt + 1][3], doa0, doa1, doa2, doa3, vb0_1, vb1_1);
            }
        }

        // Step 2 & 3: wait sK(kv_base); prefetch next sV
        tsuki_cp_async_wait<0>();
        __syncthreads();
        if (has_next) {
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(v_head, rs_v, kv_base + 64, seq_kv, sV);
            tsuki_cp_async_commit();
        }

        // Step 4: S = Q_w @ K_64^T [16, 64]
        float s[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            s[jt][0] = 0.0f; s[jt][1] = 0.0f; s[jt][2] = 0.0f; s[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t qa0, qa1, qa2, qa3;
            tsuki_ldmatrix_x4(qa0, qa1, qa2, qa3, &sQ[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                int32_t k_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(s[jt][0], s[jt][1], s[jt][2], s[jt][3], qa0, qa1, qa2, qa3, kb0_0, kb1_0);
                tsuki_mma_m16n8k16_bf16_f32(s[jt + 1][0], s[jt + 1][1], s[jt + 1][2], s[jt + 1][3], qa0, qa1, qa2, qa3, kb0_1, kb1_1);
            }
        }

        if (full_tile) {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                float p0 = exp2f(__fmaf_rn(s[jt][0], scale_log2, neg_lse0_log2));
                float p1 = exp2f(__fmaf_rn(s[jt][1], scale_log2, neg_lse0_log2));
                float p2 = exp2f(__fmaf_rn(s[jt][2], scale_log2, neg_lse1_log2));
                float p3 = exp2f(__fmaf_rn(s[jt][3], scale_log2, neg_lse1_log2));
                dp[jt][0] = p0 * (dp[jt][0] - dv0);
                dp[jt][1] = p1 * (dp[jt][1] - dv0);
                dp[jt][2] = p2 * (dp[jt][2] - dv1);
                dp[jt][3] = p3 * (dp[jt][3] - dv1);
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                int32_t kvc0 = kv_base + jt * 8 + tid * 2;
                int32_t kvc1 = kvc0 + 1;
                float p0 = ((q_row0 < seq_q) && (kvc0 < seq_kv) && (neg_lse0_log2 > -INFINITY)) ? exp2f(__fmaf_rn(s[jt][0], scale_log2, neg_lse0_log2)) : 0.0f;
                float p1 = ((q_row0 < seq_q) && (kvc1 < seq_kv) && (neg_lse0_log2 > -INFINITY)) ? exp2f(__fmaf_rn(s[jt][1], scale_log2, neg_lse0_log2)) : 0.0f;
                float p2 = ((q_row1 < seq_q) && (kvc0 < seq_kv) && (neg_lse1_log2 > -INFINITY)) ? exp2f(__fmaf_rn(s[jt][2], scale_log2, neg_lse1_log2)) : 0.0f;
                float p3 = ((q_row1 < seq_q) && (kvc1 < seq_kv) && (neg_lse1_log2 > -INFINITY)) ? exp2f(__fmaf_rn(s[jt][3], scale_log2, neg_lse1_log2)) : 0.0f;
                dp[jt][0] = p0 * (dp[jt][0] - dv0);
                dp[jt][1] = p1 * (dp[jt][1] - dv0);
                dp[jt][2] = p2 * (dp[jt][2] - dv1);
                dp[jt][3] = p3 * (dp[jt][3] - dv1);
            }
        }

        // Step 5: dQ += dS @ K_64 (pack dp in-place to save registers)
#pragma unroll
        for (int32_t k_half = 0; k_half < 4; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t k_row = k_half * 16 + ld_trans_row_off;
            uint32_t ds_a0 = tsuki_pack_bf16x2_f32(dp[t0][0], dp[t0][1]);
            uint32_t ds_a1 = tsuki_pack_bf16x2_f32(dp[t0][2], dp[t0][3]);
            uint32_t ds_a2 = tsuki_pack_bf16x2_f32(dp[t1][0], dp[t1][1]);
            uint32_t ds_a3 = tsuki_pack_bf16x2_f32(dp[t1][2], dp[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                tsuki_ldmatrix_x4_trans(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dq_acc[j][0], dq_acc[j][1], dq_acc[j][2], dq_acc[j][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, kb0_0, kb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dq_acc[j + 1][0], dq_acc[j + 1][1], dq_acc[j + 1][2], dq_acc[j + 1][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, kb0_1, kb1_1
                );
            }
        }

        // Step 6 & 7: wait sV(next), launch sK(next)
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(k_head, row_stride, kv_base + 64, seq_kv, sK);
            tsuki_cp_async_commit();
        }
    }

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (q_row0 < seq_q) {
            *reinterpret_cast<uint32_t*>(&dq_head[static_cast<int64_t>(q_row0) * rs_dq + col0]) =
                tsuki_pack_bf16x2_f32(dq_acc[j][0] * scale, dq_acc[j][1] * scale);
        }
        if (q_row1 < seq_q) {
            *reinterpret_cast<uint32_t*>(&dq_head[static_cast<int64_t>(q_row1) * rs_dq + col0]) =
                tsuki_pack_bf16x2_f32(dq_acc[j][2] * scale, dq_acc[j][3] * scale);
        }
    }
}

// 2-Warp Cross-Attention Friendly FlashAttention-2 Backward dK/dV (head_dim=128, zero atomics, Bkv=32 Bq=64)
// Grid: (ceil(seq_kv / 32), n_heads), Block: 64 (2 warps x 16 KV rows), DynSmem: 49,664 B -> 2 blocks/SM on SM89
__global__ __launch_bounds__(64, 2) void k_flash_attn_bwd_dkv_b32q64_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    uint16_t* __restrict__ dk,
    uint16_t* __restrict__ dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2E;

    const int32_t kv_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t kv_blk_base = kv_blk * 32;
    if (kv_blk_base >= seq_kv) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sK = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sV = sK + 32;
    Tile128* sQ = sV + 32;
    Tile128* sDO = sQ + 64;
    float* sNegLSE = reinterpret_cast<float*>(sDO + 64);
    float* sD = sNegLSE + 64;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t rs_dk = (dk_row_stride > 0) ? dk_row_stride : row_stride;
    const int64_t rs_dv = (dv_row_stride > 0) ? dv_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const int64_t lse_head_off = static_cast<int64_t>(head) * seq_q;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* do_head = d_out + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    uint16_t* dk_head = dk + head_col_off;
    uint16_t* dv_head = dv + head_col_off;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, 64>(k_head, row_stride, kv_blk_base, seq_kv, sK);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, 64>(v_head, rs_v, kv_blk_base, seq_kv, sV);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 64>(do_head, row_stride, 0, seq_q, sDO);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 64>(q_head, row_stride, 0, seq_q, sQ);
    tsuki_cp_async_commit();
    {
        int32_t qr = static_cast<int32_t>(threadIdx.x);
        if (qr < seq_q) {
            float lse_val = lse[lse_head_off + qr];
            sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
            sD[threadIdx.x] = d_dot[lse_head_off + qr];
        } else {
            sNegLSE[threadIdx.x] = -INFINITY;
            sD[threadIdx.x] = 0.0f;
        }
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t kv_w_base = warp * 16;
    const int32_t kv_local0 = kv_w_base + gid;
    const int32_t kv_local1 = kv_w_base + gid + 8;
    const int32_t kv_row0 = kv_blk_base + kv_local0;
    const int32_t kv_row1 = kv_blk_base + kv_local1;

    const int32_t ld_a_row = kv_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    float dk_acc[16][4];
    float dv_acc[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        dk_acc[j][0] = 0.0f; dk_acc[j][1] = 0.0f; dk_acc[j][2] = 0.0f; dk_acc[j][3] = 0.0f;
        dv_acc[j][0] = 0.0f; dv_acc[j][1] = 0.0f; dv_acc[j][2] = 0.0f; dv_acc[j][3] = 0.0f;
    }

    for (int32_t q_base = 0; q_base < seq_q; q_base += 64) {
        const bool has_next = (q_base + 64 < seq_q);
        const bool full_tile = (q_base + 64 <= seq_q) && (kv_blk_base + 32 <= seq_kv);

        // Step 1: dP^T = V_w @ dO_64^T [16, 64]
        float dpt[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            dpt[jt][0] = 0.0f; dpt[jt][1] = 0.0f; dpt[jt][2] = 0.0f; dpt[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t va0, va1, va2, va3;
            tsuki_ldmatrix_x4(va0, va1, va2, va3, &sV[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                int32_t do_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt][0], dpt[jt][1], dpt[jt][2], dpt[jt][3], va0, va1, va2, va3, dob0_0, dob1_0);
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt + 1][0], dpt[jt + 1][1], dpt[jt + 1][2], dpt[jt + 1][3], va0, va1, va2, va3, dob0_1, dob1_1);
            }
        }

        // Step 2: wait for sQ(q_base) & sNegLSE/sD
        tsuki_cp_async_wait<0>();
        __syncthreads();

        // Step 3: S^T = K_w @ Q_64^T [16, 64]
        float st[8][4];
#pragma unroll
        for (int32_t jt = 0; jt < 8; ++jt) {
            st[jt][0] = 0.0f; st[jt][1] = 0.0f; st[jt][2] = 0.0f; st[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t ka0, ka1, ka2, ka3;
            tsuki_ldmatrix_x4(ka0, ka1, ka2, ka3, &sK[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 8; jt += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                int32_t q_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(st[jt][0], st[jt][1], st[jt][2], st[jt][3], ka0, ka1, ka2, ka3, qb0_0, qb1_0);
                tsuki_mma_m16n8k16_bf16_f32(st[jt + 1][0], st[jt + 1][1], st[jt + 1][2], st[jt + 1][3], ka0, ka1, ka2, ka3, qb0_1, qb1_1);
            }
        }

        if (full_tile) {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                float p0 = exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0));
                float p1 = exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1));
                float p2 = exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0));
                float p3 = exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1));
                st[jt][0] = p0; st[jt][1] = p1; st[jt][2] = p2; st[jt][3] = p3;
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0);
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1);
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0);
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1);
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 8; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                bool v0 = (q_base + qc0 < seq_q) && (kv_row0 < seq_kv) && (nl0 > -INFINITY);
                bool v1 = (q_base + qc1 < seq_q) && (kv_row0 < seq_kv) && (nl1 > -INFINITY);
                bool v2 = (q_base + qc0 < seq_q) && (kv_row1 < seq_kv) && (nl0 > -INFINITY);
                bool v3 = (q_base + qc1 < seq_q) && (kv_row1 < seq_kv) && (nl1 > -INFINITY);
                float p0 = v0 ? exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0)) : 0.0f;
                float p1 = v1 ? exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1)) : 0.0f;
                float p2 = v2 ? exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0)) : 0.0f;
                float p3 = v3 ? exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1)) : 0.0f;
                st[jt][0] = p0; st[jt][1] = p1; st[jt][2] = p2; st[jt][3] = p3;
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0);
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1);
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0);
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1);
            }
        }

        // Step 4: dV += P^T @ dO_64
#pragma unroll
        for (int32_t k_half = 0; k_half < 4; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t do_row = k_half * 16 + ld_trans_row_off;
            uint32_t p_a0 = tsuki_pack_bf16x2_f32(st[t0][0], st[t0][1]);
            uint32_t p_a1 = tsuki_pack_bf16x2_f32(st[t0][2], st[t0][3]);
            uint32_t p_a2 = tsuki_pack_bf16x2_f32(st[t1][0], st[t1][1]);
            uint32_t p_a3 = tsuki_pack_bf16x2_f32(st[t1][2], st[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                tsuki_ldmatrix_x4_trans(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j][0], dv_acc[j][1], dv_acc[j][2], dv_acc[j][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_0, dob1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j + 1][0], dv_acc[j + 1][1], dv_acc[j + 1][2], dv_acc[j + 1][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_1, dob1_1
                );
            }
        }

        // Step 5 & 6: overlap next sDO load with dK GEMM
        if (has_next) {
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 64>(do_head, row_stride, q_base + 64, seq_q, sDO);
            tsuki_cp_async_commit();
        }

        // Step 7: dK += dS^T @ Q_64
#pragma unroll
        for (int32_t k_half = 0; k_half < 4; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t q_row = k_half * 16 + ld_trans_row_off;
            uint32_t ds_a0 = tsuki_pack_bf16x2_f32(dpt[t0][0], dpt[t0][1]);
            uint32_t ds_a1 = tsuki_pack_bf16x2_f32(dpt[t0][2], dpt[t0][3]);
            uint32_t ds_a2 = tsuki_pack_bf16x2_f32(dpt[t1][0], dpt[t1][1]);
            uint32_t ds_a3 = tsuki_pack_bf16x2_f32(dpt[t1][2], dpt[t1][3]);
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                tsuki_ldmatrix_x4_trans(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j][0], dk_acc[j][1], dk_acc[j][2], dk_acc[j][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_0, qb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j + 1][0], dk_acc[j + 1][1], dk_acc[j + 1][2], dk_acc[j + 1][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_1, qb1_1
                );
            }
        }

        // Step 8 & 9: wait sDO(next), ensure all warps done with sQ/sNegLSE/sD, launch sQ(next)
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 64>(q_head, row_stride, q_base + 64, seq_q, sQ);
            tsuki_cp_async_commit();
            int32_t qr = q_base + 64 + static_cast<int32_t>(threadIdx.x);
            if (qr < seq_q) {
                float lse_val = lse[lse_head_off + qr];
                sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
                sD[threadIdx.x] = d_dot[lse_head_off + qr];
            } else {
                sNegLSE[threadIdx.x] = -INFINITY;
                sD[threadIdx.x] = 0.0f;
            }
        }
    }

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (kv_row0 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row0) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][0] * scale, dk_acc[j][1] * scale);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row0) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][0], dv_acc[j][1]);
        }
        if (kv_row1 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row1) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][2] * scale, dk_acc[j][3] * scale);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row1) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][2], dv_acc[j][3]);
        }
    }
}

// Fused 1-Kernel 5-GEMM FlashAttention-2 Backward (dK/dV + dQ via FP32 atomicAdd, head_dim=128)
// Native [L,H,D], Bkv=64 Bq=64, 8 warps (4x2 partition), XOR swizzle + cp.async + cyclic q_blk schedule.
// Grid: (ceil(seq_kv / 64), n_heads), Block: 256 (8 warps), DynSmem: 74,240 B (72.5 KiB) -> 1 block/SM
__global__ __launch_bounds__(256, 1) void k_flash_attn_bwd_dkvdq_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    float* __restrict__ dq_accum,
    uint16_t* __restrict__ dk,
    uint16_t* __restrict__ dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = scale * kLog2E;

    const int32_t kv_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t kv_blk_base = kv_blk * 64;
    if (kv_blk_base >= seq_kv) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    using Tile64 = uint16_t[64];
    Tile128* sK = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sV = sK + 64;
    Tile128* sQ = sV + 64;
    Tile128* sDO = sQ + 64;
    Tile64* sBuf = reinterpret_cast<Tile64*>(sDO + 64);
    float* sLSE = reinterpret_cast<float*>(sBuf + 64);
    float* sD = sLSE + 64;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t rs_dk = (dk_row_stride > 0) ? dk_row_stride : row_stride;
    const int64_t rs_dv = (dv_row_stride > 0) ? dv_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const int64_t lse_head_off = static_cast<int64_t>(head) * seq_q;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* do_head = d_out + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    float* dq_acc_head = dq_accum + static_cast<int64_t>(head) * seq_q * 128;
    uint16_t* dk_head = dk + head_col_off;
    uint16_t* dv_head = dv + head_col_off;

    const int32_t num_q_blks = (seq_q + 63) / 64;
    const int32_t q_blk_0 = kv_blk % num_q_blks;
    const int32_t q_base_0 = q_blk_0 * 64;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(k_head, row_stride, kv_blk_base, seq_kv, sK);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(v_head, rs_v, kv_blk_base, seq_kv, sV);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(do_head, row_stride, q_base_0, seq_q, sDO);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(q_head, row_stride, q_base_0, seq_q, sQ);
    tsuki_cp_async_commit();
    if (threadIdx.x < 64) {
        int32_t qr = q_base_0 + static_cast<int32_t>(threadIdx.x);
        if (qr < seq_q) {
            sLSE[threadIdx.x] = lse[lse_head_off + qr] * kLog2E;
            sD[threadIdx.x] = d_dot[lse_head_off + qr];
        } else {
            sLSE[threadIdx.x] = -INFINITY;
            sD[threadIdx.x] = 0.0f;
        }
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t wm = warp & 3;
    const int32_t wn = warp >> 2;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;

    const int32_t row_w_base = wm * 16;
    const int32_t d_w_base = wn * 64;
    const int32_t q_w_col_base = wn * 32;
    const int32_t kv_local0 = row_w_base + gid;
    const int32_t kv_local1 = kv_local0 + 8;
    const int32_t kv_row0 = kv_blk_base + kv_local0;
    const int32_t kv_row1 = kv_blk_base + kv_local1;

    const int32_t ld_a_row = row_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;
    const int32_t ds_kv_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int32_t ds_q_col = row_w_base + (((lane >> 3) & 1) << 3);

    float dk_acc[8][4];
    float dv_acc[8][4];
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
        dk_acc[j][0] = 0.0f; dk_acc[j][1] = 0.0f; dk_acc[j][2] = 0.0f; dk_acc[j][3] = 0.0f;
        dv_acc[j][0] = 0.0f; dv_acc[j][1] = 0.0f; dv_acc[j][2] = 0.0f; dv_acc[j][3] = 0.0f;
    }

    for (int32_t step = 0; step < num_q_blks; ++step) {
        const int32_t q_blk = (kv_blk + step) % num_q_blks;
        const int32_t q_base = q_blk * 64;
        const bool has_next = (step + 1 < num_q_blks);
        const int32_t next_q_base = has_next ? (((kv_blk + step + 1) % num_q_blks) * 64) : 0;
        const bool full_tile = (q_base + 64 <= seq_q) && (kv_blk_base + 64 <= seq_kv);

        // GEMM 1: dP^T = V_wm @ dO_wn^T [16, 32] (while sQ/sLSE/sD load settles)
        float dpt[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            dpt[jt][0] = 0.0f; dpt[jt][1] = 0.0f; dpt[jt][2] = 0.0f; dpt[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t va0, va1, va2, va3;
            tsuki_ldmatrix_x4(va0, va1, va2, va3, &sV[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                int32_t do_row = q_w_col_base + (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt][0], dpt[jt][1], dpt[jt][2], dpt[jt][3], va0, va1, va2, va3, dob0_0, dob1_0);
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt + 1][0], dpt[jt + 1][1], dpt[jt + 1][2], dpt[jt + 1][3], va0, va1, va2, va3, dob0_1, dob1_1);
            }
        }

        // Wait for sQ(q_base) & sLSE/sD
        tsuki_cp_async_wait<0>();
        __syncthreads();

        // GEMM 2: S^T = K_wm @ Q_wn^T [16, 32]
        float st[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            st[jt][0] = 0.0f; st[jt][1] = 0.0f; st[jt][2] = 0.0f; st[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t ka0, ka1, ka2, ka3;
            tsuki_ldmatrix_x4(ka0, ka1, ka2, ka3, &sK[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                int32_t q_row = q_w_col_base + (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(st[jt][0], st[jt][1], st[jt][2], st[jt][3], ka0, ka1, ka2, ka3, qb0_0, qb1_0);
                tsuki_mma_m16n8k16_bf16_f32(st[jt + 1][0], st[jt + 1][1], st[jt + 1][2], st[jt + 1][3], ka0, ka1, ka2, ka3, qb0_1, qb1_1);
            }
        }

        // Softmax P^T + dS^T, write P^T into sBuf
        if (full_tile) {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = q_w_col_base + jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float lse0 = sLSE[qc0];
                float lse1 = sLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                float p0 = (lse0 > -INFINITY) ? exp2f(st[jt][0] * scale_log2 - lse0) : 0.0f;
                float p1 = (lse1 > -INFINITY) ? exp2f(st[jt][1] * scale_log2 - lse1) : 0.0f;
                float p2 = (lse0 > -INFINITY) ? exp2f(st[jt][2] * scale_log2 - lse0) : 0.0f;
                float p3 = (lse1 > -INFINITY) ? exp2f(st[jt][3] * scale_log2 - lse1) : 0.0f;
                *reinterpret_cast<uint32_t*>(&sBuf[kv_local0][tsuki_fa_swizzle_col64(kv_local0, qc0)]) =
                    tsuki_pack_bf16x2_f32(p0, p1);
                *reinterpret_cast<uint32_t*>(&sBuf[kv_local1][tsuki_fa_swizzle_col64(kv_local1, qc0)]) =
                    tsuki_pack_bf16x2_f32(p2, p3);
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0) * scale;
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1) * scale;
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0) * scale;
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1) * scale;
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = q_w_col_base + jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float lse0 = sLSE[qc0];
                float lse1 = sLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                bool v0 = (q_base + qc0 < seq_q) && (kv_row0 < seq_kv) && (lse0 > -INFINITY);
                bool v1 = (q_base + qc1 < seq_q) && (kv_row0 < seq_kv) && (lse1 > -INFINITY);
                bool v2 = (q_base + qc0 < seq_q) && (kv_row1 < seq_kv) && (lse0 > -INFINITY);
                bool v3 = (q_base + qc1 < seq_q) && (kv_row1 < seq_kv) && (lse1 > -INFINITY);
                float p0 = v0 ? exp2f(st[jt][0] * scale_log2 - lse0) : 0.0f;
                float p1 = v1 ? exp2f(st[jt][1] * scale_log2 - lse1) : 0.0f;
                float p2 = v2 ? exp2f(st[jt][2] * scale_log2 - lse0) : 0.0f;
                float p3 = v3 ? exp2f(st[jt][3] * scale_log2 - lse1) : 0.0f;
                *reinterpret_cast<uint32_t*>(&sBuf[kv_local0][tsuki_fa_swizzle_col64(kv_local0, qc0)]) =
                    tsuki_pack_bf16x2_f32(p0, p1);
                *reinterpret_cast<uint32_t*>(&sBuf[kv_local1][tsuki_fa_swizzle_col64(kv_local1, qc0)]) =
                    tsuki_pack_bf16x2_f32(p2, p3);
                dpt[jt][0] = p0 * (dpt[jt][0] - dv0) * scale;
                dpt[jt][1] = p1 * (dpt[jt][1] - dv1) * scale;
                dpt[jt][2] = p2 * (dpt[jt][2] - dv0) * scale;
                dpt[jt][3] = p3 * (dpt[jt][3] - dv1) * scale;
            }
        }
        __syncthreads();

        // GEMM 3: dV += P^T @ dO [16, 64]
#pragma unroll
        for (int32_t ks = 0; ks < 64; ks += 16) {
            uint32_t p_a0, p_a1, p_a2, p_a3;
            tsuki_ldmatrix_x4(
                p_a0, p_a1, p_a2, p_a3,
                &sBuf[ld_a_row][tsuki_fa_swizzle_col64(ld_a_row, ks + ld_a_col_off)]
            );
            int32_t do_row = ks + ld_trans_row_off;
#pragma unroll
            for (int32_t j = 0; j < 8; j += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                tsuki_ldmatrix_x4_trans(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, d_w_base + (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j][0], dv_acc[j][1], dv_acc[j][2], dv_acc[j][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_0, dob1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dv_acc[j + 1][0], dv_acc[j + 1][1], dv_acc[j + 1][2], dv_acc[j + 1][3],
                    p_a0, p_a1, p_a2, p_a3, dob0_1, dob1_1
                );
            }
        }

        // All warps done reading sBuf(P^T) and sDO(q_base); overlap next sDO prefetch while storing dS^T into sBuf
        __syncthreads();
        if (has_next) {
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(do_head, row_stride, next_q_base, seq_q, sDO);
            tsuki_cp_async_commit();
        }
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            int32_t qc0 = q_w_col_base + jt * 8 + tid * 2;
            *reinterpret_cast<uint32_t*>(&sBuf[kv_local0][tsuki_fa_swizzle_col64(kv_local0, qc0)]) =
                tsuki_pack_bf16x2_f32(dpt[jt][0], dpt[jt][1]);
            *reinterpret_cast<uint32_t*>(&sBuf[kv_local1][tsuki_fa_swizzle_col64(kv_local1, qc0)]) =
                tsuki_pack_bf16x2_f32(dpt[jt][2], dpt[jt][3]);
        }
        __syncthreads();

        // GEMM 4: dK += dS^T @ Q [16, 64]
#pragma unroll
        for (int32_t ks = 0; ks < 64; ks += 16) {
            uint32_t ds_a0, ds_a1, ds_a2, ds_a3;
            tsuki_ldmatrix_x4(
                ds_a0, ds_a1, ds_a2, ds_a3,
                &sBuf[ld_a_row][tsuki_fa_swizzle_col64(ld_a_row, ks + ld_a_col_off)]
            );
            int32_t q_row = ks + ld_trans_row_off;
#pragma unroll
            for (int32_t j = 0; j < 8; j += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                tsuki_ldmatrix_x4_trans(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, d_w_base + (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j][0], dk_acc[j][1], dk_acc[j][2], dk_acc[j][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_0, qb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dk_acc[j + 1][0], dk_acc[j + 1][1], dk_acc[j + 1][2], dk_acc[j + 1][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, qb0_1, qb1_1
                );
            }
        }

        // GEMM 5: dQ_tile = (dS^T)^T @ K [16, 64] (Q rows wm*16..+15, D cols wn*64..+63)
        float dq_tile[8][4];
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
            dq_tile[j][0] = 0.0f; dq_tile[j][1] = 0.0f; dq_tile[j][2] = 0.0f; dq_tile[j][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 64; ks += 16) {
            uint32_t ds_a0, ds_a1, ds_a2, ds_a3;
            int32_t ds_kv_row = ks + ds_kv_row_off;
            tsuki_ldmatrix_x4_trans(
                ds_a0, ds_a1, ds_a2, ds_a3,
                &sBuf[ds_kv_row][tsuki_fa_swizzle_col64(ds_kv_row, ds_q_col)]
            );
            int32_t k_row = ks + ld_trans_row_off;
#pragma unroll
            for (int32_t j = 0; j < 8; j += 2) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                tsuki_ldmatrix_x4_trans(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, d_w_base + (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dq_tile[j][0], dq_tile[j][1], dq_tile[j][2], dq_tile[j][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, kb0_0, kb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    dq_tile[j + 1][0], dq_tile[j + 1][1], dq_tile[j + 1][2], dq_tile[j + 1][3],
                    ds_a0, ds_a1, ds_a2, ds_a3, kb0_1, kb1_1
                );
            }
        }

        // Stage dQ through dead sQ SMEM (32x128 FP32 = 16 KiB) in 2 halves for 100% coalesced RED.E.ADD.F32
        __syncthreads();
        float (*sDQ)[128] = reinterpret_cast<float (*)[128]>(sQ);
#pragma unroll
        for (int32_t half = 0; half < 2; ++half) {
            if ((wm >> 1) == half) {
                int32_t r0 = (wm & 1) * 16 + gid;
                int32_t r1 = r0 + 8;
#pragma unroll
                for (int32_t j = 0; j < 8; ++j) {
                    int32_t c0 = d_w_base + j * 8 + tid * 2;
                    *reinterpret_cast<float2*>(&sDQ[r0][tsuki_fa_dq_swizzle_f32(r0, c0)]) =
                        make_float2(dq_tile[j][0], dq_tile[j][1]);
                    *reinterpret_cast<float2*>(&sDQ[r1][tsuki_fa_dq_swizzle_f32(r1, c0)]) =
                        make_float2(dq_tile[j][2], dq_tile[j][3]);
                }
            }
            __syncthreads();
#pragma unroll
            for (int32_t r = warp; r < 32; r += 8) {
                int32_t qr = q_base + half * 32 + r;
                if (qr < seq_q) {
                    float* dst_row = dq_acc_head + static_cast<int64_t>(qr) * 128;
#pragma unroll
                    for (int32_t c = 0; c < 128; c += 32) {
                        atomicAdd(&dst_row[c + lane], sDQ[r][tsuki_fa_dq_swizzle_f32(r, c + lane)]);
                    }
                }
            }
            if (half == 0) {
                __syncthreads();
            }
        }

        // Wait sDO(next), ensure all warps done with sQ/sLSE/sD, launch sQ(next) & populate sLSE/sD
        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
            tsuki_cp_async_bf16_tile_128_lhd_swizzled<64, 256>(q_head, row_stride, next_q_base, seq_q, sQ);
            tsuki_cp_async_commit();
            if (threadIdx.x < 64) {
                int32_t qr = next_q_base + static_cast<int32_t>(threadIdx.x);
                if (qr < seq_q) {
                    sLSE[threadIdx.x] = lse[lse_head_off + qr] * kLog2E;
                    sD[threadIdx.x] = d_dot[lse_head_off + qr];
                } else {
                    sLSE[threadIdx.x] = -INFINITY;
                    sD[threadIdx.x] = 0.0f;
                }
            }
        }
    }

#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
        int32_t col0 = d_w_base + j * 8 + tid * 2;
        if (kv_row0 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row0) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][0], dk_acc[j][1]);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row0) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][0], dv_acc[j][1]);
        }
        if (kv_row1 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row1) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][2], dk_acc[j][3]);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row1) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][2], dv_acc[j][3]);
        }
    }
}

// 5-GEMM register-direct 1-kernel FlashAttention-2 backward (Bq=32, Bkv=64 or 128).
// Keeps P^T (GEMM 3) and dS^T (GEMM 4) in registers, staging only dS^T [BKV, 32] into sDO for GEMM 5 (dQ).
template <int32_t BKV, int32_t THREADS, bool SEPARATE_DS = false>
__device__ __forceinline__ void tsuki_fa2_bwd_dkvdq_q32_impl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    float* __restrict__ dq_accum,
    uint16_t* __restrict__ dk,
    uint16_t* __restrict__ dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr int32_t kWarps = THREADS / 32;
    constexpr int32_t kDPerWarp = 128 / (kWarps / 2);
    constexpr int32_t kJTilesDq = kDPerWarp / 8;
    const float scale_log2 = scale * kLog2E;

    const int32_t kv_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t head = static_cast<int32_t>(blockIdx.y);
    if (head >= n_heads) return;

    const int32_t kv_blk_base = kv_blk * BKV;
    if (kv_blk_base >= seq_kv) return;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    using Tile128 = uint16_t[128];
    Tile128* sK = reinterpret_cast<Tile128*>(smem_raw);
    Tile128* sV = sK + BKV;
    Tile128* sQ = sV + BKV;
    Tile128* sDO = sQ + 32;
    uint16_t (*sDS_T)[32] = SEPARATE_DS
        ? reinterpret_cast<uint16_t (*)[32]>(sDO + 32)
        : reinterpret_cast<uint16_t (*)[32]>(sDO);
    float (*sDQ)[8][32] = reinterpret_cast<float (*)[8][32]>(sDS_T + BKV);
    float* sNegLSE = SEPARATE_DS
        ? reinterpret_cast<float*>(sDQ + kWarps)
        : reinterpret_cast<float*>(sDO + 32);
    float* sD = sNegLSE + 32;

    const int64_t row_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_v = (v_row_stride > 0) ? v_row_stride : row_stride;
    const int64_t rs_dk = (dk_row_stride > 0) ? dk_row_stride : row_stride;
    const int64_t rs_dv = (dv_row_stride > 0) ? dv_row_stride : row_stride;
    const int64_t head_col_off = static_cast<int64_t>(head) * 128;
    const int64_t lse_head_off = static_cast<int64_t>(head) * seq_q;
    const uint16_t* q_head = q + head_col_off;
    const uint16_t* do_head = d_out + head_col_off;
    const uint16_t* k_head = k + head_col_off;
    const uint16_t* v_head = v + head_col_off;
    float* dq_acc_head = dq_accum + static_cast<int64_t>(head) * seq_q * 128;
    uint16_t* dk_head = dk + head_col_off;
    uint16_t* dv_head = dv + head_col_off;

    const int32_t num_q_blks = (seq_q + 31) / 32;
    const int32_t q_blk_0 = kv_blk % num_q_blks;
    const int32_t q_base_0 = q_blk_0 * 32;

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<BKV, THREADS>(k_head, row_stride, kv_blk_base, seq_kv, sK);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<BKV, THREADS>(v_head, rs_v, kv_blk_base, seq_kv, sV);
    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, THREADS>(do_head, row_stride, q_base_0, seq_q, sDO);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, THREADS>(q_head, row_stride, q_base_0, seq_q, sQ);
    tsuki_cp_async_commit();
    if (threadIdx.x < 32) {
        int32_t qr = q_base_0 + static_cast<int32_t>(threadIdx.x);
        if (qr < seq_q) {
            float lse_val = lse[lse_head_off + qr];
            sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
            sD[threadIdx.x] = d_dot[lse_head_off + qr];
        } else {
            sNegLSE[threadIdx.x] = -INFINITY;
            sD[threadIdx.x] = 0.0f;
        }
    }
    if constexpr (SEPARATE_DS) {
        tsuki_cp_async_wait<0>();
        __syncthreads();
    }

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;
    const int32_t kv_w_base = warp * 16;
    const int32_t kv_local0 = kv_w_base + gid;
    const int32_t kv_local1 = kv_w_base + gid + 8;
    const int32_t kv_row0 = kv_blk_base + kv_local0;
    const int32_t kv_row1 = kv_blk_base + kv_local1;

    const int32_t ld_a_row = kv_w_base + (lane & 15);
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_b_k_off = ((lane >> 3) & 1) << 3;
    const int32_t ld_b_lane7 = lane & 7;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;

    const int32_t wm_q = warp & 1;
    const int32_t wn_d = warp >> 1;
    const int32_t q_w_base = wm_q * 16;
    const int32_t d_w_base = wn_d * kDPerWarp;
    const int32_t ds_kv_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int32_t ds_q_col = q_w_base + (((lane >> 3) & 1) << 3);

    float dk_acc[16][4];
    float dv_acc[16][4];
#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        dk_acc[j][0] = 0.0f; dk_acc[j][1] = 0.0f; dk_acc[j][2] = 0.0f; dk_acc[j][3] = 0.0f;
        dv_acc[j][0] = 0.0f; dv_acc[j][1] = 0.0f; dv_acc[j][2] = 0.0f; dv_acc[j][3] = 0.0f;
    }

    for (int32_t step = 0; step < num_q_blks; ++step) {
        const int32_t q_blk = (kv_blk + step) % num_q_blks;
        const int32_t q_base = q_blk * 32;
        const bool has_next = (step + 1 < num_q_blks);
        const int32_t next_q_base = has_next ? (((kv_blk + step + 1) % num_q_blks) * 32) : 0;
        const bool full_tile = (q_base + 32 <= seq_q) && (kv_blk_base + BKV <= seq_kv);

        // GEMM 1: dP^T = V_w @ dO_32^T [16, 32] (overlaps sQ load)
        float dpt[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            dpt[jt][0] = 0.0f; dpt[jt][1] = 0.0f; dpt[jt][2] = 0.0f; dpt[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t va0, va1, va2, va3;
            tsuki_ldmatrix_x4(va0, va1, va2, va3, &sV[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                int32_t do_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt][0], dpt[jt][1], dpt[jt][2], dpt[jt][3], va0, va1, va2, va3, dob0_0, dob1_0);
                tsuki_mma_m16n8k16_bf16_f32(dpt[jt + 1][0], dpt[jt + 1][1], dpt[jt + 1][2], dpt[jt + 1][3], va0, va1, va2, va3, dob0_1, dob1_1);
            }
        }

        if (!SEPARATE_DS && step == 0) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
        }

        // GEMM 2: S^T = K_w @ Q_32^T [16, 32]
        float st[4][4];
#pragma unroll
        for (int32_t jt = 0; jt < 4; ++jt) {
            st[jt][0] = 0.0f; st[jt][1] = 0.0f; st[jt][2] = 0.0f; st[jt][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < 128; ks += 16) {
            uint32_t ka0, ka1, ka2, ka3;
            tsuki_ldmatrix_x4(ka0, ka1, ka2, ka3, &sK[ld_a_row][tsuki_fa_swizzle_col(ld_a_row, ks + ld_a_col_off)]);
#pragma unroll
            for (int32_t jt = 0; jt < 4; jt += 2) {
                uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                int32_t q_row = (jt + ld_trans_j_off) * 8 + ld_b_lane7;
                tsuki_ldmatrix_x4(
                    qb0_0, qb1_0, qb0_1, qb1_1,
                    &sQ[q_row][tsuki_fa_swizzle_col(q_row, ks + ld_b_k_off)]
                );
                tsuki_mma_m16n8k16_bf16_f32(st[jt][0], st[jt][1], st[jt][2], st[jt][3], ka0, ka1, ka2, ka3, qb0_0, qb1_0);
                tsuki_mma_m16n8k16_bf16_f32(st[jt + 1][0], st[jt + 1][1], st[jt + 1][2], st[jt + 1][3], ka0, ka1, ka2, ka3, qb0_1, qb1_1);
            }
        }

        // In-register softmax & immediate BF16x2 packing: P^T -> p_u32, scale * dS^T -> ds_u32
        uint32_t p_u32[4][2];
        uint32_t ds_u32[4][2];
        if (full_tile) {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                float p0 = exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0));
                float p1 = exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1));
                float p2 = exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0));
                float p3 = exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1));
                float ds0 = p0 * (dpt[jt][0] - dv0) * scale;
                float ds1 = p1 * (dpt[jt][1] - dv1) * scale;
                float ds2 = p2 * (dpt[jt][2] - dv0) * scale;
                float ds3 = p3 * (dpt[jt][3] - dv1) * scale;
                p_u32[jt][0] = tsuki_pack_bf16x2_f32(p0, p1);
                p_u32[jt][1] = tsuki_pack_bf16x2_f32(p2, p3);
                ds_u32[jt][0] = tsuki_pack_bf16x2_f32(ds0, ds1);
                ds_u32[jt][1] = tsuki_pack_bf16x2_f32(ds2, ds3);
            }
        } else {
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                int32_t qc1 = qc0 + 1;
                float nl0 = sNegLSE[qc0];
                float nl1 = sNegLSE[qc1];
                float dv0 = sD[qc0];
                float dv1 = sD[qc1];
                bool v0 = (q_base + qc0 < seq_q) && (kv_row0 < seq_kv) && (nl0 > -INFINITY);
                bool v1 = (q_base + qc1 < seq_q) && (kv_row0 < seq_kv) && (nl1 > -INFINITY);
                bool v2 = (q_base + qc0 < seq_q) && (kv_row1 < seq_kv) && (nl0 > -INFINITY);
                bool v3 = (q_base + qc1 < seq_q) && (kv_row1 < seq_kv) && (nl1 > -INFINITY);
                float p0 = v0 ? exp2f(__fmaf_rn(st[jt][0], scale_log2, nl0)) : 0.0f;
                float p1 = v1 ? exp2f(__fmaf_rn(st[jt][1], scale_log2, nl1)) : 0.0f;
                float p2 = v2 ? exp2f(__fmaf_rn(st[jt][2], scale_log2, nl0)) : 0.0f;
                float p3 = v3 ? exp2f(__fmaf_rn(st[jt][3], scale_log2, nl1)) : 0.0f;
                float ds0 = v0 ? (p0 * (dpt[jt][0] - dv0) * scale) : 0.0f;
                float ds1 = v1 ? (p1 * (dpt[jt][1] - dv1) * scale) : 0.0f;
                float ds2 = v2 ? (p2 * (dpt[jt][2] - dv0) * scale) : 0.0f;
                float ds3 = v3 ? (p3 * (dpt[jt][3] - dv1) * scale) : 0.0f;
                p_u32[jt][0] = tsuki_pack_bf16x2_f32(p0, p1);
                p_u32[jt][1] = tsuki_pack_bf16x2_f32(p2, p3);
                ds_u32[jt][0] = tsuki_pack_bf16x2_f32(ds0, ds1);
                ds_u32[jt][1] = tsuki_pack_bf16x2_f32(ds2, ds3);
            }
        }

        // GEMM 3: dV += P^T @ dO_32 (register-direct P^T)
#pragma unroll
        for (int32_t k_half = 0; k_half < 2; ++k_half) {
            int32_t t0 = k_half * 2;
            int32_t t1 = t0 + 1;
            int32_t do_row = k_half * 16 + ld_trans_row_off;
            uint32_t pa0 = p_u32[t0][0];
            uint32_t pa1 = p_u32[t0][1];
            uint32_t pa2 = p_u32[t1][0];
            uint32_t pa3 = p_u32[t1][1];
#pragma unroll
            for (int32_t j = 0; j < 16; j += 2) {
                uint32_t dob0_0, dob1_0, dob0_1, dob1_1;
                tsuki_ldmatrix_x4_trans(
                    dob0_0, dob1_0, dob0_1, dob1_1,
                    &sDO[do_row][tsuki_fa_swizzle_col(do_row, (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dv_acc[j][0], dv_acc[j][1], dv_acc[j][2], dv_acc[j][3], pa0, pa1, pa2, pa3, dob0_0, dob1_0);
                tsuki_mma_m16n8k16_bf16_f32(dv_acc[j + 1][0], dv_acc[j + 1][1], dv_acc[j + 1][2], dv_acc[j + 1][3], pa0, pa1, pa2, pa3, dob0_1, dob1_1);
            }
        }

        if constexpr (SEPARATE_DS) {
            // Separate sDS_T lets warps store dS^T immediately after GEMM 3 and finish GEMM 4 before one shared barrier.
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&sDS_T[kv_local0][tsuki_fa_swizzle_col32(kv_local0, qc0)]) = ds_u32[jt][0];
                *reinterpret_cast<uint32_t*>(&sDS_T[kv_local1][tsuki_fa_swizzle_col32(kv_local1, qc0)]) = ds_u32[jt][1];
            }
            // GEMM 4: dK += dS^T @ Q_32 (register-direct dS^T)
#pragma unroll
            for (int32_t k_half = 0; k_half < 2; ++k_half) {
                int32_t t0 = k_half * 2;
                int32_t t1 = t0 + 1;
                int32_t q_row = k_half * 16 + ld_trans_row_off;
                uint32_t ds_a0 = ds_u32[t0][0];
                uint32_t ds_a1 = ds_u32[t0][1];
                uint32_t ds_a2 = ds_u32[t1][0];
                uint32_t ds_a3 = ds_u32[t1][1];
#pragma unroll
                for (int32_t j = 0; j < 16; j += 2) {
                    uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                    tsuki_ldmatrix_x4_trans(
                        qb0_0, qb1_0, qb0_1, qb1_1,
                        &sQ[q_row][tsuki_fa_swizzle_col(q_row, (j + ld_trans_j_off) * 8)]
                    );
                    tsuki_mma_m16n8k16_bf16_f32(dk_acc[j][0], dk_acc[j][1], dk_acc[j][2], dk_acc[j][3], ds_a0, ds_a1, ds_a2, ds_a3, qb0_0, qb1_0);
                    tsuki_mma_m16n8k16_bf16_f32(dk_acc[j + 1][0], dk_acc[j + 1][1], dk_acc[j + 1][2], dk_acc[j + 1][3], ds_a0, ds_a1, ds_a2, ds_a3, qb0_1, qb1_1);
                }
            }
            __syncthreads();
            if (has_next) {
                tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, THREADS>(do_head, row_stride, next_q_base, seq_q, sDO);
                tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, THREADS>(q_head, row_stride, next_q_base, seq_q, sQ);
                tsuki_cp_async_commit();
                if (threadIdx.x < 32) {
                    int32_t qr = next_q_base + static_cast<int32_t>(threadIdx.x);
                    if (qr < seq_q) {
                        float lse_val = lse[lse_head_off + qr];
                        sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
                        sD[threadIdx.x] = d_dot[lse_head_off + qr];
                    } else {
                        sNegLSE[threadIdx.x] = -INFINITY;
                        sD[threadIdx.x] = 0.0f;
                    }
                }
            }
        } else {
            // Shared sDO / sDS_T path: finish sDO reads before overwriting sDO with sDS_T.
            __syncthreads();
#pragma unroll
            for (int32_t jt = 0; jt < 4; ++jt) {
                int32_t qc0 = jt * 8 + tid * 2;
                *reinterpret_cast<uint32_t*>(&sDS_T[kv_local0][tsuki_fa_swizzle_col32(kv_local0, qc0)]) = ds_u32[jt][0];
                *reinterpret_cast<uint32_t*>(&sDS_T[kv_local1][tsuki_fa_swizzle_col32(kv_local1, qc0)]) = ds_u32[jt][1];
            }

            // GEMM 4: dK += dS^T @ Q_32 (register-direct dS^T)
#pragma unroll
            for (int32_t k_half = 0; k_half < 2; ++k_half) {
                int32_t t0 = k_half * 2;
                int32_t t1 = t0 + 1;
                int32_t q_row = k_half * 16 + ld_trans_row_off;
                uint32_t ds_a0 = ds_u32[t0][0];
                uint32_t ds_a1 = ds_u32[t0][1];
                uint32_t ds_a2 = ds_u32[t1][0];
                uint32_t ds_a3 = ds_u32[t1][1];
#pragma unroll
                for (int32_t j = 0; j < 16; j += 2) {
                    uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
                    tsuki_ldmatrix_x4_trans(
                        qb0_0, qb1_0, qb0_1, qb1_1,
                        &sQ[q_row][tsuki_fa_swizzle_col(q_row, (j + ld_trans_j_off) * 8)]
                    );
                    tsuki_mma_m16n8k16_bf16_f32(dk_acc[j][0], dk_acc[j][1], dk_acc[j][2], dk_acc[j][3], ds_a0, ds_a1, ds_a2, ds_a3, qb0_0, qb1_0);
                    tsuki_mma_m16n8k16_bf16_f32(dk_acc[j + 1][0], dk_acc[j + 1][1], dk_acc[j + 1][2], dk_acc[j + 1][3], ds_a0, ds_a1, ds_a2, ds_a3, qb0_1, qb1_1);
                }
            }

            // Ensure all warps done with sQ / sNegLSE / sD / sDS_T stores before launching sQ(next)
            __syncthreads();
            if (has_next) {
                tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, THREADS>(q_head, row_stride, next_q_base, seq_q, sQ);
                tsuki_cp_async_commit();
                if (threadIdx.x < 32) {
                    int32_t qr = next_q_base + static_cast<int32_t>(threadIdx.x);
                    if (qr < seq_q) {
                        float lse_val = lse[lse_head_off + qr];
                        sNegLSE[threadIdx.x] = (lse_val > -INFINITY) ? (-lse_val * kLog2E) : -INFINITY;
                        sD[threadIdx.x] = d_dot[lse_head_off + qr];
                    } else {
                        sNegLSE[threadIdx.x] = -INFINITY;
                        sD[threadIdx.x] = 0.0f;
                    }
                }
            }
        }

        // GEMM 5: dQ_tile = (sDS_T)^T @ sK [16, kDPerWarp]
        float dq_tile[kJTilesDq][4];
#pragma unroll
        for (int32_t j = 0; j < kJTilesDq; ++j) {
            dq_tile[j][0] = 0.0f; dq_tile[j][1] = 0.0f; dq_tile[j][2] = 0.0f; dq_tile[j][3] = 0.0f;
        }
#pragma unroll
        for (int32_t ks = 0; ks < BKV; ks += 16) {
            uint32_t ds_a0, ds_a1, ds_a2, ds_a3;
            int32_t ds_kv_row = ks + ds_kv_row_off;
            tsuki_ldmatrix_x4_trans(
                ds_a0, ds_a1, ds_a2, ds_a3,
                &sDS_T[ds_kv_row][tsuki_fa_swizzle_col32(ds_kv_row, ds_q_col)]
            );
            int32_t k_row = ks + ld_trans_row_off;
#pragma unroll
            for (int32_t j = 0; j < kJTilesDq; j += 2) {
                uint32_t kb0_0, kb1_0, kb0_1, kb1_1;
                tsuki_ldmatrix_x4_trans(
                    kb0_0, kb1_0, kb0_1, kb1_1,
                    &sK[k_row][tsuki_fa_swizzle_col(k_row, d_w_base + (j + ld_trans_j_off) * 8)]
                );
                tsuki_mma_m16n8k16_bf16_f32(dq_tile[j][0], dq_tile[j][1], dq_tile[j][2], dq_tile[j][3], ds_a0, ds_a1, ds_a2, ds_a3, kb0_0, kb1_0);
                tsuki_mma_m16n8k16_bf16_f32(dq_tile[j + 1][0], dq_tile[j + 1][1], dq_tile[j + 1][2], dq_tile[j + 1][3], ds_a0, ds_a1, ds_a2, ds_a3, kb0_1, kb1_1);
            }
        }

        if (SEPARATE_DS) {
            // Warp-private sDQ[warp][8][32] staging for 128B fully coalesced atomicAdd (pass 0 = upper 8 rows, pass 1 = lower 8 rows).
#pragma unroll
            for (int32_t j = 0; j < kJTilesDq; ++j) {
                int32_t sw_c = tsuki_fa_dq_swizzle_f32(gid, j * 8 + tid * 2);
                *reinterpret_cast<float2*>(&sDQ[warp][gid][sw_c]) =
                    make_float2(dq_tile[j][0], dq_tile[j][1]);
            }
            __syncwarp();
#pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                int32_t qr = q_base + q_w_base + r;
                if (qr < seq_q) {
                    float val = sDQ[warp][r][tsuki_fa_dq_swizzle_f32(r, lane)];
                    atomicAdd(&dq_acc_head[static_cast<int64_t>(qr) * 128 + d_w_base + lane], val);
                }
            }
            __syncwarp();
#pragma unroll
            for (int32_t j = 0; j < kJTilesDq; ++j) {
                int32_t sw_c = tsuki_fa_dq_swizzle_f32(gid, j * 8 + tid * 2);
                *reinterpret_cast<float2*>(&sDQ[warp][gid][sw_c]) =
                    make_float2(dq_tile[j][2], dq_tile[j][3]);
            }
            __syncwarp();
#pragma unroll
            for (int32_t r = 0; r < 8; ++r) {
                int32_t qr = q_base + q_w_base + 8 + r;
                if (qr < seq_q) {
                    float val = sDQ[warp][r][tsuki_fa_dq_swizzle_f32(r, lane)];
                    atomicAdd(&dq_acc_head[static_cast<int64_t>(qr) * 128 + d_w_base + lane], val);
                }
            }
        } else {
            const int32_t qr0 = q_base + q_w_base + gid;
            const int32_t qr1 = qr0 + 8;
            if (qr0 < seq_q) {
                float* dst0 = dq_acc_head + static_cast<int64_t>(qr0) * 128;
#pragma unroll
                for (int32_t j = 0; j < kJTilesDq; ++j) {
                    int32_t c0 = d_w_base + j * 8 + tid * 2;
                    atomicAdd(&dst0[c0], dq_tile[j][0]);
                    atomicAdd(&dst0[c0 + 1], dq_tile[j][1]);
                }
            }
            if (qr1 < seq_q) {
                float* dst1 = dq_acc_head + static_cast<int64_t>(qr1) * 128;
#pragma unroll
                for (int32_t j = 0; j < kJTilesDq; ++j) {
                    int32_t c0 = d_w_base + j * 8 + tid * 2;
                    atomicAdd(&dst1[c0], dq_tile[j][2]);
                    atomicAdd(&dst1[c0 + 1], dq_tile[j][3]);
                }
            }
        }

        if constexpr (SEPARATE_DS) {
            if (has_next) {
                tsuki_cp_async_wait<0>();
                __syncthreads();
            }
        } else {
            if (has_next) {
                __syncthreads();
                tsuki_cp_async_bf16_tile_128_lhd_swizzled<32, THREADS>(do_head, row_stride, next_q_base, seq_q, sDO);
                tsuki_cp_async_commit();
                tsuki_cp_async_wait<0>();
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
        int32_t col0 = j * 8 + tid * 2;
        if (kv_row0 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row0) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][0], dk_acc[j][1]);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row0) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][0], dv_acc[j][1]);
        }
        if (kv_row1 < seq_kv) {
            *reinterpret_cast<uint32_t*>(&dk_head[static_cast<int64_t>(kv_row1) * rs_dk + col0]) =
                tsuki_pack_bf16x2_f32(dk_acc[j][2], dk_acc[j][3]);
            *reinterpret_cast<uint32_t*>(&dv_head[static_cast<int64_t>(kv_row1) * rs_dv + col0]) =
                tsuki_pack_bf16x2_f32(dv_acc[j][2], dv_acc[j][3]);
        }
    }
}

__global__ __launch_bounds__(128, 2) void k_flash_attn_bwd_dkvdq_b64q32_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    float* __restrict__ dq_accum,
    uint16_t* __restrict__ dk,
    uint16_t* __restrict__ dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    tsuki_fa2_bwd_dkvdq_q32_impl<64, 128, false>(
        q, k, v, d_out, lse, d_dot, dq_accum, dk, dv,
        n_heads, seq_q, seq_kv, scale, v_row_stride, dk_row_stride, dv_row_stride
    );
}

__global__ __launch_bounds__(256, 1) void k_flash_attn_bwd_dkvdq_b128q32_bf16_d128(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ d_out,
    const float* __restrict__ lse,
    const float* __restrict__ d_dot,
    float* __restrict__ dq_accum,
    uint16_t* __restrict__ dk,
    uint16_t* __restrict__ dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    tsuki_fa2_bwd_dkvdq_q32_impl<128, 256, true>(
        q, k, v, d_out, lse, d_dot, dq_accum, dk, dv,
        n_heads, seq_q, seq_kv, scale, v_row_stride, dk_row_stride, dv_row_stride
    );
}

// Convert head-major [n_heads, seq_q, 128] FP32 dq_accum to native [seq_q, n_heads, 128] BF16 (or strided)
// Grid: (ceil(seq_q / 4), n_heads), Block: 128 (4 warps x 1 row/warp, float4 load / uint2 store)
__global__ void k_fa_dq_hld_f32_to_lhd_bf16(
    const float* __restrict__ dq_accum_hld,
    uint16_t* __restrict__ dq_lhd,
    int32_t n_heads,
    int32_t seq_q,
    int64_t dq_row_stride
) {
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t q = static_cast<int32_t>(blockIdx.x) * 4 + warp;
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (q >= seq_q || h >= n_heads) return;

    const int64_t def_stride = static_cast<int64_t>(n_heads) * 128;
    const int64_t rs_dq = (dq_row_stride > 0) ? dq_row_stride : def_stride;
    const int64_t hld_base = (static_cast<int64_t>(h) * seq_q + q) * 128 + lane * 4;
    const int64_t lhd_base = static_cast<int64_t>(q) * rs_dq + static_cast<int64_t>(h) * 128 + lane * 4;
    const float4 f4 = *reinterpret_cast<const float4*>(&dq_accum_hld[hld_base]);
    *reinterpret_cast<uint2*>(&dq_lhd[lhd_base]) = make_uint2(
        tsuki_pack_bf16x2_f32(f4.x, f4.y),
        tsuki_pack_bf16x2_f32(f4.z, f4.w)
    );
}

extern "C" {

int32_t tsuki_gemm_strided_batched_bf16(
    int32_t m,
    int32_t n,
    int32_t k,
    const uint16_t* a,
    int32_t trans_a,
    int64_t stride_a,
    const uint16_t* b,
    int32_t trans_b,
    int64_t stride_b,
    uint16_t* c,
    int64_t stride_c,
    int32_t batch_count,
    float alpha,
    float beta
) {
    if (s_cublas == nullptr) {
        set_error_str("tsuki_gemm_strided_batched_bf16 called before tsuki_cuda_init");
        return -2;
    }
    if (m <= 0 || n <= 0 || k <= 0 || batch_count <= 0) {
        set_error_str("tsuki_gemm_strided_batched_bf16 requires positive m, n, k, batch_count");
        return -3;
    }
    cublasOperation_t op_a = (trans_a != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = (trans_b != 0) ? CUBLAS_OP_T : CUBLAS_OP_N;
    int32_t lda = (trans_a != 0) ? m : k;
    int32_t ldb = (trans_b != 0) ? k : n;
    int32_t ldc = n;

    cublasStatus_t st = cublasGemmStridedBatchedEx(
        s_cublas,
        op_b,
        op_a,
        n,
        m,
        k,
        &alpha,
        b,
        CUDA_R_16BF,
        ldb,
        static_cast<long long>(stride_b),
        a,
        CUDA_R_16BF,
        lda,
        static_cast<long long>(stride_a),
        &beta,
        c,
        CUDA_R_16BF,
        ldc,
        static_cast<long long>(stride_c),
        batch_count,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return check_cublas(st, "cublasGemmStridedBatchedEx(BF16)");
}

int32_t tsuki_silu_bf16(const uint16_t* x, uint16_t* out, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_silu_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(out),
        n
    );
    return check_kernel("k_silu_bf16");
}

int32_t tsuki_dit_patchify_bf16(
    const uint16_t* latent,
    uint16_t* patches,
    int32_t t_frames,
    int32_t h,
    int32_t w
) {
    if (t_frames <= 0 || h <= 0 || w <= 0 || (h & 1) != 0 || (w & 1) != 0) {
        set_error_str("tsuki_dit_patchify_bf16 requires positive t_frames and positive even h, w");
        return -3;
    }
    int64_t total = static_cast<int64_t>(t_frames) * (h >> 1) * (w >> 1) * 68;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_dit_patchify_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(latent),
        reinterpret_cast<__nv_bfloat16*>(patches),
        t_frames,
        h,
        w
    );
    return check_kernel("k_dit_patchify_bf16");
}

int32_t tsuki_dit_unpatchify_bf16(
    const uint16_t* tokens,
    uint16_t* out,
    int32_t t_frames,
    int32_t h,
    int32_t w
) {
    if (t_frames <= 0 || h <= 0 || w <= 0 || (h & 1) != 0 || (w & 1) != 0) {
        set_error_str("tsuki_dit_unpatchify_bf16 requires positive t_frames and positive even h, w");
        return -3;
    }
    int64_t total = static_cast<int64_t>(16) * t_frames * h * w;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_dit_unpatchify_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(tokens),
        reinterpret_cast<__nv_bfloat16*>(out),
        t_frames,
        h,
        w
    );
    return check_kernel("k_dit_unpatchify_bf16");
}

int32_t tsuki_layernorm_adaln_bf16(
    const uint16_t* x,
    const uint16_t* mod,
    uint16_t* out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    float eps
) {
    if (rows <= 0 || dim <= 0 || tokens_per_frame <= 0 || mod_stride < 2 * dim) {
        set_error_str("tsuki_layernorm_adaln_bf16 invalid dimensions");
        return -3;
    }
    const int threads = 256;
    if ((dim & 7) == 0 && dim <= 2048 && (mod_stride & 7) == 0
        && tsuki_is_aligned16(x) && tsuki_is_aligned16(mod) && tsuki_is_aligned16(out)) {
        k_layernorm_adaln_bf16_vec8<<<rows, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(mod),
            reinterpret_cast<__nv_bfloat16*>(out),
            rows,
            dim,
            tokens_per_frame,
            mod_stride,
            eps
        );
        return check_kernel("k_layernorm_adaln_bf16_vec8");
    }
    k_layernorm_adaln_bf16<<<rows, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(mod),
        reinterpret_cast<__nv_bfloat16*>(out),
        rows,
        dim,
        tokens_per_frame,
        mod_stride,
        eps
    );
    return check_kernel("k_layernorm_adaln_bf16");
}

int32_t tsuki_gated_residual_add_out_bf16(
    const uint16_t* x_in,
    const uint16_t* sub,
    const uint16_t* mod,
    uint16_t* x_out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    int32_t gate_offset
) {
    if (rows <= 0 || dim <= 0 || tokens_per_frame <= 0 || gate_offset + dim > mod_stride) {
        set_error_str("tsuki_gated_residual_add_out_bf16 invalid dimensions");
        return -3;
    }
    const int threads = 256;
    if ((dim & 7) == 0 && (mod_stride & 7) == 0 && (gate_offset & 7) == 0
        && tsuki_is_aligned16(x_in) && tsuki_is_aligned16(sub)
        && tsuki_is_aligned16(mod) && tsuki_is_aligned16(x_out)) {
        k_gated_residual_add_out_bf16_vec8<<<rows, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in),
            reinterpret_cast<const __nv_bfloat16*>(sub),
            reinterpret_cast<const __nv_bfloat16*>(mod),
            reinterpret_cast<__nv_bfloat16*>(x_out),
            rows,
            dim >> 3,
            tokens_per_frame,
            mod_stride >> 3,
            gate_offset >> 3
        );
        return check_kernel("k_gated_residual_add_out_bf16_vec8");
    }
    int64_t total = static_cast<int64_t>(rows) * dim;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_gated_residual_add_out_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in),
        reinterpret_cast<const __nv_bfloat16*>(sub),
        reinterpret_cast<const __nv_bfloat16*>(mod),
        reinterpret_cast<__nv_bfloat16*>(x_out),
        rows,
        dim,
        tokens_per_frame,
        mod_stride,
        gate_offset
    );
    return check_kernel("k_gated_residual_add_out_bf16");
}

int32_t tsuki_gated_residual_add_bf16(
    uint16_t* x,
    const uint16_t* sub,
    const uint16_t* mod,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    int32_t gate_offset
) {
    return tsuki_gated_residual_add_out_bf16(
        x, sub, mod, x, rows, dim, tokens_per_frame, mod_stride, gate_offset
    );
}

int32_t tsuki_gated_residual_add_layernorm_adaln_bf16(
    const uint16_t* x_in,
    const uint16_t* sub,
    const uint16_t* mod_gate,
    const uint16_t* mod_ln,
    uint16_t* x_out,
    uint16_t* norm_out,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_gate_stride,
    int32_t gate_offset,
    int32_t mod_ln_stride,
    float eps
) {
    if (rows <= 0 || dim <= 0 || tokens_per_frame <= 0
        || gate_offset + dim > mod_gate_stride || mod_ln_stride < 2 * dim) {
        set_error_str("tsuki_gated_residual_add_layernorm_adaln_bf16 invalid dimensions");
        return -3;
    }
    const int threads = 256;
    if ((dim & 7) == 0 && dim <= 2048
        && (mod_gate_stride & 7) == 0 && (gate_offset & 7) == 0 && (mod_ln_stride & 7) == 0
        && tsuki_is_aligned16(x_in) && tsuki_is_aligned16(sub)
        && tsuki_is_aligned16(mod_gate) && tsuki_is_aligned16(mod_ln)
        && tsuki_is_aligned16(x_out) && tsuki_is_aligned16(norm_out)) {
        k_gated_residual_add_layernorm_adaln_bf16_vec8<<<rows, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in),
            reinterpret_cast<const __nv_bfloat16*>(sub),
            reinterpret_cast<const __nv_bfloat16*>(mod_gate),
            reinterpret_cast<const __nv_bfloat16*>(mod_ln),
            reinterpret_cast<__nv_bfloat16*>(x_out),
            reinterpret_cast<__nv_bfloat16*>(norm_out),
            rows,
            dim,
            tokens_per_frame,
            mod_gate_stride,
            gate_offset,
            mod_ln_stride,
            eps
        );
        return check_kernel("k_gated_residual_add_layernorm_adaln_bf16_vec8");
    }
    k_gated_residual_add_layernorm_adaln_bf16_scalar<<<rows, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_in),
        reinterpret_cast<const __nv_bfloat16*>(sub),
        reinterpret_cast<const __nv_bfloat16*>(mod_gate),
        reinterpret_cast<const __nv_bfloat16*>(mod_ln),
        reinterpret_cast<__nv_bfloat16*>(x_out),
        reinterpret_cast<__nv_bfloat16*>(norm_out),
        rows,
        dim,
        tokens_per_frame,
        mod_gate_stride,
        gate_offset,
        mod_ln_stride,
        eps
    );
    return check_kernel("k_gated_residual_add_layernorm_adaln_bf16_scalar");
}

int32_t tsuki_dit_qk_norm_rope3d_lhd_bf16(
    const uint16_t* x_lhd,
    const uint16_t* norm_weight,
    const float* rope_cos,
    const float* rope_sin,
    uint16_t* out_lhd,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    if (!x_lhd || !norm_weight || !out_lhd) {
        set_error_str("tsuki_dit_qk_norm_rope3d_lhd_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_lhd_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_lhd_bf16 requires positive seq_len/n_heads and even head_dim <= 128");
        return -3;
    }
    if (head_dim == 128
        && tsuki_is_aligned4(x_lhd) && tsuki_is_aligned4(norm_weight) && tsuki_is_aligned4(out_lhd)
        && (rope_cos == nullptr || (tsuki_is_aligned8(rope_cos) && tsuki_is_aligned8(rope_sin)))) {
        k_dit_qk_norm_rope3d_lhd_bf16_hd128<<<static_cast<unsigned int>(seq_len), 256>>>(
            x_lhd, norm_weight, rope_cos, rope_sin, out_lhd, seq_len, n_heads, eps
        );
        return check_kernel("k_dit_qk_norm_rope3d_lhd_bf16_hd128");
    }
    dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(n_heads), 1);
    const int threads = 128;
    k_dit_qk_norm_rope3d_lhd_bf16<<<grid, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_lhd),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight),
        rope_cos,
        rope_sin,
        reinterpret_cast<__nv_bfloat16*>(out_lhd),
        seq_len,
        n_heads,
        head_dim,
        eps
    );
    return check_kernel("k_dit_qk_norm_rope3d_lhd_bf16");
}

int32_t tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16(
    const uint16_t* q_lhd,
    const uint16_t* q_norm_weight,
    uint16_t* q_out_lhd,
    const uint16_t* k_lhd,
    const uint16_t* k_norm_weight,
    uint16_t* k_out_lhd,
    const float* rope_cos,
    const float* rope_sin,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps,
    int64_t in_row_stride,
    int64_t out_row_stride
) {
    if (!q_lhd || !q_norm_weight || !q_out_lhd || !k_lhd || !k_norm_weight || !k_out_lhd) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim != 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16 requires positive seq_len/n_heads and head_dim == 128");
        return -3;
    }
    if ((in_row_stride > 0 && ((in_row_stride & 1) != 0 || in_row_stride < static_cast<int64_t>(n_heads) * 128))
        || (out_row_stride > 0 && ((out_row_stride & 1) != 0 || out_row_stride < static_cast<int64_t>(n_heads) * 128))) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16 invalid row stride");
        return -3;
    }
    if (!tsuki_is_aligned4(q_lhd) || !tsuki_is_aligned4(q_norm_weight) || !tsuki_is_aligned4(q_out_lhd)
        || !tsuki_is_aligned4(k_lhd) || !tsuki_is_aligned4(k_norm_weight) || !tsuki_is_aligned4(k_out_lhd)
        || (rope_cos != nullptr && (!tsuki_is_aligned8(rope_cos) || !tsuki_is_aligned8(rope_sin)))) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_strided_bf16 requires 4B aligned bf16 and 8B aligned rope pointers");
        return -3;
    }
    k_dit_qk_norm_rope3d_qk_lhd_bf16_hd128<<<static_cast<unsigned int>(seq_len), 256>>>(
        q_lhd, q_norm_weight, q_out_lhd, k_lhd, k_norm_weight, k_out_lhd,
        rope_cos, rope_sin, seq_len, n_heads, eps, in_row_stride, out_row_stride
    );
    return check_kernel("k_dit_qk_norm_rope3d_qk_lhd_bf16_hd128");
}

int32_t tsuki_dit_qk_norm_rope3d_qk_lhd_bf16(
    const uint16_t* q_lhd,
    const uint16_t* q_norm_weight,
    uint16_t* q_out_lhd,
    const uint16_t* k_lhd,
    const uint16_t* k_norm_weight,
    uint16_t* k_out_lhd,
    const float* rope_cos,
    const float* rope_sin,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    if (!q_lhd || !q_norm_weight || !q_out_lhd || !k_lhd || !k_norm_weight || !k_out_lhd) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bf16 requires positive seq_len/n_heads and even head_dim <= 128");
        return -3;
    }
    if (head_dim == 128
        && tsuki_is_aligned4(q_lhd) && tsuki_is_aligned4(q_norm_weight) && tsuki_is_aligned4(q_out_lhd)
        && tsuki_is_aligned4(k_lhd) && tsuki_is_aligned4(k_norm_weight) && tsuki_is_aligned4(k_out_lhd)
        && (rope_cos == nullptr || (tsuki_is_aligned8(rope_cos) && tsuki_is_aligned8(rope_sin)))) {
        k_dit_qk_norm_rope3d_qk_lhd_bf16_hd128<<<static_cast<unsigned int>(seq_len), 256>>>(
            q_lhd, q_norm_weight, q_out_lhd, k_lhd, k_norm_weight, k_out_lhd,
            rope_cos, rope_sin, seq_len, n_heads, eps, 0, 0
        );
        return check_kernel("k_dit_qk_norm_rope3d_qk_lhd_bf16_hd128");
    }
    int32_t rc = tsuki_dit_qk_norm_rope3d_lhd_bf16(
        q_lhd, q_norm_weight, rope_cos, rope_sin, q_out_lhd, seq_len, n_heads, head_dim, eps
    );
    if (rc != 0) return rc;
    return tsuki_dit_qk_norm_rope3d_lhd_bf16(
        k_lhd, k_norm_weight, rope_cos, rope_sin, k_out_lhd, seq_len, n_heads, head_dim, eps
    );
}

int32_t tsuki_dit_qk_norm_rope3d_transpose_bf16(
    const uint16_t* x_lhd,
    const uint16_t* norm_weight,
    const float* rope_cos,
    const float* rope_sin,
    uint16_t* out_hld,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    if (!x_lhd || !norm_weight || !out_hld) {
        set_error_str("tsuki_dit_qk_norm_rope3d_transpose_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_transpose_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_transpose_bf16 requires positive seq_len/n_heads and even head_dim <= 128");
        return -3;
    }
    dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(n_heads), 1);
    const int threads = 128;
    k_dit_qk_norm_rope3d_transpose_bf16<<<grid, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_lhd),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight),
        rope_cos,
        rope_sin,
        reinterpret_cast<__nv_bfloat16*>(out_hld),
        seq_len,
        n_heads,
        head_dim,
        eps
    );
    return check_kernel("k_dit_qk_norm_rope3d_transpose_bf16");
}

int32_t tsuki_transpose_lhd_to_hld_bf16(
    const uint16_t* src,
    uint16_t* dst,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim
) {
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0) {
        set_error_str("tsuki_transpose_lhd_to_hld_bf16 requires positive dims");
        return -3;
    }
    int64_t total = static_cast<int64_t>(seq_len) * n_heads * head_dim;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_transpose_lhd_to_hld_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<__nv_bfloat16*>(dst),
        seq_len,
        n_heads,
        head_dim
    );
    return check_kernel("k_transpose_lhd_to_hld_bf16");
}

int32_t tsuki_transpose_hld_to_lhd_bf16(
    const uint16_t* src,
    uint16_t* dst,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim
) {
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0) {
        set_error_str("tsuki_transpose_hld_to_lhd_bf16 requires positive dims");
        return -3;
    }
    int64_t total = static_cast<int64_t>(seq_len) * n_heads * head_dim;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_transpose_hld_to_lhd_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<__nv_bfloat16*>(dst),
        seq_len,
        n_heads,
        head_dim
    );
    return check_kernel("k_transpose_hld_to_lhd_bf16");
}

// ---------- M3.1 Training / Backward & FP32 C-ABI Wrappers ----------

int32_t tsuki_gemm_f32(
    const float* a,
    const float* b,
    float* c,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t trans_a,
    int32_t trans_b,
    float alpha,
    float beta
) {
    if (!s_cublas) {
        set_error_str("tsuki_gemm_f32 called before tsuki_cuda_init");
        return -2;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        set_error_str("tsuki_gemm_f32 requires positive m, n, k");
        return -3;
    }
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = trans_a ? m : k;
    int ldb = trans_b ? k : n;
    int ldc = n;

    cublasStatus_t st = cublasGemmEx(
        s_cublas,
        op_b,
        op_a,
        n,
        m,
        k,
        &alpha,
        b, CUDA_R_32F, ldb,
        a, CUDA_R_32F, lda,
        &beta,
        c, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F_PEDANTIC,
        CUBLAS_GEMM_DEFAULT
    );
    return check_cublas(st, "cublasGemmEx(F32)");
}

int32_t tsuki_gemm_bf16_f32out(
    const uint16_t* a,
    const uint16_t* b,
    float* c,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t trans_a,
    int32_t trans_b,
    float alpha,
    float beta
) {
    if (!s_cublas) {
        set_error_str("tsuki_gemm_bf16_f32out called before tsuki_cuda_init");
        return -2;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        set_error_str("tsuki_gemm_bf16_f32out requires positive m, n, k");
        return -3;
    }
    int32_t a_ld = (trans_a != 0) ? m : k;
    int32_t b_ld = (trans_b != 0) ? k : n;
    return tsuki_lt_gemm_bf16_impl(m, n, k, a, a_ld, trans_a, b, b_ld, trans_b, c, n, true, alpha, beta);
}

int32_t tsuki_gemm_bf16_f32out_strided(
    const uint16_t* a,
    int32_t a_ld,
    const uint16_t* b,
    int32_t b_ld,
    float* c,
    int32_t c_ld,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t trans_a,
    int32_t trans_b,
    float alpha,
    float beta
) {
    if (!s_cublas) {
        set_error_str("tsuki_gemm_bf16_f32out_strided called before tsuki_cuda_init");
        return -2;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        set_error_str("tsuki_gemm_bf16_f32out_strided requires positive m, n, k");
        return -3;
    }
    return tsuki_lt_gemm_bf16_impl(m, n, k, a, a_ld, trans_a, b, b_ld, trans_b, c, c_ld, true, alpha, beta);
}

int32_t tsuki_gemm_strided_batched_bf16_f32out(
    const uint16_t* a,
    const uint16_t* b,
    float* c,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t trans_a,
    int32_t trans_b,
    int64_t stride_a,
    int64_t stride_b,
    int64_t stride_c,
    int32_t batch_count,
    float alpha,
    float beta
) {
    if (!s_cublas) {
        set_error_str("tsuki_gemm_strided_batched_bf16_f32out called before tsuki_cuda_init");
        return -2;
    }
    if (m <= 0 || n <= 0 || k <= 0 || batch_count <= 0) {
        set_error_str("tsuki_gemm_strided_batched_bf16_f32out requires positive m, n, k, batch_count");
        return -3;
    }
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    int lda = trans_a ? m : k;
    int ldb = trans_b ? k : n;
    int ldc = n;

    cublasStatus_t st = cublasGemmStridedBatchedEx(
        s_cublas,
        op_b,
        op_a,
        n,
        m,
        k,
        &alpha,
        b, CUDA_R_16BF, ldb, static_cast<long long>(stride_b),
        a, CUDA_R_16BF, lda, static_cast<long long>(stride_a),
        &beta,
        c, CUDA_R_32F, ldc, static_cast<long long>(stride_c),
        batch_count,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return check_cublas(st, "cublasGemmStridedBatchedEx(BF16->F32)");
}

int32_t tsuki_add_f32_to_bf16(const float* src, uint16_t* dst, float scale, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_add_f32_to_bf16<<<blocks, threads>>>(src, reinterpret_cast<__nv_bfloat16*>(dst), scale, n);
    return check_kernel("k_add_f32_to_bf16");
}

int32_t tsuki_scale_f32(float* buf, float scale, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_scale_f32<<<blocks, threads>>>(buf, scale, n);
    return check_kernel("k_scale_f32");
}

int32_t tsuki_add_split_f32_2way(const float* src, float* dst0, float* dst1, int64_t n_each) {
    if (n_each <= 0) return 0;
    if (!src || !dst0 || !dst1) {
        set_error_str("tsuki_add_split_f32_2way null pointer");
        return -3;
    }
    const int threads = 256;
    if ((n_each & 3) == 0 && tsuki_is_aligned16(src) && tsuki_is_aligned16(dst0) && tsuki_is_aligned16(dst1)) {
        int64_t n4 = n_each >> 2;
        int64_t raw_blocks = (n4 + threads - 1) / threads;
        int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
        k_add_split_f32_2way_vec4<<<blocks, threads>>>(src, dst0, dst1, n4);
        return check_kernel("k_add_split_f32_2way_vec4");
    }
    int64_t raw_blocks = (n_each + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_add_split_f32_2way<<<blocks, threads>>>(src, dst0, dst1, n_each);
    return check_kernel("k_add_split_f32_2way");
}

int32_t tsuki_add_split_f32_3way(const float* src, float* dst0, float* dst1, float* dst2, int64_t n_each) {
    if (n_each <= 0) return 0;
    if (!src || !dst0 || !dst1 || !dst2) {
        set_error_str("tsuki_add_split_f32_3way null pointer");
        return -3;
    }
    const int threads = 256;
    if ((n_each & 3) == 0 && tsuki_is_aligned16(src) && tsuki_is_aligned16(dst0)
        && tsuki_is_aligned16(dst1) && tsuki_is_aligned16(dst2)) {
        int64_t n4 = n_each >> 2;
        int64_t raw_blocks = (n4 + threads - 1) / threads;
        int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
        k_add_split_f32_3way_vec4<<<blocks, threads>>>(src, dst0, dst1, dst2, n4);
        return check_kernel("k_add_split_f32_3way_vec4");
    }
    int64_t raw_blocks = (n_each + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_add_split_f32_3way<<<blocks, threads>>>(src, dst0, dst1, dst2, n_each);
    return check_kernel("k_add_split_f32_3way");
}

int32_t tsuki_mse_loss_bwd_bf16(
    const uint16_t* pred,
    const float* target,
    uint16_t* grad_pred,
    float* partial_buf,
    int32_t partial_cap,
    float* loss_out,
    int64_t n
) {
    if (n <= 0 || partial_buf == nullptr || loss_out == nullptr) {
        set_error_str("tsuki_mse_loss_bwd_bf16 requires positive n and valid buffers");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 1024 ? 1024 : raw_blocks);
    if (partial_cap < blocks) {
        set_error_str("tsuki_mse_loss_bwd_bf16 partial_cap < blocks");
        return -3;
    }
    k_mse_loss_bwd_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(pred),
        target,
        reinterpret_cast<__nv_bfloat16*>(grad_pred),
        partial_buf,
        n
    );
    int32_t rc = check_kernel("k_mse_loss_bwd_bf16");
    if (rc != 0) return rc;
    k_mse_finalize_f32<<<1, 256>>>(
        partial_buf,
        blocks,
        1.0 / static_cast<double>(n),
        loss_out
    );
    return check_kernel("k_mse_finalize_f32");
}

int32_t tsuki_dit_unpatchify_bwd_bf16(
    const uint16_t* d_out,
    uint16_t* d_tokens,
    int32_t t_frames,
    int32_t h,
    int32_t w
) {
    if (t_frames <= 0 || h <= 0 || w <= 0 || (h & 1) != 0 || (w & 1) != 0) {
        set_error_str("tsuki_dit_unpatchify_bwd_bf16 requires positive dims and even h/w");
        return -3;
    }
    int64_t total = static_cast<int64_t>(16) * t_frames * h * w;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_dit_unpatchify_bwd_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_out),
        reinterpret_cast<__nv_bfloat16*>(d_tokens),
        t_frames,
        h,
        w
    );
    return check_kernel("k_dit_unpatchify_bwd_bf16");
}

int32_t tsuki_layernorm_adaln_bwd_bf16(
    const uint16_t* d_out,
    const uint16_t* x,
    const uint16_t* mod,
    uint16_t* d_x,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    float eps,
    int32_t accum
) {
    if (rows <= 0 || dim <= 0 || tokens_per_frame <= 0 || mod_stride < 2 * dim) {
        set_error_str("tsuki_layernorm_adaln_bwd_bf16 invalid dims");
        return -3;
    }
    const int threads = 256;
    if ((dim & 7) == 0 && dim <= 2048 && (mod_stride & 7) == 0
        && tsuki_is_aligned16(d_out) && tsuki_is_aligned16(x)
        && tsuki_is_aligned16(mod) && tsuki_is_aligned16(d_x)) {
        k_layernorm_adaln_bwd_bf16_vec8<<<rows, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_out),
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(mod),
            reinterpret_cast<__nv_bfloat16*>(d_x),
            rows,
            dim,
            tokens_per_frame,
            mod_stride,
            eps,
            accum
        );
        return check_kernel("k_layernorm_adaln_bwd_bf16_vec8");
    }
    k_layernorm_adaln_bwd_bf16<<<rows, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_out),
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(mod),
        reinterpret_cast<__nv_bfloat16*>(d_x),
        rows,
        dim,
        tokens_per_frame,
        mod_stride,
        eps,
        accum
    );
    return check_kernel("k_layernorm_adaln_bwd_bf16");
}

int32_t tsuki_layernorm_adaln_bwd_gated_mul_bf16(
    const uint16_t* d_out,
    const uint16_t* x,
    const uint16_t* mod_ln,
    const uint16_t* mod_gate,
    uint16_t* d_x,
    uint16_t* d_sub_next,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_ln_stride,
    int32_t mod_gate_stride,
    int32_t gate_offset,
    float eps,
    int32_t accum
) {
    if (rows <= 0 || dim <= 0 || tokens_per_frame <= 0
        || mod_ln_stride < 2 * dim || gate_offset < 0 || gate_offset + dim > mod_gate_stride) {
        set_error_str("tsuki_layernorm_adaln_bwd_gated_mul_bf16 invalid dims");
        return -3;
    }
    const int threads = 256;
    if ((dim & 7) == 0 && dim <= 2048
        && (mod_ln_stride & 7) == 0 && (mod_gate_stride & 7) == 0 && (gate_offset & 7) == 0
        && tsuki_is_aligned16(d_out) && tsuki_is_aligned16(x)
        && tsuki_is_aligned16(mod_ln) && tsuki_is_aligned16(mod_gate)
        && tsuki_is_aligned16(d_x) && tsuki_is_aligned16(d_sub_next)) {
        k_layernorm_adaln_bwd_gated_mul_bf16_vec8<<<rows, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_out),
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<const __nv_bfloat16*>(mod_ln),
            reinterpret_cast<const __nv_bfloat16*>(mod_gate),
            reinterpret_cast<__nv_bfloat16*>(d_x),
            reinterpret_cast<__nv_bfloat16*>(d_sub_next),
            rows,
            dim,
            tokens_per_frame,
            mod_ln_stride,
            mod_gate_stride,
            gate_offset,
            eps,
            accum
        );
        return check_kernel("k_layernorm_adaln_bwd_gated_mul_bf16_vec8");
    }
    k_layernorm_adaln_bwd_gated_mul_bf16_scalar<<<rows, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_out),
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<const __nv_bfloat16*>(mod_ln),
        reinterpret_cast<const __nv_bfloat16*>(mod_gate),
        reinterpret_cast<__nv_bfloat16*>(d_x),
        reinterpret_cast<__nv_bfloat16*>(d_sub_next),
        rows,
        dim,
        tokens_per_frame,
        mod_ln_stride,
        mod_gate_stride,
        gate_offset,
        eps,
        accum
    );
    return check_kernel("k_layernorm_adaln_bwd_gated_mul_bf16_scalar");
}

int32_t tsuki_gated_mul_bf16(
    const uint16_t* dx,
    const uint16_t* mod,
    uint16_t* d_sub,
    int32_t rows,
    int32_t dim,
    int32_t tokens_per_frame,
    int32_t mod_stride,
    int32_t gate_offset
) {
    if (rows <= 0 || dim <= 0 || tokens_per_frame <= 0 || gate_offset + dim > mod_stride) {
        set_error_str("tsuki_gated_mul_bf16 invalid dims");
        return -3;
    }
    const int threads = 256;
    if ((dim & 7) == 0 && (mod_stride & 7) == 0 && (gate_offset & 7) == 0
        && tsuki_is_aligned16(dx) && tsuki_is_aligned16(mod) && tsuki_is_aligned16(d_sub)) {
        k_gated_mul_bf16_vec8<<<rows, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(dx),
            reinterpret_cast<const __nv_bfloat16*>(mod),
            reinterpret_cast<__nv_bfloat16*>(d_sub),
            rows,
            dim >> 3,
            tokens_per_frame,
            mod_stride >> 3,
            gate_offset >> 3
        );
        return check_kernel("k_gated_mul_bf16_vec8");
    }
    int64_t total = static_cast<int64_t>(rows) * dim;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_gated_mul_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(dx),
        reinterpret_cast<const __nv_bfloat16*>(mod),
        reinterpret_cast<__nv_bfloat16*>(d_sub),
        rows,
        dim,
        tokens_per_frame,
        mod_stride,
        gate_offset
    );
    return check_kernel("k_gated_mul_bf16");
}

int32_t tsuki_gelu_bwd_bf16(const uint16_t* d_out, const uint16_t* x, uint16_t* d_x, int64_t n) {
    if (n <= 0) return 0;
    const int threads = 256;
    if ((n & 7) == 0 && tsuki_is_aligned16(d_out) && tsuki_is_aligned16(x) && tsuki_is_aligned16(d_x)) {
        int64_t n8 = n >> 3;
        int64_t raw_blocks = (n8 + threads - 1) / threads;
        int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
        k_gelu_bwd_bf16_vec8<<<blocks, threads>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_out),
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_bfloat16*>(d_x),
            n8
        );
        return check_kernel("k_gelu_bwd_bf16_vec8");
    }
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_gelu_bwd_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_out),
        reinterpret_cast<const __nv_bfloat16*>(x),
        reinterpret_cast<__nv_bfloat16*>(d_x),
        n
    );
    return check_kernel("k_gelu_bwd_bf16");
}

int32_t tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16(
    const uint16_t* d_out_lhd,
    const uint16_t* x_lhd,
    const uint16_t* norm_weight,
    const float* rope_cos,
    const float* rope_sin,
    uint16_t* d_x_lhd,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    if (!d_out_lhd || !x_lhd || !norm_weight || !d_x_lhd) {
        set_error_str("tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16 requires positive seq_len/n_heads and even head_dim <= 128");
        return -3;
    }
    if (head_dim == 128
        && tsuki_is_aligned4(d_out_lhd) && tsuki_is_aligned4(x_lhd)
        && tsuki_is_aligned4(norm_weight) && tsuki_is_aligned4(d_x_lhd)
        && (rope_cos == nullptr || (tsuki_is_aligned8(rope_cos) && tsuki_is_aligned8(rope_sin)))) {
        k_dit_qk_norm_rope3d_lhd_bwd_bf16_hd128<<<static_cast<unsigned int>(seq_len), 256>>>(
            d_out_lhd, x_lhd, norm_weight, rope_cos, rope_sin, d_x_lhd, seq_len, n_heads, eps
        );
        return check_kernel("k_dit_qk_norm_rope3d_lhd_bwd_bf16_hd128");
    }
    dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(n_heads), 1);
    const int threads = 128;
    k_dit_qk_norm_rope3d_lhd_bwd_bf16<<<grid, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_out_lhd),
        reinterpret_cast<const __nv_bfloat16*>(x_lhd),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight),
        rope_cos,
        rope_sin,
        reinterpret_cast<__nv_bfloat16*>(d_x_lhd),
        seq_len,
        n_heads,
        head_dim,
        eps
    );
    return check_kernel("k_dit_qk_norm_rope3d_lhd_bwd_bf16");
}

int32_t tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16(
    const uint16_t* d_out_q_lhd,
    const uint16_t* x_q_lhd,
    const uint16_t* q_norm_weight,
    uint16_t* d_x_q_lhd,
    const uint16_t* d_out_k_lhd,
    const uint16_t* x_k_lhd,
    const uint16_t* k_norm_weight,
    uint16_t* d_x_k_lhd,
    const float* rope_cos,
    const float* rope_sin,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps,
    int64_t dout_row_stride,
    int64_t x_row_stride,
    int64_t dx_row_stride
) {
    if (!d_out_q_lhd || !x_q_lhd || !q_norm_weight || !d_x_q_lhd
        || !d_out_k_lhd || !x_k_lhd || !k_norm_weight || !d_x_k_lhd) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim != 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16 requires positive seq_len/n_heads and head_dim == 128");
        return -3;
    }
    const int64_t min_stride = static_cast<int64_t>(n_heads) * 128;
    if ((dout_row_stride > 0 && ((dout_row_stride & 1) != 0 || dout_row_stride < min_stride))
        || (x_row_stride > 0 && ((x_row_stride & 1) != 0 || x_row_stride < min_stride))
        || (dx_row_stride > 0 && ((dx_row_stride & 1) != 0 || dx_row_stride < min_stride))) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16 invalid row stride");
        return -3;
    }
    if (!tsuki_is_aligned4(d_out_q_lhd) || !tsuki_is_aligned4(x_q_lhd)
        || !tsuki_is_aligned4(q_norm_weight) || !tsuki_is_aligned4(d_x_q_lhd)
        || !tsuki_is_aligned4(d_out_k_lhd) || !tsuki_is_aligned4(x_k_lhd)
        || !tsuki_is_aligned4(k_norm_weight) || !tsuki_is_aligned4(d_x_k_lhd)
        || (rope_cos != nullptr && (!tsuki_is_aligned8(rope_cos) || !tsuki_is_aligned8(rope_sin)))) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_strided_bf16 requires 4B aligned bf16 and 8B aligned rope pointers");
        return -3;
    }
    k_dit_qk_norm_rope3d_qk_lhd_bwd_bf16_hd128<<<static_cast<unsigned int>(seq_len), 256>>>(
        d_out_q_lhd, x_q_lhd, q_norm_weight, d_x_q_lhd,
        d_out_k_lhd, x_k_lhd, k_norm_weight, d_x_k_lhd,
        rope_cos, rope_sin, seq_len, n_heads, eps,
        dout_row_stride, x_row_stride, dx_row_stride
    );
    return check_kernel("k_dit_qk_norm_rope3d_qk_lhd_bwd_bf16_hd128");
}

int32_t tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_bf16(
    const uint16_t* d_out_q_lhd,
    const uint16_t* x_q_lhd,
    const uint16_t* q_norm_weight,
    uint16_t* d_x_q_lhd,
    const uint16_t* d_out_k_lhd,
    const uint16_t* x_k_lhd,
    const uint16_t* k_norm_weight,
    uint16_t* d_x_k_lhd,
    const float* rope_cos,
    const float* rope_sin,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    if (!d_out_q_lhd || !x_q_lhd || !q_norm_weight || !d_x_q_lhd
        || !d_out_k_lhd || !x_k_lhd || !k_norm_weight || !d_x_k_lhd) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_qk_lhd_bwd_bf16 requires positive seq_len/n_heads and even head_dim <= 128");
        return -3;
    }
    if (head_dim == 128
        && tsuki_is_aligned4(d_out_q_lhd) && tsuki_is_aligned4(x_q_lhd)
        && tsuki_is_aligned4(q_norm_weight) && tsuki_is_aligned4(d_x_q_lhd)
        && tsuki_is_aligned4(d_out_k_lhd) && tsuki_is_aligned4(x_k_lhd)
        && tsuki_is_aligned4(k_norm_weight) && tsuki_is_aligned4(d_x_k_lhd)
        && (rope_cos == nullptr || (tsuki_is_aligned8(rope_cos) && tsuki_is_aligned8(rope_sin)))) {
        k_dit_qk_norm_rope3d_qk_lhd_bwd_bf16_hd128<<<static_cast<unsigned int>(seq_len), 256>>>(
            d_out_q_lhd, x_q_lhd, q_norm_weight, d_x_q_lhd,
            d_out_k_lhd, x_k_lhd, k_norm_weight, d_x_k_lhd,
            rope_cos, rope_sin, seq_len, n_heads, eps, 0, 0, 0
        );
        return check_kernel("k_dit_qk_norm_rope3d_qk_lhd_bwd_bf16_hd128");
    }
    int32_t rc = tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16(
        d_out_q_lhd, x_q_lhd, q_norm_weight, rope_cos, rope_sin, d_x_q_lhd, seq_len, n_heads, head_dim, eps
    );
    if (rc != 0) return rc;
    return tsuki_dit_qk_norm_rope3d_lhd_bwd_bf16(
        d_out_k_lhd, x_k_lhd, k_norm_weight, rope_cos, rope_sin, d_x_k_lhd, seq_len, n_heads, head_dim, eps
    );
}

int32_t tsuki_dit_qk_norm_rope3d_transpose_bwd_bf16(
    const uint16_t* d_out_hld,
    const uint16_t* x_lhd,
    const uint16_t* norm_weight,
    const float* rope_cos,
    const float* rope_sin,
    uint16_t* d_x_lhd,
    int32_t seq_len,
    int32_t n_heads,
    int32_t head_dim,
    float eps
) {
    if (!d_out_hld || !x_lhd || !norm_weight || !d_x_lhd) {
        set_error_str("tsuki_dit_qk_norm_rope3d_transpose_bwd_bf16 null pointer");
        return -3;
    }
    if ((rope_cos == nullptr) != (rope_sin == nullptr)) {
        set_error_str("tsuki_dit_qk_norm_rope3d_transpose_bwd_bf16 rope_cos and rope_sin must both be null or both non-null");
        return -3;
    }
    if (seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 128) {
        set_error_str("tsuki_dit_qk_norm_rope3d_transpose_bwd_bf16 requires positive seq_len/n_heads and even head_dim <= 128");
        return -3;
    }
    dim3 grid(static_cast<unsigned int>(seq_len), static_cast<unsigned int>(n_heads), 1);
    const int threads = 128;
    k_dit_qk_norm_rope3d_transpose_bwd_bf16<<<grid, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_out_hld),
        reinterpret_cast<const __nv_bfloat16*>(x_lhd),
        reinterpret_cast<const __nv_bfloat16*>(norm_weight),
        rope_cos,
        rope_sin,
        reinterpret_cast<__nv_bfloat16*>(d_x_lhd),
        seq_len,
        n_heads,
        head_dim,
        eps
    );
    return check_kernel("k_dit_qk_norm_rope3d_transpose_bwd_bf16");
}

int32_t tsuki_sdpa_bwd_row_dot_bf16(
    const uint16_t* out_hld,
    const uint16_t* d_out_hld,
    float* d_dot_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t q_offset,
    int32_t q_rows,
    int32_t head_dim
) {
    if (n_heads <= 0 || seq_q <= 0 || q_rows <= 0 || q_offset < 0 || q_offset + q_rows > seq_q || head_dim <= 0 || head_dim > 128) {
        set_error_str("tsuki_sdpa_bwd_row_dot_bf16 invalid dims");
        return -3;
    }
    dim3 grid(static_cast<unsigned int>(q_rows), static_cast<unsigned int>(n_heads), 1);
    const int threads = 128;
    k_sdpa_bwd_row_dot_bf16<<<grid, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(out_hld),
        reinterpret_cast<const __nv_bfloat16*>(d_out_hld),
        d_dot_out,
        n_heads,
        seq_q,
        q_offset,
        q_rows,
        head_dim
    );
    return check_kernel("k_sdpa_bwd_row_dot_bf16");
}

int32_t tsuki_sdpa_bwd_ds_bf16(
    const uint16_t* p_bf16,
    const float* dp_f32,
    const float* d_dot_f32,
    uint16_t* ds_bf16,
    int32_t n_heads,
    int32_t q_rows,
    int32_t k_len,
    float scale
) {
    if (n_heads <= 0 || q_rows <= 0 || k_len <= 0) {
        set_error_str("tsuki_sdpa_bwd_ds_bf16 invalid dims");
        return -3;
    }
    int64_t total = static_cast<int64_t>(n_heads) * q_rows * k_len;
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    k_sdpa_bwd_ds_bf16<<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(p_bf16),
        dp_f32,
        d_dot_f32,
        reinterpret_cast<__nv_bfloat16*>(ds_bf16),
        n_heads,
        q_rows,
        k_len,
        scale
    );
    return check_kernel("k_sdpa_bwd_ds_bf16");
}

int32_t tsuki_sum_sq_f32_partial(
    const float* x,
    float* partial_out,
    int64_t n,
    int32_t partial_cap,
    int32_t* out_blocks
) {
    if (out_blocks == nullptr || partial_cap <= 0) {
        set_error_str("tsuki_sum_sq_f32_partial invalid partial_cap/out_blocks");
        return -3;
    }
    if (n <= 0) {
        *out_blocks = 0;
        return 0;
    }
    if (x == nullptr || partial_out == nullptr) {
        set_error_str("tsuki_sum_sq_f32_partial null pointer");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int32_t cap = partial_cap > 1024 ? 1024 : partial_cap;
    int32_t blocks = (raw_blocks > cap) ? cap : static_cast<int32_t>(raw_blocks);
    if (blocks < 1) blocks = 1;
    k_sum_sq_f32_partial<<<blocks, threads>>>(x, partial_out, n);
    int32_t rc = check_kernel("k_sum_sq_f32_partial");
    if (rc != 0) return rc;
    *out_blocks = blocks;
    return 0;
}

int32_t tsuki_gather_rows_bf16_to_f32(
    const uint16_t* src,
    float* dst,
    int64_t n_src_rows,
    int64_t n_dst_rows,
    int64_t cols
) {
    if (n_src_rows < 0 || n_dst_rows < 0 || cols < 0 || n_dst_rows > n_src_rows) {
        set_error_str("tsuki_gather_rows_bf16_to_f32 invalid row/col bounds");
        return -3;
    }
    if (n_dst_rows == 0 || cols == 0) {
        return 0;
    }
    if (src == nullptr || dst == nullptr) {
        set_error_str("tsuki_gather_rows_bf16_to_f32 null pointer");
        return -3;
    }
    if (n_dst_rows > (INT64_MAX / cols)) {
        set_error_str("tsuki_gather_rows_bf16_to_f32 element count overflow");
        return -3;
    }
    int64_t total = n_dst_rows * cols;
    const int64_t threads = 256;
    int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 0x7FFFFFFFLL) {
        set_error_str("tsuki_gather_rows_bf16_to_f32 gridDim overflow");
        return -3;
    }
    k_gather_rows_bf16_to_f32<<<static_cast<int32_t>(blocks), static_cast<int32_t>(threads)>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        dst,
        n_src_rows,
        n_dst_rows,
        cols
    );
    return check_kernel("k_gather_rows_bf16_to_f32");
}

int32_t tsuki_fill_gaussian_sketch_f32(
    float* out,
    int64_t n,
    uint64_t seed,
    float scale
) {
    if (n < 0) {
        set_error_str("tsuki_fill_gaussian_sketch_f32 negative count");
        return -3;
    }
    if (n == 0) {
        return 0;
    }
    if (out == nullptr) {
        set_error_str("tsuki_fill_gaussian_sketch_f32 null pointer");
        return -3;
    }
    int64_t pairs = (n + 1) >> 1;
    const int threads = 256;
    int64_t raw_blocks = (pairs + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_fill_gaussian_sketch_f32<<<blocks, threads>>>(out, n, seed, scale);
    return check_kernel("k_fill_gaussian_sketch_f32");
}

int32_t tsuki_adamw_step_f32(
    float* w,
    const float* g,
    float* m,
    float* v,
    int64_t n,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double bc1,
    double bc2
) {
    if (n < 0) {
        set_error_str("tsuki_adamw_step_f32 negative count");
        return -3;
    }
    if (n == 0) {
        return 0;
    }
    if (!w || !g || !m || !v) {
        set_error_str("tsuki_adamw_step_f32 null pointer");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_adamw_step_f32<<<blocks, threads>>>(w, g, m, v, n, lr, beta1, beta2, eps, wd, bc1, bc2);
    return check_kernel("k_adamw_step_f32");
}

int32_t tsuki_adamw_step_fused_f32(
    float* w,
    uint16_t* w_bf16,
    const float* g,
    float* m,
    float* v,
    int64_t n,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double bc1,
    double bc2,
    float grad_clip_scale
) {
    if (n < 0) {
        set_error_str("tsuki_adamw_step_fused_f32 negative count");
        return -3;
    }
    if (n == 0) {
        return 0;
    }
    if (!w || !g || !m || !v) {
        set_error_str("tsuki_adamw_step_fused_f32 null pointer");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_adamw_step_fused_f32<<<blocks, threads>>>(
        w, w_bf16, g, m, v, n, lr, beta1, beta2, eps, wd, bc1, bc2, grad_clip_scale
    );
    return check_kernel("k_adamw_step_fused_f32");
}

int32_t tsuki_muon_momentum_f32(
    const float* g,
    float* mom,
    float* u_out,
    int64_t n,
    double momentum,
    int32_t nesterov
) {
    if (n < 0) {
        set_error_str("tsuki_muon_momentum_f32 negative count");
        return -3;
    }
    if (n == 0) {
        return 0;
    }
    if (!g || !mom || !u_out) {
        set_error_str("tsuki_muon_momentum_f32 null pointer");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_muon_momentum_f32<<<blocks, threads>>>(g, mom, u_out, n, momentum, nesterov);
    return check_kernel("k_muon_momentum_f32");
}

int32_t tsuki_normuon_mean_sq_f32(
    const float* u,
    float* v_mean,
    int32_t rows,
    int32_t cols,
    int32_t use_row
) {
    if (rows < 0 || cols < 0) {
        set_error_str("tsuki_normuon_mean_sq_f32 negative dim");
        return -3;
    }
    int64_t len = static_cast<int64_t>(use_row ? rows : cols);
    if (len == 0 || rows == 0 || cols == 0) {
        return 0;
    }
    if (!u || !v_mean) {
        set_error_str("tsuki_normuon_mean_sq_f32 null pointer");
        return -3;
    }
    const int64_t threads = 256;
    int64_t blocks = (len + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    if (blocks < 1) blocks = 1;
    k_normuon_mean_sq_f32<<<static_cast<int>(blocks), static_cast<int>(threads)>>>(u, v_mean, rows, cols, use_row);
    return check_kernel("k_normuon_mean_sq_f32");
}

int32_t tsuki_scale_axis_f32(
    float* u,
    const float* scales,
    int32_t rows,
    int32_t cols,
    int32_t use_row
) {
    if (rows < 0 || cols < 0) {
        set_error_str("tsuki_scale_axis_f32 negative dim");
        return -3;
    }
    if (rows == 0 || cols == 0) {
        return 0;
    }
    if (!u || !scales) {
        set_error_str("tsuki_scale_axis_f32 null pointer");
        return -3;
    }
    int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
    const int threads = 256;
    int64_t raw_blocks = (total + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_scale_axis_f32<<<blocks, threads>>>(u, scales, rows, cols, use_row);
    return check_kernel("k_scale_axis_f32");
}

int32_t tsuki_muon_apply_update_f32(
    float* w,
    const float* ortho,
    int64_t n,
    double eff_lr,
    double scale,
    double wd,
    int32_t cautious_wd
) {
    if (n < 0) {
        set_error_str("tsuki_muon_apply_update_f32 negative count");
        return -3;
    }
    if (n == 0) {
        return 0;
    }
    if (!w || !ortho) {
        set_error_str("tsuki_muon_apply_update_f32 null pointer");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_muon_apply_update_f32<<<blocks, threads>>>(w, ortho, n, eff_lr, scale, wd, cautious_wd);
    return check_kernel("k_muon_apply_update_f32");
}

int32_t tsuki_normuon_ema_scale_f32(
    const float* v_mean,
    float* v_state,
    float* scales_out,
    int32_t* applied_flag_out,
    int32_t expected_v,
    double beta2,
    double eps
) {
    if (expected_v < 0) {
        set_error_str("tsuki_normuon_ema_scale_f32 negative expected_v");
        return -3;
    }
    if (expected_v == 0) {
        return 0;
    }
    if (!v_mean || !v_state || !scales_out) {
        set_error_str("tsuki_normuon_ema_scale_f32 null pointer");
        return -3;
    }
    k_normuon_ema_scale_f32<<<1, 256>>>(v_mean, v_state, scales_out, applied_flag_out, expected_v, beta2, eps);
    return check_kernel("k_normuon_ema_scale_f32");
}

int32_t tsuki_renorm_frob_from_partials_f32(
    float* buf,
    const float* partials,
    int32_t num_partials,
    int64_t n,
    double target_norm,
    double eps,
    const int32_t* apply_flag
) {
    if (n < 0 || num_partials < 0) {
        set_error_str("tsuki_renorm_frob_from_partials_f32 negative count");
        return -3;
    }
    if (n == 0) {
        return 0;
    }
    if (!buf || !partials || num_partials == 0) {
        set_error_str("tsuki_renorm_frob_from_partials_f32 invalid partials/pointer");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_renorm_frob_from_partials_f32<<<blocks, threads>>>(buf, partials, num_partials, n, target_norm, eps, apply_flag);
    return check_kernel("k_renorm_frob_from_partials_f32");
}

static constexpr size_t kFaFwdSmemBytes = 3 * 64 * 128 * sizeof(uint16_t);
static constexpr size_t kFaFwdB128SmemBytes = (128 + 64 + 64) * 128 * sizeof(uint16_t);
static constexpr size_t kFaDkvSmemBytes = (64 + 64 + 32 + 32) * 128 * sizeof(uint16_t) + 2 * 32 * sizeof(float);
static constexpr size_t kFaDqSmemBytes = (64 + 64 + 32 + 32) * 128 * sizeof(uint16_t);
static constexpr size_t kFaDkvB128SmemBytes = (128 + 128 + 64 + 64) * 128 * sizeof(uint16_t) + 2 * 64 * sizeof(float);
static constexpr size_t kFaDqB128SmemBytes = (128 + 128 + 64 + 64) * 128 * sizeof(uint16_t);
static constexpr size_t kFaDkvB32Q64SmemBytes = (32 + 32 + 64 + 64) * 128 * sizeof(uint16_t) + 2 * 64 * sizeof(float);
static constexpr size_t kFaBwd1kSmemBytes =
    (4 * 64 * 128 + 64 * 64) * sizeof(uint16_t) + 2 * 64 * sizeof(float);
static constexpr size_t kFaBwd1kB128Q32SmemBytes =
    (128 + 128 + 32 + 32) * 128 * sizeof(uint16_t)
    + (128 * 32) * sizeof(uint16_t)
    + (8 * 8 * 32 + 2 * 32) * sizeof(float);

static int32_t tsuki_ensure_fa_smem_configured() {
    if (s_active_device < 0) {
        set_error_str("FlashAttention-2 called before tsuki_cuda_init");
        return -1;
    }
    int32_t active_dev = s_active_device;
    if (s_fa_smem_configured_dev.load(std::memory_order_acquire) == active_dev) {
        return 0;
    }
    int32_t rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_fwd_bf16_d128,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kFaFwdSmemBytes)
        ),
        "cudaFuncSetAttribute(k_flash_attn_fwd_bf16_d128, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_fwd_bf16_d128,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_flash_attn_fwd_bf16_d128, carveout)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dkv_bf16_d128,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kFaDkvSmemBytes)
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dkv_bf16_d128, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dkv_bf16_d128,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dkv_bf16_d128, carveout)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dq_bf16_d128,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kFaDqSmemBytes)
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dq_bf16_d128, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dq_bf16_d128,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dq_bf16_d128, carveout)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dkvdq_bf16_d128,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kFaBwd1kSmemBytes)
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dkvdq_bf16_d128, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dkvdq_bf16_d128,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dkvdq_bf16_d128, carveout)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dkvdq_b64q32_bf16_d128,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kFaDkvSmemBytes)
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dkvdq_b64q32_bf16_d128, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_flash_attn_bwd_dkvdq_b64q32_bf16_d128,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_flash_attn_bwd_dkvdq_b64q32_bf16_d128, carveout)"
    );
    if (rc != 0) return rc;
    int max_optin_smem = 0;
    s_fa_fwd_b128_supported = false;
    if (cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, active_dev) == cudaSuccess
        && max_optin_smem >= static_cast<int>(kFaFwdB128SmemBytes)) {
        if (cudaFuncSetAttribute(
                k_flash_attn_fwd_b128_bf16_d128,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kFaFwdB128SmemBytes)
            ) == cudaSuccess
            && cudaFuncSetAttribute(
                k_flash_attn_fwd_b128_bf16_d128,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            ) == cudaSuccess) {
            s_fa_fwd_b128_supported = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    s_fa_1k_b128q32_supported = false;
    if (cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, active_dev) == cudaSuccess
        && max_optin_smem >= static_cast<int>(kFaBwd1kB128Q32SmemBytes)) {
        if (cudaFuncSetAttribute(
                k_flash_attn_bwd_dkvdq_b128q32_bf16_d128,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kFaBwd1kB128Q32SmemBytes)
            ) == cudaSuccess
            && cudaFuncSetAttribute(
                k_flash_attn_bwd_dkvdq_b128q32_bf16_d128,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            ) == cudaSuccess) {
            s_fa_1k_b128q32_supported = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    s_fa_b128_supported = false;
    if (cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, active_dev) == cudaSuccess
        && max_optin_smem >= static_cast<int>(kFaDkvB128SmemBytes)) {
        if (cudaFuncSetAttribute(
                k_flash_attn_bwd_dkv_b128_bf16_d128,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kFaDkvB128SmemBytes)
            ) == cudaSuccess
            && cudaFuncSetAttribute(
                k_flash_attn_bwd_dkv_b128_bf16_d128,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            ) == cudaSuccess
            && cudaFuncSetAttribute(
                k_flash_attn_bwd_dq_b128_bf16_d128,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kFaDqB128SmemBytes)
            ) == cudaSuccess
            && cudaFuncSetAttribute(
                k_flash_attn_bwd_dq_b128_bf16_d128,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            ) == cudaSuccess) {
            s_fa_b128_supported = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    s_fa_b32q64_supported = false;
    if (cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, active_dev) == cudaSuccess
        && max_optin_smem >= static_cast<int>(kFaDkvB32Q64SmemBytes)) {
        if (cudaFuncSetAttribute(
                k_flash_attn_bwd_dkv_b32q64_bf16_d128,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(kFaDkvB32Q64SmemBytes)
            ) == cudaSuccess
            && cudaFuncSetAttribute(
                k_flash_attn_bwd_dkv_b32q64_bf16_d128,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared
            ) == cudaSuccess) {
            s_fa_b32q64_supported = true;
        } else {
            (void)cudaGetLastError();
        }
    } else {
        (void)cudaGetLastError();
    }
    s_fa_smem_configured_dev.store(active_dev, std::memory_order_release);
    return 0;
}

static int32_t tsuki_validate_fa2_fwd_args(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride
) {
    if (n_heads <= 0 || seq_q <= 0 || seq_kv <= 0) {
        set_error_str("tsuki_flash_attn_fwd_bf16_d128 requires positive n_heads, seq_q, seq_kv");
        return -3;
    }
    if (!q || !k || !v || !out) {
        set_error_str("tsuki_flash_attn_fwd_bf16_d128 null pointer");
        return -3;
    }
    if (!tsuki_is_aligned16(q) || !tsuki_is_aligned16(k) || !tsuki_is_aligned16(v) || !tsuki_is_aligned4(out)) {
        set_error_str("tsuki_flash_attn_fwd_bf16_d128 requires 16B aligned q/k/v and 4B aligned out");
        return -3;
    }
    const int64_t min_stride = static_cast<int64_t>(n_heads) * 128;
    if (q_row_stride < 0 || k_row_stride < 0 || v_row_stride < 0
        || (q_row_stride & 7) != 0 || (k_row_stride & 7) != 0 || (v_row_stride & 7) != 0
        || (q_row_stride != 0 && q_row_stride < min_stride)
        || (k_row_stride != 0 && k_row_stride < min_stride)
        || (v_row_stride != 0 && v_row_stride < min_stride)) {
        set_error_str("tsuki_flash_attn_fwd_bf16_d128 invalid row stride (must be 0 or >= n_heads*128 and divisible by 8)");
        return -3;
    }
    return 0;
}

static int32_t tsuki_validate_fa2_bwd_args(
    const char* fn_name,
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    const float* d_dot_tmp,
    const uint16_t* dq,
    const uint16_t* dk,
    const uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    int64_t v_row_stride,
    int64_t dq_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride,
    bool require_kv_out
) {
    if (n_heads <= 0 || seq_q <= 0 || seq_kv <= 0) {
        std::snprintf(s_last_error, sizeof(s_last_error), "%s requires positive n_heads, seq_q, seq_kv", fn_name);
        return -3;
    }
    if (!q || !k || !v || !out || !d_out || !lse || !d_dot_tmp || !dq) {
        std::snprintf(s_last_error, sizeof(s_last_error), "%s null pointer", fn_name);
        return -3;
    }
    if (require_kv_out) {
        if (!dk || !dv) {
            std::snprintf(s_last_error, sizeof(s_last_error), "%s null dk/dv pointer", fn_name);
            return -3;
        }
    } else if ((dk == nullptr) != (dv == nullptr)) {
        std::snprintf(s_last_error, sizeof(s_last_error), "%s: dk and dv must both be null or both non-null", fn_name);
        return -3;
    }
    if (!tsuki_is_aligned16(q) || !tsuki_is_aligned16(k) || !tsuki_is_aligned16(v)
        || !tsuki_is_aligned16(d_out) || !tsuki_is_aligned8(out) || !tsuki_is_aligned4(dq)
        || (dk != nullptr && (!tsuki_is_aligned4(dk) || !tsuki_is_aligned4(dv)))) {
        std::snprintf(
            s_last_error,
            sizeof(s_last_error),
            "%s requires 16B aligned q/k/v/d_out, 8B aligned out, 4B aligned dq/dk/dv",
            fn_name
        );
        return -3;
    }
    const int64_t min_stride = static_cast<int64_t>(n_heads) * 128;
    if (v_row_stride < 0 || dq_row_stride < 0 || dk_row_stride < 0 || dv_row_stride < 0
        || (v_row_stride & 7) != 0 || (dq_row_stride & 3) != 0 || (dk_row_stride & 1) != 0 || (dv_row_stride & 1) != 0
        || (v_row_stride != 0 && v_row_stride < min_stride)
        || (dq_row_stride != 0 && dq_row_stride < min_stride)
        || (dk_row_stride != 0 && dk_row_stride < min_stride)
        || (dv_row_stride != 0 && dv_row_stride < min_stride)) {
        std::snprintf(s_last_error, sizeof(s_last_error), "%s invalid row stride alignment or extent", fn_name);
        return -3;
    }
    return 0;
}

int32_t tsuki_flash_attn_fwd_variant_strided_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    uint16_t* out,
    float* lse_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride,
    int32_t variant
) {
    int32_t v_rc = tsuki_validate_fa2_fwd_args(
        q, k, v, out, n_heads, seq_q, seq_kv, q_row_stride, k_row_stride, v_row_stride
    );
    if (v_rc != 0) return v_rc;
    int32_t rc = tsuki_ensure_fa_smem_configured();
    if (rc != 0) return rc;
    if (variant == 1 && s_fa_fwd_b128_supported) {
        dim3 grid(static_cast<unsigned int>((seq_q + 127) / 128), static_cast<unsigned int>(n_heads), 1);
        dim3 block(256, 1, 1);
        k_flash_attn_fwd_b128_bf16_d128<<<grid, block, kFaFwdB128SmemBytes>>>(
            q, k, v, out, lse_out, n_heads, seq_q, seq_kv, scale, q_row_stride, k_row_stride, v_row_stride
        );
        return check_kernel("k_flash_attn_fwd_b128_bf16_d128");
    }
    dim3 grid(static_cast<unsigned int>((seq_q + 63) / 64), static_cast<unsigned int>(n_heads), 1);
    dim3 block(128, 1, 1);
    k_flash_attn_fwd_bf16_d128<<<grid, block, kFaFwdSmemBytes>>>(
        q, k, v, out, lse_out, n_heads, seq_q, seq_kv, scale, q_row_stride, k_row_stride, v_row_stride
    );
    return check_kernel("k_flash_attn_fwd_bf16_d128");
}

int32_t tsuki_flash_attn_fwd_strided_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    uint16_t* out,
    float* lse_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride
) {
    return tsuki_flash_attn_fwd_variant_strided_bf16_d128(
        q, k, v, out, lse_out, n_heads, seq_q, seq_kv, scale, q_row_stride, k_row_stride, v_row_stride, 0
    );
}

int32_t tsuki_flash_attn_capability_flags(int32_t* out_flags) {
    if (out_flags == nullptr) {
        set_error_str("tsuki_flash_attn_capability_flags null out_flags");
        return -3;
    }
    int32_t rc = tsuki_ensure_fa_smem_configured();
    if (rc != 0) return rc;
    int32_t flags = 0;
    if (s_fa_b128_supported) flags |= 1;
    if (s_fa_b32q64_supported) flags |= 2;
    if (s_fa_fwd_b128_supported) flags |= 4;
    if (s_fa_1k_b128q32_supported) flags |= 8;
    *out_flags = flags;
    return 0;
}

int32_t tsuki_flash_attn_fwd_autotune_query(
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    int32_t* out_cached
) {
    if (out_cached == nullptr) {
        set_error_str("tsuki_flash_attn_fwd_autotune_query null out_cached");
        return -3;
    }
    *out_cached = 0;
    if (n_heads <= 0 || seq_q <= 0 || seq_kv <= 0) {
        return 0;
    }
    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        if (cudaGetDevice(&dev_id) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
    }
    Fa2BwdTuneKey key{dev_id, n_heads, seq_q, seq_kv};
    std::lock_guard<std::mutex> lk(s_fa2_fwd_tune_mu);
    auto it = s_fa2_fwd_tune_cache.find(key);
    if (it != s_fa2_fwd_tune_cache.end()) {
        *out_cached = it->second;
    }
    return 0;
}

int32_t tsuki_flash_attn_fwd_autotune_select_strided(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    uint16_t* out,
    float* lse_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride,
    int32_t verbose,
    int32_t* out_mode
) {
    if (out_mode == nullptr) {
        set_error_str("tsuki_flash_attn_fwd_autotune_select null out_mode");
        return -3;
    }
    *out_mode = 1;
    if (n_heads <= 0 || seq_q < 256 || seq_kv < 64) {
        return 0;
    }
    if (!q || !k || !v || !out) {
        set_error_str("tsuki_flash_attn_fwd_autotune_select null pointer");
        return -3;
    }
    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        int32_t rc = check_cuda(cudaGetDevice(&dev_id), "cudaGetDevice(fa2_fwd_autotune)");
        if (rc != 0) return rc;
    }
    Fa2BwdTuneKey key{dev_id, n_heads, seq_q, seq_kv};
    {
        std::lock_guard<std::mutex> lk(s_fa2_fwd_tune_mu);
        auto it = s_fa2_fwd_tune_cache.find(key);
        if (it != s_fa2_fwd_tune_cache.end()) {
            *out_mode = it->second;
            return 0;
        }
    }
    int32_t cfg_rc = tsuki_ensure_fa_smem_configured();
    if (cfg_rc != 0) return cfg_rc;
    if (!s_fa_fwd_b128_supported) {
        std::lock_guard<std::mutex> lk(s_fa2_fwd_tune_mu);
        s_fa2_fwd_tune_cache[key] = 1;
        *out_mode = 1;
        return 0;
    }
    if (out == q || out == k || out == v) {
        *out_mode = 1;
        return 0;
    }
    cudaEvent_t ev_s = nullptr;
    cudaEvent_t ev_e = nullptr;
    int32_t rc = check_cuda(cudaEventCreate(&ev_s), "cudaEventCreate(fa2_fwd_s)");
    if (rc != 0) return rc;
    rc = check_cuda(cudaEventCreate(&ev_e), "cudaEventCreate(fa2_fwd_e)");
    if (rc != 0) {
        cudaEventDestroy(ev_s);
        return rc;
    }
    auto time_fwd = [&](int32_t var, float* out_ms) -> int32_t {
        constexpr int kWarmup = 1;
        constexpr int kIters = 3;
        for (int i = 0; i < kWarmup; ++i) {
            int32_t r = tsuki_flash_attn_fwd_variant_strided_bf16_d128(
                q, k, v, out, lse_out, n_heads, seq_q, seq_kv, scale, q_row_stride, k_row_stride, v_row_stride, var
            );
            if (r != 0) return r;
        }
        int32_t r = check_cuda(cudaEventRecord(ev_s, nullptr), "cudaEventRecord(fa2_fwd_s)");
        if (r != 0) return r;
        for (int i = 0; i < kIters; ++i) {
            r = tsuki_flash_attn_fwd_variant_strided_bf16_d128(
                q, k, v, out, lse_out, n_heads, seq_q, seq_kv, scale, q_row_stride, k_row_stride, v_row_stride, var
            );
            if (r != 0) return r;
        }
        r = check_cuda(cudaEventRecord(ev_e, nullptr), "cudaEventRecord(fa2_fwd_e)");
        if (r != 0) return r;
        r = check_cuda(cudaEventSynchronize(ev_e), "cudaEventSynchronize(fa2_fwd_e)");
        if (r != 0) return r;
        float ms = 0.0f;
        r = check_cuda(cudaEventElapsedTime(&ms, ev_s, ev_e), "cudaEventElapsedTime(fa2_fwd)");
        if (r != 0) return r;
        *out_ms = ms / static_cast<float>(kIters);
        return 0;
    };
    float ms_b64 = 0.0f;
    float ms_b128 = 0.0f;
    rc = time_fwd(0, &ms_b64);
    if (rc == 0) rc = time_fwd(1, &ms_b128);
    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    if (rc != 0) return rc;

    int32_t selected = (ms_b128 > 0.0f && ms_b128 < ms_b64 * 0.99f) ? 2 : 1;
    {
        std::lock_guard<std::mutex> lk(s_fa2_fwd_tune_mu);
        s_fa2_fwd_tune_cache[key] = selected;
    }
    if (verbose != 0) {
        std::fprintf(
            stderr,
            "[fa2-fwd-autotune] dev=%d shape=(H=%d,Lq=%d,Lkv=%d) b64=%.3fms b128=%.3fms -> %s\n",
            dev_id, n_heads, seq_q, seq_kv, ms_b64, ms_b128, (selected == 2) ? "b128" : "b64"
        );
    }
    *out_mode = selected;
    return 0;
}

int32_t tsuki_flash_attn_fwd_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    uint16_t* out,
    float* lse_out,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale
) {
    return tsuki_flash_attn_fwd_strided_bf16_d128(
        q, k, v, out, lse_out, n_heads, seq_q, seq_kv, scale, 0, 0, 0
    );
}

int32_t tsuki_flash_attn_bwd_2kernel_strided_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride,
    int32_t dkv_variant,
    int32_t dq_variant
) {
    int32_t v_rc = tsuki_validate_fa2_bwd_args(
        "tsuki_flash_attn_bwd_2kernel_bf16_d128",
        q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv,
        n_heads, seq_q, seq_kv, v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, false
    );
    if (v_rc != 0) return v_rc;
    int32_t cfg_rc = tsuki_ensure_fa_smem_configured();
    if (cfg_rc != 0) return cfg_rc;
    {
        dim3 grid_d(static_cast<unsigned int>((seq_q + 3) / 4), static_cast<unsigned int>(n_heads), 1);
        dim3 block_d(128, 1, 1);
        k_flash_attn_bwd_prep_d_f32<<<grid_d, block_d>>>(out, d_out, d_dot_tmp, nullptr, n_heads, seq_q);
        int32_t rc = check_kernel("k_flash_attn_bwd_prep_d_f32");
        if (rc != 0) return rc;
    }
    if (dk != nullptr && dv != nullptr) {
        int32_t eff_dkv = dkv_variant;
        if (eff_dkv == 1 && !s_fa_b128_supported) eff_dkv = 0;
        if (eff_dkv == 2 && !s_fa_b32q64_supported) eff_dkv = 0;
        if (eff_dkv == 2) {
            dim3 grid_kv(static_cast<unsigned int>((seq_kv + 31) / 32), static_cast<unsigned int>(n_heads), 1);
            dim3 block_kv(64, 1, 1);
            k_flash_attn_bwd_dkv_b32q64_bf16_d128<<<grid_kv, block_kv, kFaDkvB32Q64SmemBytes>>>(
                q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
                v_row_stride, dk_row_stride, dv_row_stride
            );
            int32_t rc = check_kernel("k_flash_attn_bwd_dkv_b32q64_bf16_d128");
            if (rc != 0) return rc;
        } else if (eff_dkv == 1) {
            dim3 grid_kv(static_cast<unsigned int>((seq_kv + 127) / 128), static_cast<unsigned int>(n_heads), 1);
            dim3 block_kv(256, 1, 1);
            k_flash_attn_bwd_dkv_b128_bf16_d128<<<grid_kv, block_kv, kFaDkvB128SmemBytes>>>(
                q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
                v_row_stride, dk_row_stride, dv_row_stride
            );
            int32_t rc = check_kernel("k_flash_attn_bwd_dkv_b128_bf16_d128");
            if (rc != 0) return rc;
        } else {
            dim3 grid_kv(static_cast<unsigned int>((seq_kv + 63) / 64), static_cast<unsigned int>(n_heads), 1);
            dim3 block_kv(128, 1, 1);
            k_flash_attn_bwd_dkv_bf16_d128<<<grid_kv, block_kv, kFaDkvSmemBytes>>>(
                q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
                v_row_stride, dk_row_stride, dv_row_stride
            );
            int32_t rc = check_kernel("k_flash_attn_bwd_dkv_bf16_d128");
            if (rc != 0) return rc;
        }
    }
    {
        int32_t eff_dq = (dq_variant == 1 && s_fa_b128_supported) ? 1 : 0;
        if (eff_dq == 1) {
            dim3 grid_q(static_cast<unsigned int>((seq_q + 127) / 128), static_cast<unsigned int>(n_heads), 1);
            dim3 block_q(256, 1, 1);
            k_flash_attn_bwd_dq_b128_bf16_d128<<<grid_q, block_q, kFaDqB128SmemBytes>>>(
                q, k, v, d_out, lse, d_dot_tmp, dq, n_heads, seq_q, seq_kv, scale,
                v_row_stride, dq_row_stride
            );
            int32_t rc = check_kernel("k_flash_attn_bwd_dq_b128_bf16_d128");
            if (rc != 0) return rc;
        } else {
            dim3 grid_q(static_cast<unsigned int>((seq_q + 63) / 64), static_cast<unsigned int>(n_heads), 1);
            dim3 block_q(128, 1, 1);
            k_flash_attn_bwd_dq_bf16_d128<<<grid_q, block_q, kFaDqSmemBytes>>>(
                q, k, v, d_out, lse, d_dot_tmp, dq, n_heads, seq_q, seq_kv, scale,
                v_row_stride, dq_row_stride
            );
            int32_t rc = check_kernel("k_flash_attn_bwd_dq_bf16_d128");
            if (rc != 0) return rc;
        }
    }
    return 0;
}

int32_t tsuki_flash_attn_bwd_strided_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    int32_t v_rc = tsuki_validate_fa2_bwd_args(
        "tsuki_flash_attn_bwd_bf16_d128",
        q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv,
        n_heads, seq_q, seq_kv, v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, false
    );
    if (v_rc != 0) return v_rc;
    int32_t cfg_rc = tsuki_ensure_fa_smem_configured();
    if (cfg_rc != 0) return cfg_rc;
    {
        dim3 grid_d(static_cast<unsigned int>((seq_q + 3) / 4), static_cast<unsigned int>(n_heads), 1);
        dim3 block_d(128, 1, 1);
        k_flash_attn_bwd_prep_d_f32<<<grid_d, block_d>>>(out, d_out, d_dot_tmp, nullptr, n_heads, seq_q);
        int32_t rc = check_kernel("k_flash_attn_bwd_prep_d_f32");
        if (rc != 0) return rc;
    }
    if (dk != nullptr && dv != nullptr) {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 63) / 64), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(128, 1, 1);
        k_flash_attn_bwd_dkv_bf16_d128<<<grid_kv, block_kv, kFaDkvSmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        int32_t rc = check_kernel("k_flash_attn_bwd_dkv_bf16_d128");
        if (rc != 0) return rc;
    }
    {
        dim3 grid_q(static_cast<unsigned int>((seq_q + 63) / 64), static_cast<unsigned int>(n_heads), 1);
        dim3 block_q(128, 1, 1);
        k_flash_attn_bwd_dq_bf16_d128<<<grid_q, block_q, kFaDqSmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dq, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dq_row_stride
        );
        int32_t rc = check_kernel("k_flash_attn_bwd_dq_bf16_d128");
        if (rc != 0) return rc;
    }
    return 0;
}

int32_t tsuki_flash_attn_bwd_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale
) {
    return tsuki_flash_attn_bwd_strided_bf16_d128(
        q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv, n_heads, seq_q, seq_kv, scale, 0, 0, 0, 0
    );
}

int32_t tsuki_flash_attn_bwd_b128_strided_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    int32_t v_rc = tsuki_validate_fa2_bwd_args(
        "tsuki_flash_attn_bwd_b128_bf16_d128",
        q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv,
        n_heads, seq_q, seq_kv, v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, false
    );
    if (v_rc != 0) return v_rc;
    int32_t cfg_rc = tsuki_ensure_fa_smem_configured();
    if (cfg_rc != 0) return cfg_rc;
    if (!s_fa_b128_supported) {
        return tsuki_flash_attn_bwd_strided_bf16_d128(
            q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride
        );
    }
    {
        dim3 grid_d(static_cast<unsigned int>((seq_q + 3) / 4), static_cast<unsigned int>(n_heads), 1);
        dim3 block_d(128, 1, 1);
        k_flash_attn_bwd_prep_d_f32<<<grid_d, block_d>>>(out, d_out, d_dot_tmp, nullptr, n_heads, seq_q);
        int32_t rc = check_kernel("k_flash_attn_bwd_prep_d_f32");
        if (rc != 0) return rc;
    }
    if (dk != nullptr && dv != nullptr) {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 127) / 128), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(256, 1, 1);
        k_flash_attn_bwd_dkv_b128_bf16_d128<<<grid_kv, block_kv, kFaDkvB128SmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        int32_t rc = check_kernel("k_flash_attn_bwd_dkv_b128_bf16_d128");
        if (rc != 0) return rc;
    }
    {
        dim3 grid_q(static_cast<unsigned int>((seq_q + 127) / 128), static_cast<unsigned int>(n_heads), 1);
        dim3 block_q(256, 1, 1);
        k_flash_attn_bwd_dq_b128_bf16_d128<<<grid_q, block_q, kFaDqB128SmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dq, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dq_row_stride
        );
        int32_t rc = check_kernel("k_flash_attn_bwd_dq_b128_bf16_d128");
        if (rc != 0) return rc;
    }
    return 0;
}

int32_t tsuki_flash_attn_bwd_b128_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale
) {
    return tsuki_flash_attn_bwd_b128_strided_bf16_d128(
        q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv, n_heads, seq_q, seq_kv, scale, 0, 0, 0, 0
    );
}

int32_t tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    float* dq_accum_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride,
    int32_t variant
) {
    int32_t v_rc = tsuki_validate_fa2_bwd_args(
        "tsuki_flash_attn_bwd_1kernel_bf16_d128",
        q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv,
        n_heads, seq_q, seq_kv, v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, true
    );
    if (v_rc != 0) return v_rc;
    if (!tsuki_is_aligned16(dq_accum_tmp) || !tsuki_is_aligned8(dq)) {
        set_error_str("tsuki_flash_attn_bwd_1kernel_bf16_d128 requires 16B aligned dq_accum_tmp and 8B aligned dq");
        return -3;
    }
    int32_t cfg_rc = tsuki_ensure_fa_smem_configured();
    if (cfg_rc != 0) return cfg_rc;
    {
        dim3 grid_d(static_cast<unsigned int>((seq_q + 3) / 4), static_cast<unsigned int>(n_heads), 1);
        dim3 block_d(128, 1, 1);
        k_flash_attn_bwd_prep_d_f32<<<grid_d, block_d>>>(out, d_out, d_dot_tmp, dq_accum_tmp, n_heads, seq_q);
        int32_t rc = check_kernel("k_flash_attn_bwd_prep_d_f32");
        if (rc != 0) return rc;
    }
    int32_t eff_var = variant;
    if (eff_var == 2 && !s_fa_1k_b128q32_supported) eff_var = 1;
    if (eff_var == 2) {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 127) / 128), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(256, 1, 1);
        k_flash_attn_bwd_dkvdq_b128q32_bf16_d128<<<grid_kv, block_kv, kFaBwd1kB128Q32SmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dq_accum_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        int32_t rc = check_kernel("k_flash_attn_bwd_dkvdq_b128q32_bf16_d128");
        if (rc != 0) return rc;
    } else if (eff_var == 1) {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 63) / 64), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(128, 1, 1);
        k_flash_attn_bwd_dkvdq_b64q32_bf16_d128<<<grid_kv, block_kv, kFaDkvSmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dq_accum_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        int32_t rc = check_kernel("k_flash_attn_bwd_dkvdq_b64q32_bf16_d128");
        if (rc != 0) return rc;
    } else {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 63) / 64), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(256, 1, 1);
        k_flash_attn_bwd_dkvdq_bf16_d128<<<grid_kv, block_kv, kFaBwd1kSmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dq_accum_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        int32_t rc = check_kernel("k_flash_attn_bwd_dkvdq_bf16_d128");
        if (rc != 0) return rc;
    }
    {
        dim3 grid_q(static_cast<unsigned int>((seq_q + 3) / 4), static_cast<unsigned int>(n_heads), 1);
        dim3 block_q(128, 1, 1);
        k_fa_dq_hld_f32_to_lhd_bf16<<<grid_q, block_q>>>(dq_accum_tmp, dq, n_heads, seq_q, dq_row_stride);
        return check_kernel("k_fa_dq_hld_f32_to_lhd_bf16");
    }
}

int32_t tsuki_flash_attn_bwd_1kernel_strided_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    float* dq_accum_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride
) {
    return tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128(
        q, k, v, out, d_out, lse, d_dot_tmp, dq_accum_tmp, dq, dk, dv, n_heads, seq_q, seq_kv, scale,
        v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, 0
    );
}

int32_t tsuki_flash_attn_bwd_1kernel_bf16_d128(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    float* dq_accum_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale
) {
    return tsuki_flash_attn_bwd_1kernel_strided_bf16_d128(
        q, k, v, out, d_out, lse, d_dot_tmp, dq_accum_tmp, dq, dk, dv, n_heads, seq_q, seq_kv, scale,
        0, 0, 0, 0
    );
}

int32_t tsuki_flash_attn_bwd_autotune_query(
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    int32_t* out_cached
) {
    if (out_cached == nullptr) {
        set_error_str("tsuki_flash_attn_bwd_autotune_query null out_cached");
        return -3;
    }
    *out_cached = 0;
    if (n_heads <= 0 || seq_q <= 0 || seq_kv <= 0) {
        return 0;
    }
    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        if (cudaGetDevice(&dev_id) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
    }
    Fa2BwdTuneKey key{dev_id, n_heads, seq_q, seq_kv};
    std::lock_guard<std::mutex> lk(s_fa2_bwd_tune_mu);
    auto it = s_fa2_bwd_tune_cache.find(key);
    if (it != s_fa2_bwd_tune_cache.end()) {
        *out_cached = it->second;
    }
    return 0;
}

int32_t tsuki_flash_attn_bwd_autotune_select_strided(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    float* dq_accum_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int64_t v_row_stride,
    int64_t dq_row_stride,
    int64_t dk_row_stride,
    int64_t dv_row_stride,
    int32_t verbose,
    int32_t* out_mode
) {
    if (out_mode == nullptr) {
        set_error_str("tsuki_flash_attn_bwd_autotune_select null out_mode");
        return -3;
    }
    *out_mode = 2;
    if (n_heads <= 0 || seq_q < 256 || seq_kv < 64 || dk == nullptr || dv == nullptr) {
        return 0;
    }
    if (!q || !k || !v || !out || !d_out || !lse || !d_dot_tmp || !dq_accum_tmp || !dq) {
        set_error_str("tsuki_flash_attn_bwd_autotune_select null pointer");
        return -3;
    }
    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        int32_t rc = check_cuda(cudaGetDevice(&dev_id), "cudaGetDevice(fa2_autotune)");
        if (rc != 0) return rc;
    }
    Fa2BwdTuneKey key{dev_id, n_heads, seq_q, seq_kv};
    {
        std::lock_guard<std::mutex> lk(s_fa2_bwd_tune_mu);
        auto it = s_fa2_bwd_tune_cache.find(key);
        if (it != s_fa2_bwd_tune_cache.end()) {
            *out_mode = it->second;
            return 0;
        }
    }

    // Refuse probing if any output aliases any const input (probe writes multiple iterations).
    const void* outs[3] = {dq, dk, dv};
    const void* ins[5] = {q, k, v, out, d_out};
    bool aliased = false;
    for (int oi = 0; oi < 3; ++oi) {
        for (int ii = 0; ii < 5; ++ii) {
            if (outs[oi] == ins[ii]) aliased = true;
        }
    }
    if (aliased || dk == dq || dv == dq || dk == dv
        || !tsuki_is_aligned16(dq_accum_tmp) || !tsuki_is_aligned8(dq)) {
        *out_mode = 2;
        return 0;
    }

    int32_t cfg_rc = tsuki_ensure_fa_smem_configured();
    if (cfg_rc != 0) return cfg_rc;

    cudaEvent_t ev_s = nullptr;
    cudaEvent_t ev_e = nullptr;
    int32_t rc = check_cuda(cudaEventCreate(&ev_s), "cudaEventCreate(fa2_s)");
    if (rc != 0) return rc;
    rc = check_cuda(cudaEventCreate(&ev_e), "cudaEventCreate(fa2_e)");
    if (rc != 0) {
        cudaEventDestroy(ev_s);
        return rc;
    }

    auto time_gpu_op = [&](auto&& fn, float* out_ms) -> int32_t {
        constexpr int kWarmup = 1;
        constexpr int kIters = 3;
        for (int i = 0; i < kWarmup; ++i) {
            int32_t r = fn();
            if (r != 0) return r;
        }
        int32_t r = check_cuda(cudaEventRecord(ev_s, nullptr), "cudaEventRecord(fa2_s)");
        if (r != 0) return r;
        for (int i = 0; i < kIters; ++i) {
            r = fn();
            if (r != 0) return r;
        }
        r = check_cuda(cudaEventRecord(ev_e, nullptr), "cudaEventRecord(fa2_e)");
        if (r != 0) return r;
        r = check_cuda(cudaEventSynchronize(ev_e), "cudaEventSynchronize(fa2_e)");
        if (r != 0) return r;
        float ms = 0.0f;
        r = check_cuda(cudaEventElapsedTime(&ms, ev_s, ev_e), "cudaEventElapsedTime(fa2)");
        if (r != 0) return r;
        *out_ms = ms / static_cast<float>(kIters);
        return 0;
    };

    {
        dim3 grid_d(static_cast<unsigned int>((seq_q + 3) / 4), static_cast<unsigned int>(n_heads), 1);
        dim3 block_d(128, 1, 1);
        k_flash_attn_bwd_prep_d_f32<<<grid_d, block_d>>>(out, d_out, d_dot_tmp, nullptr, n_heads, seq_q);
        rc = check_kernel("k_flash_attn_bwd_prep_d_f32");
    }

    auto launch_dkv_b64 = [&]() -> int32_t {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 63) / 64), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(128, 1, 1);
        k_flash_attn_bwd_dkv_bf16_d128<<<grid_kv, block_kv, kFaDkvSmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        return check_kernel("k_flash_attn_bwd_dkv_bf16_d128");
    };
    auto launch_dkv_b128 = [&]() -> int32_t {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 127) / 128), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(256, 1, 1);
        k_flash_attn_bwd_dkv_b128_bf16_d128<<<grid_kv, block_kv, kFaDkvB128SmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        return check_kernel("k_flash_attn_bwd_dkv_b128_bf16_d128");
    };
    auto launch_dkv_b32q64 = [&]() -> int32_t {
        dim3 grid_kv(static_cast<unsigned int>((seq_kv + 31) / 32), static_cast<unsigned int>(n_heads), 1);
        dim3 block_kv(64, 1, 1);
        k_flash_attn_bwd_dkv_b32q64_bf16_d128<<<grid_kv, block_kv, kFaDkvB32Q64SmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dk, dv, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dk_row_stride, dv_row_stride
        );
        return check_kernel("k_flash_attn_bwd_dkv_b32q64_bf16_d128");
    };
    auto launch_dq_b64 = [&]() -> int32_t {
        dim3 grid_q(static_cast<unsigned int>((seq_q + 63) / 64), static_cast<unsigned int>(n_heads), 1);
        dim3 block_q(128, 1, 1);
        k_flash_attn_bwd_dq_bf16_d128<<<grid_q, block_q, kFaDqSmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dq, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dq_row_stride
        );
        return check_kernel("k_flash_attn_bwd_dq_bf16_d128");
    };
    auto launch_dq_b128 = [&]() -> int32_t {
        dim3 grid_q(static_cast<unsigned int>((seq_q + 127) / 128), static_cast<unsigned int>(n_heads), 1);
        dim3 block_q(256, 1, 1);
        k_flash_attn_bwd_dq_b128_bf16_d128<<<grid_q, block_q, kFaDqB128SmemBytes>>>(
            q, k, v, d_out, lse, d_dot_tmp, dq, n_heads, seq_q, seq_kv, scale,
            v_row_stride, dq_row_stride
        );
        return check_kernel("k_flash_attn_bwd_dq_b128_bf16_d128");
    };

    float ms_dkv_b64 = 0.0f;
    float ms_dkv_b128 = 0.0f;
    float ms_dkv_b32q64 = 0.0f;
    float ms_dq_b64 = 0.0f;
    float ms_dq_b128 = 0.0f;
    float ms_best_2k = 0.0f;
    float ms_1k_b64q64 = 0.0f;
    float ms_1k_b64q32 = 0.0f;
    float ms_1k_b128q32 = 0.0f;

    if (rc == 0) rc = time_gpu_op(launch_dkv_b64, &ms_dkv_b64);
    if (rc == 0 && s_fa_b128_supported) rc = time_gpu_op(launch_dkv_b128, &ms_dkv_b128);
    if (rc == 0 && s_fa_b32q64_supported) rc = time_gpu_op(launch_dkv_b32q64, &ms_dkv_b32q64);

    if (rc == 0) rc = time_gpu_op(launch_dq_b64, &ms_dq_b64);
    if (rc == 0 && s_fa_b128_supported) rc = time_gpu_op(launch_dq_b128, &ms_dq_b128);

    int32_t best_dkv = 0;
    float best_dkv_ms = ms_dkv_b64;
    if (s_fa_b128_supported && ms_dkv_b128 > 0.0f && ms_dkv_b128 < best_dkv_ms) {
        best_dkv = 1;
        best_dkv_ms = ms_dkv_b128;
    }
    if (s_fa_b32q64_supported && ms_dkv_b32q64 > 0.0f && ms_dkv_b32q64 < best_dkv_ms) {
        best_dkv = 2;
    }

    int32_t best_dq = 0;
    if (s_fa_b128_supported && ms_dq_b128 > 0.0f && ms_dq_b128 < ms_dq_b64) {
        best_dq = 1;
    }

    if (rc == 0) {
        rc = time_gpu_op([&]() -> int32_t {
            return tsuki_flash_attn_bwd_2kernel_strided_bf16_d128(
                q, k, v, out, d_out, lse, d_dot_tmp, dq, dk, dv,
                n_heads, seq_q, seq_kv, scale,
                v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride,
                best_dkv, best_dq
            );
        }, &ms_best_2k);
    }
    if (rc == 0 && seq_kv >= 256) {
        rc = time_gpu_op([&]() -> int32_t {
            return tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128(
                q, k, v, out, d_out, lse, d_dot_tmp, dq_accum_tmp, dq, dk, dv,
                n_heads, seq_q, seq_kv, scale,
                v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, 0
            );
        }, &ms_1k_b64q64);
        if (rc == 0) {
            rc = time_gpu_op([&]() -> int32_t {
                return tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128(
                    q, k, v, out, d_out, lse, d_dot_tmp, dq_accum_tmp, dq, dk, dv,
                    n_heads, seq_q, seq_kv, scale,
                    v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, 1
                );
            }, &ms_1k_b64q32);
        }
        if (rc == 0 && s_fa_1k_b128q32_supported) {
            rc = time_gpu_op([&]() -> int32_t {
                return tsuki_flash_attn_bwd_1kernel_variant_strided_bf16_d128(
                    q, k, v, out, d_out, lse, d_dot_tmp, dq_accum_tmp, dq, dk, dv,
                    n_heads, seq_q, seq_kv, scale,
                    v_row_stride, dq_row_stride, dk_row_stride, dv_row_stride, 2
                );
            }, &ms_1k_b128q32);
        }
    }
    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    if (rc != 0) return rc;

    int32_t best_2k_mode = 2;
    if (best_dkv == 0 && best_dq == 0) best_2k_mode = 2;
    else if (best_dkv == 1 && best_dq == 1) best_2k_mode = 3;
    else if (best_dkv == 2 && best_dq == 0) best_2k_mode = 4;
    else if (best_dkv == 2 && best_dq == 1) best_2k_mode = 5;
    else if (best_dkv == 0 && best_dq == 1) best_2k_mode = 6;
    else best_2k_mode = 7;

    int32_t best_1k_mode = 1;
    float best_1k_ms = ms_1k_b64q64;
    if (ms_1k_b64q32 > 0.0f && (best_1k_ms <= 0.0f || ms_1k_b64q32 < best_1k_ms)) {
        best_1k_mode = 8;
        best_1k_ms = ms_1k_b64q32;
    }
    if (s_fa_1k_b128q32_supported && ms_1k_b128q32 > 0.0f && (best_1k_ms <= 0.0f || ms_1k_b128q32 < best_1k_ms)) {
        best_1k_mode = 9;
        best_1k_ms = ms_1k_b128q32;
    }

    int32_t selected_mode = (best_1k_ms > 0.0f && ms_best_2k > 0.0f && best_1k_ms < ms_best_2k * 0.97f)
        ? best_1k_mode
        : best_2k_mode;
    {
        std::lock_guard<std::mutex> lk(s_fa2_bwd_tune_mu);
        s_fa2_bwd_tune_cache[key] = selected_mode;
    }
    if (verbose != 0) {
        const char* dkv_name = (best_dkv == 2) ? "b32q64" : ((best_dkv == 1) ? "b128" : "b64");
        const char* dq_name = (best_dq == 1) ? "b128" : "b64";
        const char* label = "2k";
        if (selected_mode == 1) label = "1k_b64q64";
        else if (selected_mode == 2) label = "2k_b64_b64";
        else if (selected_mode == 3) label = "2k_b128_b128";
        else if (selected_mode == 4) label = "2k_b32q64_b64";
        else if (selected_mode == 5) label = "2k_b32q64_b128";
        else if (selected_mode == 6) label = "2k_b64_b128";
        else if (selected_mode == 7) label = "2k_b128_b64";
        else if (selected_mode == 8) label = "1k_b64q32";
        else if (selected_mode == 9) label = "1k_b128q32";
        std::fprintf(
            stderr,
            "[fa2-bwd-autotune] dev=%d shape=(H=%d,Lq=%d,Lkv=%d) dkv(b64=%.3f,b128=%.3f,b32q64=%.3f)->%s dq(b64=%.3f,b128=%.3f)->%s 2k=%.3fms 1k(b64q64=%.3f,b64q32=%.3f,b128q32=%.3f) -> %s\n",
            dev_id, n_heads, seq_q, seq_kv,
            ms_dkv_b64, ms_dkv_b128, ms_dkv_b32q64, dkv_name,
            ms_dq_b64, ms_dq_b128, dq_name,
            ms_best_2k, ms_1k_b64q64, ms_1k_b64q32, ms_1k_b128q32, label
        );
    }
    *out_mode = selected_mode;
    return 0;
}

int32_t tsuki_flash_attn_bwd_autotune_select(
    const uint16_t* q,
    const uint16_t* k,
    const uint16_t* v,
    const uint16_t* out,
    const uint16_t* d_out,
    const float* lse,
    float* d_dot_tmp,
    float* dq_accum_tmp,
    uint16_t* dq,
    uint16_t* dk,
    uint16_t* dv,
    int32_t n_heads,
    int32_t seq_q,
    int32_t seq_kv,
    float scale,
    int32_t verbose,
    int32_t* out_use_1kernel
) {
    return tsuki_flash_attn_bwd_autotune_select_strided(
        q, k, v, out, d_out, lse, d_dot_tmp, dq_accum_tmp, dq, dk, dv,
        n_heads, seq_q, seq_kv, scale, 0, 0, 0, 0, verbose, out_use_1kernel
    );
}

}  // extern "C"

struct TsukiPtrLen {
    void* ptr;
    int64_t len;
};

struct TsukiAdamwDesc {
    float* w;
    uint16_t* w_bf16;
    const float* g;
    float* m;
    float* v;
    int64_t n;
    double lr_scale;
};

struct TsukiCopyDesc {
    void* dst;
    const void* src;
    int64_t n_elems;
};

__device__ __forceinline__ uint64_t tsuki_splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__global__ void k_rf_noisy_splitmix64_bf16_f32(
    float* __restrict__ target_inout,
    uint16_t* __restrict__ xt_out,
    int64_t n,
    uint64_t rng_state0,
    float sigma
) {
    constexpr double kInv2Pow53 = 1.11022302462515654042e-16;
    constexpr double kTwoPi = 6.28318530717958647692;
    constexpr uint64_t kInc = 0x9E3779B97F4A7C15ULL;
    const float one_m_s = 1.0f - sigma;
    __nv_bfloat16* xt_bf16 = reinterpret_cast<__nv_bfloat16*>(xt_out);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        uint64_t s1 = rng_state0 + (2ULL * static_cast<uint64_t>(i) + 1ULL) * kInc;
        uint64_t s2 = s1 + kInc;
        uint64_t z1 = tsuki_splitmix64_mix(s1);
        uint64_t z2 = tsuki_splitmix64_mix(s2);
        double u1 = (static_cast<double>(z1 >> 11) + 0.5) * kInv2Pow53;
        double u2 = static_cast<double>(z2 >> 11) * kInv2Pow53;
        float eps = static_cast<float>(sqrt(-2.0 * log(u1)) * cos(kTwoPi * u2));
        float x0_q = __bfloat162float(__float2bfloat16_rn(target_inout[i]));
        float e_q = __bfloat162float(__float2bfloat16_rn(eps));
        xt_bf16[i] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(one_m_s, x0_q), __fmul_rn(sigma, e_q)));
        target_inout[i] = __bfloat162float(__float2bfloat16_rn(e_q - x0_q));
    }
}

__global__ void k_zero_f32_batch(
    const TsukiPtrLen* __restrict__ descs,
    int32_t count
) {
    int32_t t = static_cast<int32_t>(blockIdx.y);
    if (t >= count) return;
    TsukiPtrLen d = descs[t];
    float* dst = reinterpret_cast<float*>(d.ptr);
    int64_t n = d.len;
    if (!dst || n <= 0) return;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < n; i += stride) {
        dst[i] = 0.0f;
    }
}

__global__ void k_sum_sq_f32_batch(
    const TsukiPtrLen* __restrict__ descs,
    int32_t count,
    double* __restrict__ out_sq
) {
    int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= count) return;
    TsukiPtrLen d = descs[t];
    const float* x = reinterpret_cast<const float*>(d.ptr);
    int64_t n = d.len;

    __shared__ double s_sum[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    double local_sq = 0.0;
    if (x != nullptr && n > 0) {
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
            double v = static_cast<double>(x[i]);
            local_sq += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sq += __shfl_down_sync(0xFFFFFFFFu, local_sq, off);
    }
    if (lane == 0) s_sum[warp] = local_sq;
    __syncthreads();
    if (warp == 0) {
        double tot = (lane < num_warps) ? s_sum[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) {
            out_sq[t] = tot;
        }
    }
}

__global__ void k_adamw_step_fused_batch_f32(
    const TsukiAdamwDesc* __restrict__ descs,
    int32_t count,
    double base_lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double bc1,
    double bc2,
    float grad_clip_scale
) {
    int32_t t = static_cast<int32_t>(blockIdx.y);
    if (t >= count) return;
    TsukiAdamwDesc d = descs[t];
    if (d.n <= 0 || d.lr_scale <= 0.0 || !d.w || !d.g || !d.m || !d.v) return;

    double lr = base_lr * d.lr_scale;
    double one_m_b1 = 1.0 - beta1;
    double one_m_b2 = 1.0 - beta2;
    double decay = 1.0 - lr * wd;
    bool do_scale = (grad_clip_scale != 1.0f);
    __nv_bfloat16* w_bf16_typed = reinterpret_cast<__nv_bfloat16*>(d.w_bf16);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t i = idx; i < d.n; i += stride) {
        float gf = do_scale ? (d.g[i] * grad_clip_scale) : d.g[i];
        double gv = static_cast<double>(gf);
        double m_new = beta1 * static_cast<double>(d.m[i]) + one_m_b1 * gv;
        double v_new = beta2 * static_cast<double>(d.v[i]) + one_m_b2 * (gv * gv);
        d.m[i] = static_cast<float>(m_new);
        d.v[i] = static_cast<float>(v_new);
        double m_hat = m_new / bc1;
        double v_hat = v_new / bc2;
        double w_val = static_cast<double>(d.w[i]) * decay;
        float w_out = static_cast<float>(w_val - lr * m_hat / (sqrt(v_hat) + eps));
        d.w[i] = w_out;
        if (w_bf16_typed != nullptr) {
            w_bf16_typed[i] = __float2bfloat16_rn(w_out);
        }
    }
}

__global__ void k_copy_bf16_batch(
    const TsukiCopyDesc* __restrict__ descs,
    int32_t count
) {
    int32_t t = static_cast<int32_t>(blockIdx.y);
    if (t >= count) return;
    TsukiCopyDesc d = descs[t];
    if (!d.dst || !d.src || d.n_elems <= 0) return;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    if (((reinterpret_cast<uintptr_t>(d.dst) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(d.src) & 15u) == 0)
        && ((d.n_elems & 7) == 0)) {
        const uint4* sv4 = reinterpret_cast<const uint4*>(d.src);
        uint4* dv4 = reinterpret_cast<uint4*>(d.dst);
        int64_t n8 = d.n_elems >> 3;
        for (int64_t i = idx; i < n8; i += stride) {
            dv4[i] = sv4[i];
        }
    } else {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(d.src);
        uint16_t* d16 = reinterpret_cast<uint16_t*>(d.dst);
        for (int64_t i = idx; i < d.n_elems; i += stride) {
            d16[i] = s16[i];
        }
    }
}

extern "C" {

int32_t tsuki_rf_noisy_splitmix64_bf16_f32(
    float* target_inout,
    uint16_t* xt_out,
    int64_t n,
    uint64_t rng_state0,
    float sigma
) {
    if (n < 0) {
        set_error_str("tsuki_rf_noisy_splitmix64_bf16_f32 negative count");
        return -3;
    }
    if (n == 0) return 0;
    if (!target_inout || !xt_out) {
        set_error_str("tsuki_rf_noisy_splitmix64_bf16_f32 null pointer");
        return -3;
    }
    const int threads = 256;
    int64_t raw_blocks = (n + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    if (blocks < 1) blocks = 1;
    k_rf_noisy_splitmix64_bf16_f32<<<blocks, threads>>>(
        target_inout, xt_out, n, rng_state0, sigma
    );
    return check_kernel("k_rf_noisy_splitmix64_bf16_f32");
}

int32_t tsuki_zero_f32_batch(
    const TsukiPtrLen* descs,
    int32_t count,
    int64_t max_len
) {
    if (count < 0 || max_len < 0) {
        set_error_str("tsuki_zero_f32_batch negative count/len");
        return -3;
    }
    if (count == 0 || max_len == 0) return 0;
    if (!descs) {
        set_error_str("tsuki_zero_f32_batch null descs");
        return -3;
    }
    const int threads = 256;
    int64_t raw_bx = (max_len + threads - 1) / threads;
    int bx = static_cast<int>(raw_bx > 128 ? 128 : (raw_bx < 1 ? 1 : raw_bx));
    dim3 grid(static_cast<unsigned int>(bx), static_cast<unsigned int>(count), 1);
    k_zero_f32_batch<<<grid, threads>>>(descs, count);
    return check_kernel("k_zero_f32_batch");
}

int32_t tsuki_sum_sq_f32_batch(
    const TsukiPtrLen* descs,
    int32_t count,
    double* out_sq
) {
    if (count < 0) {
        set_error_str("tsuki_sum_sq_f32_batch negative count");
        return -3;
    }
    if (count == 0) return 0;
    if (!descs || !out_sq) {
        set_error_str("tsuki_sum_sq_f32_batch null pointer");
        return -3;
    }
    k_sum_sq_f32_batch<<<static_cast<unsigned int>(count), 256>>>(descs, count, out_sq);
    return check_kernel("k_sum_sq_f32_batch");
}

int32_t tsuki_adamw_step_fused_batch_f32(
    const TsukiAdamwDesc* descs,
    int32_t count,
    int64_t max_len,
    double base_lr,
    double beta1,
    double beta2,
    double eps,
    double wd,
    double bc1,
    double bc2,
    float grad_clip_scale
) {
    if (count < 0 || max_len < 0) {
        set_error_str("tsuki_adamw_step_fused_batch_f32 negative count/len");
        return -3;
    }
    if (count == 0 || max_len == 0) return 0;
    if (!descs) {
        set_error_str("tsuki_adamw_step_fused_batch_f32 null descs");
        return -3;
    }
    const int threads = 256;
    int64_t raw_bx = (max_len + threads - 1) / threads;
    int bx = static_cast<int>(raw_bx > 128 ? 128 : (raw_bx < 1 ? 1 : raw_bx));
    dim3 grid(static_cast<unsigned int>(bx), static_cast<unsigned int>(count), 1);
    k_adamw_step_fused_batch_f32<<<grid, threads>>>(
        descs, count, base_lr, beta1, beta2, eps, wd, bc1, bc2, grad_clip_scale
    );
    return check_kernel("k_adamw_step_fused_batch_f32");
}

int32_t tsuki_copy_bf16_batch(
    const TsukiCopyDesc* descs,
    int32_t count,
    int64_t max_len
) {
    if (count < 0 || max_len < 0) {
        set_error_str("tsuki_copy_bf16_batch negative count/len");
        return -3;
    }
    if (count == 0 || max_len == 0) return 0;
    if (!descs) {
        set_error_str("tsuki_copy_bf16_batch null descs");
        return -3;
    }
    const int threads = 256;
    int64_t raw_bx = (max_len + threads - 1) / threads;
    int bx = static_cast<int>(raw_bx > 128 ? 128 : (raw_bx < 1 ? 1 : raw_bx));
    dim3 grid(static_cast<unsigned int>(bx), static_cast<unsigned int>(count), 1);
    k_copy_bf16_batch<<<grid, threads>>>(descs, count);
    return check_kernel("k_copy_bf16_batch");
}

}  // extern "C"

template <int32_t ROWS, int32_t COLS, int32_t THREADS = 128>
__device__ __forceinline__ void tsuki_cp_async_bf16_rect_swizzled(
    const uint16_t* __restrict__ g_base,
    int64_t row_stride,
    int32_t row_base,
    int32_t row_limit,
    int32_t col_base,
    uint16_t (*smem)[COLS]
) {
    constexpr int32_t kVecsPerRow = COLS >> 3;
    constexpr int32_t kVecsTotal = ROWS * kVecsPerRow;
#pragma unroll
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < kVecsTotal; i += THREADS) {
        int32_t lr = i / kVecsPerRow;
        int32_t c8 = (i % kVecsPerRow) << 3;
        int32_t phys_c8 = (COLS == 32) ? tsuki_fa_swizzle_col32(lr, c8) : tsuki_fa_swizzle_col64(lr, c8);
        int32_t gr = row_base + lr;
        bool valid = (gr < row_limit);
        const void* g_ptr = valid
            ? static_cast<const void*>(&g_base[static_cast<int64_t>(gr) * row_stride + col_base + c8])
            : static_cast<const void*>(g_base);
        tsuki_cp_async_cg_16(&smem[lr][phys_c8], g_ptr, valid ? 16 : 0);
    }
}

// Fused 1-pass LoRA backward (rank=32):
//   grad_up += grad_scale * dy^T @ h   (FP32 atomicAdd with cyclic n_blk order)
//   dh       = dy @ up                 (BF16 register-accumulated single write)
// Reads dy only once across out_dim; BM=128, BN=64, R=32, 4 warps (128 threads), 48 KiB DynSmem.
static constexpr size_t kLoraBwdFusedSmemBytes =
    (128 * 32 + 2 * 128 * 64 + 2 * 64 * 32) * sizeof(uint16_t);

template <bool SPLIT_N>
__device__ __forceinline__ void tsuki_lora_bwd_grad_up_and_dh_bf16_r32_impl(
    const uint16_t* __restrict__ dy,
    int64_t dy_ld,
    const uint16_t* __restrict__ h,
    int64_t h_ld,
    const uint16_t* __restrict__ up,
    float* __restrict__ grad_up,
    uint16_t* __restrict__ dh,
    int64_t dh_ld,
    int32_t rows,
    int32_t out_dim,
    float grad_scale,
    int32_t s_id,
    int32_t split_n,
    float* __restrict__ dh_f32_ws,
    int32_t* __restrict__ tile_done
) {
    const int32_t m_blk = static_cast<int32_t>(blockIdx.x);
    const int32_t m_base = m_blk * 128;
    if (m_base >= rows) return;
    const int32_t num_n_blks = out_dim / 64;
    if (num_n_blks <= 0) return;

    int32_t n_blk_start = 0;
    int32_t n_blk_count = num_n_blks;
    if constexpr (SPLIT_N) {
        const int32_t base_cnt = num_n_blks / split_n;
        const int32_t rem = num_n_blks % split_n;
        n_blk_count = base_cnt + (s_id < rem ? 1 : 0);
        if (n_blk_count <= 0) return;
        n_blk_start = s_id * base_cnt + (s_id < rem ? s_id : rem);
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint16_t (*sH)[32] = reinterpret_cast<uint16_t (*)[32]>(smem_raw);
    uint16_t (*sDY)[128][64] = reinterpret_cast<uint16_t (*)[128][64]>(sH + 128);
    uint16_t (*sUP)[64][32] = reinterpret_cast<uint16_t (*)[64][32]>(sDY + 2);

    const int32_t local_0 = m_blk % n_blk_count;
    const int32_t n_blk_0 = n_blk_start + local_0;
    const int32_t n_base_0 = n_blk_0 * 64;

    tsuki_cp_async_bf16_rect_swizzled<128, 32, 128>(h, h_ld, m_base, rows, 0, sH);
    tsuki_cp_async_bf16_rect_swizzled<128, 64, 128>(dy, dy_ld, m_base, rows, n_base_0, sDY[0]);
    tsuki_cp_async_bf16_rect_swizzled<64, 32, 128>(up, 32, n_base_0, out_dim, 0, sUP[0]);
    tsuki_cp_async_commit();
    tsuki_cp_async_wait<0>();
    __syncthreads();

    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t gid = lane >> 2;
    const int32_t tid = lane & 3;

    const int32_t ld_a_row_off = lane & 15;
    const int32_t ld_a_col_off = (lane >> 4) << 3;
    const int32_t ld_trans_row_off = lane & 15;
    const int32_t ld_trans_j_off = lane >> 4;
    const int32_t dy_t_row_off = ((lane >> 4) << 3) + (lane & 7);
    const int32_t bn_w_base = warp * 16;
    const int32_t dy_t_col = bn_w_base + (((lane >> 3) & 1) << 3);

    float dh_acc[2][4][4];
#pragma unroll
    for (int32_t mh = 0; mh < 2; ++mh) {
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            dh_acc[mh][j][0] = 0.0f; dh_acc[mh][j][1] = 0.0f;
            dh_acc[mh][j][2] = 0.0f; dh_acc[mh][j][3] = 0.0f;
        }
    }

    for (int32_t step = 0; step < n_blk_count; ++step) {
        const int32_t cur = step & 1;
        const int32_t nxt = cur ^ 1;
        const int32_t n_blk = n_blk_start + ((local_0 + step) % n_blk_count);
        const int32_t n_base = n_blk * 64;
        const bool has_next = (step + 1 < n_blk_count);
        if (has_next) {
            const int32_t n_blk_next = n_blk_start + ((local_0 + step + 1) % n_blk_count);
            const int32_t n_base_next = n_blk_next * 64;
            tsuki_cp_async_bf16_rect_swizzled<128, 64, 128>(dy, dy_ld, m_base, rows, n_base_next, sDY[nxt]);
            tsuki_cp_async_bf16_rect_swizzled<64, 32, 128>(up, 32, n_base_next, out_dim, 0, sUP[nxt]);
            tsuki_cp_async_commit();
        }

        // Part A: dH[128, 32] += sDY[cur][128, 64] @ sUP[cur][64, 32]
#pragma unroll
        for (int32_t ks = 0; ks < 64; ks += 16) {
            uint32_t da0[2], da1[2], da2[2], da3[2];
#pragma unroll
            for (int32_t mh = 0; mh < 2; ++mh) {
                int32_t dy_a_row = warp * 32 + mh * 16 + ld_a_row_off;
                int32_t dy_a_col = ks + ld_a_col_off;
                tsuki_ldmatrix_x4(
                    da0[mh], da1[mh], da2[mh], da3[mh],
                    &sDY[cur][dy_a_row][tsuki_fa_swizzle_col64(dy_a_row, dy_a_col)]
                );
            }
#pragma unroll
            for (int32_t j = 0; j < 4; j += 2) {
                uint32_t ub0_0, ub1_0, ub0_1, ub1_1;
                int32_t up_row = ks + ld_trans_row_off;
                int32_t up_col = (j + ld_trans_j_off) * 8;
                tsuki_ldmatrix_x4_trans(
                    ub0_0, ub1_0, ub0_1, ub1_1,
                    &sUP[cur][up_row][tsuki_fa_swizzle_col32(up_row, up_col)]
                );
#pragma unroll
                for (int32_t mh = 0; mh < 2; ++mh) {
                    tsuki_mma_m16n8k16_bf16_f32(
                        dh_acc[mh][j][0], dh_acc[mh][j][1], dh_acc[mh][j][2], dh_acc[mh][j][3],
                        da0[mh], da1[mh], da2[mh], da3[mh], ub0_0, ub1_0
                    );
                    tsuki_mma_m16n8k16_bf16_f32(
                        dh_acc[mh][j + 1][0], dh_acc[mh][j + 1][1], dh_acc[mh][j + 1][2], dh_acc[mh][j + 1][3],
                        da0[mh], da1[mh], da2[mh], da3[mh], ub0_1, ub1_1
                    );
                }
            }
        }

        // Part B: grad_up[n_base..+64, 32] += grad_scale * sDY[cur]^T @ sH
        float gu_tile[4][4];
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            gu_tile[j][0] = 0.0f; gu_tile[j][1] = 0.0f;
            gu_tile[j][2] = 0.0f; gu_tile[j][3] = 0.0f;
        }
#pragma unroll
        for (int32_t km = 0; km < 128; km += 16) {
            uint32_t dt0, dt1, dt2, dt3;
            int32_t dy_t_row = km + dy_t_row_off;
            tsuki_ldmatrix_x4_trans(
                dt0, dt1, dt2, dt3,
                &sDY[cur][dy_t_row][tsuki_fa_swizzle_col64(dy_t_row, dy_t_col)]
            );
#pragma unroll
            for (int32_t j = 0; j < 4; j += 2) {
                uint32_t hb0_0, hb1_0, hb0_1, hb1_1;
                int32_t h_row = km + ld_trans_row_off;
                int32_t h_col = (j + ld_trans_j_off) * 8;
                tsuki_ldmatrix_x4_trans(
                    hb0_0, hb1_0, hb0_1, hb1_1,
                    &sH[h_row][tsuki_fa_swizzle_col32(h_row, h_col)]
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    gu_tile[j][0], gu_tile[j][1], gu_tile[j][2], gu_tile[j][3],
                    dt0, dt1, dt2, dt3, hb0_0, hb1_0
                );
                tsuki_mma_m16n8k16_bf16_f32(
                    gu_tile[j + 1][0], gu_tile[j + 1][1], gu_tile[j + 1][2], gu_tile[j + 1][3],
                    dt0, dt1, dt2, dt3, hb0_1, hb1_1
                );
            }
        }

        const int32_t gn0 = n_base + bn_w_base + gid;
        const int32_t gn1 = gn0 + 8;
        float* gu_row0 = grad_up + static_cast<int64_t>(gn0) * 32;
        float* gu_row1 = grad_up + static_cast<int64_t>(gn1) * 32;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
            int32_t c0 = j * 8 + tid * 2;
            atomicAdd(&gu_row0[c0], gu_tile[j][0] * grad_scale);
            atomicAdd(&gu_row0[c0 + 1], gu_tile[j][1] * grad_scale);
            atomicAdd(&gu_row1[c0], gu_tile[j][2] * grad_scale);
            atomicAdd(&gu_row1[c0 + 1], gu_tile[j][3] * grad_scale);
        }

        if (has_next) {
            tsuki_cp_async_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (!SPLIT_N) {
#pragma unroll
        for (int32_t mh = 0; mh < 2; ++mh) {
            int32_t gr0 = m_base + warp * 32 + mh * 16 + gid;
            int32_t gr1 = gr0 + 8;
            if (gr0 < rows) {
                uint16_t* dst0 = dh + static_cast<int64_t>(gr0) * dh_ld;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    int32_t c0 = j * 8 + tid * 2;
                    *reinterpret_cast<uint32_t*>(&dst0[c0]) =
                        tsuki_pack_bf16x2_f32(dh_acc[mh][j][0], dh_acc[mh][j][1]);
                }
            }
            if (gr1 < rows) {
                uint16_t* dst1 = dh + static_cast<int64_t>(gr1) * dh_ld;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    int32_t c0 = j * 8 + tid * 2;
                    *reinterpret_cast<uint32_t*>(&dst1[c0]) =
                        tsuki_pack_bf16x2_f32(dh_acc[mh][j][2], dh_acc[mh][j][3]);
                }
            }
        }
    } else {
#pragma unroll
        for (int32_t mh = 0; mh < 2; ++mh) {
            int32_t gr0 = m_base + warp * 32 + mh * 16 + gid;
            int32_t gr1 = gr0 + 8;
            if (gr0 < rows) {
                float* w0 = dh_f32_ws + static_cast<int64_t>(gr0) * 32;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    int32_t c0 = j * 8 + tid * 2;
                    atomicAdd(&w0[c0], dh_acc[mh][j][0]);
                    atomicAdd(&w0[c0 + 1], dh_acc[mh][j][1]);
                }
            }
            if (gr1 < rows) {
                float* w1 = dh_f32_ws + static_cast<int64_t>(gr1) * 32;
#pragma unroll
                for (int32_t j = 0; j < 4; ++j) {
                    int32_t c0 = j * 8 + tid * 2;
                    atomicAdd(&w1[c0], dh_acc[mh][j][2]);
                    atomicAdd(&w1[c0 + 1], dh_acc[mh][j][3]);
                }
            }
        }
        __threadfence();
        __syncthreads();
        // Reuse smem_raw[0..4) after loop & barrier so total DynSmem stays at 49,152 B.
        int32_t* s_is_last = reinterpret_cast<int32_t*>(smem_raw);
        if (threadIdx.x == 0) {
            int32_t prev = atomicAdd(&tile_done[m_blk], 1);
            int32_t last = (prev == split_n - 1) ? 1 : 0;
            if (last != 0) {
                atomicExch(&tile_done[m_blk], 0);
            }
            *s_is_last = last;
        }
        __syncthreads();
        if (*s_is_last == 0) {
            return;
        }
        for (int32_t mr = warp; mr < 128; mr += 4) {
            const int32_t gr = m_base + mr;
            if (gr < rows) {
                float* w_row = dh_f32_ws + static_cast<int64_t>(gr) * 32;
                uint16_t* dh_row = dh + static_cast<int64_t>(gr) * dh_ld;
                float val = atomicExch(&w_row[lane], 0.0f);
                float odd_val = __shfl_down_sync(0xffffffffu, val, 1);
                if ((lane & 1) == 0) {
                    *reinterpret_cast<uint32_t*>(&dh_row[lane]) =
                        tsuki_pack_bf16x2_f32(val, odd_val);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 2) void k_lora_bwd_grad_up_and_dh_bf16_r32(
    const uint16_t* __restrict__ dy,
    int64_t dy_ld,
    const uint16_t* __restrict__ h,
    int64_t h_ld,
    const uint16_t* __restrict__ up,
    float* __restrict__ grad_up,
    uint16_t* __restrict__ dh,
    int64_t dh_ld,
    int32_t rows,
    int32_t out_dim,
    float grad_scale
) {
    tsuki_lora_bwd_grad_up_and_dh_bf16_r32_impl<false>(
        dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, grad_scale,
        0, 1, nullptr, nullptr
    );
}

__global__ __launch_bounds__(128, 2) void k_lora_bwd_grad_up_and_dh_bf16_r32_splitn(
    const uint16_t* __restrict__ dy,
    int64_t dy_ld,
    const uint16_t* __restrict__ h,
    int64_t h_ld,
    const uint16_t* __restrict__ up,
    float* __restrict__ grad_up,
    uint16_t* __restrict__ dh,
    int64_t dh_ld,
    int32_t rows,
    int32_t out_dim,
    float grad_scale,
    int32_t split_n,
    float* __restrict__ dh_f32_ws,
    int32_t* __restrict__ tile_done
) {
    tsuki_lora_bwd_grad_up_and_dh_bf16_r32_impl<true>(
        dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, grad_scale,
        static_cast<int32_t>(blockIdx.y), split_n, dh_f32_ws, tile_done
    );
}

struct TsukiLoraBwdGroup3 {
    const uint16_t* dy0;
    const uint16_t* dy1;
    const uint16_t* dy2;
    const uint16_t* h0;
    const uint16_t* h1;
    const uint16_t* h2;
    const uint16_t* up0;
    const uint16_t* up1;
    const uint16_t* up2;
    float* grad_up0;
    float* grad_up1;
    float* grad_up2;
    uint16_t* dh0;
    uint16_t* dh1;
    uint16_t* dh2;
};

__device__ __forceinline__ void tsuki_select_lora_group(
    const TsukiLoraBwdGroup3& grp,
    int32_t g,
    const uint16_t*& dy,
    const uint16_t*& h,
    const uint16_t*& up,
    float*& grad_up,
    uint16_t*& dh
) {
    dy = (g == 0) ? grp.dy0 : ((g == 1) ? grp.dy1 : grp.dy2);
    h = (g == 0) ? grp.h0 : ((g == 1) ? grp.h1 : grp.h2);
    up = (g == 0) ? grp.up0 : ((g == 1) ? grp.up1 : grp.up2);
    grad_up = (g == 0) ? grp.grad_up0 : ((g == 1) ? grp.grad_up1 : grp.grad_up2);
    dh = (g == 0) ? grp.dh0 : ((g == 1) ? grp.dh1 : grp.dh2);
}

__global__ __launch_bounds__(128, 2) void k_lora_bwd_grad_up_and_dh_bf16_r32_group(
    TsukiLoraBwdGroup3 grp,
    int64_t dy_ld,
    int64_t h_ld,
    int64_t dh_ld,
    int32_t group_count,
    int32_t rows,
    int32_t out_dim,
    float grad_scale
) {
    const int32_t g = static_cast<int32_t>(blockIdx.y);
    if (g >= group_count) return;
    const uint16_t* dy = nullptr;
    const uint16_t* h = nullptr;
    const uint16_t* up = nullptr;
    float* grad_up = nullptr;
    uint16_t* dh = nullptr;
    tsuki_select_lora_group(grp, g, dy, h, up, grad_up, dh);
    tsuki_lora_bwd_grad_up_and_dh_bf16_r32_impl<false>(
        dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld,
        rows, out_dim, grad_scale, 0, 1, nullptr, nullptr
    );
}

__global__ __launch_bounds__(128, 2) void k_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn(
    TsukiLoraBwdGroup3 grp,
    int64_t dy_ld,
    int64_t h_ld,
    int64_t dh_ld,
    int32_t group_count,
    int32_t rows,
    int32_t out_dim,
    float grad_scale,
    int32_t split_n,
    float* __restrict__ dh_f32_ws,
    int32_t* __restrict__ tile_done
) {
    const int32_t gy = static_cast<int32_t>(blockIdx.y);
    const int32_t g = gy / split_n;
    const int32_t s_id = gy % split_n;
    if (g >= group_count) return;
    const uint16_t* dy = nullptr;
    const uint16_t* h = nullptr;
    const uint16_t* up = nullptr;
    float* grad_up = nullptr;
    uint16_t* dh = nullptr;
    tsuki_select_lora_group(grp, g, dy, h, up, grad_up, dh);
    const int32_t m_blks = (rows + 127) / 128;
    float* ws_g = dh_f32_ws + static_cast<int64_t>(g) * rows * 32;
    int32_t* td_g = tile_done + static_cast<int64_t>(g) * m_blks;
    tsuki_lora_bwd_grad_up_and_dh_bf16_r32_impl<true>(
        dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld,
        rows, out_dim, grad_scale, s_id, split_n, ws_g, td_g
    );
}

static int32_t tsuki_ensure_lora_bwd_smem_configured() {
    if (s_active_device < 0) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided called before tsuki_cuda_init");
        return -1;
    }
    int32_t active_dev = s_active_device;
    if (s_lora_bwd_smem_configured_dev.load(std::memory_order_acquire) == active_dev) {
        return 0;
    }
    int32_t rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kLoraBwdFusedSmemBytes)
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32, carveout)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32_splitn,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kLoraBwdFusedSmemBytes)
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32_splitn, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32_splitn,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32_splitn, carveout)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32_group,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kLoraBwdFusedSmemBytes)
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32_group, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32_group,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32_group, carveout)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kLoraBwdFusedSmemBytes)
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn, maxSmem)"
    );
    if (rc != 0) return rc;
    rc = check_cuda(
        cudaFuncSetAttribute(
            k_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        ),
        "cudaFuncSetAttribute(k_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn, carveout)"
    );
    if (rc != 0) return rc;
    s_lora_bwd_smem_configured_dev.store(active_dev, std::memory_order_release);
    return 0;
}

static int32_t tsuki_ensure_lora_splitn_ws_locked(int32_t rows, int32_t group_count = 1) {
    if (rows <= 0 || group_count <= 0) {
        set_error_str("tsuki_ensure_lora_splitn_ws_locked invalid rows/group_count");
        return -3;
    }
    const int64_t rows_64 = static_cast<int64_t>(rows);
    const int64_t group_64 = static_cast<int64_t>(group_count);
    const int64_t total_rows_64 = rows_64 * group_64;
    const int64_t total_blks_64 = ((rows_64 + 127) / 128) * group_64;
    const int64_t max_i32 = static_cast<int64_t>((std::numeric_limits<int32_t>::max)());
    if (total_rows_64 > max_i32 || total_blks_64 > max_i32) {
        set_error_str("tsuki_ensure_lora_splitn_ws_locked workspace row/block count overflow");
        return -3;
    }
    const int32_t total_rows = static_cast<int32_t>(total_rows_64);
    const int32_t total_blks = static_cast<int32_t>(total_blks_64);
    if (total_rows > s_lora_dh_f32_ws_rows) {
        if (s_lora_dh_f32_ws != nullptr) {
            int32_t rc = check_cuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(lora_dh_ws)");
            if (rc != 0) return rc;
            cudaFree(s_lora_dh_f32_ws);
            s_lora_dh_f32_ws = nullptr;
            s_lora_dh_f32_ws_rows = 0;
        }
        const size_t bytes = static_cast<size_t>(total_rows) * 32 * sizeof(float);
        float* ptr = nullptr;
        int32_t rc = check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc(lora_dh_f32_ws)");
        if (rc != 0) return rc;
        rc = check_cuda(cudaMemset(ptr, 0, bytes), "cudaMemset(lora_dh_f32_ws)");
        if (rc != 0) {
            cudaFree(ptr);
            return rc;
        }
        s_lora_dh_f32_ws = ptr;
        s_lora_dh_f32_ws_rows = total_rows;
    }
    if (total_blks > s_lora_tile_done_ws_blks) {
        if (s_lora_tile_done_ws != nullptr) {
            int32_t rc = check_cuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(lora_tile_ws)");
            if (rc != 0) return rc;
            cudaFree(s_lora_tile_done_ws);
            s_lora_tile_done_ws = nullptr;
            s_lora_tile_done_ws_blks = 0;
        }
        const size_t bytes = static_cast<size_t>(total_blks) * sizeof(int32_t);
        int32_t* ptr = nullptr;
        int32_t rc = check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc(lora_tile_done_ws)");
        if (rc != 0) return rc;
        rc = check_cuda(cudaMemset(ptr, 0, bytes), "cudaMemset(lora_tile_done_ws)");
        if (rc != 0) {
            cudaFree(ptr);
            return rc;
        }
        s_lora_tile_done_ws = ptr;
        s_lora_tile_done_ws_blks = total_blks;
    }
    return 0;
}

static int32_t tsuki_validate_lora_bwd_fused_args(
    const uint16_t* dy,
    int64_t dy_ld,
    const uint16_t* h,
    int64_t h_ld,
    const uint16_t* up,
    const float* grad_up,
    const uint16_t* dh,
    int64_t dh_ld,
    int32_t rows,
    int32_t out_dim,
    bool check_grad_up
) {
    if (rows < 0 || out_dim < 0 || (out_dim % 64) != 0 || (dy_ld & 7) != 0 || (h_ld & 7) != 0 || (dh_ld & 7) != 0) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided invalid dims/strides");
        return -3;
    }
    if (dy_ld < out_dim || h_ld < 32 || dh_ld < 32) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided stride smaller than width");
        return -3;
    }
    if (rows == 0 || out_dim == 0) return 1;
    if (!dy || !h || !up || !dh || (check_grad_up && !grad_up)) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided null pointer");
        return -3;
    }
    if (!tsuki_is_aligned16(dy) || !tsuki_is_aligned16(h) || !tsuki_is_aligned16(up) || !tsuki_is_aligned16(dh)) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided misaligned 16B pointer");
        return -3;
    }
    return 0;
}

extern "C" {

int32_t tsuki_lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided(
    const uint16_t* dy,
    int64_t dy_ld,
    const uint16_t* h,
    int64_t h_ld,
    const uint16_t* up,
    float* grad_up,
    uint16_t* dh,
    int64_t dh_ld,
    int32_t rows,
    int32_t out_dim,
    float grad_scale,
    int32_t split_n
) {
    if (split_n <= 0) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided invalid split_n");
        return -3;
    }
    int32_t v = tsuki_validate_lora_bwd_fused_args(
        dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, true
    );
    if (v != 0) return (v > 0) ? 0 : v;
    int32_t cfg_rc = tsuki_ensure_lora_bwd_smem_configured();
    if (cfg_rc != 0) return cfg_rc;

    const int32_t num_n_blks = out_dim / 64;
    const int32_t eff_split_n = (split_n < num_n_blks) ? split_n : num_n_blks;
    if (eff_split_n <= 1) {
        dim3 grid(static_cast<unsigned int>((rows + 127) / 128), 1, 1);
        dim3 block(128, 1, 1);
        k_lora_bwd_grad_up_and_dh_bf16_r32<<<grid, block, kLoraBwdFusedSmemBytes>>>(
            dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, grad_scale
        );
        return check_kernel("k_lora_bwd_grad_up_and_dh_bf16_r32");
    }

    std::lock_guard<std::mutex> lk(s_lora_splitn_ws_mu);
    int32_t ws_rc = tsuki_ensure_lora_splitn_ws_locked(rows);
    if (ws_rc != 0) return ws_rc;
    dim3 grid(static_cast<unsigned int>((rows + 127) / 128), static_cast<unsigned int>(eff_split_n), 1);
    dim3 block(128, 1, 1);
    k_lora_bwd_grad_up_and_dh_bf16_r32_splitn<<<grid, block, kLoraBwdFusedSmemBytes>>>(
        dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, grad_scale,
        eff_split_n, s_lora_dh_f32_ws, s_lora_tile_done_ws
    );
    return check_kernel("k_lora_bwd_grad_up_and_dh_bf16_r32_splitn");
}

int32_t tsuki_lora_bwd_grad_up_and_dh_bf16_r32_strided(
    const uint16_t* dy,
    int64_t dy_ld,
    const uint16_t* h,
    int64_t h_ld,
    const uint16_t* up,
    float* grad_up,
    uint16_t* dh,
    int64_t dh_ld,
    int32_t rows,
    int32_t out_dim,
    float grad_scale
) {
    return tsuki_lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided(
        dy, dy_ld, h, h_ld, up, grad_up, dh, dh_ld, rows, out_dim, grad_scale, 1
    );
}

int32_t tsuki_lora_bwd_autotune_query(
    int32_t rows,
    int32_t out_dim,
    int32_t* out_cached
) {
    if (out_cached == nullptr) {
        set_error_str("tsuki_lora_bwd_autotune_query null out_cached");
        return -3;
    }
    *out_cached = 0;
    if (rows < 64 || out_dim <= 0 || (out_dim % 64) != 0) {
        return 0;
    }
    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        int32_t rc = check_cuda(cudaGetDevice(&dev_id), "cudaGetDevice(lora_bwd_query)");
        if (rc != 0) return rc;
    }
    LoraBwdTuneKey key{dev_id, rows, out_dim};
    std::lock_guard<std::mutex> lk(s_lora_bwd_tune_mu);
    auto it = s_lora_bwd_tune_cache.find(key);
    if (it != s_lora_bwd_tune_cache.end()) {
        *out_cached = it->second;
    }
    return 0;
}

int32_t tsuki_lora_bwd_autotune_select_strided(
    const uint16_t* dy,
    int64_t dy_ld,
    const uint16_t* h,
    int64_t h_ld,
    const uint16_t* up,
    uint16_t* dh,
    int64_t dh_ld,
    int32_t rows,
    int32_t out_dim,
    float grad_scale,
    int32_t verbose,
    int32_t* out_mode
) {
    if (out_mode == nullptr) {
        set_error_str("tsuki_lora_bwd_autotune_select_strided null out_mode");
        return -3;
    }
    *out_mode = -1;
    if (rows < 64 || out_dim <= 0 || (out_dim % 64) != 0 || (dy_ld & 7) != 0 || (h_ld & 7) != 0 || (dh_ld & 7) != 0) {
        return 0;
    }
    if (dy_ld < out_dim || h_ld < 32 || dh_ld < 32) {
        return 0;
    }
    if (!dy || !h || !up || !dh) {
        set_error_str("tsuki_lora_bwd_autotune_select_strided null pointer");
        return -3;
    }
    if (!tsuki_is_aligned16(dy) || !tsuki_is_aligned16(h) || !tsuki_is_aligned16(up) || !tsuki_is_aligned16(dh)) {
        return 0;
    }
    // Never cache fallback when output aliases an input buffer.
    if (dh == dy || dh == h || dh == up) {
        *out_mode = -1;
        return 0;
    }

    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        int32_t rc = check_cuda(cudaGetDevice(&dev_id), "cudaGetDevice(lora_bwd_autotune)");
        if (rc != 0) return rc;
    }
    LoraBwdTuneKey key{dev_id, rows, out_dim};
    {
        std::lock_guard<std::mutex> lk(s_lora_bwd_tune_mu);
        auto it = s_lora_bwd_tune_cache.find(key);
        if (it != s_lora_bwd_tune_cache.end()) {
            *out_mode = it->second;
            return 0;
        }
    }

    int32_t sm_count = 1;
    int32_t rc = check_cuda(
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id),
        "cudaDeviceGetAttribute(sm_count)"
    );
    if (rc != 0) return rc;
    if (sm_count < 1) sm_count = 1;

    float* grad_up_tmp = nullptr;
    const size_t gu_bytes = static_cast<size_t>(out_dim) * 32 * sizeof(float);
    rc = check_cuda(cudaMalloc(&grad_up_tmp, gu_bytes), "cudaMalloc(lora_autotune_gu_tmp)");
    if (rc != 0) return rc;
    rc = check_cuda(cudaMemset(grad_up_tmp, 0, gu_bytes), "cudaMemset(lora_autotune_gu_tmp)");
    if (rc != 0) {
        cudaFree(grad_up_tmp);
        return rc;
    }

    cudaEvent_t ev_s = nullptr;
    cudaEvent_t ev_e = nullptr;
    rc = check_cuda(cudaEventCreate(&ev_s), "cudaEventCreate(lora_bwd_s)");
    if (rc != 0) {
        cudaFree(grad_up_tmp);
        return rc;
    }
    rc = check_cuda(cudaEventCreate(&ev_e), "cudaEventCreate(lora_bwd_e)");
    if (rc != 0) {
        cudaEventDestroy(ev_s);
        cudaFree(grad_up_tmp);
        return rc;
    }

    auto time_gpu_op = [&](auto&& fn, float* out_ms) -> int32_t {
        constexpr int kWarmup = 1;
        constexpr int kIters = 3;
        for (int i = 0; i < kWarmup; ++i) {
            int32_t r = fn();
            if (r != 0) return r;
        }
        int32_t r = check_cuda(cudaEventRecord(ev_s, nullptr), "cudaEventRecord(lora_bwd_s)");
        if (r != 0) return r;
        for (int i = 0; i < kIters; ++i) {
            r = fn();
            if (r != 0) return r;
        }
        r = check_cuda(cudaEventRecord(ev_e, nullptr), "cudaEventRecord(lora_bwd_e)");
        if (r != 0) return r;
        r = check_cuda(cudaEventSynchronize(ev_e), "cudaEventSynchronize(lora_bwd_e)");
        if (r != 0) return r;
        float ms = 0.0f;
        r = check_cuda(cudaEventElapsedTime(&ms, ev_s, ev_e), "cudaEventElapsedTime(lora_bwd)");
        if (r != 0) return r;
        *out_ms = ms / static_cast<float>(kIters);
        return 0;
    };

    float ms_cublas = 0.0f;
    rc = time_gpu_op([&]() -> int32_t {
        int32_t r1 = tsuki_gemm_bf16_f32out_strided(
            dy, static_cast<int32_t>(dy_ld),
            h, static_cast<int32_t>(h_ld),
            grad_up_tmp, 32,
            out_dim, 32, rows,
            1, 0, grad_scale, 1.0f
        );
        if (r1 != 0) return r1;
        return tsuki_gemm_bf16_strided(
            rows, 32, out_dim,
            dy, static_cast<int32_t>(dy_ld), 0,
            up, 32, 0,
            dh, static_cast<int32_t>(dh_ld),
            1.0f, 0.0f
        );
    }, &ms_cublas);

    static constexpr int32_t kCandidateSplits[5] = {1, 2, 4, 8, 16};
    float split_ms[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t m_blks = (rows + 127) / 128;
    const int32_t num_n_blks = out_dim / 64;

    int32_t best_split = 0;
    float best_fused_ms = 0.0f;
    for (int i = 0; i < 5 && rc == 0; ++i) {
        const int32_t sp = kCandidateSplits[i];
        if (sp > 1 && (sp > num_n_blks || m_blks * sp > 4 * sm_count)) {
            continue;
        }
        rc = time_gpu_op([&]() -> int32_t {
            return tsuki_lora_bwd_grad_up_and_dh_bf16_r32_splitn_strided(
                dy, dy_ld, h, h_ld, up, grad_up_tmp, dh, dh_ld, rows, out_dim, grad_scale, sp
            );
        }, &split_ms[i]);
        if (rc != 0) break;
        if (split_ms[i] > 0.0f) {
            if (best_split == 0 || split_ms[i] < best_fused_ms * (best_split == 1 && sp > 1 ? 0.99f : 1.0f)) {
                best_split = sp;
                best_fused_ms = split_ms[i];
            }
        }
    }

    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    cudaFree(grad_up_tmp);
    if (rc != 0) return rc;

    const int32_t selected = (best_split > 0 && best_fused_ms > 0.0f && ms_cublas > 0.0f && best_fused_ms < ms_cublas * 0.98f)
        ? best_split
        : -1;
    {
        std::lock_guard<std::mutex> lk(s_lora_bwd_tune_mu);
        s_lora_bwd_tune_cache[key] = selected;
    }
    if (verbose != 0) {
        std::fprintf(
            stderr,
            "[lora-bwd-autotune] dev=%d sm=%d shape=(rows=%d,out_dim=%d) cublas=%.3fms split(1=%.3f,2=%.3f,4=%.3f,8=%.3f,16=%.3f) -> %s",
            dev_id, sm_count, rows, out_dim, ms_cublas,
            split_ms[0], split_ms[1], split_ms[2], split_ms[3], split_ms[4],
            (selected < 0) ? "cublas" : "fused_split"
        );
        if (selected > 0) {
            std::fprintf(stderr, "%d", selected);
        }
        std::fprintf(stderr, "\n");
    }
    *out_mode = selected;
    return 0;
}

int32_t tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided(
    const uint16_t* const* dy_ptrs,
    int64_t dy_ld,
    const uint16_t* const* h_ptrs,
    int64_t h_ld,
    const uint16_t* const* up_ptrs,
    float* const* grad_up_ptrs,
    uint16_t* const* dh_ptrs,
    int64_t dh_ld,
    int32_t group_count,
    int32_t rows,
    int32_t out_dim,
    float grad_scale,
    int32_t split_n
) {
    if (group_count <= 0 || group_count > 3) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided group_count must be in 1..=3");
        return -3;
    }
    if (split_n <= 0) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided invalid split_n");
        return -3;
    }
    if (!dy_ptrs || !h_ptrs || !up_ptrs || !grad_up_ptrs || !dh_ptrs) {
        set_error_str("tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided null pointer array");
        return -3;
    }
    TsukiLoraBwdGroup3 grp{};
    for (int32_t g = 0; g < group_count; ++g) {
        int32_t v = tsuki_validate_lora_bwd_fused_args(
            dy_ptrs[g], dy_ld, h_ptrs[g], h_ld, up_ptrs[g], grad_up_ptrs[g], dh_ptrs[g], dh_ld,
            rows, out_dim, true
        );
        if (v != 0) return (v > 0) ? 0 : v;
    }
    grp.dy0 = dy_ptrs[0];
    grp.h0 = h_ptrs[0];
    grp.up0 = up_ptrs[0];
    grp.grad_up0 = grad_up_ptrs[0];
    grp.dh0 = dh_ptrs[0];
    if (group_count > 1) {
        grp.dy1 = dy_ptrs[1];
        grp.h1 = h_ptrs[1];
        grp.up1 = up_ptrs[1];
        grp.grad_up1 = grad_up_ptrs[1];
        grp.dh1 = dh_ptrs[1];
    }
    if (group_count > 2) {
        grp.dy2 = dy_ptrs[2];
        grp.h2 = h_ptrs[2];
        grp.up2 = up_ptrs[2];
        grp.grad_up2 = grad_up_ptrs[2];
        grp.dh2 = dh_ptrs[2];
    }
    int32_t cfg_rc = tsuki_ensure_lora_bwd_smem_configured();
    if (cfg_rc != 0) return cfg_rc;

    const int32_t num_n_blks = out_dim / 64;
    const int32_t eff_split_n = (split_n < num_n_blks) ? split_n : num_n_blks;
    if (eff_split_n <= 1) {
        dim3 grid(static_cast<unsigned int>((rows + 127) / 128), static_cast<unsigned int>(group_count), 1);
        dim3 block(128, 1, 1);
        k_lora_bwd_grad_up_and_dh_bf16_r32_group<<<grid, block, kLoraBwdFusedSmemBytes>>>(
            grp, dy_ld, h_ld, dh_ld, group_count, rows, out_dim, grad_scale
        );
        return check_kernel("k_lora_bwd_grad_up_and_dh_bf16_r32_group");
    }

    std::lock_guard<std::mutex> lk(s_lora_splitn_ws_mu);
    int32_t ws_rc = tsuki_ensure_lora_splitn_ws_locked(rows, group_count);
    if (ws_rc != 0) return ws_rc;
    dim3 grid(
        static_cast<unsigned int>((rows + 127) / 128),
        static_cast<unsigned int>(group_count * eff_split_n),
        1
    );
    dim3 block(128, 1, 1);
    k_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn<<<grid, block, kLoraBwdFusedSmemBytes>>>(
        grp, dy_ld, h_ld, dh_ld, group_count, rows, out_dim, grad_scale,
        eff_split_n, s_lora_dh_f32_ws, s_lora_tile_done_ws
    );
    return check_kernel("k_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn");
}

int32_t tsuki_lora_bwd_group_autotune_query(
    int32_t group_count,
    int32_t rows,
    int32_t out_dim,
    int32_t* out_cached
) {
    if (out_cached == nullptr) {
        set_error_str("tsuki_lora_bwd_group_autotune_query null out_cached");
        return -3;
    }
    *out_cached = 0;
    if (group_count <= 0 || group_count > 3 || rows < 64 || out_dim <= 0 || (out_dim % 64) != 0) {
        return 0;
    }
    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        int32_t rc = check_cuda(cudaGetDevice(&dev_id), "cudaGetDevice(lora_bwd_group_query)");
        if (rc != 0) return rc;
    }
    LoraBwdGroupTuneKey key{dev_id, group_count, rows, out_dim};
    std::lock_guard<std::mutex> lk(s_lora_bwd_group_tune_mu);
    auto it = s_lora_bwd_group_tune_cache.find(key);
    if (it != s_lora_bwd_group_tune_cache.end()) {
        *out_cached = it->second;
    }
    return 0;
}

int32_t tsuki_lora_bwd_group_autotune_select_strided(
    const uint16_t* const* dy_ptrs,
    int64_t dy_ld,
    const uint16_t* const* h_ptrs,
    int64_t h_ld,
    const uint16_t* const* up_ptrs,
    uint16_t* const* dh_ptrs,
    int64_t dh_ld,
    int32_t group_count,
    int32_t rows,
    int32_t out_dim,
    float grad_scale,
    int32_t verbose,
    int32_t* out_mode
) {
    if (out_mode == nullptr) {
        set_error_str("tsuki_lora_bwd_group_autotune_select_strided null out_mode");
        return -3;
    }
    *out_mode = -1;
    if (group_count <= 0 || group_count > 3 || rows < 64 || out_dim <= 0 || (out_dim % 64) != 0
        || (dy_ld & 7) != 0 || (h_ld & 7) != 0 || (dh_ld & 7) != 0) {
        return 0;
    }
    if (dy_ld < out_dim || h_ld < 32 || dh_ld < 32) {
        return 0;
    }
    if (!dy_ptrs || !h_ptrs || !up_ptrs || !dh_ptrs) {
        set_error_str("tsuki_lora_bwd_group_autotune_select_strided null pointer array");
        return -3;
    }
    for (int32_t g = 0; g < group_count; ++g) {
        if (!dy_ptrs[g] || !h_ptrs[g] || !up_ptrs[g] || !dh_ptrs[g]) {
            set_error_str("tsuki_lora_bwd_group_autotune_select_strided null element pointer");
            return -3;
        }
        if (!tsuki_is_aligned16(dy_ptrs[g]) || !tsuki_is_aligned16(h_ptrs[g])
            || !tsuki_is_aligned16(up_ptrs[g]) || !tsuki_is_aligned16(dh_ptrs[g])) {
            return 0;
        }
        for (int32_t j = 0; j < group_count; ++j) {
            if (dh_ptrs[g] == dy_ptrs[j] || dh_ptrs[g] == h_ptrs[j] || dh_ptrs[g] == up_ptrs[j]
                || (g != j && dh_ptrs[g] == dh_ptrs[j])) {
                *out_mode = -1;
                return 0;
            }
        }
    }

    int32_t dev_id = s_active_device;
    if (dev_id < 0) {
        int32_t rc = check_cuda(cudaGetDevice(&dev_id), "cudaGetDevice(lora_bwd_group_autotune)");
        if (rc != 0) return rc;
    }
    LoraBwdGroupTuneKey key{dev_id, group_count, rows, out_dim};
    {
        std::lock_guard<std::mutex> lk(s_lora_bwd_group_tune_mu);
        auto it = s_lora_bwd_group_tune_cache.find(key);
        if (it != s_lora_bwd_group_tune_cache.end()) {
            *out_mode = it->second;
            return 0;
        }
    }

    int32_t sm_count = 1;
    int32_t rc = check_cuda(
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_id),
        "cudaDeviceGetAttribute(sm_count)"
    );
    if (rc != 0) return rc;
    if (sm_count < 1) sm_count = 1;

    float* grad_up_tmp = nullptr;
    const size_t gu_elems_per = static_cast<size_t>(out_dim) * 32;
    const size_t gu_bytes = static_cast<size_t>(group_count) * gu_elems_per * sizeof(float);
    rc = check_cuda(cudaMalloc(&grad_up_tmp, gu_bytes), "cudaMalloc(lora_group_autotune_gu_tmp)");
    if (rc != 0) return rc;
    rc = check_cuda(cudaMemset(grad_up_tmp, 0, gu_bytes), "cudaMemset(lora_group_autotune_gu_tmp)");
    if (rc != 0) {
        cudaFree(grad_up_tmp);
        return rc;
    }
    float* gu_ptrs[3] = {
        grad_up_tmp,
        grad_up_tmp + gu_elems_per,
        grad_up_tmp + 2 * gu_elems_per,
    };

    cudaEvent_t ev_s = nullptr;
    cudaEvent_t ev_e = nullptr;
    rc = check_cuda(cudaEventCreate(&ev_s), "cudaEventCreate(lora_bwd_group_s)");
    if (rc != 0) {
        cudaFree(grad_up_tmp);
        return rc;
    }
    rc = check_cuda(cudaEventCreate(&ev_e), "cudaEventCreate(lora_bwd_group_e)");
    if (rc != 0) {
        cudaEventDestroy(ev_s);
        cudaFree(grad_up_tmp);
        return rc;
    }

    auto time_gpu_op = [&](auto&& fn, float* out_ms) -> int32_t {
        constexpr int kWarmup = 1;
        constexpr int kIters = 3;
        for (int i = 0; i < kWarmup; ++i) {
            int32_t r = fn();
            if (r != 0) return r;
        }
        int32_t r = check_cuda(cudaEventRecord(ev_s, nullptr), "cudaEventRecord(lora_bwd_group_s)");
        if (r != 0) return r;
        for (int i = 0; i < kIters; ++i) {
            r = fn();
            if (r != 0) return r;
        }
        r = check_cuda(cudaEventRecord(ev_e, nullptr), "cudaEventRecord(lora_bwd_group_e)");
        if (r != 0) return r;
        r = check_cuda(cudaEventSynchronize(ev_e), "cudaEventSynchronize(lora_bwd_group_e)");
        if (r != 0) return r;
        float ms = 0.0f;
        r = check_cuda(cudaEventElapsedTime(&ms, ev_s, ev_e), "cudaEventElapsedTime(lora_bwd_group)");
        if (r != 0) return r;
        *out_ms = ms / static_cast<float>(kIters);
        return 0;
    };

    float ms_cublas = 0.0f;
    rc = time_gpu_op([&]() -> int32_t {
        for (int32_t g = 0; g < group_count; ++g) {
            int32_t r1 = tsuki_gemm_bf16_f32out_strided(
                dy_ptrs[g], static_cast<int32_t>(dy_ld),
                h_ptrs[g], static_cast<int32_t>(h_ld),
                gu_ptrs[g], 32,
                out_dim, 32, rows,
                1, 0, grad_scale, 1.0f
            );
            if (r1 != 0) return r1;
            int32_t r2 = tsuki_gemm_bf16_strided(
                rows, 32, out_dim,
                dy_ptrs[g], static_cast<int32_t>(dy_ld), 0,
                up_ptrs[g], 32, 0,
                dh_ptrs[g], static_cast<int32_t>(dh_ld),
                1.0f, 0.0f
            );
            if (r2 != 0) return r2;
        }
        return 0;
    }, &ms_cublas);

    static constexpr int32_t kCandidateSplits[4] = {1, 2, 4, 8};
    float split_ms[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int32_t m_blks = (rows + 127) / 128;
    const int32_t num_n_blks = out_dim / 64;

    int32_t best_split = 0;
    float best_fused_ms = 0.0f;
    for (int i = 0; i < 4 && rc == 0; ++i) {
        const int32_t sp = kCandidateSplits[i];
        if (sp > 2 && (sp > num_n_blks || m_blks * group_count * sp > 4 * sm_count)) {
            continue;
        }
        if (sp == 2 && sp > num_n_blks) {
            continue;
        }
        rc = time_gpu_op([&]() -> int32_t {
            return tsuki_lora_bwd_grad_up_and_dh_bf16_r32_group_splitn_strided(
                dy_ptrs, dy_ld, h_ptrs, h_ld, up_ptrs, gu_ptrs, dh_ptrs, dh_ld,
                group_count, rows, out_dim, grad_scale, sp
            );
        }, &split_ms[i]);
        if (rc != 0) break;
        if (split_ms[i] > 0.0f) {
            if (best_split == 0 || split_ms[i] < best_fused_ms * (best_split == 1 && sp > 1 ? 0.99f : 1.0f)) {
                best_split = sp;
                best_fused_ms = split_ms[i];
            }
        }
    }

    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    cudaFree(grad_up_tmp);
    if (rc != 0) return rc;

    const int32_t selected = (best_split > 0 && best_fused_ms > 0.0f && ms_cublas > 0.0f && best_fused_ms < ms_cublas * 0.98f)
        ? best_split
        : -1;
    {
        std::lock_guard<std::mutex> lk(s_lora_bwd_group_tune_mu);
        s_lora_bwd_group_tune_cache[key] = selected;
    }
    if (verbose != 0) {
        std::fprintf(
            stderr,
            "[lora-bwd-group-autotune] dev=%d sm=%d g=%d shape=(rows=%d,out_dim=%d) cublas=%.3fms split(1=%.3f,2=%.3f,4=%.3f,8=%.3f) -> %s",
            dev_id, sm_count, group_count, rows, out_dim, ms_cublas,
            split_ms[0], split_ms[1], split_ms[2], split_ms[3],
            (selected < 0) ? "cublas" : "group_split"
        );
        if (selected > 0) {
            std::fprintf(stderr, "%d", selected);
        }
        std::fprintf(stderr, "\n");
    }
    *out_mode = selected;
    return 0;
}

}  // extern "C"
