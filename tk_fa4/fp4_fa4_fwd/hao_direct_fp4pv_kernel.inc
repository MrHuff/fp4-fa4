#pragma once

struct alignas(16) hao_direct_q1_scale_slot {
    float raw_max[128];
};

template <typename C>
struct hao_direct_q1_max_config : C {
    static constexpr int HAO_DIRECT_MX_MAX_SAMPLE_STRIDE =
        C::HAO_DIRECT_MX_Q1_MAX_SAMPLE_STRIDE;
};

template <typename C, int Stage>
struct hao_direct_pair_scale_stage_config : C {
    static constexpr int HAO_DIRECT_MX_PAIR_SCALE_REUSE =
        ((C::HAO_DIRECT_MX_PAIR_SCALE_STAGE_MASK & (1 << Stage))
             ? C::HAO_DIRECT_MX_PAIR_SCALE_REUSE
             : 0) |
        ((C::HAO_DIRECT_MX_Q3_SCALE_REUSE_STAGE_MASK & (1 << Stage))
             ? 2
             : 0) |
        (C::HAO_DIRECT_MX_LAGGED_Q1_SCALE ? 1 : 0) |
        (C::HAO_DIRECT_MX_Q1_SCALE_OFFLOAD ? 1 : 0);
    static constexpr int HAO_DIRECT_MX_Q1_PAIR_PROBE =
        (C::HAO_DIRECT_MX_PAIR_SCALE_STAGE_MASK & (1 << Stage))
            ? C::HAO_DIRECT_MX_Q1_PAIR_PROBE
            : 0;
    static constexpr int HAO_DIRECT_MX_MODE23_NATIVE_DENSITY =
        !(C::HAO_DIRECT_MX_MODE23_NATIVE_STAGE_MASK & (1 << Stage))
            ? 0
            : (C::HAO_DIRECT_MX_Q1_SELF_MAX == 3 ||
         C::HAO_DIRECT_MX_Q1_SELF_MAX == 4) && Stage == 0 &&
                !C::HAO_DIRECT_MX_MODE23_SELF_STAGE0_NATIVE
            ? 0
            : C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY;
    static constexpr uint32_t
        HAO_DIRECT_MX_MODE23_NATIVE_DENSITY3_QUARTER_MASK =
            (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY3_STAGE_MASK &
             (1 << Stage))
                ? C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY3_QUARTER_MASK
                : 0;
    static constexpr bool HAO_DIRECT_MX_MODE23_EARLY_NATIVE =
        C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE &&
        (C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_STAGE_MASK &
         (1 << Stage));
};

__device__ __forceinline__ float hao_direct_max3_f32(
    float a,
    float b,
    float c
) {
    float result;
    asm volatile(
        "{max.f32 %0, %1, %2, %3;}"
        : "=f"(result)
        : "f"(a), "f"(b), "f"(c));
    return result;
}

// A full software-scanned quarter has 32 scores plus its initial -infinity.
// A ternary maximum consumes these 33 operands in 16 instructions. Keeping
// -infinity as an operand also preserves an all-NaN quarter's previous result.
__device__ __forceinline__ float hao_direct_dense_quarter_max(const score_quarter_regs &scores) {
    const float p0 = hao_direct_max3_f32(scores.v0.x, scores.v0.y, scores.v1.x);
    const float p1 = hao_direct_max3_f32(scores.v1.y, scores.v2.x, scores.v2.y);
    const float p2 = hao_direct_max3_f32(scores.v3.x, scores.v3.y, scores.v4.x);
    const float p3 = hao_direct_max3_f32(scores.v4.y, scores.v5.x, scores.v5.y);
    const float p4 = hao_direct_max3_f32(scores.v6.x, scores.v6.y, scores.v7.x);
    const float p5 = hao_direct_max3_f32(scores.v7.y, scores.v8.x, scores.v8.y);
    const float p6 = hao_direct_max3_f32(scores.v9.x, scores.v9.y, scores.v10.x);
    const float p7 = hao_direct_max3_f32(scores.v10.y, scores.v11.x, scores.v11.y);
    const float p8 = hao_direct_max3_f32(scores.v12.x, scores.v12.y, scores.v13.x);
    const float p9 = hao_direct_max3_f32(scores.v13.y, scores.v14.x, scores.v14.y);
    const float p10 = hao_direct_max3_f32(scores.v15.x, scores.v15.y, base_types::constants<float>::neg_infty());
    const float p11 = hao_direct_max3_f32(p0, p1, p2);
    const float p12 = hao_direct_max3_f32(p3, p4, p5);
    const float p13 = hao_direct_max3_f32(p6, p7, p8);
    const float p14 = hao_direct_max3_f32(p9, p10, p11);
    return hao_direct_max3_f32(p12, p13, p14);
}

template <typename C>
__device__ __forceinline__ void hao_direct_reduce_q1_score_quarter(
    score_quarter_regs &scores,
    float &result
) {
    if constexpr (C::HAO_DIRECT_MX_Q1_MAX_SAMPLE_STRIDE == 2) {
        float p0 = hao_direct_max3_f32(
            result, scores.v0.x, scores.v0.y);
        float p1 = hao_direct_max3_f32(
            result, scores.v2.x, scores.v2.y);
        float p2 = hao_direct_max3_f32(
            result, scores.v4.x, scores.v4.y);
        float p3 = hao_direct_max3_f32(
            result, scores.v6.x, scores.v6.y);
        p0 = hao_direct_max3_f32(p0, scores.v8.x, scores.v8.y);
        p1 = hao_direct_max3_f32(p1, scores.v10.x, scores.v10.y);
        p2 = hao_direct_max3_f32(p2, scores.v12.x, scores.v12.y);
        p3 = hao_direct_max3_f32(p3, scores.v14.x, scores.v14.y);
        p0 = hao_direct_max3_f32(p0, p1, p2);
        result = hao_direct_max3_f32(result, p0, p3);
    } else if constexpr (
        C::HAO_DIRECT_MX_Q1_MAX_SAMPLE_STRIDE == 3) {
        float p0 = hao_direct_max3_f32(
            result, scores.v0.x, scores.v0.y);
        float p1 = hao_direct_max3_f32(
            result, scores.v1.x, scores.v1.y);
        float p2 = hao_direct_max3_f32(
            result, scores.v2.x, scores.v2.y);
        float p3 = hao_direct_max3_f32(
            result, scores.v4.x, scores.v4.y);
        p0 = hao_direct_max3_f32(p0, scores.v5.x, scores.v5.y);
        p1 = hao_direct_max3_f32(p1, scores.v6.x, scores.v6.y);
        p2 = hao_direct_max3_f32(p2, scores.v8.x, scores.v8.y);
        p3 = hao_direct_max3_f32(p3, scores.v9.x, scores.v9.y);
        p0 = hao_direct_max3_f32(p0, scores.v10.x, scores.v10.y);
        p1 = hao_direct_max3_f32(p1, scores.v12.x, scores.v12.y);
        p2 = hao_direct_max3_f32(p2, scores.v13.x, scores.v13.y);
        p3 = hao_direct_max3_f32(p3, scores.v14.x, scores.v14.y);
        p0 = hao_direct_max3_f32(p0, p1, p2);
        result = hao_direct_max3_f32(result, p0, p3);
    } else {
        upstream_reduce_score_quarter<hao_direct_q1_max_config<C>>(
            scores, result);
    }
}

template <int ProbeCount>
__device__ __forceinline__ float hao_direct_q1_pair_scale_probe(
    const score_quarter_regs &scores
) {
    static_assert(
        ProbeCount == 4 || ProbeCount == 8 || ProbeCount == 16);
    constexpr float NEG_INF =
        base_types::constants<float>::neg_infty();
    if constexpr (ProbeCount == 4) {
        const float p0 = hao_direct_max3_f32(
            scores.v0.x, scores.v4.x, scores.v8.x);
        return hao_direct_max3_f32(
            NEG_INF, p0, scores.v12.x);
    } else if constexpr (ProbeCount == 8) {
        const float p0 = hao_direct_max3_f32(
            NEG_INF, scores.v0.x, scores.v0.y);
        const float p1 = hao_direct_max3_f32(
            NEG_INF, scores.v4.x, scores.v4.y);
        const float p2 = hao_direct_max3_f32(
            NEG_INF, scores.v8.x, scores.v8.y);
        const float p3 = hao_direct_max3_f32(
            NEG_INF, scores.v12.x, scores.v12.y);
        return hao_direct_max3_f32(
            NEG_INF,
            hao_direct_max3_f32(p0, p1, p2),
            p3);
    } else {
        float p0 = hao_direct_max3_f32(
            NEG_INF, scores.v0.x, scores.v0.y);
        float p1 = hao_direct_max3_f32(
            NEG_INF, scores.v2.x, scores.v2.y);
        float p2 = hao_direct_max3_f32(
            NEG_INF, scores.v4.x, scores.v4.y);
        float p3 = hao_direct_max3_f32(
            NEG_INF, scores.v6.x, scores.v6.y);
        p0 = hao_direct_max3_f32(p0, scores.v8.x, scores.v8.y);
        p1 = hao_direct_max3_f32(p1, scores.v10.x, scores.v10.y);
        p2 = hao_direct_max3_f32(p2, scores.v12.x, scores.v12.y);
        p3 = hao_direct_max3_f32(p3, scores.v14.x, scores.v14.y);
        return hao_direct_max3_f32(
            NEG_INF,
            hao_direct_max3_f32(p0, p1, p2),
            p3);
    }
}

__device__ __forceinline__ void hao_direct_fp4pv_wait(
    semaphore &sem,
    int phase
) {
    const uint32_t mbar_ptr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sem));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "HAO_DIRECT_FP4PV_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 "
#if TK_HAO_DIRECT_WAIT_HINT == 10000000
        "P1, [%0], %1, 10000000;\n"
#else
        "P1, [%0], %1;\n"
#endif
        "@P1 bra.uni HAO_DIRECT_FP4PV_WAIT_DONE;\n"
        "bra.uni HAO_DIRECT_FP4PV_WAIT;\n"
        "HAO_DIRECT_FP4PV_WAIT_DONE:\n"
        "}\n"
        :: "r"(mbar_ptr), "r"(phase)
        : "memory");
}

template <typename C>
__device__ __forceinline__ void hao_direct_publish_row_stats(semaphore &full) {
    if constexpr (C::HAO_DIRECT_DENSE_ONLINE_MX || C::HAO_DIRECT_SHIFTLESS_ROW_STATS) {
        // Each of the 128 reader lanes releases its own row's stores.
        arrive(full);
    } else {
        __threadfence_block();
        if (warp::elect_leader()) {
            arrive(full);
        }
    }
}

template <typename C, typename G>
__device__ __forceinline__ void hao_direct_n96_lifecycle_stamp(
    const G &g,
    int slot,
    int value
) {
#if TK_HAO_DIRECT_N96_LIFECYCLE_DEBUG
    if constexpr (
        C::HAO_DIRECT_TWO_RESIDENT_D128 ||
        C::HAO_DIRECT_SM103_GROUP2) {
        if (
            ((!C::HAO_DIRECT_SM103_GROUP2 && blockIdx.x == 0) ||
             (C::HAO_DIRECT_SM103_GROUP2 &&
              cluster_ctarank() == 0)) &&
            warp::laneid() == 0 &&
            g.lifecycle_debug != nullptr) {
            reinterpret_cast<volatile int *>(
                g.lifecycle_debug)[slot] = value;
        }
    }
#else
    (void)g;
    (void)slot;
    (void)value;
#endif
}

template <typename C, typename G>
__device__ __forceinline__ void hao_direct_group2_trap(
    const G &g,
    int stage
) {
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        if (stage == g.group2_trap_stage &&
            blockIdx.x == 0 && cluster_ctarank() == 0 &&
            warp::laneid() == 0) {
            asm volatile("trap;");
        }
    }
}

template <typename C>
struct hao_direct_task {
    int batch;
    int head;
    int kv_head;
    int pair;
    int qtile0;
    int qtile1;
};

template <typename C>
__device__ __forceinline__ hao_direct_task<C>
hao_direct_decode_task(int logical_job) {
    constexpr int QUERY_TILES_PER_JOB = C::QUERY_TILES_PER_JOB;
    constexpr int PAIRS_PER_BATCH =
        C::QUERY_TILES / QUERY_TILES_PER_JOB;
    const int batch =
        logical_job / (C::HEADS * PAIRS_PER_BATCH);
    const int local =
        logical_job % (C::HEADS * PAIRS_PER_BATCH);
    int head;
    int pair;
    if constexpr (C::TASK_ORDER == 1) {
        head = local / PAIRS_PER_BATCH;
        pair = local % PAIRS_PER_BATCH;
    } else {
        head = local % C::HEADS;
        pair = local / C::HEADS;
    }
    if constexpr (C::HAO_DIRECT_CAUSAL) {
        // Long causal jobs run first so persistent CTAs do not finish with
        // one straggling wave of the largest triangular tiles.
        pair = PAIRS_PER_BATCH - 1 - pair;
    }
    const int qtile0 = pair * QUERY_TILES_PER_JOB;
    const int qtile1 =
        C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
            ? qtile0
            : qtile0 + 1;
    const int kv_head = head / C::QUERIES_PER_KV_HEAD;
    return {batch, head, kv_head, pair, qtile0, qtile1};
}

template <typename C>
__device__ __forceinline__ int hao_direct_logical_job_start() {
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        return int(blockIdx.x) / C::CLUSTER_SIZE;
    }
    return int(blockIdx.x);
}

template <typename C>
__device__ __forceinline__ int hao_direct_logical_job_stride() {
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        return int(gridDim.x) / C::CLUSTER_SIZE;
    }
    return int(gridDim.x);
}

template <typename C>
__device__ __forceinline__ int hao_direct_query_tile(
    const hao_direct_task<C> &task,
    int stage
) {
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        return task.qtile0 +
            stage * C::CLUSTER_SIZE + cluster_ctarank();
    }
    if constexpr (C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY) {
        return task.qtile0;
    }
    return stage == 0 ? task.qtile0 : task.qtile1;
}

template <typename C>
__device__ __forceinline__ int hao_direct_key_tiles(
    const hao_direct_task<C> &task
) {
    if constexpr (C::HAO_DIRECT_CAUSAL) {
        // The two adjacent query stages share one pipeline length. Stage 0
        // masks the final tile completely while stage 1 masks its diagonal.
        return hao_direct_query_tile<C>(
                   task, C::QUERY_STAGES - 1) +
            1;
    }
    return C::N_TILES;
}

template <typename C>
__device__ __forceinline__ void hao_direct_arrive_rank0(
    semaphore &bar
) {
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        tma::cluster::arrive(bar, 0);
    } else {
        arrive(bar);
    }
}

template <typename C>
__device__ __forceinline__ bool hao_direct_publication_leader() {
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        return warp::laneid() == 0;
    }
    return warp::elect_leader();
}

template <typename C>
struct globals_fp4pv_hao_direct {
    using Parent = globals_fp4pv_upstream_fp8pv<C>;
    using q_tile = typename Parent::q_tile;
    using q_sc_tile = std::conditional_t<
        C::HAO_DIRECT_NV_QK_COMPACT_FOLDED_SCALES,
        st_hf<1, 256, false>,
        std::conditional_t<
            C::HAO_DIRECT_NVFP4_QK,
            typename Parent::q_sc_tile,
            st_hf<1, 256, false>>>;
    using k_tile = std::conditional_t<
        C::HAO_DIRECT_SM103_GROUP2,
        st_fp4e2m1_2<C::Nb / C::CLUSTER_SIZE, C::Dqk / 2>,
        typename Parent::k_tile>;
    using k_sc_tile = std::conditional_t<
        C::HAO_DIRECT_NV_QK_COMPACT_FOLDED_SCALES,
        st_hf<1, 256, false>,
        std::conditional_t<
            C::HAO_DIRECT_NVFP4_QK,
            typename Parent::k_sc_tile,
            st_hf<1, 256, false>>>;
    using o_tile = typename Parent::o_tile;
    using q_gl = typename Parent::q_gl;
    using q_sc_gl = gl<
        half, -1, -1, -1, 256,
        tma::descriptor<q_sc_tile, dim::ROW>>;
    using q_sg_gl = typename Parent::q_sg_gl;
    using k_gl = gl<
        fp4e2m1_2, -1, -1, -1, -1,
        tma::descriptor<k_tile, dim::ROW>>;
    using k_sc_gl = gl<
        half, -1, -1, -1, 256,
        tma::descriptor<k_sc_tile, dim::ROW>>;
    using k_sg_gl = typename Parent::k_sg_gl;
    using o_gl = typename Parent::o_gl;
    using lse_gl = typename Parent::lse_gl;
    using v_fp4_tile = std::conditional_t<
        C::HAO_DIRECT_SM103_GROUP2,
        st_fp4e2m1_2<C::Dvo / C::CLUSTER_SIZE, C::Nb / 2>,
        st_fp4e2m1_2<
            C::Dvo,
            C::HAO_DIRECT_SM103_N256 || C::Nb == 96
                ? 64
                : C::Nb / 2>>;
    using v_fp4_compact_tile = st_fp4e2m1_2<C::Dvo, C::Nb / 2>;
    using v_fp4_gl_tile = std::conditional_t<
        C::HAO_DIRECT_SM103_N256_COMPACT_V,
        v_fp4_compact_tile,
        v_fp4_tile>;
    using v_sc_tile = std::conditional_t<
        C::HAO_DIRECT_NVFP4_PV,
        st_hf<2, 256, false>,
        st_hf<1, 256, false>>;
    using p_sc_tile = std::conditional_t<
        C::HAO_DIRECT_SM103_N256,
        st_hf<4, 256, false>,
        v_sc_tile>;
    using v_fp4_gl = gl<
        fp4e2m1_2, -1, -1, -1, -1,
        tma::descriptor<v_fp4_gl_tile, dim::ROW>>;
    using v_sc_gl = gl<
        half, -1, -1, -1, 256,
        tma::descriptor<v_sc_tile, dim::ROW>>;

    q_gl q;
    q_sc_gl q_sc;
    q_sg_gl q_sg;
    k_gl k;
    k_sc_gl k_sc;
    k_sg_gl k_sg;
    v_fp4_gl v_fp4;
    v_sc_gl v_sc;
    float v_global_decode = 1.0f;
    o_gl o;
    lse_gl lse;
    int disable_lse_store = 0;
    int *lifecycle_debug = nullptr;
    int group2_trap_stage = -1;
    // Optional compact forward-to-backward handoff in query-contiguous
    // [batch, head, key_tile, query_row] order.
    uint32_t *p_scale_output = nullptr;
    const uint32_t *dense_qk_scale_flags = nullptr;
};

static constexpr int HaoDirectScaleScanBlocks = 128;

// NVFP4 uses unsigned E4M3 block scales. The tensor-core encoding reserves
// 0x7f for NaN and requires a zero high bit. If all bytes are below 0x80,
// adding one cannot carry between bytes and identifies exactly 0x7f.
__device__ __forceinline__ uint32_t hao_direct_invalid_ue4m3_bytes(uint32_t bits) {
    return (bits | (bits + 0x01010101u)) & 0x80808080u;
}

template <int Blocks>
__global__ void hao_direct_check_dense_qk_scales(
    const uint4 *q, size_t q_words, const uint4 *k, size_t k_words,
    const float *q_global, size_t q_heads, const float *k_global, size_t k_heads,
    uint32_t *block_flags
) {
    const size_t start = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(Blocks) * blockDim.x;
    uint32_t bad = 0;
    auto scan_local = [&](const uint4 *src, size_t size) {
        for (size_t i = start; i < size; i += stride) {
            const uint4 v = src[i];
            bad |= hao_direct_invalid_ue4m3_bytes(v.x) | hao_direct_invalid_ue4m3_bytes(v.y) |
                   hao_direct_invalid_ue4m3_bytes(v.z) | hao_direct_invalid_ue4m3_bytes(v.w);
        }
    };
    auto scan_global = [&](const float *src, size_t size) {
        for (size_t i = start; i < size; i += stride) {
            // Two values in this interval give a finite nonnegative combined
            // QK decode at D128. All other scalars use the ordinary selector.
            const float v = src[i];
            bad |= !(v >= 0.f && v <= 0x1p60f);
        }
    };
    scan_local(q, q_words);
    scan_local(k, k_words);
    scan_global(q_global, q_heads);
    scan_global(k_global, k_heads);
    const int block_bad = __syncthreads_or(bad != 0);
    if (threadIdx.x == 0) block_flags[blockIdx.x] = block_bad;
}

template <typename C>
__device__ __forceinline__ float qk_scale_log2(
    const globals_fp4pv_hao_direct<C> &g,
    int b,
    int q_head,
    int kv_head
) {
    static_assert(C::Dqk == 64 || C::Dqk == 128);
    constexpr float LOG2E_OVER_SQRT_D =
        C::Dqk == 64
            ? 0.18033688011112042f
            : (C::HAO_DIRECT_DENSE_ONLINE_MX
                   ? 0.12751743082459868f  // log2(e) / sqrt(128)
                   : 0.1275170599133291f); // released scale for other routes
    float q_scale = 0.0f;
    float k_scale = 0.0f;
    if (warp::laneid() == 0) {
        q_scale = g.q_sg[{b, q_head, 0, 0}];
        k_scale = g.k_sg[{b, kv_head, 0, 0}];
    }
    q_scale = __shfl_sync(0xffffffffu, q_scale, 0);
    k_scale = __shfl_sync(0xffffffffu, k_scale, 0);
    return LOG2E_OVER_SQRT_D * q_scale * k_scale;
}

template <typename C>
struct hao_direct_n256_v_padded_payload {
    using G = globals_fp4pv_hao_direct<C>;
    typename G::v_fp4_tile
        segment[C::HAO_DIRECT_SM103_WIDE_SEGMENTS];
};

template <typename C>
struct hao_direct_n256_v_compact_payload {
    using G = globals_fp4pv_hao_direct<C>;
    typename G::v_fp4_compact_tile tile;
};

template <typename C>
using hao_direct_n256_v_payload = std::conditional_t<
    C::HAO_DIRECT_SM103_N256_COMPACT_V,
    hao_direct_n256_v_compact_payload<C>,
    hao_direct_n256_v_padded_payload<C>>;

template <typename C>
union hao_direct_fp4_kv_payload_slot {
    using G = globals_fp4pv_hao_direct<C>;
    typename G::k_tile k;
    std::conditional_t<
        C::HAO_DIRECT_SM103_N256,
        hao_direct_n256_v_payload<C>,
        typename G::v_fp4_tile> v;
};

template <typename C>
struct hao_direct_n256_k_scale {
    using G = globals_fp4pv_hao_direct<C>;
    typename G::k_sc_tile half[2];
};

template <typename C>
struct hao_direct_n256_v_scale {
    using G = globals_fp4pv_hao_direct<C>;
    typename G::v_sc_tile
        segment[C::HAO_DIRECT_SM103_WIDE_SEGMENTS];
};

template <typename C>
union hao_direct_fp4_kv_scale_slot {
    using G = globals_fp4pv_hao_direct<C>;
    std::conditional_t<
        C::HAO_DIRECT_SM103_N256,
        hao_direct_n256_k_scale<C>,
        typename G::k_sc_tile> k;
    std::conditional_t<
        C::HAO_DIRECT_SM103_N256,
        hao_direct_n256_v_scale<C>,
        typename G::v_sc_tile> v;
};

template <typename C>
struct hao_direct_q3_smem_slot {
    uint32_t word[8][C::Mb];
};

struct hao_direct_q3_fp8_words {
    uint32_t word[8];
};

struct hao_direct_nv_denom_half_snapshot {
    uint32_t word[2][4];
    uint32_t scale_half;
};

struct hao_direct_nv_first_payload_smem {
    uint32_t word[128][8];
};

struct hao_direct_mx_denom_payload_smem {
    // Four padding words keep every row 16-byte aligned while rotating row
    // starts over eight shared-memory bank groups.
    uint32_t word[128][20];
};

using hao_direct_n256_output_prefix_smem = st_fl<16, 128, false>;

using hao_direct_sparse_p_tile = st_fp4e2m1_2<128, 32>;

struct hao_direct_sparse_selector_lut {
    uint8_t data[256];
};

struct hao_direct_sparse_p {
    static constexpr bool SPARSE = true;
    uint32_t addr;
    hao_direct_sparse_p_tile *payload;
    uint32_t tail_addr;
    hao_direct_sparse_p_tile *tail_payload;
    sv_hf<128> *metadata_halves;
    hao_direct_sparse_selector_lut *selector_lut;
};

template <typename P>
concept hao_direct_sparse_p_type =
    std::is_same_v<
        std::remove_cv_t<P>,
        hao_direct_sparse_p>;

template <typename C>
struct hao_direct_pipeline_smem_layout {
    using G = globals_fp4pv_hao_direct<C>;
    using Payload = hao_direct_fp4_kv_payload_slot<C>;
    using Scale = hao_direct_fp4_kv_scale_slot<C>;
    static constexpr int ALIGNMENT = 1024;
    static constexpr int align_up(int offset) {
        return ((offset + ALIGNMENT - 1) / ALIGNMENT) *
               ALIGNMENT;
    }
    static constexpr int append(int offset, int bytes) {
        return align_up(offset) + bytes;
    }
    static constexpr int bytes() {
        int offset = C::HAO_DIRECT_SHARED_P_LOOKAHEAD
            ? C::QUERY_STAGES * int(sizeof(st_fp4e2m1_2<128, 64>))
            : 0;
        offset = append(
            offset,
            C::QUERY_STAGES * int(sizeof(typename G::q_tile)));
        offset = append(
            offset,
            C::QUERY_STAGES * int(sizeof(typename G::q_sc_tile)));
        offset = append(
            offset, C::KV_STAGES * int(sizeof(Payload)));
        offset = append(
            offset, C::KV_STAGES * int(sizeof(Scale)));
        if constexpr (C::HAO_DIRECT_SPARSE_PV) {
            offset = append(
                offset,
                (C::HAO_DIRECT_SPARSE_SPLIT_K128 ? 4 : 2) *
                    int(sizeof(hao_direct_sparse_p_tile)));
            offset = append(
                offset,
                4 * int(sizeof(sv_hf<C::Mb>)));
            if constexpr (
                C::HAO_DIRECT_SPARSE_SELECTOR_MODE >= 4) {
                offset = append(
                    offset,
                    int(sizeof(hao_direct_sparse_selector_lut)));
            }
        }
        offset = append(
            offset,
            C::QUERY_STAGES * int(sizeof(typename G::o_tile)));
        offset = append(
            offset,
            C::QUERY_STAGES * int(sizeof(typename G::p_sc_tile)));
        offset = append(
            offset, C::QUERY_STAGES * int(sizeof(sv_fl<C::Mb>)));
        offset = append(
            offset, C::QUERY_STAGES * int(sizeof(sv_fl<C::Mb>)));
        if constexpr (C::HAO_DIRECT_MX_ALTERNATE_LSE_STAT) {
            offset = append(
                offset,
                C::QUERY_STAGES * int(sizeof(sv_fl<C::Mb>)));
        }
        offset = append(offset, 2 * int(sizeof(sv_fl<C::Mb>)));
        if constexpr (
            C::HAO_DIRECT_NV_DENOM_SMEM_HANDOFF ||
            C::HAO_DIRECT_MX_DENOM_EARLY_SMEM) {
            offset = append(
                offset,
                C::QUERY_STAGES *
                    int(sizeof(hao_direct_nv_first_payload_smem)));
        }
        if constexpr (C::HAO_DIRECT_MX_DENOM_PAYLOAD_SMEM) {
            offset = append(
                offset,
                C::QUERY_STAGES *
                    int(sizeof(hao_direct_mx_denom_payload_smem)));
        }
        if constexpr (C::HAO_DIRECT_MX_DUAL_Q3_SMEM_WG) {
            offset = append(
                offset,
                C::QUERY_STAGES *
                    int(sizeof(hao_direct_q3_smem_slot<C>)));
        }
        if constexpr (
            C::HAO_DIRECT_SM103_N256_DUAL_QUERY &&
            C::Nb == 256 &&
            !C::HAO_DIRECT_SM103_N256_PREFIX_REGS) {
            offset = append(
                offset,
                int(sizeof(hao_direct_n256_output_prefix_smem)));
        }
        return offset + ALIGNMENT;
    }
};

template <bool Wait = true>
__device__ __forceinline__ void hao_direct_load_tmem_x16_to_regs(
    uint32_t source_addr,
    float2 (&values)[8]
) {
    const uint32_t address = source_addr +
        ((warpgroup::warpid() * 32) << 16);
    asm volatile(
        "{tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];}"
        : "=f"(values[0].x), "=f"(values[0].y),
          "=f"(values[1].x), "=f"(values[1].y),
          "=f"(values[2].x), "=f"(values[2].y),
          "=f"(values[3].x), "=f"(values[3].y),
          "=f"(values[4].x), "=f"(values[4].y),
          "=f"(values[5].x), "=f"(values[5].y),
          "=f"(values[6].x), "=f"(values[6].y),
          "=f"(values[7].x), "=f"(values[7].y)
        : "r"(address));
    if constexpr (Wait) {
        tensor_load_wait();
    }
}

__device__ __forceinline__ void hao_direct_restore_regs_x16_to_tmem(
    uint32_t destination_addr,
    const float2 (&values)[8]
) {
    const uint32_t address = destination_addr +
        ((warpgroup::warpid() * 32) << 16);
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};}"
        :: "f"(values[0].x), "f"(values[0].y),
           "f"(values[1].x), "f"(values[1].y),
           "f"(values[2].x), "f"(values[2].y),
           "f"(values[3].x), "f"(values[3].y),
           "f"(values[4].x), "f"(values[4].y),
           "f"(values[5].x), "f"(values[5].y),
           "f"(values[6].x), "f"(values[6].y),
           "f"(values[7].x), "f"(values[7].y),
           "r"(address));
    tensor_store_wait();
    tensor_after_thread_sync();
    warpgroup::sync(1);
}

__device__ __forceinline__ void
hao_direct_restore_regs_x16_to_tmem_async(
    uint32_t destination_addr,
    const float2 (&values)[8]
) {
    const uint32_t address = destination_addr +
        ((warpgroup::warpid() * 32) << 16);
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};}"
        :: "f"(values[0].x), "f"(values[0].y),
           "f"(values[1].x), "f"(values[1].y),
           "f"(values[2].x), "f"(values[2].y),
           "f"(values[3].x), "f"(values[3].y),
           "f"(values[4].x), "f"(values[4].y),
           "f"(values[5].x), "f"(values[5].y),
           "f"(values[6].x), "f"(values[6].y),
           "f"(values[7].x), "f"(values[7].y),
           "r"(address));
}

template <typename C, typename Output>
__device__ __forceinline__ void hao_direct_correct_output_stripe(
    Output &output, int row_group, float correction
) {
    if constexpr (!C::HAO_DIRECT_DENSE_ONLINE_MX) {
        upstream_correct_output_stripe<C>(output, row_group, correction, false);
    } else {
        const float2 scale = {correction, correction};
        // Issue independent 16-column loads before waiting on either stripe.
        #pragma unroll
        for (int col = 0; col < C::Dvo; col += 32) {
            float2 stripes[2][8];
            #pragma unroll
            for (int stripe = 0; stripe < 2; ++stripe) {
                hao_direct_load_tmem_x16_to_regs<false>(
                    output.addr + col + 16 * stripe, stripes[stripe]);
            }
            tensor_load_wait();
            #pragma unroll
            for (int stripe = 0; stripe < 2; ++stripe) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    stripes[stripe][i] = __fmul2_rn(stripes[stripe][i], scale);
                }
                hao_direct_restore_regs_x16_to_tmem_async(
                    output.addr + col + 16 * stripe, stripes[stripe]);
            }
        }
        tensor_store_wait();
        // Publish the corrected accumulator before signaling readiness for PV.
        tensor_before_thread_sync();
    }
}

template <typename Scratch>
__device__ __forceinline__ void hao_direct_save_tmem_x16_to_smem(
    uint32_t source_addr,
    Scratch &scratch
) {
    static_assert(Scratch::rows == 16 && Scratch::cols == 128);
    float2 values[8];
    hao_direct_load_tmem_x16_to_regs(source_addr, values);
    const int row = warpgroup::laneid();
    #pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        scratch[{pair * 2 + 0, row}] = values[pair].x;
        scratch[{pair * 2 + 1, row}] = values[pair].y;
    }
    tensor_after_thread_sync();
    warpgroup::sync(1);
}

template <typename Scratch>
__device__ __forceinline__ void hao_direct_restore_smem_x16_to_tmem(
    uint32_t destination_addr,
    const Scratch &scratch
) {
    static_assert(Scratch::rows == 16 && Scratch::cols == 128);
    float2 values[8];
    const int row = warpgroup::laneid();
    #pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = scratch[{pair * 2 + 0, row}];
        values[pair].y = scratch[{pair * 2 + 1, row}];
    }
    const uint32_t address = destination_addr +
        ((warpgroup::warpid() * 32) << 16);
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};}"
        :: "f"(values[0].x), "f"(values[0].y),
           "f"(values[1].x), "f"(values[1].y),
           "f"(values[2].x), "f"(values[2].y),
           "f"(values[3].x), "f"(values[3].y),
           "f"(values[4].x), "f"(values[4].y),
           "f"(values[5].x), "f"(values[5].y),
           "f"(values[6].x), "f"(values[6].y),
           "f"(values[7].x), "f"(values[7].y),
           "r"(address));
    tensor_store_wait();
    tensor_after_thread_sync();
    warpgroup::sync(1);
}

template <typename C>
__device__ __forceinline__ void hao_direct_store_q3_fp8_smem(
    hao_direct_q3_smem_slot<C> &dst,
    int row_group,
    const score_quarter_regs &scores
) {
    static_assert(
        sizeof(score_quarter_regs) == 16 * sizeof(float2));
    const int row = row_group * 32 + warp::laneid();
    const float2 *values =
        reinterpret_cast<const float2 *>(&scores);
    #pragma unroll
    for (int word = 0; word < 8; ++word) {
        dst.word[word][row] =
            upstream_pack_fp8_four(
                values[2 * word],
                values[2 * word + 1]);
    }
}

template <typename C>
__device__ __forceinline__ void hao_direct_load_q3_fp8_smem(
    score_quarter_regs &scores,
    const hao_direct_q3_smem_slot<C> &src,
    int row_group
) {
    static_assert(
        sizeof(score_quarter_regs) == 16 * sizeof(float2));
    const int row = row_group * 32 + warp::laneid();
    hao_direct_q3_fp8_words packed_words;
    #pragma unroll
    for (int word = 0; word < 8; ++word) {
        packed_words.word[word] = src.word[word][row];
    }
    float2 *values = reinterpret_cast<float2 *>(&scores);
    #pragma unroll
    for (int word = 0; word < 8; ++word) {
        const uint32_t packed = packed_words.word[word];
        uint32_t half_lo;
        uint32_t half_hi;
        asm volatile(
            "{\n"
            ".reg .b16 lo, hi;\n"
            "mov.b32 {lo, hi}, %2;\n"
            "cvt.rn.f16x2.e4m3x2 %0, lo;\n"
            "cvt.rn.f16x2.e4m3x2 %1, hi;\n"
            "}\n"
            : "=r"(half_lo), "=r"(half_hi)
            : "r"(packed));
        values[2 * word] = __half22float2(
            *reinterpret_cast<const half_2 *>(&half_lo));
        values[2 * word + 1] = __half22float2(
            *reinterpret_cast<const half_2 *>(&half_hi));
    }
}

template <typename P>
__device__ __forceinline__ void hao_direct_store_q3_fp8_tmem(
    const P &p,
    int row_group,
    const score_quarter_regs &scores
) {
    static_assert(
        sizeof(score_quarter_regs) == 16 * sizeof(float2));
    const float2 *values =
        reinterpret_cast<const float2 *>(&scores);
    hao_direct_q3_fp8_words packed;
    #pragma unroll
    for (int word = 0; word < 8; ++word) {
        packed.word[word] =
            upstream_pack_fp8_four(
                values[2 * word],
                values[2 * word + 1]);
    }
    const uint32_t addr =
        p.addr + (row_group * 32 << 16) + 8;
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x8.b32 "
        "[%0], {%1,%2,%3,%4,%5,%6,%7,%8};}"
        :: "r"(addr),
           "r"(packed.word[0]), "r"(packed.word[1]),
           "r"(packed.word[2]), "r"(packed.word[3]),
           "r"(packed.word[4]), "r"(packed.word[5]),
           "r"(packed.word[6]), "r"(packed.word[7]));
}

template <typename P>
__device__ __forceinline__ void hao_direct_load_q3_fp8_tmem(
    hao_direct_q3_fp8_words &packed,
    const P &p,
    int row_group
) {
    const uint32_t addr =
        p.addr + (row_group * 32 << 16) + 8;
    asm volatile(
        "{tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];}"
        : "=r"(packed.word[0]), "=r"(packed.word[1]),
          "=r"(packed.word[2]), "=r"(packed.word[3]),
          "=r"(packed.word[4]), "=r"(packed.word[5]),
          "=r"(packed.word[6]), "=r"(packed.word[7])
        : "r"(addr));
}

__device__ __forceinline__ void hao_direct_unpack_q3_fp8_words(
    score_quarter_regs &scores,
    const hao_direct_q3_fp8_words &packed_words
) {
    float2 *values = reinterpret_cast<float2 *>(&scores);
    #pragma unroll
    for (int word = 0; word < 8; ++word) {
        const uint32_t packed = packed_words.word[word];
        uint32_t half_lo;
        uint32_t half_hi;
        asm volatile(
            "{\n"
            ".reg .b16 lo, hi;\n"
            "mov.b32 {lo, hi}, %2;\n"
            "cvt.rn.f16x2.e4m3x2 %0, lo;\n"
            "cvt.rn.f16x2.e4m3x2 %1, hi;\n"
            "}\n"
            : "=r"(half_lo), "=r"(half_hi)
            : "r"(packed));
        values[2 * word] = __half22float2(
            *reinterpret_cast<const half_2 *>(&half_lo));
        values[2 * word + 1] = __half22float2(
            *reinterpret_cast<const half_2 *>(&half_hi));
    }
}

template <typename TT, typename ST>
__device__ __forceinline__ void hao_direct_load_mxfp4_scale_ranklocal(
    TT &dst,
    const ST &src
) {
    auto &source =
        *reinterpret_cast<const st_fp8e8m0<32, 16, false> *>(
            &src.data[0]);
    fp4pv_load_mxnv_scale_async_ranklocal(dst, source);
}

template <typename C, typename TT, typename ST>
__device__ __forceinline__ void hao_direct_load_mxfp4_scale_cluster(
    TT &dst,
    const ST &src
) {
    auto &source =
        *reinterpret_cast<const st_fp8e8m0<32, 16, false> *>(
            &src.data[0]);
    fp4pv_load_mxnv_scale_async_cluster<C>(dst, source);
}

template <int Half, bool Wait = true>
__device__ __forceinline__ void
hao_direct_store_mxfp4_p_scale_half_packed(
    uint32_t page_addr,
    int reader_warp,
    uint32_t packed
) {
    static_assert(Half == 0 || Half == 1);
    full_tt_fp8e8m0<16> page(page_addr);
    fp4pv_store_mxfp4_scale_tmem_32x32b_x1(
        page, reader_warp, packed);
    if constexpr (Wait) {
        fp4pv_tmem_store_wait();
    }
}

template <int Chunk>
__device__ __forceinline__ void
hao_direct_store_n256_fixed_p_scale_direct(
    uint32_t scale_base,
    int reader_warp
) {
    static_assert(Chunk >= 0 && Chunk < 3);
    constexpr uint32_t E8M0_ONE_K96 = 0x007f7f7fu;
    constexpr uint32_t E8M0_ONE_K64 = 0x00007f7fu;
    hao_direct_store_mxfp4_p_scale_half_packed<0, false>(
        scale_base + 4 * Chunk,
        reader_warp,
        Chunk < 2 ? E8M0_ONE_K96 : E8M0_ONE_K64);
}

template <int Half, bool Wait = true>
__device__ __forceinline__ void
hao_direct_store_mxfp4_p_scale_half_register(
    uint32_t page_addr,
    int reader_warp,
    uint8_t first_quarter,
    uint8_t second_quarter
) {
    static_assert(Half == 0 || Half == 1);
    uint32_t packed =
        static_cast<uint32_t>(first_quarter) |
        (static_cast<uint32_t>(second_quarter) << 8);
    if constexpr (Half == 1) {
        packed <<= 16;
    }
    hao_direct_store_mxfp4_p_scale_half_packed<Half, Wait>(
        page_addr, reader_warp, packed);
}

template <typename PScale>
__device__ __forceinline__ void
hao_direct_store_mxfp4_scale_byte_linear(
    PScale &p_scale_smem,
    int row,
    int quarter,
    uint8_t e8m0
) {
    const uint32_t base = __cvta_generic_to_shared(
        &reinterpret_cast<uint8_t &>(p_scale_smem.data[0]));
    const uint32_t address =
        base + static_cast<uint32_t>((row & 127) * 4 + quarter);
    asm volatile(
        "st.shared.b8 [%0], %1;"
        :: "r"(address), "r"(static_cast<uint32_t>(e8m0)));
}

template <typename PScale>
__device__ __forceinline__ uint8_t
hao_direct_load_mxfp4_scale_byte_linear(
    PScale &p_scale_smem,
    int row,
    int quarter
) {
    const uint32_t base = __cvta_generic_to_shared(
        &reinterpret_cast<uint8_t &>(p_scale_smem.data[0]));
    const uint32_t address =
        base + static_cast<uint32_t>((row & 127) * 4 + quarter);
    uint32_t e8m0;
    asm volatile(
        "ld.shared.u8 %0, [%1];"
        : "=r"(e8m0)
        : "r"(address));
    return static_cast<uint8_t>(e8m0);
}

template <typename PScale>
__device__ __forceinline__ uint8_t
hao_direct_load_mxfp4_scale_byte_swizzled(
    PScale &p_scale_smem,
    int row,
    int quarter
) {
    const int source = fp4pv_scale_swizzle_idx(row & 127, quarter);
    const uint32_t base = __cvta_generic_to_shared(
        &reinterpret_cast<uint8_t &>(p_scale_smem.data[0]));
    uint32_t e8m0;
    asm volatile(
        "ld.shared.u8 %0, [%1];"
        : "=r"(e8m0)
        : "r"(base + static_cast<uint32_t>(source)));
    return static_cast<uint8_t>(e8m0);
}

template <int Chunk, typename PScale>
__device__ __forceinline__ void
hao_direct_store_n192_p_scale_direct(
    uint32_t scale_base,
    PScale &p_scale_smem,
    int reader_warp
) {
    static_assert(Chunk == 0 || Chunk == 1);
    const int row = reader_warp * 32 + warp::laneid();
    constexpr int Quarter = Chunk * 3;
    const uint32_t packed =
        static_cast<uint32_t>(
            hao_direct_load_mxfp4_scale_byte_swizzled(
                p_scale_smem, row, Quarter)) |
        (static_cast<uint32_t>(
             hao_direct_load_mxfp4_scale_byte_swizzled(
                 p_scale_smem, row, Quarter + 1)) << 8) |
        (static_cast<uint32_t>(
             hao_direct_load_mxfp4_scale_byte_swizzled(
                 p_scale_smem, row, Quarter + 2)) << 16);
    hao_direct_store_mxfp4_p_scale_half_packed<0, false>(
        scale_base + 4 * Chunk,
        reader_warp,
        packed);
}

template <typename PScale>
__device__ __forceinline__ uint32_t
hao_direct_load_mxfp4_scale_word_linear(
    PScale &p_scale_smem,
    int row
) {
    const uint32_t base = __cvta_generic_to_shared(
        &reinterpret_cast<uint8_t &>(p_scale_smem.data[0]));
    const uint32_t address =
        base + static_cast<uint32_t>((row & 127) * 4);
    uint32_t packed;
    asm volatile(
        "ld.shared.b32 %0, [%1];"
        : "=r"(packed)
        : "r"(address));
    return packed;
}

template <
    int Half,
    bool Wait = true,
    bool LinearScratch = false,
    typename PScale>
__device__ __forceinline__ void
hao_direct_store_mxfp4_p_scale_half_direct(
    uint32_t page_addr,
    PScale &p_scale_smem,
    int reader_warp
) {
    static_assert(Half == 0 || Half == 1);
    uint32_t packed;
    if constexpr (LinearScratch) {
        packed = hao_direct_load_mxfp4_scale_word_linear(
            p_scale_smem, reader_warp * 32 + warp::laneid());
    } else {
        packed = fp4pv_load_mxfp4_scale_word_swizzled(
            p_scale_smem, reader_warp * 32 + warp::laneid());
    }
    if constexpr (Half == 0) {
        packed &= 0x0000ffffu;
    } else {
        packed &= 0xffff0000u;
    }
    hao_direct_store_mxfp4_p_scale_half_packed<Half, Wait>(
        page_addr, reader_warp, packed);
}

template <int Chunk, typename ST>
__device__ __forceinline__ void hao_direct_load_nvfp4_scale_ranklocal(
    uint32_t dst_addr,
    const ST &src
) {
    static_assert(Chunk == 0 || Chunk == 1);
    full_tt_fp8e4m3<16> dst(dst_addr);
    fp4pv_load_q_scale_chunk_ranklocal(dst, src, Chunk);
}

template <int Half, typename PScale>
__device__ __forceinline__ void
hao_direct_store_nvfp4_p_scale_half_direct(
    uint32_t page_addr,
    PScale &p_scale_smem,
    int reader_warp
) {
    static_assert(Half == 0 || Half == 1);
    const uint32_t base = __cvta_generic_to_shared(
        &reinterpret_cast<uint8_t &>(p_scale_smem.data[0]));
    const uint32_t address =
        base + warp::laneid() * 16 + reader_warp * 4 +
        Half * 512;
    uint32_t packed;
    asm volatile(
        "ld.shared.b32 %0, [%1];"
        : "=r"(packed)
        : "r"(address));
    const uint32_t tmem_addr =
        page_addr + static_cast<uint32_t>(reader_warp);
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x1.b32 "
        "[%0], {%1};}"
        :: "r"(tmem_addr), "r"(packed));
}

template <typename PScale>
__device__ __forceinline__ void
hao_direct_store_sparse_nvfp4_p_scale_direct(
    uint32_t page_addr,
    PScale &p_scale_smem,
    int reader_warp
) {
    const uint32_t base = __cvta_generic_to_shared(
        &reinterpret_cast<uint8_t &>(p_scale_smem.data[0]));
    const uint32_t address =
        base + warp::laneid() * 16 + reader_warp * 4;
    const uint32_t tail_address = address + 512;
    uint32_t first;
    uint32_t tail;
    asm volatile(
        "ld.shared.b32 %0, [%2];\n\t"
        "ld.shared.b32 %1, [%3];"
        : "=r"(first), "=r"(tail)
        : "r"(address), "r"(tail_address));
    // Quarter-local scale encoding duplicates each block-32 scale. Select
    // bytes q0[0], q1[0], q2[0], q3[0] into one sparse K128 scale word.
    const uint32_t packed = __byte_perm(first, tail, 0x6420);
    const uint32_t tmem_addr =
        page_addr + static_cast<uint32_t>(reader_warp);
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x1.b32 "
        "[%0], {%1};}"
        :: "r"(tmem_addr), "r"(packed));
}

template <int Half, typename PScale>
__device__ __forceinline__ void
hao_direct_store_sparse_nvfp4_p_scale_half_direct(
    uint32_t page_addr,
    PScale &p_scale_smem,
    int reader_warp
) {
    static_assert(Half == 0 || Half == 1);
    const uint32_t base = __cvta_generic_to_shared(
        &reinterpret_cast<uint8_t &>(p_scale_smem.data[0]));
    const uint32_t address =
        base + warp::laneid() * 16 + reader_warp * 4 +
        Half * 512;
    uint32_t duplicated;
    asm volatile(
        "ld.shared.b32 %0, [%1];"
        : "=r"(duplicated)
        : "r"(address));
    // Keep the owned block-32 scales in their natural K64 half. Scale values
    // for the permanently zero half are irrelevant, so repeat the owned pair.
    const uint32_t packed =
        __byte_perm(duplicated, duplicated, 0x2020);
    const uint32_t tmem_addr =
        page_addr + static_cast<uint32_t>(reader_warp);
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x1.b32 "
        "[%0], {%1};}"
        :: "r"(tmem_addr), "r"(packed));
}

template <int Half>
__device__ __forceinline__ void
hao_direct_store_nvfp4_p_scale_half_register(
    uint32_t page_addr,
    int reader_warp,
    uint16_t first_quarter,
    uint16_t second_quarter
) {
    static_assert(Half == 0 || Half == 1);
    const uint32_t packed =
        static_cast<uint32_t>(first_quarter) |
        (static_cast<uint32_t>(second_quarter) << 16);
    const uint32_t tmem_addr =
        page_addr + static_cast<uint32_t>(reader_warp);
    asm volatile(
        "{tcgen05.st.sync.aligned.32x32b.x1.b32 "
        "[%0], {%1};}"
        :: "r"(tmem_addr), "r"(packed));
}

template <typename ST>
__device__ __forceinline__ uint32_t
hao_direct_fp4_smem_descriptor_low(const ST &tile) {
    static_assert(ST::swizzle);
    const uint32_t smem_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&tile.data[0]));
    // K-major FP4 descriptors use a 16-byte leading dimension. The stride,
    // Blackwell-valid bit, and swizzle mode live in the constant high word
    // materialized inside each MMA assembly block.
    return ((smem_addr & 0x3ffffu) >> 4) | (1u << 16);
}

template <typename ST>
__device__ __forceinline__ uint32_t
hao_direct_scale_smem_descriptor_low(const ST &tile) {
    static_assert(!ST::swizzle);
    const uint32_t smem_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&tile.data[0]));
    return ((smem_addr & 0x3ffffu) >> 4) | (8u << 16);
}

template <typename ST>
consteval uint32_t hao_direct_fp4_smem_descriptor_high() {
    constexpr uint32_t stride_bytes =
        ST::swizzle_bytes == 128 ? 1024 :
        ST::swizzle_bytes == 64 ? 512 : 256;
    constexpr uint32_t swizzle_mode =
        ST::swizzle_bytes == 128 ? 1 :
        ST::swizzle_bytes == 64 ? 2 : 3;
    return (stride_bytes >> 4) |
           (1u << (46 - 32)) |
           (swizzle_mode << (62 - 32));
}

template <typename ST>
consteval uint32_t hao_direct_fp4_k64_descriptor_offset() {
    if constexpr (
        ST::swizzle_bytes == 128 ||
        ST::swizzle_bytes == 64) {
        return 32 >> 4;
    } else {
        return (ST::rows / kittens::TILE_ROW_DIM<typename ST::T>) *
               (512 >> 4);
    }
}

template <typename C, typename QScale, typename KScale>
__device__ __forceinline__ void
hao_direct_preload_qk_nvfp4_compact_scales(
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base);

template <
    int N,
    int Accumulate,
    typename Score,
    typename QDesc,
    typename KDesc>
__device__ __forceinline__ void
hao_direct_issue_nvfp4_folded_qk_chunk(
    Score &score,
    QDesc &q_desc,
    KDesc &k_desc,
    int chunk,
    uint32_t q_scale_addr,
    uint32_t k_scale_addr
) {
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            float, T_AB, T_SAB, 128, N, false, 0>();
    if (chunk == 0) {
        detail::tcgen05::st_st<
            T_AB, T_SAB, Accumulate, 1, 16>(
                score.addr,
                q_desc.chunk_descriptor(0),
                k_desc.chunk_descriptor(0),
                q_scale_addr,
                k_scale_addr,
                IDESC);
    } else {
        detail::tcgen05::st_st<T_AB, T_SAB, 1, 1, 16>(
            score.addr,
            q_desc.chunk_descriptor(1),
            k_desc.chunk_descriptor(1),
            q_scale_addr,
            k_scale_addr,
            IDESC);
    }
}

template <
    typename C,
    typename Score,
    typename Q,
    typename K,
    typename Finished>
__device__ __forceinline__ void
hao_direct_issue_qk_nvfp4_no_scale_copy_ceiling(
    Score &score,
    Q &q,
    K &k,
    uint32_t scale_base,
    Finished &finished
) {
    static_assert(C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES);
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    using T_D = typename Score::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Nb, false, 0>();
    constexpr uint32_t DESC_HI =
        hao_direct_fp4_smem_descriptor_high<Q>();
    constexpr uint32_t K64_DESC_OFFSET =
        hao_direct_fp4_k64_descriptor_offset<Q>();
    const uint32_t q_desc_low =
        hao_direct_fp4_smem_descriptor_low(q);
    const uint32_t k_desc_low =
        hao_direct_fp4_smem_descriptor_low(k);
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb;\n\t"
        ".reg .b64 q_desc, k_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET)
        : "memory");
    detail::tcgen05::commit<1>(finished);
}

template <
    typename C,
    typename Score,
    typename Q,
    typename K,
    typename QScale,
    typename KScale>
__device__ __forceinline__ void
hao_direct_issue_qk_nvfp4_n96(
    Score &score,
    Q &q,
    K &k,
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base,
    semaphore &finished
) {
    static_assert(C::HAO_DIRECT_N96);
    static_assert(
        C::Nb == 96 && C::Dqk == 128 &&
        C::HAO_DIRECT_NVFP4_QK);
    static_assert(C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES);
    hao_direct_preload_qk_nvfp4_compact_scales<C>(
        q_scale_smem, k_scale_smem, scale_base);
    st_descriptor<Q, transpose::N> q_desc(q);
    st_descriptor<K, transpose::N> k_desc(k);
    hao_direct_issue_nvfp4_folded_qk_chunk<96, 0>(
        score,
        q_desc,
        k_desc,
        0,
        scale_base,
        scale_base + 8);
    hao_direct_issue_nvfp4_folded_qk_chunk<96, 1>(
        score,
        q_desc,
        k_desc,
        1,
        scale_base,
        scale_base + 8);
    detail::tcgen05::commit<1>(finished);
}

template <
    typename C,
    int Accumulate,
    bool Commit = true,
    typename Output,
    typename P,
    typename V,
    typename PScale,
    typename VScale>
__device__ __forceinline__ void
hao_direct_issue_pv_mxfp4_k96(
    Output &output,
    P &p,
    V &v,
    PScale &p_scale_smem,
    VScale &v_scale_smem,
    uint32_t scale_base,
    semaphore &finished,
    bool accumulate_runtime = false
) {
    static_assert(C::HAO_DIRECT_N96);
    static_assert(
        C::Nb == 96 && C::Dvo == 128 &&
        C::HAO_DIRECT_MXFP4_PV);
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e8m0;
    constexpr uint64_t LBO_FIELD_MASK = 0x3fffull << 16;
    constexpr uint64_t ABSOLUTE_LBO_MODE = 1ull << 52;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            float, T_AB, T_SAB, 128, 128, false, 0>() |
        (1u << 31);

    full_tt_fp8e8m0<16> p_scale(scale_base);
    full_tt_fp8e8m0<16> v_scale(scale_base + 16);
    if constexpr (!C::HAO_DIRECT_N96_DUAL_QUERY) {
        hao_direct_load_mxfp4_scale_ranklocal(
            p_scale, p_scale_smem);
    }
    hao_direct_load_mxfp4_scale_ranklocal(
        v_scale, v_scale_smem);

    st_descriptor<V, transpose::N> v_desc(v);
    const uint64_t current = v_desc.chunk_descriptor(0);
    const uint64_t next = v_desc.chunk_descriptor(1);
    const uint64_t v_desc_k96 =
        (current & ~LBO_FIELD_MASK) |
        ((next & 0x3fffull) << 16) |
        ABSOLUTE_LBO_MODE;
    const int accumulate =
        Accumulate >= 0 ? Accumulate : int(accumulate_runtime);
    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.eq.u32 p, 1, %6;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32 "
        "[%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(output.addr),
           "r"(p.addr),
           "l"(v_desc_k96),
           "n"(IDESC),
           "r"(p_scale.addr),
           "r"(v_scale.addr),
           "r"(accumulate)
        : "memory");
    if constexpr (Commit) {
        detail::tcgen05::commit<1>(finished);
    }
}

template <
    typename C,
    typename Output,
    typename P,
    typename VBundle,
    typename VScaleBundle>
__device__ __forceinline__ void
hao_direct_issue_pv_mxfp4_n256(
    Output &output,
    P &p,
    VBundle &v,
    VScaleBundle &v_scale_smem,
    uint32_t scale_base,
    semaphore &p_tail_ready,
    int p_phase,
    semaphore &finished,
    bool accumulate
) {
    static_assert(C::HAO_DIRECT_SM103_N256);
    static_assert(
        (C::Nb == 192 || C::Nb == 256) && C::Dvo == 128 &&
        C::HAO_DIRECT_MXFP4_PV);
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e8m0;
    constexpr uint64_t LBO_FIELD_MASK = 0x3fffull << 16;
    constexpr uint64_t ABSOLUTE_LBO_MODE = 1ull << 52;
    constexpr uint32_t IDESC_K96 =
        detail::tcgen05::instruction_descriptor<
            float, T_AB, T_SAB, 128, 128, false, 0>() |
        (1u << 31);
    constexpr uint32_t IDESC_K64 =
        detail::tcgen05::instruction_descriptor<
            float, T_AB, T_SAB, 128, 128, false, 0>();

    full_tt_fp8e8m0<16> p_scale0(scale_base);
    full_tt_fp8e8m0<16> p_scale1(scale_base + 4);
    full_tt_fp8e8m0<16> p_scale2(scale_base + 8);
    constexpr uint32_t V_SCALE_OFFSET = C::Nb == 192 ? 8 : 12;
    full_tt_fp8e8m0<16> v_scale0(scale_base + V_SCALE_OFFSET);
    full_tt_fp8e8m0<16> v_scale1(scale_base + V_SCALE_OFFSET + 4);
    full_tt_fp8e8m0<16> v_scale2(scale_base + V_SCALE_OFFSET + 8);
    hao_direct_load_mxfp4_scale_ranklocal(
        v_scale0, v_scale_smem.segment[0]);
    hao_direct_load_mxfp4_scale_ranklocal(
        v_scale1, v_scale_smem.segment[1]);
    if constexpr (C::Nb == 256) {
        hao_direct_load_mxfp4_scale_ranklocal(
            v_scale2, v_scale_smem.segment[2]);
    }

    uint64_t v_desc0_k96;
    uint64_t v_desc1_k96;
    uint64_t v_desc2_k64;
    if constexpr (C::HAO_DIRECT_SM103_N256_COMPACT_V) {
        using VTile =
            std::remove_reference_t<decltype(v.tile)>;
        st_descriptor<VTile, transpose::N> v_desc(v.tile);
        const uint64_t base = v_desc.chunk_descriptor(0);
        auto descriptor_at = [&](uint32_t byte_offset) {
            constexpr uint32_t SWIZZLE_BYTES = VTile::swizzle_bytes;
            constexpr uint32_t SWIZZLE_STRIDE =
                SWIZZLE_BYTES == 128
                    ? 2048u
                    : (SWIZZLE_BYTES == 64 ? 1024u : 512u);
            constexpr uint32_t OUTER_STRIDE =
                (VTile::rows / TILE_ROW_DIM<typename VTile::T>) *
                SWIZZLE_STRIDE;
            static_assert(
                SWIZZLE_BYTES == 32 || SWIZZLE_BYTES == 64 ||
                    SWIZZLE_BYTES == 128,
                "wide compact V requires a supported swizzle");
            const uint32_t physical_offset =
                (byte_offset % SWIZZLE_BYTES) +
                (byte_offset / SWIZZLE_BYTES) * OUTER_STRIDE;
            return base +
                detail::matrix_descriptor_encode(physical_offset);
        };
        const uint64_t v0_next = descriptor_at(32);
        const uint64_t v1_current = descriptor_at(48);
        const uint64_t v1_next = descriptor_at(80);
        v_desc0_k96 =
            (base & ~LBO_FIELD_MASK) |
            ((v0_next & 0x3fffull) << 16) |
            ABSOLUTE_LBO_MODE;
        v_desc1_k96 =
            (v1_current & ~LBO_FIELD_MASK) |
            ((v1_next & 0x3fffull) << 16) |
            ABSOLUTE_LBO_MODE;
        if constexpr (C::Nb == 256) {
            v_desc2_k64 = descriptor_at(96);
        }
    } else {
        using VSegment =
            std::remove_reference_t<decltype(v.segment[0])>;
        st_descriptor<VSegment, transpose::N> v_desc0(v.segment[0]);
        st_descriptor<VSegment, transpose::N> v_desc1(v.segment[1]);
        const uint64_t v0_current = v_desc0.chunk_descriptor(0);
        const uint64_t v0_next = v_desc0.chunk_descriptor(1);
        const uint64_t v1_current = v_desc1.chunk_descriptor(0);
        const uint64_t v1_next = v_desc1.chunk_descriptor(1);
        v_desc0_k96 =
            (v0_current & ~LBO_FIELD_MASK) |
            ((v0_next & 0x3fffull) << 16) |
            ABSOLUTE_LBO_MODE;
        v_desc1_k96 =
            (v1_current & ~LBO_FIELD_MASK) |
            ((v1_next & 0x3fffull) << 16) |
            ABSOLUTE_LBO_MODE;
        if constexpr (C::Nb == 256) {
            st_descriptor<VSegment, transpose::N> v_desc2(v.segment[2]);
            v_desc2_k64 = v_desc2.chunk_descriptor(0);
        }
    }

    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.eq.u32 p, 1, %6;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32 "
        "[%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(output.addr),
           "r"(p.addr),
           "l"(v_desc0_k96),
           "n"(IDESC_K96),
           "r"(p_scale0.addr),
           "r"(v_scale0.addr),
           "r"(int(accumulate))
        : "memory");
    if constexpr (C::HAO_DIRECT_SM103_N192_EARLY_K96) {
        hao_direct_fp4pv_wait(p_tail_ready, p_phase);
        tensor_after_thread_sync();
    }
    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32 "
        "[%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(output.addr),
           "r"(p.addr + 12),
           "l"(v_desc1_k96),
           "n"(IDESC_K96),
           "r"(p_scale1.addr),
           "r"(v_scale1.addr)
        : "memory");
    if constexpr (C::Nb == 256) {
        asm volatile(
            "{.reg .pred p;\n\t"
            "setp.ne.u32 p, 1, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32 "
            "[%0], [%1], %2, %3, [%4], [%5], p;}\n"
            :: "r"(output.addr),
               "r"(p.addr + 24),
               "l"(v_desc2_k64),
               "n"(IDESC_K64),
               "r"(p_scale2.addr),
               "r"(v_scale2.addr)
            : "memory");
    }
    detail::tcgen05::commit<1>(finished);
}

template <typename C, typename Score, typename Q, typename K>
__device__ __forceinline__ void
hao_direct_issue_qk_nvfp4_one_folded_scale(
    Score &score,
    Q &q,
    K &k,
    uint32_t scale_base
) {
    static_assert(
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 1 ||
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 2);
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    using T_D = typename Score::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Nb, false, 0>();
    static_assert(Q::swizzle_bytes == K::swizzle_bytes);
    constexpr uint32_t DESC_HI =
        hao_direct_fp4_smem_descriptor_high<Q>();
    constexpr uint32_t K64_DESC_OFFSET =
        hao_direct_fp4_k64_descriptor_offset<Q>();
    const uint32_t q_desc_low =
        hao_direct_fp4_smem_descriptor_low(q);
    const uint32_t k_desc_low =
        hao_direct_fp4_smem_descriptor_low(k);
    if constexpr (C::HAO_DIRECT_NV_Q_FOLDED_K64_SCALES) {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb;\n\t"
        ".reg .b64 q_desc, k_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "add.u32 sfb, %3, 12;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET)
        : "memory");
    } else {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb;\n\t"
        ".reg .b64 q_desc, k_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "add.u32 sfa, %3, 4;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET)
        : "memory");
    }
}

template <
    typename C,
    typename Score,
    typename Q,
    typename K,
    typename QScale,
    typename KScale>
__device__ __forceinline__ void
hao_direct_issue_qk_nvfp4_compact_scales(
    Score &score,
    Q &q,
    K &k,
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base,
    semaphore &finished
) {
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    using T_D = typename Score::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Nb, false, 0>();
    static_assert(Q::swizzle_bytes == K::swizzle_bytes);
    constexpr uint32_t DESC_HI =
        hao_direct_fp4_smem_descriptor_high<Q>();
    constexpr uint32_t K64_DESC_OFFSET =
        hao_direct_fp4_k64_descriptor_offset<Q>();
    const uint32_t q_desc_low =
        hao_direct_fp4_smem_descriptor_low(q);
    const uint32_t k_desc_low =
        hao_direct_fp4_smem_descriptor_low(k);
    const uint32_t q_scale_desc_low =
        hao_direct_scale_smem_descriptor_low(q_scale_smem);
    const uint32_t k_scale_desc_low =
        hao_direct_scale_smem_descriptor_low(k_scale_smem);
    constexpr uint32_t SCALE_DESC_HI =
        8u | (1u << (46 - 32));
    if constexpr (C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 2) {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb, "
        "scale_hi, scale_lo, scale_dst;\n\t"
        ".reg .b64 q_desc, k_desc, scale_desc;\n\t"
        "mov.b32 scale_hi, %9;\n\t"
        "mov.b32 scale_lo, %7;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%3], scale_desc;\n\t"
        "add.u32 scale_lo, %7, 32;\n\t"
        "add.u32 scale_dst, %3, 4;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 scale_lo, %8;\n\t"
        "add.u32 scale_dst, %3, 8;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "add.u32 sfa, %3, 4;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET),
           "r"(q_scale_desc_low),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    } else if constexpr (
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 1) {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb, "
        "scale_hi, scale_lo, scale_dst;\n\t"
        ".reg .b64 q_desc, k_desc, scale_desc;\n\t"
        "mov.b32 scale_hi, %9;\n\t"
        "mov.b32 scale_lo, %7;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%3], scale_desc;\n\t"
        "mov.b32 scale_lo, %8;\n\t"
        "add.u32 scale_dst, %3, 8;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "add.u32 scale_lo, %8, 32;\n\t"
        "add.u32 scale_dst, %3, 12;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "add.u32 sfb, %3, 12;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET),
           "r"(q_scale_desc_low),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    } else if constexpr (C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES) {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb, "
        "scale_hi, scale_lo, scale_dst;\n\t"
        ".reg .b64 q_desc, k_desc, scale_desc;\n\t"
        "mov.b32 scale_hi, %9;\n\t"
        "mov.b32 scale_lo, %7;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%3], scale_desc;\n\t"
        "mov.b32 scale_lo, %8;\n\t"
        "add.u32 scale_dst, %3, 8;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET),
           "r"(q_scale_desc_low),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    } else {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb, "
        "scale_hi, scale_lo, scale_dst;\n\t"
        ".reg .b64 q_desc, k_desc, scale_desc;\n\t"
        "mov.b32 scale_hi, %9;\n\t"
        "mov.b32 scale_lo, %7;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%3], scale_desc;\n\t"
        "add.u32 scale_lo, %7, 32;\n\t"
        "add.u32 scale_dst, %3, 4;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 scale_lo, %8;\n\t"
        "add.u32 scale_dst, %3, 8;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "add.u32 scale_lo, %8, 32;\n\t"
        "add.u32 scale_dst, %3, 12;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "add.u32 sfa, %3, 4;\n\t"
        "add.u32 sfb, %3, 12;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET),
           "r"(q_scale_desc_low),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    }
    detail::tcgen05::commit<1>(finished);
}

template <
    typename C,
    typename Score,
    typename Q,
    typename K,
    typename QScale,
    typename KScale>
__device__ __forceinline__ void
hao_direct_issue_qk_nvfp4_n256(
    Score &score,
    Q &q,
    K &k,
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base,
    semaphore &finished
) {
    static_assert(C::HAO_DIRECT_SM103_N256);
    static_assert(
        C::Nb == 256 && C::Dqk == 128 &&
        C::HAO_DIRECT_NVFP4_QK);
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    using T_D = typename Score::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, 128, 256, false, 0>();

    full_tt_fp8e4m3<16> q_scale_k0(scale_base);
    full_tt_fp8e4m3<16> q_scale_k1(scale_base + 4);
    full_tt_fp8e4m3<16> k_scale_lo_k0(scale_base + 8);
    full_tt_fp8e4m3<16> k_scale_hi_k0(scale_base + 12);
    full_tt_fp8e4m3<16> k_scale_lo_k1(scale_base + 16);
    full_tt_fp8e4m3<16> k_scale_hi_k1(scale_base + 20);
    hao_direct_load_nvfp4_scale_ranklocal<0>(
        q_scale_k0.addr, q_scale_smem);
    hao_direct_load_nvfp4_scale_ranklocal<1>(
        q_scale_k1.addr, q_scale_smem);
    hao_direct_load_nvfp4_scale_ranklocal<0>(
        k_scale_lo_k0.addr, k_scale_smem.half[0]);
    hao_direct_load_nvfp4_scale_ranklocal<0>(
        k_scale_hi_k0.addr, k_scale_smem.half[1]);
    hao_direct_load_nvfp4_scale_ranklocal<1>(
        k_scale_lo_k1.addr, k_scale_smem.half[0]);
    hao_direct_load_nvfp4_scale_ranklocal<1>(
        k_scale_hi_k1.addr, k_scale_smem.half[1]);

    st_descriptor<Q, transpose::N> q_desc(q);
    st_descriptor<K, transpose::N> k_desc(k);
    detail::tcgen05::st_st<T_AB, T_SAB, 0, 1, 16>(
        score.addr,
        q_desc.chunk_descriptor(0),
        k_desc.chunk_descriptor(0),
        q_scale_k0.addr,
        k_scale_lo_k0.addr,
        IDESC);
    detail::tcgen05::st_st<T_AB, T_SAB, 1, 1, 16>(
        score.addr,
        q_desc.chunk_descriptor(1),
        k_desc.chunk_descriptor(1),
        q_scale_k1.addr,
        k_scale_lo_k1.addr,
        IDESC);
    detail::tcgen05::commit<1>(finished);
}

template <
    typename C,
    typename Score,
    typename Q,
    typename K,
    typename QScale,
    typename KScale>
__device__ __forceinline__ void
hao_direct_issue_qk_nvfp4_n256_folded(
    Score &score,
    Q &q,
    K &k,
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base,
    semaphore &finished
) {
    static_assert(C::HAO_DIRECT_SM103_N256_DUAL_QUERY);
    static_assert(C::Nb == 192 || C::Nb == 256);
    static_assert(C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES);
    // One folded Q page is shared by both D-K64 chunks. The two K pages
    // cover the low/high N128 halves and are likewise reused across D.
    hao_direct_load_nvfp4_scale_ranklocal<0>(
        scale_base, q_scale_smem);
    hao_direct_load_nvfp4_scale_ranklocal<0>(
        scale_base + 8, k_scale_smem.half[0]);
    hao_direct_load_nvfp4_scale_ranklocal<0>(
        scale_base + 12, k_scale_smem.half[1]);
    hao_direct_issue_qk_nvfp4_no_scale_copy_ceiling<C>(
        score, q, k, scale_base, finished);
}

template <typename C, typename QScale, typename KScale>
__device__ __forceinline__ void
hao_direct_preload_qk_nvfp4_compact_scales(
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base
) {
    const uint32_t q_scale_desc_low =
        hao_direct_scale_smem_descriptor_low(q_scale_smem);
    const uint32_t k_scale_desc_low =
        hao_direct_scale_smem_descriptor_low(k_scale_smem);
    constexpr uint32_t SCALE_DESC_HI =
        8u | (1u << (46 - 32));
    if constexpr (C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 2) {
        asm volatile(
        "{\n\t"
        ".reg .b32 scale_hi, scale_lo, scale_dst;\n\t"
        ".reg .b64 scale_desc;\n\t"
        "mov.b32 scale_hi, %3;\n\t"
        "mov.b32 scale_lo, %1;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%0], scale_desc;\n\t"
        "add.u32 scale_lo, %1, 32;\n\t"
        "add.u32 scale_dst, %0, 4;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 scale_lo, %2;\n\t"
        "add.u32 scale_dst, %0, 8;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "}\n"
        :: "r"(scale_base),
           "r"(q_scale_desc_low),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    } else if constexpr (
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 1) {
        asm volatile(
        "{\n\t"
        ".reg .b32 scale_hi, scale_lo, scale_dst;\n\t"
        ".reg .b64 scale_desc;\n\t"
        "mov.b32 scale_hi, %3;\n\t"
        "mov.b32 scale_lo, %1;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%0], scale_desc;\n\t"
        "mov.b32 scale_lo, %2;\n\t"
        "add.u32 scale_dst, %0, 8;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "add.u32 scale_lo, %2, 32;\n\t"
        "add.u32 scale_dst, %0, 12;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "}\n"
        :: "r"(scale_base),
           "r"(q_scale_desc_low),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    } else if constexpr (C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES) {
        if constexpr (C::HAO_DIRECT_NV_QK_PRELOAD_PAGE_MASK == 3) {
            asm volatile(
            "{\n\t"
            ".reg .b32 scale_hi, scale_lo, scale_dst;\n\t"
            ".reg .b64 scale_desc;\n\t"
            "mov.b32 scale_hi, %3;\n\t"
            "mov.b32 scale_lo, %1;\n\t"
            "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[%0], scale_desc;\n\t"
            "mov.b32 scale_lo, %2;\n\t"
            "add.u32 scale_dst, %0, 8;\n\t"
            "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[scale_dst], scale_desc;\n\t"
            "}\n"
            :: "r"(scale_base),
               "r"(q_scale_desc_low),
               "r"(k_scale_desc_low),
               "n"(SCALE_DESC_HI)
            : "memory");
        } else if constexpr (
            C::HAO_DIRECT_NV_QK_PRELOAD_PAGE_MASK == 1) {
            asm volatile(
            "{\n\t"
            ".reg .b32 scale_hi;\n\t"
            ".reg .b64 scale_desc;\n\t"
            "mov.b32 scale_hi, %2;\n\t"
            "mov.b64 scale_desc, {%1, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[%0], scale_desc;\n\t"
            "}\n"
            :: "r"(scale_base),
               "r"(q_scale_desc_low),
               "n"(SCALE_DESC_HI)
            : "memory");
        } else {
            asm volatile(
            "{\n\t"
            ".reg .b32 scale_hi, scale_dst;\n\t"
            ".reg .b64 scale_desc;\n\t"
            "mov.b32 scale_hi, %2;\n\t"
            "add.u32 scale_dst, %0, 8;\n\t"
            "mov.b64 scale_desc, {%1, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[scale_dst], scale_desc;\n\t"
            "}\n"
            :: "r"(scale_base),
               "r"(k_scale_desc_low),
               "n"(SCALE_DESC_HI)
            : "memory");
        }
    } else {
        asm volatile(
        "{\n\t"
        ".reg .b32 scale_hi, scale_lo, scale_dst;\n\t"
        ".reg .b64 scale_desc;\n\t"
        "mov.b32 scale_hi, %3;\n\t"
        "mov.b32 scale_lo, %1;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%0], scale_desc;\n\t"
        "add.u32 scale_lo, %1, 32;\n\t"
        "add.u32 scale_dst, %0, 4;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 scale_lo, %2;\n\t"
        "add.u32 scale_dst, %0, 8;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "add.u32 scale_lo, %2, 32;\n\t"
        "add.u32 scale_dst, %0, 12;\n\t"
        "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "}\n"
        :: "r"(scale_base),
           "r"(q_scale_desc_low),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    }
}

template <
    typename C,
    typename Score,
    typename Q,
    typename K,
    typename QScale,
    typename KScale>
__device__ __forceinline__ void
hao_direct_issue_qk_nvfp4_preloaded_scales(
    Score &score,
    Q &q,
    K &k,
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base,
    semaphore &finished
) {
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    using T_D = typename Score::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Nb, false, 0>();
    static_assert(Q::swizzle_bytes == K::swizzle_bytes);
    constexpr uint32_t DESC_HI =
        hao_direct_fp4_smem_descriptor_high<Q>();
    constexpr uint32_t K64_DESC_OFFSET =
        hao_direct_fp4_k64_descriptor_offset<Q>();
    const uint32_t q_desc_low =
        hao_direct_fp4_smem_descriptor_low(q);
    const uint32_t k_desc_low =
        hao_direct_fp4_smem_descriptor_low(k);
    const uint32_t q_scale_desc_low =
        hao_direct_scale_smem_descriptor_low(q_scale_smem);
    const uint32_t k_scale_desc_low =
        hao_direct_scale_smem_descriptor_low(k_scale_smem);
    constexpr uint32_t SCALE_DESC_HI =
        8u | (1u << (46 - 32));
    if constexpr (
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 1 ||
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALE_MASK == 2) {
        hao_direct_issue_qk_nvfp4_one_folded_scale<C>(
            score,
            q,
            k,
            scale_base);
    } else if constexpr (
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES &&
        C::HAO_DIRECT_NV_QK_PRELOAD_PAGE_MASK == 1) {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb, "
        "scale_hi, scale_dst;\n\t"
        ".reg .b64 q_desc, k_desc, scale_desc;\n\t"
        "mov.b32 scale_hi, %8;\n\t"
        "add.u32 scale_dst, %3, 8;\n\t"
        "mov.b64 scale_desc, {%7, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[scale_dst], scale_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET),
           "r"(k_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    } else if constexpr (
        C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES &&
        C::HAO_DIRECT_NV_QK_PRELOAD_PAGE_MASK == 2) {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb, "
        "scale_hi;\n\t"
        ".reg .b64 q_desc, k_desc, scale_desc;\n\t"
        "mov.b32 scale_hi, %8;\n\t"
        "mov.b64 scale_desc, {%7, scale_hi};\n\t"
        "tcgen05.cp.cta_group::1.32x128b.warpx4 "
        "[%3], scale_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET),
           "r"(q_scale_desc_low),
           "n"(SCALE_DESC_HI)
        : "memory");
    } else if constexpr (C::HAO_DIRECT_NV_QK_FOLDED_K64_SCALES) {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb;\n\t"
        ".reg .b64 q_desc, k_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET)
        : "memory");
    } else {
        asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b32 desc_hi, q_lo, k_lo, idesc, sfa, sfb;\n\t"
        ".reg .b64 q_desc, k_desc;\n\t"
        "mov.b32 desc_hi, %5;\n\t"
        "mov.b32 idesc, %4;\n\t"
        "mov.b32 sfa, %3;\n\t"
        "add.u32 sfb, %3, 8;\n\t"
        "mov.b64 q_desc, {%1, desc_hi};\n\t"
        "mov.b64 k_desc, {%2, desc_hi};\n\t"
        "setp.eq.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "add.u32 q_lo, %1, %6;\n\t"
        "add.u32 k_lo, %2, %6;\n\t"
        "add.u32 sfa, %3, 4;\n\t"
        "add.u32 sfb, %3, 12;\n\t"
        "mov.b64 q_desc, {q_lo, desc_hi};\n\t"
        "mov.b64 k_desc, {k_lo, desc_hi};\n\t"
        "setp.ne.u32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::4X [%0], q_desc, k_desc, idesc, "
        "[sfa], [sfb], p;\n\t"
        "}\n"
        :: "r"(score.addr),
           "r"(q_desc_low),
           "r"(k_desc_low),
           "r"(scale_base),
           "n"(IDESC),
           "n"(DESC_HI),
           "n"(K64_DESC_OFFSET)
        : "memory");
    }
    detail::tcgen05::commit<1>(finished);
}

template <
    typename C,
    typename Score,
    typename Q,
    typename K,
    typename QScale,
    typename KScale>
__device__ __forceinline__ void hao_direct_issue_qk_mxfp4_compact_scales(
    Score &score,
    Q &q,
    K &k,
    QScale &q_scale_smem,
    KScale &k_scale_smem,
    uint32_t scale_base,
    semaphore &finished
) {
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e8m0;
    using T_D = typename Score::T;
    constexpr uint32_t IDESC0 =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Nb, false, 0>();
    constexpr uint32_t IDESC1 =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Nb, false, 2>();
    st_descriptor<Q, 0> q_desc(q);
    st_descriptor<K, 0> k_desc(k);
    full_tt_fp8e8m0<16> q_sc(scale_base);
    full_tt_fp8e8m0<16> k_sc(scale_base + 16);
    hao_direct_load_mxfp4_scale_ranklocal(q_sc, q_scale_smem);
    hao_direct_load_mxfp4_scale_ranklocal(k_sc, k_scale_smem);
    detail::tcgen05::template st_st<
        T_AB, T_SAB, 0, 1, 32>(
            score.addr,
            q_desc.chunk_descriptor(0),
            k_desc.chunk_descriptor(0),
            q_sc.addr,
            k_sc.addr,
            IDESC0);
    detail::tcgen05::template st_st<
        T_AB, T_SAB, 1, 1, 32>(
            score.addr,
            q_desc.chunk_descriptor(1),
            k_desc.chunk_descriptor(1),
            q_sc.addr,
            k_sc.addr,
            IDESC1);
    detail::tcgen05::commit<1>(finished);
}

template <
    typename C,
    int Stage,
    typename D,
    typename P,
    typename V,
    typename PScale,
    typename VScale>
__device__ __forceinline__ void
hao_direct_issue_pv_nvfp4_n128(
    D &out,
    P &p,
    V &v,
    PScale &p_scale_smem,
    VScale &v_scale_smem,
    uint32_t scale_base,
    uint32_t v_scale_base,
    semaphore &p_tail,
    int p_phase,
    bool accumulate
) {
    constexpr bool PREFETCH_V_SCALE =
        (C::HAO_DIRECT_NV_SOFTMAX_V_SCALE_PREFETCH_MASK &
         (1 << Stage)) != 0;
    constexpr bool LOAD_V_SCALE =
        !PREFETCH_V_SCALE &&
        (!C::HAO_DIRECT_NV_REUSE_V_SCALE || Stage == 0);
    constexpr bool LOAD_V_SCALE_FIRST =
        LOAD_V_SCALE &&
        (C::HAO_DIRECT_NV_ISSUER_V_SCALE_PREFETCH_MASK & 0x1) == 0;
    constexpr bool LOAD_V_SCALE_TAIL =
        LOAD_V_SCALE &&
        (C::HAO_DIRECT_NV_ISSUER_V_SCALE_PREFETCH_MASK & 0x2) == 0;
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    using T_D = typename D::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Dvo, false, 0>();
    constexpr uint32_t DESC_HI =
        hao_direct_fp4_smem_descriptor_high<V>();
    constexpr uint32_t K64_DESC_OFFSET =
        hao_direct_fp4_k64_descriptor_offset<V>();
    if constexpr (
        C::HAO_DIRECT_FUSED_PV_ISSUE &&
        !C::HAO_DIRECT_EARLY_P) {
        const uint32_t v_desc_low =
            hao_direct_fp4_smem_descriptor_low(v);
        const uint32_t p_scale_desc_low =
            hao_direct_scale_smem_descriptor_low(p_scale_smem);
        const uint32_t v_scale_desc_low =
            hao_direct_scale_smem_descriptor_low(v_scale_smem);
        const uint32_t p_tail_addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&p_tail));
        constexpr uint32_t SCALE_DESC_HI =
            8u | (1u << (46 - 32));
        asm volatile(
            "{\n\t"
            ".reg .pred p, ready;\n\t"
            ".reg .b32 desc_hi, idesc, sfa, sfb, v_lo, p_lo, "
            "scale_hi, scale_lo, scale_dst;\n\t"
            ".reg .b64 v_desc, scale_desc;\n\t"
            "mov.b32 scale_hi, %10;\n\t"
            "mov.b32 scale_lo, %8;\n\t"
            "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[%3], scale_desc;\n\t"
            "add.u32 scale_lo, %8, 32;\n\t"
            "add.u32 scale_dst, %3, 4;\n\t"
            "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[scale_dst], scale_desc;\n\t"
            "mov.b32 scale_lo, %9;\n\t"
            "add.u32 scale_dst, %3, 8;\n\t"
            "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[scale_dst], scale_desc;\n\t"
            "add.u32 scale_lo, %9, 32;\n\t"
            "add.u32 scale_dst, %3, 12;\n\t"
            "mov.b64 scale_desc, {scale_lo, scale_hi};\n\t"
            "tcgen05.cp.cta_group::1.32x128b.warpx4 "
            "[scale_dst], scale_desc;\n\t"
            "mov.b32 desc_hi, %7;\n\t"
            "mov.b32 idesc, %5;\n\t"
            "mov.b32 sfa, %3;\n\t"
            "add.u32 sfb, %3, 8;\n\t"
            "mov.b64 v_desc, {%2, desc_hi};\n\t"
            "setp.ne.b32 p, %5, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4."
            "block_scale.scale_vec::4X "
            "[%0], [%1], v_desc, idesc, [sfa], [sfb], p;\n\t"
            "HAO_DIRECT_NVFP4_PV_WAIT:\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 "
            "ready, [%11], %12, 10000000;\n\t"
            "@ready bra.uni HAO_DIRECT_NVFP4_PV_READY;\n\t"
            "bra.uni HAO_DIRECT_NVFP4_PV_WAIT;\n\t"
            "HAO_DIRECT_NVFP4_PV_READY:\n\t"
            "add.u32 v_lo, %2, %7;\n\t"
            "add.u32 p_lo, %1, 8;\n\t"
            "add.u32 sfa, %3, 4;\n\t"
            "add.u32 sfb, %3, 12;\n\t"
            "mov.b64 v_desc, {v_lo, desc_hi};\n\t"
            "setp.ne.b32 p, 1, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4."
            "block_scale.scale_vec::4X "
            "[%0], [p_lo], v_desc, idesc, [sfa], [sfb], p;\n\t"
            "}\n"
            :: "r"(out.addr),
               "r"(p.addr),
               "r"(v_desc_low),
               "r"(scale_base),
               "n"(IDESC),
               "r"(int(accumulate)),
               "n"(DESC_HI),
               "n"(K64_DESC_OFFSET),
               "r"(p_scale_desc_low),
               "r"(v_scale_desc_low),
               "n"(SCALE_DESC_HI),
               "r"(p_tail_addr),
               "r"(p_phase)
            : "memory");
    } else {
        const uint32_t p_scale_first =
            C::HAO_DIRECT_NV_EARLY_DIRECT_SCALE
                ? scale_base + 32
                : scale_base;
        const uint32_t p_scale_tail =
            C::HAO_DIRECT_NV_EARLY_DIRECT_SCALE
                ? scale_base + 36
                : scale_base + 4;
        if constexpr (!C::HAO_DIRECT_NV_EARLY_DIRECT_SCALE) {
            hao_direct_load_nvfp4_scale_ranklocal<0>(
                p_scale_first, p_scale_smem);
        }
        if constexpr (LOAD_V_SCALE_FIRST) {
            hao_direct_load_nvfp4_scale_ranklocal<0>(
                v_scale_base + 8, v_scale_smem);
        }
        if constexpr (
            LOAD_V_SCALE_TAIL &&
            C::HAO_DIRECT_NV_PRELOAD_V_TAIL_MODE == 1) {
            hao_direct_load_nvfp4_scale_ranklocal<1>(
                v_scale_base + 12, v_scale_smem);
        }
        const uint32_t v_desc_low =
            hao_direct_fp4_smem_descriptor_low(v);
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            ".reg .b32 desc_hi, idesc, sfa, sfb;\n\t"
            ".reg .b64 v_desc;\n\t"
            "mov.b32 desc_hi, %7;\n\t"
            "mov.b32 idesc, %5;\n\t"
            "mov.b32 sfa, %3;\n\t"
            "mov.b32 sfb, %4;\n\t"
            "mov.b64 v_desc, {%2, desc_hi};\n\t"
            "setp.ne.b32 p, %6, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4."
            "block_scale.scale_vec::4X "
            "[%0], [%1], v_desc, idesc, [sfa], [sfb], p;\n\t"
            "}\n"
            :: "r"(out.addr),
               "r"(p.addr),
               "r"(v_desc_low),
               "r"(p_scale_first),
               "r"(v_scale_base + 8),
               "n"(IDESC),
               "r"(int(accumulate)),
               "n"(DESC_HI));

        if constexpr (
            LOAD_V_SCALE_TAIL &&
            C::HAO_DIRECT_NV_PRELOAD_V_TAIL_MODE == 2) {
            hao_direct_load_nvfp4_scale_ranklocal<1>(
                v_scale_base + 12, v_scale_smem);
        }
        hao_direct_fp4pv_wait(p_tail, p_phase);

        if constexpr (!C::HAO_DIRECT_NV_EARLY_DIRECT_SCALE) {
            hao_direct_load_nvfp4_scale_ranklocal<1>(
                p_scale_tail, p_scale_smem);
        }
        if constexpr (
            LOAD_V_SCALE_TAIL &&
            C::HAO_DIRECT_NV_PRELOAD_V_TAIL_MODE == 0) {
            hao_direct_load_nvfp4_scale_ranklocal<1>(
                v_scale_base + 12, v_scale_smem);
        }
        const uint32_t v_tail_desc_low =
            v_desc_low + K64_DESC_OFFSET;
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            ".reg .b32 desc_hi, idesc, sfa, sfb;\n\t"
            ".reg .b64 v_desc;\n\t"
            "mov.b32 desc_hi, %6;\n\t"
            "mov.b32 idesc, %5;\n\t"
            "mov.b32 sfa, %3;\n\t"
            "mov.b32 sfb, %4;\n\t"
            "mov.b64 v_desc, {%2, desc_hi};\n\t"
            "setp.ne.b32 p, 1, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
            "scale_vec::4X [%0], [%1], v_desc, idesc, "
            "[sfa], [sfb], p;\n\t"
            "}\n"
            :: "r"(out.addr),
               "r"(p.addr + 8),
               "r"(v_tail_desc_low),
               "r"(p_scale_tail),
               "r"(v_scale_base + 12),
               "n"(IDESC),
               "n"(DESC_HI));
    }
}

template <
    typename C,
    int Stage,
    typename D,
    typename P,
    typename V,
    typename VScale>
__device__ __forceinline__ void
hao_direct_issue_pv_sparse_nvfp4_n128(
    D &out,
    P &p,
    V &v,
    VScale &v_scale_smem,
    uint32_t p_scale_base,
    uint32_t v_scale_base,
    semaphore &p_tail,
    int p_phase,
    bool accumulate
) {
    static_assert(C::HAO_DIRECT_SPARSE_PV);
    static_assert(hao_direct_sparse_p_type<P>);
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e4m3;
    using T_D = typename D::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Dvo, false, 0>() |
        (1u << 2);

    // Sparse NVFP4 consumes one block-32 scale word for the full logical
    // K128 V tile. Sparse benchmark inputs place that precompacted page in
    // the first rank-local scale chunk.
    hao_direct_load_nvfp4_scale_ranklocal<0>(
        v_scale_base, v_scale_smem);
    st_descriptor<V, transpose::N> v_desc(v);
    if constexpr (C::HAO_DIRECT_SPARSE_SPLIT_K128) {
        st_descriptor<hao_direct_sparse_p_tile, transpose::N> first_desc(
            *p.payload);
        asm volatile(
            "{\n\t"
            ".reg .pred pred;\n\t"
            "setp.ne.b32 pred, %7, 0;\n\t"
            "tcgen05.mma.sp.cta_group::1.kind::mxf4nvf4."
            "block_scale.block16 "
            "[%0], %1, %2, [%3], %4, [%5], [%6], pred;\n\t"
            "}\n"
            :
            : "r"(out.addr),
              "l"(first_desc.chunk_descriptor(0)),
              "l"(v_desc.chunk_descriptor(0)),
              "r"(p.addr),
              "r"(IDESC),
              "r"(p_scale_base),
              "r"(v_scale_base),
              "r"(int(accumulate))
            : "memory");

        hao_direct_fp4pv_wait(p_tail, p_phase);
        st_descriptor<hao_direct_sparse_p_tile, transpose::N> tail_desc(
            *p.tail_payload);
        asm volatile(
            "{\n\t"
            ".reg .pred pred;\n\t"
            "setp.ne.b32 pred, 1, 0;\n\t"
            "tcgen05.mma.sp.cta_group::1.kind::mxf4nvf4."
            "block_scale.block16 "
            "[%0], %1, %2, [%3], %4, [%5], [%6], pred;\n\t"
            "}\n"
            :
            : "r"(out.addr),
              "l"(tail_desc.chunk_descriptor(0)),
              "l"(v_desc.chunk_descriptor(0)),
              "r"(p.tail_addr),
              "r"(IDESC),
              "r"(p_scale_base + 4),
              "r"(v_scale_base)
            : "memory");
    } else {
        hao_direct_fp4pv_wait(p_tail, p_phase);
        st_descriptor<hao_direct_sparse_p_tile, transpose::N> p_desc(
            *p.payload);
        asm volatile(
            "{\n\t"
            ".reg .pred pred;\n\t"
            "setp.ne.b32 pred, %7, 0;\n\t"
            "tcgen05.mma.sp.cta_group::1.kind::mxf4nvf4."
            "block_scale.block16 "
            "[%0], %1, %2, [%3], %4, [%5], [%6], pred;\n\t"
            "}\n"
            :
            : "r"(out.addr),
              "l"(p_desc.chunk_descriptor(0)),
              "l"(v_desc.chunk_descriptor(0)),
              "r"(p.addr),
              "r"(IDESC),
              "r"(p_scale_base),
              "r"(v_scale_base),
              "r"(int(accumulate))
            : "memory");
    }
}

template <
    typename C,
    int Stage,
    typename D,
    typename P,
    typename V,
    typename PScale,
    typename VScale>
__device__ __forceinline__ void hao_direct_issue_pv_mxfp4_first(
    D &out,
    P &p,
    V &v,
    PScale &p_scale_smem,
    VScale &v_scale_smem,
    uint32_t scale_base,
    bool accumulate
) {
    static_assert(Stage == 0 || Stage == 1);
    constexpr bool PREFETCH_V_SCALE =
        (C::HAO_DIRECT_MX_SOFTMAX_V_SCALE_PREFETCH_MASK &
         (1 << Stage)) != 0;
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e8m0;
    using T_D = typename D::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Dvo, false, 0>();
    st_descriptor<V, 0> v_desc(v);
    full_tt_fp8e8m0<16> p_sc(
        C::HAO_DIRECT_MX_EARLY_P
            ? scale_base + 32
            : scale_base);
    full_tt_fp8e8m0<16> v_sc(scale_base + 16);
    if constexpr (!C::HAO_DIRECT_MX_EARLY_DIRECT_SCALE) {
        hao_direct_load_mxfp4_scale_ranklocal(
            p_sc, p_scale_smem);
    }
    if constexpr (
        !PREFETCH_V_SCALE &&
        (C::HAO_DIRECT_SCALE_COPY_CEILING_MASK & 2) == 0) {
        hao_direct_load_mxfp4_scale_ranklocal(
            v_sc, v_scale_smem);
    }
    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::2X [%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(out.addr),
           "r"(p.addr),
           "l"(v_desc.chunk_descriptor(0)),
           "r"(IDESC),
           "r"(p_sc.addr),
           "r"(v_sc.addr),
           "r"(int(accumulate)));
}

template <
    typename C,
    typename D,
    typename P,
    typename V,
    typename PScale>
__device__ __forceinline__ void hao_direct_issue_pv_mxfp4_tail(
    D &out,
    P &p,
    V &v,
    PScale &p_scale_smem,
    uint32_t scale_base,
    semaphore &p_tail,
    int p_phase
) {
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e8m0;
    using T_D = typename D::T;
    constexpr uint32_t IDESC =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Dvo, false, 2>();
    st_descriptor<V, 0> v_desc(v);
    full_tt_fp8e8m0<16> p_sc(
        C::HAO_DIRECT_MX_EARLY_P
            ? scale_base + 48
            : scale_base);
    full_tt_fp8e8m0<16> v_sc(scale_base + 16);

    hao_direct_fp4pv_wait(p_tail, p_phase);
    if constexpr (
        C::HAO_DIRECT_MX_EARLY_P &&
        !C::HAO_DIRECT_MX_EARLY_DIRECT_SCALE) {
        hao_direct_load_mxfp4_scale_ranklocal(
            p_sc, p_scale_smem);
    }
    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.ne.b32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::2X [%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(out.addr),
           "r"(p.addr + 8),
           "l"(v_desc.chunk_descriptor(1)),
           "r"(IDESC),
           "r"(p_sc.addr),
           "r"(v_sc.addr));
}

template <typename C, typename D, typename P, typename V, typename PScale, typename VScale>
__device__ __forceinline__ void hao_direct_issue_pv_shared_mxfp4_n128(
    D &out, P &p, V &v, PScale &p_scale, VScale &v_scale, uint32_t scale_base,
    bool accumulate
) {
    static_assert(C::HAO_DIRECT_SHARED_P_LOOKAHEAD);
    st_descriptor<P, 0> p_desc(p);
    st_descriptor<V, 0> v_desc(v);
    full_tt_fp8e8m0<16> p_sc(scale_base), v_sc(scale_base + 16);
    hao_direct_load_mxfp4_scale_ranklocal(p_sc, p_scale);
    hao_direct_load_mxfp4_scale_ranklocal(v_sc, v_scale);
    auto issue = [&]<int Half>(bool keep_output) {
        constexpr uint32_t idesc = detail::tcgen05::instruction_descriptor<
            typename D::T, fp4e2m1_2, fp8e8m0, C::Mb, C::Dvo, false, Half * 2>();
        fp4pv_publish_shared_backing_proxy_only();
        asm volatile(
            "{.reg .pred acc; setp.ne.b32 acc, %6, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X "
            "[%0], %1, %2, %3, [%4], [%5], acc;}"
            :: "r"(out.addr), "l"(p_desc.chunk_descriptor(Half)), "l"(v_desc.chunk_descriptor(Half)),
               "r"(idesc), "r"(p_sc.addr), "r"(v_sc.addr), "r"(int(keep_output)));
    };
    issue.template operator()<0>(accumulate);
    issue.template operator()<1>(true);
}

template <
    typename C,
    int Stage,
    typename D,
    typename P,
    typename V,
    typename PScale,
    typename VScale>
__device__ __forceinline__ void hao_direct_issue_pv_mxfp4_n128(
    D &out,
    P &p,
    V &v,
    PScale &p_scale_smem,
    VScale &v_scale_smem,
    uint32_t scale_base,
    uint32_t v_scale_base,
    semaphore &p_tail,
    int p_phase,
    semaphore &p_first_reusable,
    semaphore &p_tail_reusable,
    bool accumulate,
    bool release_overwrite
) {
    static_assert(Stage == 0 || Stage == 1);
    constexpr bool PREFETCH_V_SCALE =
        (C::HAO_DIRECT_MX_SOFTMAX_V_SCALE_PREFETCH_MASK &
         (1 << Stage)) != 0;
    constexpr bool RELEASE_TRIPLE_P =
        C::HAO_DIRECT_D64_TRIPLE_P &&
        C::HAO_DIRECT_D64_TRIPLE_P_STAGE == Stage;
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e8m0;
    using T_D = typename D::T;
    constexpr uint32_t IDESC0 =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Dvo, false, 0>();
    constexpr uint32_t IDESC1 =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, C::Mb, C::Dvo, false, 2>();
    st_descriptor<V, 0> v_desc(v);
    // QK reuses scale_base + [0, 32) between the two stage-local PV calls.
    // Both direct P-scale pages therefore live in retired score quarter 1.
    full_tt_fp8e8m0<16> p_sc_first(
        C::HAO_DIRECT_MX_EARLY_P
            ? scale_base + 32
            : scale_base);
    full_tt_fp8e8m0<16> p_sc_tail(
        C::HAO_DIRECT_MX_EARLY_P
            ? scale_base + 48
            : scale_base);
    full_tt_fp8e8m0<16> v_sc(v_scale_base);
    if constexpr (!C::HAO_DIRECT_MX_EARLY_DIRECT_SCALE) {
        hao_direct_load_mxfp4_scale_ranklocal(
            p_sc_first, p_scale_smem);
    }
    if constexpr (
        !PREFETCH_V_SCALE &&
        (C::HAO_DIRECT_SCALE_COPY_CEILING_MASK & 2) == 0) {
        hao_direct_load_mxfp4_scale_ranklocal(
            v_sc, v_scale_smem);
    }
    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::2X [%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(out.addr),
           "r"(p.addr),
           "l"(v_desc.chunk_descriptor(0)),
           "r"(IDESC0),
           "r"(p_sc_first.addr),
           "r"(v_sc.addr),
           "r"(int(accumulate)));

    if constexpr (
        RELEASE_TRIPLE_P &&
        C::HAO_DIRECT_D64_TRIPLE_P_SPLIT_RELEASE) {
        detail::tcgen05::commit<1>(p_first_reusable);
    }

    if constexpr (!C::HAO_DIRECT_DENSE_COMBINED_P) {
        // The split publisher releases the second half and its scale on p_tail.
        hao_direct_fp4pv_wait(p_tail, p_phase);
        tensor_after_thread_sync();
    }

    if constexpr (
        C::HAO_DIRECT_MX_EARLY_P &&
        !C::HAO_DIRECT_MX_EARLY_DIRECT_SCALE) {
        hao_direct_load_mxfp4_scale_ranklocal(
            p_sc_tail, p_scale_smem);
    }

    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.ne.b32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale."
        "scale_vec::2X [%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(out.addr),
           "r"(p.addr + 8),
           "l"(v_desc.chunk_descriptor(1)),
           "r"(IDESC1),
           "r"(p_sc_tail.addr),
           "r"(v_sc.addr));

    if constexpr (
        RELEASE_TRIPLE_P &&
        !C::HAO_DIRECT_D64_TRIPLE_P_KV_RELEASE &&
        !C::HAO_DIRECT_D64_TRIPLE_P_NO_RELEASE &&
        !C::HAO_DIRECT_D64_V1_OVERWRITE_P0_SCALE) {
        detail::tcgen05::commit<1>(p_tail_reusable);
    }
    if constexpr (
        C::HAO_DIRECT_D64_V1_OVERWRITE_SYNC &&
        Stage == 0) {
        detail::tcgen05::commit<1>(p_first_reusable);
    }
    if constexpr (
        C::HAO_DIRECT_D64_V1_OVERWRITE_P0_SCALE &&
        Stage == 1) {
        if (release_overwrite) {
            detail::tcgen05::commit<1>(p_tail_reusable);
        }
    }
}

template <
    typename C,
    typename D,
    typename P,
    typename V,
    typename PScale,
    typename VScale>
__device__ __forceinline__ void hao_direct_issue_pv_mxfp4_group2_n128(
    D &out,
    P &p,
    V &v,
    PScale &p_scale_smem,
    VScale &v_scale_smem,
    uint32_t scale_base,
    semaphore &p_tail,
    int p_phase,
    bool accumulate
) {
    static_assert(C::HAO_DIRECT_SM103_GROUP2);
    static_assert(
        C::CLUSTER_SIZE == 2 && C::Mb == 128 &&
        C::Nb == 128 && C::Dvo == 128);
    using T_AB = fp4e2m1_2;
    using T_SAB = fp8e8m0;
    using T_D = typename D::T;
    constexpr int M = C::Mb * C::CLUSTER_SIZE;
    constexpr int N = V::rows * C::CLUSTER_SIZE;
    static_assert(M == 256 && N == C::Dvo);
    constexpr uint32_t IDESC0 =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, M, N, false, 0>();
    constexpr uint32_t IDESC1 =
        detail::tcgen05::instruction_descriptor<
            T_D, T_AB, T_SAB, M, N, false, 2>();
    st_descriptor<V, 0> v_desc(v);
    full_tt_fp8e8m0<16> p_sc_first(scale_base + 32);
    full_tt_fp8e8m0<16> p_sc_tail(scale_base + 48);
    full_tt_fp8e8m0<16> v_sc(scale_base + 16);

    if constexpr (!C::HAO_DIRECT_MX_EARLY_DIRECT_SCALE) {
        hao_direct_load_mxfp4_scale_cluster<C>(
            p_sc_first, p_scale_smem);
    }
    hao_direct_load_mxfp4_scale_cluster<C>(v_sc, v_scale_smem);
    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.ne.b32 p, %6, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale."
        "scale_vec::2X [%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(out.addr),
           "r"(p.addr),
           "l"(v_desc.chunk_descriptor(0)),
           "r"(IDESC0),
           "r"(p_sc_first.addr),
           "r"(v_sc.addr),
           "r"(int(accumulate)));

    hao_direct_fp4pv_wait(p_tail, p_phase);
    if constexpr (!C::HAO_DIRECT_MX_EARLY_DIRECT_SCALE) {
        hao_direct_load_mxfp4_scale_cluster<C>(
            p_sc_tail, p_scale_smem);
    }
    asm volatile(
        "{.reg .pred p;\n\t"
        "setp.ne.b32 p, 1, 0;\n\t"
        "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale."
        "scale_vec::2X [%0], [%1], %2, %3, [%4], [%5], p;}\n"
        :: "r"(out.addr),
           "r"(p.addr + 8),
           "l"(v_desc.chunk_descriptor(1)),
           "r"(IDESC1),
           "r"(p_sc_tail.addr),
           "r"(v_sc.addr));
}

template <int Quarter, int Pair, typename C>
__device__ __forceinline__ float2 hao_direct_exp2_fp8_pair(
    float2 value,
    float row_max,
    float scale_log2
) {
    const float2 mul = {scale_log2, scale_log2};
    const float2 bias = {
        -row_max * scale_log2,
        -row_max * scale_log2};
    return fp4pv_stage2_exp2_pair<
        C::ONLINE_STAGE2_EX2_EMU_PERIOD,
        C::ONLINE_STAGE2_EX2_EMU_MASK,
        Quarter * 16 + Pair>(
            __ffma2_rn(value, mul, bias));
}

template <int Quarter, int Slice, typename C>
__device__ __forceinline__ float2 hao_direct_transform_pack_fp8_four(
    float2 &s0,
    float2 &s1,
    float2 &s2,
    float2 &s3,
    float row_max,
    float scale_log2,
    uint32_t &word0,
    uint32_t &word1
) {
    s0 = hao_direct_exp2_fp8_pair<
        Quarter, Slice * 4 + 0, C>(s0, row_max, scale_log2);
    s1 = hao_direct_exp2_fp8_pair<
        Quarter, Slice * 4 + 1, C>(s1, row_max, scale_log2);
    s2 = hao_direct_exp2_fp8_pair<
        Quarter, Slice * 4 + 2, C>(s2, row_max, scale_log2);
    s3 = hao_direct_exp2_fp8_pair<
        Quarter, Slice * 4 + 3, C>(s3, row_max, scale_log2);
    word0 = upstream_pack_fp8_four(s0, s1);
    word1 = upstream_pack_fp8_four(s2, s3);
    const float2 sum01 = __fadd2_rn(s0, s1);
    const float2 sum23 = __fadd2_rn(s2, s3);
    return __fadd2_rn(sum01, sum23);
}

template <int Quarter, typename C, typename P>
__device__ __forceinline__ float
hao_direct_transform_pack_retained_quarter(
    P &p,
    int reader_warp,
    score_quarter_regs &scores,
    float row_max,
    float scale_log2
) {
    uint32_t words[8];
    if constexpr (C::HAO_DIRECT_P_ILP_PIPELINE) {
        scores.v0 = hao_direct_exp2_fp8_pair<
            Quarter, 0, C>(scores.v0, row_max, scale_log2);
        scores.v1 = hao_direct_exp2_fp8_pair<
            Quarter, 1, C>(scores.v1, row_max, scale_log2);
        scores.v2 = hao_direct_exp2_fp8_pair<
            Quarter, 2, C>(scores.v2, row_max, scale_log2);
        scores.v3 = hao_direct_exp2_fp8_pair<
            Quarter, 3, C>(scores.v3, row_max, scale_log2);

        scores.v4 = hao_direct_exp2_fp8_pair<
            Quarter, 4, C>(scores.v4, row_max, scale_log2);
        scores.v5 = hao_direct_exp2_fp8_pair<
            Quarter, 5, C>(scores.v5, row_max, scale_log2);
        scores.v6 = hao_direct_exp2_fp8_pair<
            Quarter, 6, C>(scores.v6, row_max, scale_log2);
        scores.v7 = hao_direct_exp2_fp8_pair<
            Quarter, 7, C>(scores.v7, row_max, scale_log2);

        words[0] = upstream_pack_fp8_four(scores.v0, scores.v1);
        words[1] = upstream_pack_fp8_four(scores.v2, scores.v3);
        const float2 group0 = __fadd2_rn(
            __fadd2_rn(scores.v0, scores.v1),
            __fadd2_rn(scores.v2, scores.v3));

        scores.v8 = hao_direct_exp2_fp8_pair<
            Quarter, 8, C>(scores.v8, row_max, scale_log2);
        scores.v9 = hao_direct_exp2_fp8_pair<
            Quarter, 9, C>(scores.v9, row_max, scale_log2);
        scores.v10 = hao_direct_exp2_fp8_pair<
            Quarter, 10, C>(scores.v10, row_max, scale_log2);
        scores.v11 = hao_direct_exp2_fp8_pair<
            Quarter, 11, C>(scores.v11, row_max, scale_log2);

        words[2] = upstream_pack_fp8_four(scores.v4, scores.v5);
        words[3] = upstream_pack_fp8_four(scores.v6, scores.v7);
        const float2 group1 = __fadd2_rn(
            __fadd2_rn(scores.v4, scores.v5),
            __fadd2_rn(scores.v6, scores.v7));

        scores.v12 = hao_direct_exp2_fp8_pair<
            Quarter, 12, C>(scores.v12, row_max, scale_log2);
        scores.v13 = hao_direct_exp2_fp8_pair<
            Quarter, 13, C>(scores.v13, row_max, scale_log2);
        scores.v14 = hao_direct_exp2_fp8_pair<
            Quarter, 14, C>(scores.v14, row_max, scale_log2);
        scores.v15 = hao_direct_exp2_fp8_pair<
            Quarter, 15, C>(scores.v15, row_max, scale_log2);

        words[4] = upstream_pack_fp8_four(scores.v8, scores.v9);
        words[5] = upstream_pack_fp8_four(scores.v10, scores.v11);
        const float2 group2 = __fadd2_rn(
            __fadd2_rn(scores.v8, scores.v9),
            __fadd2_rn(scores.v10, scores.v11));

        words[6] = upstream_pack_fp8_four(scores.v12, scores.v13);
        words[7] = upstream_pack_fp8_four(scores.v14, scores.v15);
        const float2 group3 = __fadd2_rn(
            __fadd2_rn(scores.v12, scores.v13),
            __fadd2_rn(scores.v14, scores.v15));

        upstream_store_p_fp8_quarter_tmem(
            p, reader_warp, Quarter, words);
        const float2 sum01 = __fadd2_rn(group0, group1);
        const float2 sum23 = __fadd2_rn(group2, group3);
        const float2 quarter_sum = __fadd2_rn(sum01, sum23);
        return quarter_sum.x + quarter_sum.y;
    }

    uint32_t w0;
    uint32_t w1;
    const float2 sum0 =
        hao_direct_transform_pack_fp8_four<Quarter, 0, C>(
        scores.v0, scores.v1, scores.v2, scores.v3,
        row_max, scale_log2, w0, w1);
    words[0] = w0;
    words[1] = w1;
    const float2 sum1 =
        hao_direct_transform_pack_fp8_four<Quarter, 1, C>(
        scores.v4, scores.v5, scores.v6, scores.v7,
        row_max, scale_log2, w0, w1);
    words[2] = w0;
    words[3] = w1;
    const float2 sum2 =
        hao_direct_transform_pack_fp8_four<Quarter, 2, C>(
        scores.v8, scores.v9, scores.v10, scores.v11,
        row_max, scale_log2, w0, w1);
    words[4] = w0;
    words[5] = w1;
    const float2 sum3 =
        hao_direct_transform_pack_fp8_four<Quarter, 3, C>(
        scores.v12, scores.v13, scores.v14, scores.v15,
        row_max, scale_log2, w0, w1);
    words[6] = w0;
    words[7] = w1;
    upstream_store_p_fp8_quarter_tmem(
        p, reader_warp, Quarter, words);
    const float2 sum01 = __fadd2_rn(sum0, sum1);
    const float2 sum23 = __fadd2_rn(sum2, sum3);
    const float2 quarter_sum = __fadd2_rn(sum01, sum23);
    return quarter_sum.x + quarter_sum.y;
}

template <int Quarter, int Pair, typename C>
__device__ __forceinline__ float2 hao_direct_exp2_nvfp4_pair(
    float2 value,
    float row_max,
    float scale_log2
) {
    const float2 mul = {scale_log2, scale_log2};
    const float2 bias = {
        -row_max * scale_log2,
        -row_max * scale_log2};
            constexpr uint32_t ex2_emu_mask =
                Quarter == 1
                    ? C::HAO_DIRECT_MX_EX2_Q1_MASK
                    : (Quarter == 2
                           ? C::HAO_DIRECT_MX_EX2_Q2_MASK
                           : 0);
    return fp4pv_stage2_exp2_pair<
        C::ONLINE_STAGE2_EX2_EMU_PERIOD,
        ex2_emu_mask,
        Quarter * 16 + Pair>(
            __ffma2_rn(value, mul, bias));
}

__device__ __forceinline__ float hao_direct_max8_pairs(
    const float2 &v0,
    const float2 &v1,
    const float2 &v2,
    const float2 &v3,
    const float2 &v4,
    const float2 &v5,
    const float2 &v6,
    const float2 &v7
) {
    float value = fmaxf(v0.x, v0.y);
    value = fmaxf(value, fmaxf(v1.x, v1.y));
    value = fmaxf(value, fmaxf(v2.x, v2.y));
    value = fmaxf(value, fmaxf(v3.x, v3.y));
    value = fmaxf(value, fmaxf(v4.x, v4.y));
    value = fmaxf(value, fmaxf(v5.x, v5.y));
    value = fmaxf(value, fmaxf(v6.x, v6.y));
    return fmaxf(value, fmaxf(v7.x, v7.y));
}

__device__ __forceinline__ float hao_direct_sum8_pairs(
    const float2 &v0,
    const float2 &v1,
    const float2 &v2,
    const float2 &v3,
    const float2 &v4,
    const float2 &v5,
    const float2 &v6,
    const float2 &v7
) {
    const float2 s01 = __fadd2_rn(v0, v1);
    const float2 s23 = __fadd2_rn(v2, v3);
    const float2 s45 = __fadd2_rn(v4, v5);
    const float2 s67 = __fadd2_rn(v6, v7);
    const float2 s0123 = __fadd2_rn(s01, s23);
    const float2 s4567 = __fadd2_rn(s45, s67);
    const float2 sum = __fadd2_rn(s0123, s4567);
    return sum.x + sum.y;
}

__device__ __forceinline__ float hao_direct_exp2_native_scalar(
    float value
) {
    float result;
    asm(
        "ex2.approx.ftz.f32 %0, %1;"
        : "=f"(result)
        : "f"(value));
    return result;
}

__device__ __forceinline__ float hao_direct_fma_sat_scalar(
    float a,
    float b,
    float c
) {
    float result;
    asm(
        "fma.rn.sat.f32 %0, %1, %2, %3;"
        : "=f"(result)
        : "f"(a), "f"(b), "f"(c));
    return result;
}

__device__ __forceinline__ int hao_direct_float_to_s32_rn_sat(
    float value
) {
    int result;
    asm(
        "cvt.rni.sat.s32.f32 %0, %1;"
        : "=r"(result)
        : "f"(value));
    return result;
}

__device__ __forceinline__ float
hao_direct_pow2_integer_scalar(int exponent) {
    int biased = exponent + 127;
    asm(
        "max.s32 %0, %0, 0;\n\t"
        "min.s32 %0, %0, 254;"
        : "+r"(biased));
    return __int_as_float(biased << 23);
}

template <typename C, int EffectiveMax = 6>
__device__ __forceinline__ uint8_t
hao_direct_select_mxfp4_e8m0(float log2_value) {
    static_assert(EffectiveMax == 4 || EffectiveMax == 6);
    constexpr float EFFECTIVE_MAX_SHIFT =
        EffectiveMax == 4 ? 0.5849625007211562f : 0.0f;
    if constexpr (C::HAO_DIRECT_MX_SCALE_SELECT == 0) {
        return isfinite(log2_value)
            ? fp4pv_log2_to_e8m0_rte_finite(
                  log2_value + EFFECTIVE_MAX_SHIFT)
            : uint8_t{0};
    } else if constexpr (C::HAO_DIRECT_MX_SCALE_SELECT == 1) {
        // Rounding a positive value to its nearest power of two changes at
        // 1.5 * 2^e. In log2 space this is one shifted floor operation. Exact
        // midpoint ties round upward here; those inputs are vanishingly rare.
        constexpr float SHIFT =
            1.0f - 0.5849625007211562f + EFFECTIVE_MAX_SHIFT;
        const int rounded =
            __float2int_rd(log2_value + SHIFT);
        int exponent;
        asm(
            "{\n\t"
            ".reg .s32 biased;\n\t"
            "add.s32 biased, %1, 127;\n\t"
            "max.s32 biased, biased, 0;\n\t"
            "min.s32 %0, biased, 254;\n\t"
            "}\n"
            : "=r"(exponent)
            : "r"(rounded));
        return static_cast<uint8_t>(exponent);
    } else if constexpr (C::HAO_DIRECT_MX_SCALE_SELECT == 3) {
        // floor(x + SHIFT) == round-to-nearest(x + SHIFT - 0.5).
        // The magic-bias conversion keeps the operation on the FP/INT ALUs
        // instead of introducing an F2I dependency into every P quarter.
        constexpr float FLOOR_OFFSET =
            -0.08496244f + EFFECTIVE_MAX_SHIFT;
        constexpr float MAGIC = 12582912.0f;
        constexpr int MAGIC_BITS = 0x4b400000;
        const float shifted = __fadd_rn(log2_value, FLOOR_OFFSET);
        const int rounded =
            __float_as_int(__fadd_rn(shifted, MAGIC)) - MAGIC_BITS;
        int exponent;
        asm(
            "{\n\t"
            ".reg .s32 biased;\n\t"
            "add.s32 biased, %1, 127;\n\t"
            "max.s32 biased, biased, 0;\n\t"
            "min.s32 %0, biased, 254;\n\t"
            "}\n"
            : "=r"(exponent)
            : "r"(rounded));
        return static_cast<uint8_t>(exponent);
    } else if constexpr (C::HAO_DIRECT_MX_SCALE_SELECT == 2) {
        const float scale =
            hao_direct_exp2_native_scalar(
                log2_value + EFFECTIVE_MAX_SHIFT);
        uint32_t exponent;
        asm(
            "{\n\t"
            ".reg .pred gt_half, eq_half, odd, bump, can_bump;\n\t"
            ".reg .b32 bits, mantissa, parity, increment;\n\t"
            "mov.b32 bits, %1;\n\t"
            "bfe.u32 %0, bits, 23, 8;\n\t"
            "and.b32 mantissa, bits, 0x7fffff;\n\t"
            "and.b32 parity, %0, 1;\n\t"
            "setp.gt.u32 gt_half, mantissa, 0x400000;\n\t"
            "setp.eq.u32 eq_half, mantissa, 0x400000;\n\t"
            "setp.ne.u32 odd, parity, 0;\n\t"
            "and.pred eq_half, eq_half, odd;\n\t"
            "or.pred bump, gt_half, eq_half;\n\t"
            "setp.lt.u32 can_bump, %0, 254;\n\t"
            "and.pred bump, bump, can_bump;\n\t"
            "selp.u32 increment, 1, 0, bump;\n\t"
            "add.u32 %0, %0, increment;\n\t"
            "min.u32 %0, %0, 254;\n\t"
            "}\n"
            : "=&r"(exponent)
            : "f"(scale));
        return static_cast<uint8_t>(exponent);
    } else {
        static_assert(C::HAO_DIRECT_MX_SCALE_SELECT == 4);
        // A ceiling, rather than a nearest-power selector, guarantees that
        // the largest value represented by this block fits in E2M1.  Keep
        // this selector independent of the slower exact-rowmax schedule so
        // it can be ablated inside the production interleaved producer.
        const int ceiling = __float2int_ru(
            log2_value + EFFECTIVE_MAX_SHIFT);
        int exponent;
        asm(
            "{\n\t"
            ".reg .s32 biased;\n\t"
            "add.s32 biased, %1, 127;\n\t"
            "max.s32 biased, biased, 0;\n\t"
            "min.s32 %0, biased, 254;\n\t"
            "}\n"
            : "=r"(exponent)
            : "r"(ceiling));
        return isfinite(log2_value)
            ? static_cast<uint8_t>(exponent)
            : uint8_t{0};
    }
}

__device__ __forceinline__ uint32_t
hao_direct_pack_e2m1_pair_from_log_fast(float2 log_value) {
    const float2 affine_scale = {2.0f, 2.0f};
    const float2 affine_bias = {2.37f, 2.37f};
    const float2 transformed =
        __ffma2_rn(log_value, affine_scale, affine_bias);
    uint32_t packed;
    asm(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .s32 x, y, low;\n\t"
        "cvt.rmi.s32.f32 x, %1;\n\t"
        "max.s32 x, x, 0;\n\t"
        "min.s32 x, x, 7;\n\t"
        "setp.ge.f32 p, %3, 0fC0000000;\n\t"
        "selp.s32 low, 1, 0, p;\n\t"
        "max.s32 x, x, low;\n\t"
        "setp.ge.f32 p, %3, 0fBED47FCC;\n\t"
        "selp.s32 low, 2, 0, p;\n\t"
        "max.s32 x, x, low;\n\t"
        "cvt.rmi.s32.f32 y, %2;\n\t"
        "max.s32 y, y, 0;\n\t"
        "min.s32 y, y, 7;\n\t"
        "setp.ge.f32 p, %4, 0fC0000000;\n\t"
        "selp.s32 low, 1, 0, p;\n\t"
        "max.s32 y, y, low;\n\t"
        "setp.ge.f32 p, %4, 0fBED47FCC;\n\t"
        "selp.s32 low, 2, 0, p;\n\t"
        "max.s32 y, y, low;\n\t"
        "shl.b32 y, y, 4;\n\t"
        "or.b32 %0, x, y;\n\t"
        "}\n"
        : "=r"(packed)
        : "f"(transformed.x),
          "f"(transformed.y),
          "f"(log_value.x),
          "f"(log_value.y));
    return packed;
}

__device__ __forceinline__ uint32_t
hao_direct_pack_e2m1_pair_from_log_predicated(float2 log_value) {
    const float2 transformed = __ffma2_rn(
        log_value,
        float2{2.0f, 2.0f},
        float2{2.37f, 2.37f});
    uint32_t packed;
    asm(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .s32 x, y;\n\t"
        "cvt.rmi.s32.f32 x, %1;\n\t"
        "max.s32 x, x, 0;\n\t"
        "min.s32 x, x, 7;\n\t"
        "setp.ge.f32 p, %3, 0fC0000000;\n\t"
        "@p max.s32 x, x, 1;\n\t"
        "setp.ge.f32 p, %3, 0fBED47FCC;\n\t"
        "@p max.s32 x, x, 2;\n\t"
        "cvt.rmi.s32.f32 y, %2;\n\t"
        "max.s32 y, y, 0;\n\t"
        "min.s32 y, y, 7;\n\t"
        "setp.ge.f32 p, %4, 0fC0000000;\n\t"
        "@p max.s32 y, y, 1;\n\t"
        "setp.ge.f32 p, %4, 0fBED47FCC;\n\t"
        "@p max.s32 y, y, 2;\n\t"
        "shl.b32 y, y, 4;\n\t"
        "or.b32 %0, x, y;\n\t"
        "}\n"
        : "=r"(packed)
        : "f"(transformed.x),
          "f"(transformed.y),
          "f"(log_value.x),
          "f"(log_value.y));
    return packed;
}

__device__ __forceinline__ uint32_t
hao_direct_pack_e2m1_pair_from_log_lut16(float2 log_value) {
    // Uniform log2 bins approximate the seven positive E2M1 rounding
    // thresholds. Each nibble in the two immediates is one output code.
    const float2 transformed = __ffma2_rn(
        log_value,
        float2{3.0601740634f, 3.0601740634f},
        float2{7.1789968086f, 7.1789968086f});
    uint32_t packed;
    asm(
        "{\n\t"
        ".reg .pred high;\n\t"
        ".reg .s32 x, y;\n\t"
        ".reg .b32 lut, shift;\n\t"
        "cvt.rmi.s32.f32 x, %1;\n\t"
        "max.s32 x, x, 0;\n\t"
        "min.s32 x, x, 15;\n\t"
        "setp.ge.s32 high, x, 8;\n\t"
        "selp.b32 lut, 0x77655433, 0x22111110, high;\n\t"
        "and.b32 shift, x, 7;\n\t"
        "shl.b32 shift, shift, 2;\n\t"
        "shr.u32 lut, lut, shift;\n\t"
        "and.b32 x, lut, 0xf;\n\t"
        "cvt.rmi.s32.f32 y, %2;\n\t"
        "max.s32 y, y, 0;\n\t"
        "min.s32 y, y, 15;\n\t"
        "setp.ge.s32 high, y, 8;\n\t"
        "selp.b32 lut, 0x77655433, 0x22111110, high;\n\t"
        "and.b32 shift, y, 7;\n\t"
        "shl.b32 shift, shift, 2;\n\t"
        "shr.u32 lut, lut, shift;\n\t"
        "and.b32 y, lut, 0xf;\n\t"
        "shl.b32 y, y, 4;\n\t"
        "or.b32 %0, x, y;\n\t"
        "}\n"
        : "=r"(packed)
        : "f"(transformed.x), "f"(transformed.y));
    return packed;
}

template <int LowCorrectionCount>
__device__ __forceinline__ uint32_t
hao_direct_pack_e2m1_pair_from_log_bits(float2 log_value) {
    static_assert(
        LowCorrectionCount >= 0 && LowCorrectionCount <= 2);
    constexpr float CODE_SCALE =
        LowCorrectionCount <= 1
            ? 1.826841f
            : 1.891177f;
    // Adding 1.5 * 2^23 makes FP32 rounding place the rounded integer in
    // the low mantissa bits. The +2 bias is exactly representable at this
    // magnitude, so the packed FMA directly produces the candidate code.
    const float2 encoded = __ffma2_rn(
        log_value,
        float2{CODE_SCALE, CODE_SCALE},
        float2{12582914.0f, 12582914.0f});
    const uint32_t log_x = __float_as_uint(log_value.x);
    const uint32_t log_y = __float_as_uint(log_value.y);
    const uint32_t encoded_x = __float_as_uint(encoded.x);
    const uint32_t encoded_y = __float_as_uint(encoded.y);
    uint32_t packed;
    if constexpr (LowCorrectionCount == 0) {
        asm(
            "{\n\t"
            ".reg .s32 x, y;\n\t"
            "sub.s32 x, %1, 0x4b400000;\n\t"
            "max.s32 x, x, 0;\n\t"
            "min.s32 x, x, 7;\n\t"
            "sub.s32 y, %2, 0x4b400000;\n\t"
            "max.s32 y, y, 0;\n\t"
            "min.s32 y, y, 7;\n\t"
            "shl.b32 y, y, 4;\n\t"
            "or.b32 %0, x, y;\n\t"
            "}\n"
            : "=r"(packed)
            : "r"(encoded_x), "r"(encoded_y));
    } else if constexpr (LowCorrectionCount == 1) {
        asm(
            "{\n\t"
            ".reg .pred p;\n\t"
            ".reg .s32 x, y;\n\t"
            "sub.s32 x, %3, 0x4b400000;\n\t"
            "max.s32 x, x, 0;\n\t"
            "min.s32 x, x, 7;\n\t"
            "setp.le.u32 p, %1, 0xc0000000;\n\t"
            "@p max.s32 x, x, 1;\n\t"
            "sub.s32 y, %4, 0x4b400000;\n\t"
            "max.s32 y, y, 0;\n\t"
            "min.s32 y, y, 7;\n\t"
            "setp.le.u32 p, %2, 0xc0000000;\n\t"
            "@p max.s32 y, y, 1;\n\t"
            "shl.b32 y, y, 4;\n\t"
            "or.b32 %0, x, y;\n\t"
            "}\n"
            : "=r"(packed)
            : "r"(log_x),
              "r"(log_y),
              "r"(encoded_x),
              "r"(encoded_y));
    } else {
        asm(
            "{\n\t"
            ".reg .pred p;\n\t"
            ".reg .s32 x, y;\n\t"
            "sub.s32 x, %3, 0x4b400000;\n\t"
            "max.s32 x, x, 0;\n\t"
            "min.s32 x, x, 7;\n\t"
            "setp.le.u32 p, %1, 0xc0000000;\n\t"
            "@p max.s32 x, x, 1;\n\t"
            "setp.le.u32 p, %1, 0xbed47fcc;\n\t"
            "@p max.s32 x, x, 2;\n\t"
            "sub.s32 y, %4, 0x4b400000;\n\t"
            "max.s32 y, y, 0;\n\t"
            "min.s32 y, y, 7;\n\t"
            "setp.le.u32 p, %2, 0xc0000000;\n\t"
            "@p max.s32 y, y, 1;\n\t"
            "setp.le.u32 p, %2, 0xbed47fcc;\n\t"
            "@p max.s32 y, y, 2;\n\t"
            "shl.b32 y, y, 4;\n\t"
            "or.b32 %0, x, y;\n\t"
            "}\n"
            : "=r"(packed)
            : "r"(log_x),
              "r"(log_y),
              "r"(encoded_x),
              "r"(encoded_y));
    }
    return packed;
}

__device__ __forceinline__ uint32_t
hao_direct_pack_e2m1_pair_from_magic_encoded(float2 encoded) {
    const uint32_t encoded_x = __float_as_uint(encoded.x);
    const uint32_t encoded_y = __float_as_uint(encoded.y);
    uint32_t packed;
    asm(
        "{\n\t"
        ".reg .s32 x, y;\n\t"
        "sub.s32 x, %1, 0x4b400000;\n\t"
        "max.s32 x, x, 0;\n\t"
        "min.s32 x, x, 7;\n\t"
        "sub.s32 y, %2, 0x4b400000;\n\t"
        "max.s32 y, y, 0;\n\t"
        "min.s32 y, y, 7;\n\t"
        "shl.b32 y, y, 4;\n\t"
        "or.b32 %0, x, y;\n\t"
        "}\n"
        : "=r"(packed)
        : "r"(encoded_x), "r"(encoded_y));
    return packed;
}

__device__ __forceinline__ uint32_t
hao_direct_pack_e2m1_pair_from_log_bits_simd(float2 log_value) {
    constexpr float CODE_SCALE = 1.826841f;
    const float2 encoded = __ffma2_rn(
        log_value,
        float2{CODE_SCALE, CODE_SCALE},
        float2{12582914.0f, 12582914.0f});

    // The 0x4b400000 magic-bias base has zero low halfwords. Packing those
    // halfwords therefore yields the signed candidate codes directly, with
    // no integer subtraction. The high halfwords of the source scores are
    // sufficient for the exact -2.0 correction.
    uint32_t candidates = __byte_perm(
        __float_as_uint(encoded.x),
        __float_as_uint(encoded.y),
        0x5410);
    const uint32_t log_prefixes = __byte_perm(
        __float_as_uint(log_value.x),
        __float_as_uint(log_value.y),
        0x7632);
    const uint32_t code_one = __vsetleu2(
        log_prefixes, 0xc000c000u);
    candidates = __vmaxs2(candidates, code_one);
    candidates = __vmins2(candidates, 0x00070007u);

    const uint32_t high_code = candidates >> 12;
    return (candidates & 0x0fu) | (high_code & 0xf0u);
}

__device__ __forceinline__ int
hao_direct_qsum_x2_from_pair_byte(uint32_t packed_byte) {
    int sum = 0;
    asm(
        "{\n\t"
        ".reg .b32 weights;\n\t"
        "prmt.b32 weights, 0x03020100, 0x0c080604, %1;\n\t"
        "dp4a.s32.s32 %0, weights, 0x01010101, %0;\n\t"
        "}\n"
        : "+r"(sum)
        : "r"(packed_byte));
    return sum;
}

__device__ __forceinline__ void
hao_direct_accumulate_qsum_x2_word(
    int &sum,
    uint32_t packed_word
) {
    asm(
        "{\n\t"
        ".reg .b32 weights, selectors;\n\t"
        "prmt.b32 weights, 0x03020100, 0x0c080604, %1;\n\t"
        "dp4a.s32.s32 %0, weights, 0x01010101, %0;\n\t"
        "shr.u32 selectors, %1, 16;\n\t"
        "prmt.b32 weights, 0x03020100, 0x0c080604, selectors;\n\t"
        "dp4a.s32.s32 %0, weights, 0x01010101, %0;\n\t"
        "}\n"
        : "+r"(sum)
        : "r"(packed_word));
}

static constexpr uint32_t HaoDirectQsumLowerWeights = 0x03020100u;

__device__ __forceinline__ void
hao_direct_decode_qsum_weight_bytes(
    uint32_t packed_word,
    uint32_t &weights_lo,
    uint32_t &weights_hi,
    uint32_t lower_weights = HaoDirectQsumLowerWeights
) {
    asm(
        "{\n\t"
        ".reg .b32 first, selectors;\n\t"
        "prmt.b32 first, %3, 0x0c080604, %2;\n\t"
        "shr.u32 selectors, %2, 16;\n\t"
        "prmt.b32 %1, %3, 0x0c080604, selectors;\n\t"
        "mov.b32 %0, first;\n\t"
        "}\n"
        : "=r"(weights_lo), "=r"(weights_hi)
        : "r"(packed_word), "r"(lower_weights));
}

template <int Accumulator = 0>
__device__ __forceinline__ int
hao_direct_qsum_x2_packed_bytes(
    const uint32_t (&words)[4], uint32_t lower_weights = HaoDirectQsumLowerWeights
) {
    uint32_t w0_lo, w0_hi;
    uint32_t w1_lo, w1_hi;
    uint32_t w2_lo, w2_hi;
    uint32_t w3_lo, w3_hi;
    hao_direct_decode_qsum_weight_bytes(words[0], w0_lo, w0_hi, lower_weights);
    hao_direct_decode_qsum_weight_bytes(words[1], w1_lo, w1_hi, lower_weights);
    hao_direct_decode_qsum_weight_bytes(words[2], w2_lo, w2_hi, lower_weights);
    hao_direct_decode_qsum_weight_bytes(words[3], w3_lo, w3_hi, lower_weights);

    // Each byte sums to at most 96, so ordinary integer addition cannot
    // carry between the four independent byte lanes.
    const uint32_t partial0 = w0_lo + w0_hi + w1_lo;
    const uint32_t partial1 = w1_hi + w2_lo + w2_hi;
    const uint32_t partial2 = w3_lo + w3_hi;
    const uint32_t packed_sum = partial0 + partial1 + partial2;
    int qsum_x2;
    asm(
        "dp4a.s32.s32 %0, %1, 0x01010101, %2;"
        : "=r"(qsum_x2)
        : "r"(packed_sum), "n"(Accumulator));
    return qsum_x2;
}

template <int SkippedWord>
__device__ __forceinline__ int
hao_direct_qsum_x2_packed_bytes3(const uint32_t (&words)[4]) {
    static_assert(SkippedWord >= 0 && SkippedWord < 4);
    constexpr int W0 = SkippedWord == 0 ? 1 : 0;
    constexpr int W1 = SkippedWord <= 1 ? 2 : 1;
    constexpr int W2 = SkippedWord <= 2 ? 3 : 2;
    uint32_t w0_lo, w0_hi;
    uint32_t w1_lo, w1_hi;
    uint32_t w2_lo, w2_hi;
    hao_direct_decode_qsum_weight_bytes(words[W0], w0_lo, w0_hi);
    hao_direct_decode_qsum_weight_bytes(words[W1], w1_lo, w1_hi);
    hao_direct_decode_qsum_weight_bytes(words[W2], w2_lo, w2_hi);
    const uint32_t packed_sum =
        (w0_lo + w0_hi) +
        (w1_lo + w1_hi) +
        (w2_lo + w2_hi);
    int qsum_x2;
    asm(
        "dp4a.s32.s32 %0, %1, 0x01010101, 0;"
        : "=r"(qsum_x2)
        : "r"(packed_sum));
    return qsum_x2;
}

__device__ __forceinline__ int
hao_direct_qsum_x2_packed_bytes_pairwise(
    const uint32_t (&words)[4]
) {
    uint32_t packed_sum0;
    {
        uint32_t w0_lo, w0_hi;
        uint32_t w1_lo, w1_hi;
        hao_direct_decode_qsum_weight_bytes(words[0], w0_lo, w0_hi);
        hao_direct_decode_qsum_weight_bytes(words[1], w1_lo, w1_hi);
        packed_sum0 = (w0_lo + w0_hi) + (w1_lo + w1_hi);
    }
    uint32_t packed_sum1;
    {
        uint32_t w2_lo, w2_hi;
        uint32_t w3_lo, w3_hi;
        hao_direct_decode_qsum_weight_bytes(words[2], w2_lo, w2_hi);
        hao_direct_decode_qsum_weight_bytes(words[3], w3_lo, w3_hi);
        packed_sum1 = (w2_lo + w2_hi) + (w3_lo + w3_hi);
    }
    int qsum_x2 = 0;
    asm(
        "dp4a.s32.s32 %0, %1, 0x01010101, %0;\n\t"
        "dp4a.s32.s32 %0, %2, 0x01010101, %0;"
        : "+r"(qsum_x2)
        : "r"(packed_sum0), "r"(packed_sum1));
    return qsum_x2;
}

__device__ __forceinline__ bool
hao_direct_word_contains_e2m1_six(uint32_t packed_word) {
    const uint32_t low_three_bits =
        packed_word &
        (packed_word >> 1) &
        (packed_word >> 2) &
        0x11111111u;
    return low_three_bits != 0;
}

template <int LocalQuarter, int PQuarter>
__device__ __forceinline__ void
hao_direct_load_nv_denom_snapshot_quarter(
    hao_direct_nv_denom_half_snapshot &snapshot,
    uint32_t p_row_base
) {
    asm volatile(
        "{tcgen05.ld.sync.aligned.32x32b.x4.b32 "
        "{%0,%1,%2,%3}, [%4];}"
        : "=r"(snapshot.word[LocalQuarter][0]),
          "=r"(snapshot.word[LocalQuarter][1]),
          "=r"(snapshot.word[LocalQuarter][2]),
          "=r"(snapshot.word[LocalQuarter][3])
        : "r"(p_row_base + PQuarter * 4));
}

template <int Quarter>
__device__ __forceinline__ void
hao_direct_store_nv_first_payload_quarter_smem(
    hao_direct_nv_first_payload_smem &dst,
    int reader_warp,
    const uint32_t (&words)[4]
) {
    static_assert(Quarter == 0 || Quarter == 1);
    const int row = reader_warp * 32 + warp::laneid();
    const uint32_t address = __cvta_generic_to_shared(
        &dst.word[row][Quarter * 4]);
    asm volatile(
        "st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
        :: "r"(address),
           "r"(words[0]),
           "r"(words[1]),
           "r"(words[2]),
           "r"(words[3]));
}

template <int Quarter>
__device__ __forceinline__ void
hao_direct_store_mx_denom_payload_quarter_smem(
    hao_direct_mx_denom_payload_smem &dst,
    int reader_warp,
    const uint32_t (&words)[4]
) {
    static_assert(Quarter >= 0 && Quarter < 4);
    const int row = reader_warp * 32 + warp::laneid();
    const uint32_t address = __cvta_generic_to_shared(
        &dst.word[row][Quarter * 4]);
    asm volatile(
        "st.shared.v4.b32 [%0], {%1,%2,%3,%4};"
        :: "r"(address),
           "r"(words[0]),
           "r"(words[1]),
           "r"(words[2]),
           "r"(words[3]));
}

__device__ __forceinline__ void
hao_direct_load_mx_denom_payload_smem(
    hao_direct_nv_denom_half_snapshot &first,
    hao_direct_nv_denom_half_snapshot &tail,
    const hao_direct_mx_denom_payload_smem &src,
    int row_group
) {
    const int row = row_group * 32 + warp::laneid();
    const uint32_t address = __cvta_generic_to_shared(
        &src.word[row][0]);
    asm volatile(
        "ld.shared.v4.b32 {%0,%1,%2,%3}, [%16];\n\t"
        "ld.shared.v4.b32 {%4,%5,%6,%7}, [%16+16];\n\t"
        "ld.shared.v4.b32 {%8,%9,%10,%11}, [%16+32];\n\t"
        "ld.shared.v4.b32 {%12,%13,%14,%15}, [%16+48];"
        : "=r"(first.word[0][0]),
          "=r"(first.word[0][1]),
          "=r"(first.word[0][2]),
          "=r"(first.word[0][3]),
          "=r"(first.word[1][0]),
          "=r"(first.word[1][1]),
          "=r"(first.word[1][2]),
          "=r"(first.word[1][3]),
          "=r"(tail.word[0][0]),
          "=r"(tail.word[0][1]),
          "=r"(tail.word[0][2]),
          "=r"(tail.word[0][3]),
          "=r"(tail.word[1][0]),
          "=r"(tail.word[1][1]),
          "=r"(tail.word[1][2]),
          "=r"(tail.word[1][3])
        : "r"(address));
}

__device__ __forceinline__ void
hao_direct_load_nv_first_payload_smem(
    hao_direct_nv_denom_half_snapshot &snapshot,
    const hao_direct_nv_first_payload_smem &src,
    int row_group
) {
    const int row = row_group * 32 + warp::laneid();
    const uint32_t address = __cvta_generic_to_shared(
        &src.word[row][0]);
    asm volatile(
        "ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
        "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+16];"
        : "=r"(snapshot.word[0][0]),
          "=r"(snapshot.word[0][1]),
          "=r"(snapshot.word[0][2]),
          "=r"(snapshot.word[0][3]),
          "=r"(snapshot.word[1][0]),
          "=r"(snapshot.word[1][1]),
          "=r"(snapshot.word[1][2]),
          "=r"(snapshot.word[1][3])
        : "r"(address));
}

__device__ __forceinline__ void
hao_direct_load_nv_first_scale(
    hao_direct_nv_denom_half_snapshot &snapshot,
    uint32_t score_base,
    int row_group
) {
    asm volatile(
        "{tcgen05.ld.sync.aligned.32x32b.x1.b32 "
        "{%0}, [%1];}"
        : "=r"(snapshot.scale_half)
        : "r"(score_base + 32 + row_group));
}

template <int Half, typename P>
__device__ __forceinline__ void
hao_direct_load_nv_denom_snapshot(
    hao_direct_nv_denom_half_snapshot &snapshot,
    const P &p,
    uint32_t score_base,
    int row_group
) {
    static_assert(Half == 0 || Half == 1);
    const uint32_t p_row_base =
        p.addr + (static_cast<uint32_t>(row_group * 32) << 16);
    hao_direct_load_nv_denom_snapshot_quarter<0, Half * 2>(
        snapshot, p_row_base);
    hao_direct_load_nv_denom_snapshot_quarter<1, Half * 2 + 1>(
        snapshot, p_row_base);
    asm volatile(
        "{tcgen05.ld.sync.aligned.32x32b.x1.b32 "
        "{%0}, [%1];}"
        : "=r"(snapshot.scale_half)
        : "r"(
              score_base +
              (Half == 0 ? 32 : 36) +
              row_group));
}

template <int Half, typename C, typename P>
__device__ __forceinline__ void
hao_direct_load_mx_denom_snapshot(
    hao_direct_nv_denom_half_snapshot &snapshot,
    const P &p,
    uint32_t score_base,
    int row_group
) {
    static_assert(Half == 0 || Half == 1);
    const uint32_t p_row_base =
        p.addr + (static_cast<uint32_t>(row_group * 32) << 16);
    if constexpr (C::HAO_DIRECT_MX_DENOM_LOAD_WIDTH == 4) {
        hao_direct_load_nv_denom_snapshot_quarter<0, Half * 2>(
            snapshot, p_row_base);
        hao_direct_load_nv_denom_snapshot_quarter<1, Half * 2 + 1>(
            snapshot, p_row_base);
    } else {
        asm volatile(
            "{tcgen05.ld.sync.aligned.32x32b.x8.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];}"
            : "=r"(snapshot.word[0][0]),
              "=r"(snapshot.word[0][1]),
              "=r"(snapshot.word[0][2]),
              "=r"(snapshot.word[0][3]),
              "=r"(snapshot.word[1][0]),
              "=r"(snapshot.word[1][1]),
              "=r"(snapshot.word[1][2]),
              "=r"(snapshot.word[1][3])
            : "r"(p_row_base + Half * 8));
    }
    asm volatile(
        "{tcgen05.ld.sync.aligned.32x32b.x1.b32 "
        "{%0}, [%1];}"
        : "=r"(snapshot.scale_half)
        : "r"(
              score_base +
              (Half == 0 ? 32 : 48) +
              row_group));
}

template <typename C, typename P, typename PScale>
__device__ __forceinline__ void
hao_direct_load_mx_denom_snapshot_pair(
    hao_direct_nv_denom_half_snapshot &first,
    hao_direct_nv_denom_half_snapshot &tail,
    const P &p,
    PScale &p_scale_smem,
    uint32_t score_base,
    int row_group
) {
    if constexpr (C::HAO_DIRECT_MX_DENOM_LOAD_WIDTH == 16) {
        const uint32_t p_row_base =
            p.addr + (static_cast<uint32_t>(row_group * 32) << 16);
        asm volatile(
            "{tcgen05.ld.sync.aligned.32x32b.x16.b32 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
            "[%16];}"
            : "=r"(first.word[0][0]),
              "=r"(first.word[0][1]),
              "=r"(first.word[0][2]),
              "=r"(first.word[0][3]),
              "=r"(first.word[1][0]),
              "=r"(first.word[1][1]),
              "=r"(first.word[1][2]),
              "=r"(first.word[1][3]),
              "=r"(tail.word[0][0]),
              "=r"(tail.word[0][1]),
              "=r"(tail.word[0][2]),
              "=r"(tail.word[0][3]),
              "=r"(tail.word[1][0]),
              "=r"(tail.word[1][1]),
              "=r"(tail.word[1][2]),
              "=r"(tail.word[1][3])
            : "r"(p_row_base));
        if constexpr (C::HAO_DIRECT_MX_DENOM_SCALE_SMEM) {
            const int row = row_group * 32 + warp::laneid();
            const uint32_t packed_scale =
                fp4pv_load_mxfp4_scale_word_swizzled(
                    p_scale_smem, row);
            first.scale_half = packed_scale;
            tail.scale_half = packed_scale;
        } else {
            asm volatile(
                "{tcgen05.ld.sync.aligned.32x32b.x1.b32 "
                "{%0}, [%2];}\n\t"
                "{tcgen05.ld.sync.aligned.32x32b.x1.b32 "
                "{%1}, [%3];}"
                : "=r"(first.scale_half), "=r"(tail.scale_half)
                : "r"(score_base + 32 + row_group),
                  "r"(score_base + 48 + row_group));
        }
    } else {
        hao_direct_load_mx_denom_snapshot<0, C>(
            first, p, score_base, row_group);
        hao_direct_load_mx_denom_snapshot<1, C>(
            tail, p, score_base, row_group);
    }
}

template <int FirstQuarter, int DenomWords, bool KnownMax>
__device__ __forceinline__ float
hao_direct_sum_nv_denom_snapshot(
    const hao_direct_nv_denom_half_snapshot &snapshot
) {
    static_assert(FirstQuarter == 0 || FirstQuarter == 2);
    static_assert(
        DenomWords == 1 || DenomWords == 2 || DenomWords == 4);
    float sum = 0.0f;
    #pragma unroll
    for (int quarter = 0; quarter < 2; ++quarter) {
        int qsum_x2 = 0;
        bool sampled_max = false;
        if constexpr (DenomWords == 4) {
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                hao_direct_accumulate_qsum_x2_word(
                    qsum_x2,
                    snapshot.word[quarter][word]);
                if constexpr (KnownMax) {
                    sampled_max =
                        sampled_max ||
                        hao_direct_word_contains_e2m1_six(
                            snapshot.word[quarter][word]);
                }
            }
        } else if constexpr (DenomWords == 2) {
            constexpr int first_word_base = FirstQuarter & 1;
            const int first_word = first_word_base ^ (quarter & 1);
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2,
                snapshot.word[quarter][first_word]);
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2,
                snapshot.word[quarter][first_word + 2]);
            if constexpr (KnownMax) {
                sampled_max =
                    hao_direct_word_contains_e2m1_six(
                        snapshot.word[quarter][first_word]) ||
                    hao_direct_word_contains_e2m1_six(
                        snapshot.word[quarter][first_word + 2]);
            }
        } else {
            constexpr int first_word = FirstQuarter & 3;
            const int word = (first_word + quarter) & 3;
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2,
                snapshot.word[quarter][word]);
            if constexpr (KnownMax) {
                sampled_max =
                    hao_direct_word_contains_e2m1_six(
                        snapshot.word[quarter][word]);
            }
        }
        const uint32_t scale_bits =
            (snapshot.scale_half >> (quarter * 16)) &
            0xffu;
        const float scale = __uint_as_float(
            (scale_bits << 20) + (120u << 23));
        float represented_sum;
        if constexpr (KnownMax) {
            constexpr float sampled_values =
                8.0f * static_cast<float>(DenomWords);
            const float residual_scale =
                sampled_max
                    ? 31.0f / (sampled_values - 1.0f)
                    : 31.0f / sampled_values;
            const float sampled_residual =
                static_cast<float>(qsum_x2) -
                (sampled_max ? 12.0f : 0.0f);
            represented_sum =
                0.5f *
                __fmaf_rn(
                    residual_scale,
                    sampled_residual,
                    12.0f);
        } else {
            constexpr float extrapolation =
                4.0f / static_cast<float>(DenomWords);
            represented_sum =
                (0.5f * extrapolation) *
                static_cast<float>(qsum_x2);
        }
        sum = __fmaf_rn(
            scale,
            represented_sum,
            sum);
    }
    return sum;
}

template <int Quarter, typename C>
__device__ __forceinline__ float
hao_direct_sum_mx_denom_quarter(
    const hao_direct_nv_denom_half_snapshot &snapshot
) {
    static_assert(Quarter >= 0 && Quarter < 4);
    constexpr int LocalQuarter = Quarter & 1;
    int qsum_x2 = 0;
    if constexpr (C::HAO_DIRECT_MX_DENOM_WORDS == 4) {
        if constexpr (C::HAO_DIRECT_MX_DENOM_DECODE_MODE == 2) {
            qsum_x2 = hao_direct_qsum_x2_packed_bytes_pairwise(
                snapshot.word[LocalQuarter]);
        } else if constexpr (C::HAO_DIRECT_MX_DENOM_DECODE_MODE == 1) {
            qsum_x2 = hao_direct_qsum_x2_packed_bytes(
                snapshot.word[LocalQuarter]);
        } else if constexpr (C::HAO_DIRECT_MX_DENOM_SUM_LANES == 1) {
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, snapshot.word[LocalQuarter][0]);
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, snapshot.word[LocalQuarter][1]);
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, snapshot.word[LocalQuarter][2]);
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, snapshot.word[LocalQuarter][3]);
        } else if constexpr (C::HAO_DIRECT_MX_DENOM_SUM_LANES == 2) {
            int qsum1_x2 = 0;
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, snapshot.word[LocalQuarter][0]);
            hao_direct_accumulate_qsum_x2_word(
                qsum1_x2, snapshot.word[LocalQuarter][1]);
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, snapshot.word[LocalQuarter][2]);
            hao_direct_accumulate_qsum_x2_word(
                qsum1_x2, snapshot.word[LocalQuarter][3]);
            qsum_x2 += qsum1_x2;
        } else {
            int qsum1_x2 = 0;
            int qsum2_x2 = 0;
            int qsum3_x2 = 0;
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, snapshot.word[LocalQuarter][0]);
            hao_direct_accumulate_qsum_x2_word(
                qsum1_x2, snapshot.word[LocalQuarter][1]);
            hao_direct_accumulate_qsum_x2_word(
                qsum2_x2, snapshot.word[LocalQuarter][2]);
            hao_direct_accumulate_qsum_x2_word(
                qsum3_x2, snapshot.word[LocalQuarter][3]);
            qsum_x2 =
                (qsum_x2 + qsum1_x2) +
                (qsum2_x2 + qsum3_x2);
        }
    } else if constexpr (C::HAO_DIRECT_MX_DENOM_WORDS == 3) {
        constexpr int SkippedWord = Quarter & 3;
        if constexpr (C::HAO_DIRECT_MX_DENOM_DECODE_MODE == 1) {
            qsum_x2 = hao_direct_qsum_x2_packed_bytes3<SkippedWord>(
                snapshot.word[LocalQuarter]);
        } else {
            if constexpr (SkippedWord != 0) {
                hao_direct_accumulate_qsum_x2_word(
                    qsum_x2, snapshot.word[LocalQuarter][0]);
            }
            if constexpr (SkippedWord != 1) {
                hao_direct_accumulate_qsum_x2_word(
                    qsum_x2, snapshot.word[LocalQuarter][1]);
            }
            if constexpr (SkippedWord != 2) {
                hao_direct_accumulate_qsum_x2_word(
                    qsum_x2, snapshot.word[LocalQuarter][2]);
            }
            if constexpr (SkippedWord != 3) {
                hao_direct_accumulate_qsum_x2_word(
                    qsum_x2, snapshot.word[LocalQuarter][3]);
            }
        }
    } else if constexpr (C::HAO_DIRECT_MX_DENOM_WORDS == 2) {
        constexpr int FirstWord = Quarter & 1;
        hao_direct_accumulate_qsum_x2_word(
            qsum_x2, snapshot.word[LocalQuarter][FirstWord]);
        hao_direct_accumulate_qsum_x2_word(
            qsum_x2, snapshot.word[LocalQuarter][FirstWord + 2]);
    } else {
        constexpr int Word = Quarter & 3;
        hao_direct_accumulate_qsum_x2_word(
            qsum_x2, snapshot.word[LocalQuarter][Word]);
    }

    const uint32_t e8m0 =
        (snapshot.scale_half >> (Quarter * 8)) & 0xffu;
    float group_scale = __uint_as_float(e8m0 << 23);
    float represented_sum;
    if constexpr (C::HAO_DIRECT_MX_DENOM_MAGIC_I2F) {
        constexpr uint32_t MAGIC_BIAS_BITS = 0x4b000000u;
        const float biased_sum = __uint_as_float(
            MAGIC_BIAS_BITS + static_cast<uint32_t>(qsum_x2));
        const float negative_scaled_bias = __uint_as_float(
            0x80000000u | ((e8m0 + 23u) << 23));
        represented_sum = __fmaf_rn(
            biased_sum, group_scale, negative_scaled_bias);
        group_scale = 1.0f;
    } else {
        represented_sum = static_cast<float>(qsum_x2);
    }
    if constexpr (!C::HAO_DIRECT_MX_DENOM_FACTOR_HOIST) {
        group_scale *= 1.0f / 6.0f;
        represented_sum *=
            2.0f / static_cast<float>(C::HAO_DIRECT_MX_DENOM_WORDS);
    }
    return group_scale * represented_sum;
}

template <int FirstQuarter, typename C>
__device__ __forceinline__ float
hao_direct_sum_mx_denom_snapshot(
    const hao_direct_nv_denom_half_snapshot &snapshot
) {
    static_assert(FirstQuarter == 0 || FirstQuarter == 2);
    return
        hao_direct_sum_mx_denom_quarter<FirstQuarter, C>(snapshot) +
        hao_direct_sum_mx_denom_quarter<FirstQuarter + 1, C>(snapshot);
}

template <typename C>
__device__ __forceinline__ void
hao_direct_accumulate_mx_denom_snapshot_pair(
    float &sum,
    const hao_direct_nv_denom_half_snapshot &first,
    const hao_direct_nv_denom_half_snapshot &tail
) {
    if constexpr (C::HAO_DIRECT_MX_DENOM_INT_SCALE_FUSION) {
        const int q0 = hao_direct_qsum_x2_packed_bytes(first.word[0]);
        const int q1 = hao_direct_qsum_x2_packed_bytes(first.word[1]);
        const int q2 = hao_direct_qsum_x2_packed_bytes(tail.word[0]);
        const int q3 = hao_direct_qsum_x2_packed_bytes(tail.word[1]);
        const uint32_t e0 = first.scale_half & 0xffu;
        const uint32_t e1 = (first.scale_half >> 8) & 0xffu;
        const uint32_t e2 = (tail.scale_half >> 16) & 0xffu;
        const uint32_t e3 = (tail.scale_half >> 24) & 0xffu;
        const uint32_t n0 = q0 == 0 ? 255u : e0;
        const uint32_t n1 = q1 == 0 ? 255u : e1;
        const uint32_t n2 = q2 == 0 ? 255u : e2;
        const uint32_t n3 = q3 == 0 ? 255u : e3;
        const uint32_t emin = min(min(n0, n1), min(n2, n3));
        if (emin != 255u) {
            const uint32_t x0 = q0 == 0 ? emin : e0;
            const uint32_t x1 = q1 == 0 ? emin : e1;
            const uint32_t x2 = q2 == 0 ? emin : e2;
            const uint32_t x3 = q3 == 0 ? emin : e3;
            const uint32_t emax = max(max(x0, x1), max(x2, x3));
            if (emax - emin <= 20u) {
                const uint32_t aligned0 =
                    static_cast<uint32_t>(q0) << (x0 - emin);
                const uint32_t aligned1 =
                    static_cast<uint32_t>(q1) << (x1 - emin);
                const uint32_t aligned2 =
                    static_cast<uint32_t>(q2) << (x2 - emin);
                const uint32_t aligned3 =
                    static_cast<uint32_t>(q3) << (x3 - emin);
                const uint32_t aligned_sum =
                    (aligned0 + aligned1) + (aligned2 + aligned3);
                const float common_scale =
                    __uint_as_float(emin << 23);
                sum = __fmaf_rn(
                    common_scale,
                    static_cast<float>(aligned_sum),
                    sum);
            } else {
                sum = __fmaf_rn(
                    __uint_as_float(e0 << 23),
                    static_cast<float>(q0),
                    sum);
                sum = __fmaf_rn(
                    __uint_as_float(e1 << 23),
                    static_cast<float>(q1),
                    sum);
                sum = __fmaf_rn(
                    __uint_as_float(e2 << 23),
                    static_cast<float>(q2),
                    sum);
                sum = __fmaf_rn(
                    __uint_as_float(e3 << 23),
                    static_cast<float>(q3),
                    sum);
            }
        }
    } else {
        sum += hao_direct_sum_mx_denom_snapshot<0, C>(first);
        sum += hao_direct_sum_mx_denom_snapshot<2, C>(tail);
    }
}

template <typename C>
__device__ __forceinline__ float
hao_direct_finalize_mx_denom(float sum) {
    if constexpr (
        C::HAO_DIRECT_MX_DENOM_FACTOR_HOIST &&
        !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
        return sum *
            (1.0f /
             (3.0f * static_cast<float>(
                 C::HAO_DIRECT_MX_DENOM_WORDS)));
    }
    return sum;
}

__device__ __forceinline__ void
hao_direct_packed_float_to_e2m1_relu(
    float f0,
    float f1,
    float f2,
    float f3,
    float f4,
    float f5,
    float f6,
    float f7,
    uint32_t &out
) {
    asm volatile(
        "{\n"
        ".reg .b8 byte0;\n"
        ".reg .b8 byte1;\n"
        ".reg .b8 byte2;\n"
        ".reg .b8 byte3;\n"
        "cvt.rn.relu.satfinite.e2m1x2.f32 "
        "byte0, %2, %1;\n"
        "cvt.rn.relu.satfinite.e2m1x2.f32 "
        "byte1, %4, %3;\n"
        "cvt.rn.relu.satfinite.e2m1x2.f32 "
        "byte2, %6, %5;\n"
        "cvt.rn.relu.satfinite.e2m1x2.f32 "
        "byte3, %8, %7;\n"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3),
          "f"(f4), "f"(f5), "f"(f6), "f"(f7));
}

struct hao_direct_mx_log_word_result {
    uint32_t word;
    int pair_owned_qsum_x2;
};

template <int PairBase, typename C>
__device__ __forceinline__ hao_direct_mx_log_word_result
hao_direct_pack_mxfp4_log_word_predicated(
    score_quarter_regs &scores,
    float2 score_scale,
    float2 quant_bias
) {
    static_assert(
        PairBase == 0 || PairBase == 4 ||
        PairBase == 8 || PairBase == 12);
    uint32_t bytes[4];
    fp4pv_stage2_static_for<0, 4>([&](auto local_pair_tag) {
        constexpr int LocalPair =
            decltype(local_pair_tag)::value;
        constexpr int Pair = PairBase + LocalPair;
        const float2 log_value = __ffma2_rn(
            (&scores.v0)[Pair],
            score_scale,
            quant_bias);
        bytes[LocalPair] =
            hao_direct_pack_e2m1_pair_from_log_predicated(
                log_value);
    });
    const uint32_t word =
        bytes[0] |
        (bytes[1] << 8) |
        (bytes[2] << 16) |
        (bytes[3] << 24);
    int pair_owned_qsum_x2 = 0;
    if constexpr (
        C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE == 4 &&
        !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
        const int sum0 =
            hao_direct_qsum_x2_from_pair_byte(bytes[0]);
        const int sum1 =
            hao_direct_qsum_x2_from_pair_byte(bytes[1]);
        const int sum2 =
            hao_direct_qsum_x2_from_pair_byte(bytes[2]);
        const int sum3 =
            hao_direct_qsum_x2_from_pair_byte(bytes[3]);
        pair_owned_qsum_x2 =
            (sum0 + sum1) + (sum2 + sum3);
    }
    return {word, pair_owned_qsum_x2};
}

template <typename C>
__device__ __forceinline__ void
hao_direct_pack_mxfp4_log_codes(
    score_quarter_regs &scores,
    float2 score_scale,
    float2 quant_bias,
    uint32_t (&words)[4]
) {
    words[0] = 0;
    words[1] = 0;
    words[2] = 0;
    words[3] = 0;
    fp4pv_stage2_static_for<0, 16>([&](auto pair_tag) {
        constexpr int Pair = decltype(pair_tag)::value;
        constexpr int Word = Pair / 4;
        constexpr int Shift = (Pair % 4) * 8;
        const float2 log_value = __ffma2_rn(
            (&scores.v0)[Pair],
            score_scale,
            quant_bias);
        uint32_t packed_byte;
        if constexpr (
            C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE == 1) {
            const fp4pv_ex2_range_f32x2 range =
                fp4pv_ex2_alu_range_f32x2(log_value);
            packed_byte =
                fp4pv_pack_e2m1_pair_from_log(range);
        } else {
            static_assert(
                C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE == 2);
            packed_byte =
                hao_direct_pack_e2m1_pair_from_log_fast(
                    log_value);
        }
        words[Word] |= packed_byte << Shift;
    });
}

__device__ __forceinline__ float hao_direct_quantize_nvfp4_group(
    float2 &v0,
    float2 &v1,
    float2 &v2,
    float2 &v3,
    float2 &v4,
    float2 &v5,
    float2 &v6,
    float2 &v7,
    uint32_t &word0,
    uint32_t &word1,
    float &scale
) {
    const float sum = hao_direct_sum8_pairs(
        v0, v1, v2, v3, v4, v5, v6, v7);
    const float group_max = hao_direct_max8_pairs(
        v0, v1, v2, v3, v4, v5, v6, v7);
    scale = group_max * (1.0f / 6.0f);
    const float inv_scale =
        group_max > 0.0f ? 6.0f / group_max : 0.0f;
    const float2 factor = {inv_scale, inv_scale};
    v0 = __fmul2_rn(v0, factor);
    v1 = __fmul2_rn(v1, factor);
    v2 = __fmul2_rn(v2, factor);
    v3 = __fmul2_rn(v3, factor);
    v4 = __fmul2_rn(v4, factor);
    v5 = __fmul2_rn(v5, factor);
    v6 = __fmul2_rn(v6, factor);
    v7 = __fmul2_rn(v7, factor);
    fp4pv_packed_float_to_e2m1(
        v0.x, v0.y, v1.x, v1.y,
        v2.x, v2.y, v3.x, v3.y,
        word0);
    fp4pv_packed_float_to_e2m1(
        v4.x, v4.y, v5.x, v5.y,
        v6.x, v6.y, v7.x, v7.y,
        word1);
    return sum;
}

template <
    int Quarter,
    int PairBase,
    typename C,
    bool ForceAffine = false>
__device__ __forceinline__ float
hao_direct_quantize_nvfp4_group_log2(
    float2 *values,
    float row_max,
    float scale_log2,
    float shared_group_max,
    float prepared_quant_bias,
    float prepared_scale,
    uint32_t &word0,
    uint32_t &word1,
    float &scale
) {
    static_assert(PairBase == 0 || PairBase == 8);
    constexpr float LOG2_FP4_MAX = 2.584962500721156f;
    constexpr bool FOLD_PWL_NORMALIZATION =
        C::HAO_DIRECT_NV_SHIFTLESS_SOFTMAX &&
        C::HAO_DIRECT_NV_PWL_EXP2_MODE != 0;
    const float2 score_scale = {scale_log2, scale_log2};
    const float2 row_bias = {
        -row_max * scale_log2,
        -row_max * scale_log2};
    float group_max;
    if constexpr (C::HAO_DIRECT_NV_QUARTER_SCALE) {
        group_max = shared_group_max;
    } else if constexpr (FOLD_PWL_NORMALIZATION) {
        group_max = hao_direct_max8_pairs(
            values[0], values[1], values[2], values[3],
            values[4], values[5], values[6], values[7]);
    } else {
        fp4pv_stage2_static_for<0, 8>([&](auto pair_tag) {
            constexpr int Pair = decltype(pair_tag)::value;
            values[Pair] =
                __ffma2_rn(values[Pair], score_scale, row_bias);
        });
        group_max = hao_direct_max8_pairs(
            values[0], values[1], values[2], values[3],
            values[4], values[5], values[6], values[7]);
    }
    float quant_bias_scalar;
    if constexpr (C::HAO_DIRECT_NV_QUARTER_SCALE) {
        quant_bias_scalar = prepared_quant_bias;
        scale = prepared_scale;
    } else {
        const float normalized_group_max =
            FOLD_PWL_NORMALIZATION
                ? (group_max - row_max) * scale_log2
                : group_max;
        const float quant_log2_scale =
            fmaxf(normalized_group_max, -100.0f) -
            LOG2_FP4_MAX;
        quant_bias_scalar =
            FOLD_PWL_NORMALIZATION
                ? -row_max * scale_log2 - quant_log2_scale
                : -quant_log2_scale;
        scale = hao_direct_exp2_native_scalar(
            quant_log2_scale +
            C::HAO_DIRECT_NV_P_GLOBAL_LOG2);
    }
    const float2 quant_bias = {
        quant_bias_scalar, quant_bias_scalar};

    constexpr float CUBIC_A =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_A;
    constexpr float CUBIC_B =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_B;
    constexpr float CUBIC_C =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_C;
    constexpr float CUBIC_D =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_D;
    const float score_scale2 = scale_log2 * scale_log2;
    const float quant_bias2 =
        quant_bias_scalar * quant_bias_scalar;
    const float cubic_raw_a_scalar =
        CUBIC_A * score_scale2 * scale_log2;
    const float cubic_raw_b_scalar =
        score_scale2 * __fmaf_rn(
            3.0f * CUBIC_A,
            quant_bias_scalar,
            CUBIC_B);
    const float cubic_raw_c_scalar =
        scale_log2 * __fmaf_rn(
            3.0f * CUBIC_A,
            quant_bias2,
            __fmaf_rn(
                2.0f * CUBIC_B,
                quant_bias_scalar,
                CUBIC_C));
    const float cubic_raw_d_scalar = __fmaf_rn(
        CUBIC_A * quant_bias_scalar,
        quant_bias2,
        __fmaf_rn(
            CUBIC_B,
            quant_bias2,
            __fmaf_rn(
                CUBIC_C,
                quant_bias_scalar,
                CUBIC_D)));
    const float2 cubic_raw_a = {
        cubic_raw_a_scalar, cubic_raw_a_scalar};
    const float2 cubic_raw_b = {
        cubic_raw_b_scalar, cubic_raw_b_scalar};
    const float2 cubic_raw_c = {
        cubic_raw_c_scalar, cubic_raw_c_scalar};
    const float2 cubic_raw_d = {
        cubic_raw_d_scalar, cubic_raw_d_scalar};
    constexpr float REFIT_CUBIC_A =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_A;
    constexpr float REFIT_CUBIC_B =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_B;
    constexpr float REFIT_CUBIC_C =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_C;
    constexpr float REFIT_CUBIC_D =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_D;
    const float refit_cubic_raw_a_scalar =
        REFIT_CUBIC_A * score_scale2 * scale_log2;
    const float refit_cubic_raw_b_scalar =
        score_scale2 * __fmaf_rn(
            3.0f * REFIT_CUBIC_A,
            quant_bias_scalar,
            REFIT_CUBIC_B);
    const float refit_cubic_raw_c_scalar =
        scale_log2 * __fmaf_rn(
            3.0f * REFIT_CUBIC_A,
            quant_bias2,
            __fmaf_rn(
                2.0f * REFIT_CUBIC_B,
                quant_bias_scalar,
                REFIT_CUBIC_C));
    const float refit_cubic_raw_d_scalar = __fmaf_rn(
        REFIT_CUBIC_A * quant_bias_scalar,
        quant_bias2,
        __fmaf_rn(
            REFIT_CUBIC_B,
            quant_bias2,
            __fmaf_rn(
                REFIT_CUBIC_C,
                quant_bias_scalar,
                REFIT_CUBIC_D)));
    const float2 refit_cubic_raw_a = {
        refit_cubic_raw_a_scalar, refit_cubic_raw_a_scalar};
    const float2 refit_cubic_raw_b = {
        refit_cubic_raw_b_scalar, refit_cubic_raw_b_scalar};
    const float2 refit_cubic_raw_c = {
        refit_cubic_raw_c_scalar, refit_cubic_raw_c_scalar};
    const float2 refit_cubic_raw_d = {
        refit_cubic_raw_d_scalar, refit_cubic_raw_d_scalar};
    constexpr float AFFINE_A =
        TK_HAO_DIRECT_FP4PV_NV_AFFINE_A;
    constexpr float AFFINE_B =
        TK_HAO_DIRECT_FP4PV_NV_AFFINE_B;
    const float2 affine_raw_scale = {
        AFFINE_A * scale_log2,
        AFFINE_A * scale_log2};
    const float2 affine_raw_bias = {
        AFFINE_A * quant_bias_scalar + AFFINE_B,
        AFFINE_A * quant_bias_scalar + AFFINE_B};
    constexpr float HINGE_M =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_M;
    constexpr float HINGE_B =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_B;
    constexpr float HINGE_D =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_D;
    constexpr float HINGE_T =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_T;
    constexpr float HINGE_LOW_M = HINGE_M - HINGE_D;
    constexpr float HINGE_LOW_B =
        HINGE_B + HINGE_D * HINGE_T;
    constexpr float HINGE_HIGH_M = HINGE_M + HINGE_D;
    constexpr float HINGE_HIGH_B =
        HINGE_B - HINGE_D * HINGE_T;
    const float2 hinge_low_raw_scale = {
        HINGE_LOW_M * scale_log2,
        HINGE_LOW_M * scale_log2};
    const float2 hinge_low_raw_bias = {
        HINGE_LOW_M * quant_bias_scalar + HINGE_LOW_B,
        HINGE_LOW_M * quant_bias_scalar + HINGE_LOW_B};
    const float2 hinge_high_raw_scale = {
        HINGE_HIGH_M * scale_log2,
        HINGE_HIGH_M * scale_log2};
    const float2 hinge_high_raw_bias = {
        HINGE_HIGH_M * quant_bias_scalar + HINGE_HIGH_B,
        HINGE_HIGH_M * quant_bias_scalar + HINGE_HIGH_B};

    fp4pv_stage2_static_for<0, 8>([&](auto pair_tag) {
        constexpr int LocalPair = decltype(pair_tag)::value;
        constexpr int Pair = PairBase + LocalPair;
        constexpr int sample_offset = Quarter & 3;
        constexpr int extra_offset = (sample_offset + 2) & 3;
        constexpr int local_word_pair = Pair & 3;
        constexpr bool four_native =
            Pair == sample_offset ||
            Pair == sample_offset + 8 ||
            Pair == 4 ||
            Pair == 12;
        constexpr bool six_native =
            four_native ||
            Pair == extra_offset ||
            Pair == extra_offset + 8;
        constexpr bool eight_native =
            local_word_pair == sample_offset ||
            local_word_pair == ((sample_offset + 2) & 3);
        constexpr bool two_native =
            Pair == sample_offset ||
            Pair == sample_offset + 8;
        constexpr bool use_six_native =
            C::HAO_DIRECT_NV_NATIVE_PAIRS == 6 &&
            ((C::HAO_DIRECT_NV_NATIVE6_QUARTER_MASK >>
              Quarter) &
             1u);
        constexpr bool native_sample =
            (C::HAO_DIRECT_NV_FAST_APPROX_MODE == 2 &&
             Quarter == 0) ||
            ((C::HAO_DIRECT_NV_PWL_EXP2_MODE == 2 ||
              C::HAO_DIRECT_NV_PWL_EXP2_MODE == 5 ||
              C::HAO_DIRECT_NV_PWL_EXP2_MODE == 6 ||
              C::HAO_DIRECT_NV_PWL_EXP2_MODE == 7 ||
              C::HAO_DIRECT_NV_PWL_EXP2_MODE == 8 ||
              C::HAO_DIRECT_NV_PWL_EXP2_MODE == 9) &&
             (C::HAO_DIRECT_NV_PWL_EXP2_MODE == 9
                  ? (C::HAO_DIRECT_NV_NATIVE_PAIRS == 8
                         ? eight_native
                         : (use_six_native
                                ? six_native
                                : four_native))
                  : four_native)) ||
            (C::HAO_DIRECT_NV_PWL_EXP2_MODE == 3 &&
             eight_native) ||
            (C::HAO_DIRECT_NV_PWL_EXP2_MODE == 4 &&
             two_native);
        if constexpr (
            C::HAO_DIRECT_NV_PWL_EXP2_MODE == 0 ||
            native_sample) {
            float2 log_value;
            if constexpr (FOLD_PWL_NORMALIZATION) {
                log_value = __ffma2_rn(
                    values[LocalPair],
                    score_scale,
                    quant_bias);
            } else {
                log_value =
                    __fadd2_rn(values[LocalPair], quant_bias);
            }
            constexpr uint32_t ex2_emu_mask =
                Quarter == 1
                    ? C::HAO_DIRECT_MX_EX2_Q1_MASK
                    : (Quarter == 2
                           ? C::HAO_DIRECT_MX_EX2_Q2_MASK
                           : 0);
            values[LocalPair] = fp4pv_stage2_exp2_pair<
                16,
                ex2_emu_mask,
                Quarter * 16 + Pair>(log_value);
        } else {
            float2 approximation;
            if constexpr (
                ForceAffine ||
                ((C::HAO_DIRECT_NV_PWL_EXP2_MODE == 5 ||
                  C::HAO_DIRECT_NV_PWL_EXP2_MODE == 6 ||
                  C::HAO_DIRECT_NV_PWL_EXP2_MODE == 7 ||
                  C::HAO_DIRECT_NV_PWL_EXP2_MODE == 8 ||
                  C::HAO_DIRECT_NV_PWL_EXP2_MODE == 9) &&
                 Quarter == 0)) {
                if constexpr (FOLD_PWL_NORMALIZATION) {
                    if constexpr (
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE != 1 &&
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE != 3 &&
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE != 4) {
                        static_assert(
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 0 ||
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 2);
                        approximation = __ffma2_rn(
                            values[LocalPair],
                            affine_raw_scale,
                            affine_raw_bias);
                    } else if constexpr (
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE == 4) {
                        const float2 low_line = __ffma2_rn(
                            values[LocalPair],
                            hinge_low_raw_scale,
                            hinge_low_raw_bias);
                        const float2 high_line = __ffma2_rn(
                            values[LocalPair],
                            hinge_high_raw_scale,
                            hinge_high_raw_bias);
                        approximation = {
                            fmaxf(low_line.x, high_line.x),
                            fmaxf(low_line.y, high_line.y)};
                    } else {
                        static_assert(
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 1 ||
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 3);
                        approximation = __ffma2_rn(
                            values[LocalPair],
                            refit_cubic_raw_a,
                            refit_cubic_raw_b);
                        approximation = __ffma2_rn(
                            approximation,
                            values[LocalPair],
                            refit_cubic_raw_c);
                        approximation = __ffma2_rn(
                            approximation,
                            values[LocalPair],
                            refit_cubic_raw_d);
                    }
                } else {
                    const float2 log_value =
                        __fadd2_rn(values[LocalPair], quant_bias);
                    if constexpr (
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE != 1 &&
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE != 3 &&
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE != 4) {
                        static_assert(
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 0 ||
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 2);
                        approximation = __ffma2_rn(
                            log_value,
                            float2{AFFINE_A, AFFINE_A},
                            float2{AFFINE_B, AFFINE_B});
                    } else if constexpr (
                        C::HAO_DIRECT_NV_FAST_APPROX_MODE == 4) {
                        const float2 low_line = __ffma2_rn(
                            log_value,
                            float2{HINGE_LOW_M, HINGE_LOW_M},
                            float2{HINGE_LOW_B, HINGE_LOW_B});
                        const float2 high_line = __ffma2_rn(
                            log_value,
                            float2{HINGE_HIGH_M, HINGE_HIGH_M},
                            float2{HINGE_HIGH_B, HINGE_HIGH_B});
                        approximation = {
                            fmaxf(low_line.x, high_line.x),
                            fmaxf(low_line.y, high_line.y)};
                    } else {
                        static_assert(
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 1 ||
                            C::HAO_DIRECT_NV_FAST_APPROX_MODE == 3);
                        approximation = __ffma2_rn(
                            log_value,
                            float2{REFIT_CUBIC_A, REFIT_CUBIC_A},
                            float2{REFIT_CUBIC_B, REFIT_CUBIC_B});
                        approximation = __ffma2_rn(
                            approximation,
                            log_value,
                            float2{REFIT_CUBIC_C, REFIT_CUBIC_C});
                        approximation = __ffma2_rn(
                            approximation,
                            log_value,
                            float2{REFIT_CUBIC_D, REFIT_CUBIC_D});
                    }
                }
            } else if constexpr (
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 4 &&
                FOLD_PWL_NORMALIZATION) {
                const float2 low_line = __ffma2_rn(
                    values[LocalPair],
                    hinge_low_raw_scale,
                    hinge_low_raw_bias);
                const float2 high_line = __ffma2_rn(
                    values[LocalPair],
                    hinge_high_raw_scale,
                    hinge_high_raw_bias);
                approximation = {
                    fmaxf(low_line.x, high_line.x),
                    fmaxf(low_line.y, high_line.y)};
            } else if constexpr (
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 4) {
                const float2 log_value =
                    __fadd2_rn(values[LocalPair], quant_bias);
                const float2 low_line = __ffma2_rn(
                    log_value,
                    float2{HINGE_LOW_M, HINGE_LOW_M},
                    float2{HINGE_LOW_B, HINGE_LOW_B});
                const float2 high_line = __ffma2_rn(
                    log_value,
                    float2{HINGE_HIGH_M, HINGE_HIGH_M},
                    float2{HINGE_HIGH_B, HINGE_HIGH_B});
                approximation = {
                    fmaxf(low_line.x, high_line.x),
                    fmaxf(low_line.y, high_line.y)};
            } else if constexpr (FOLD_PWL_NORMALIZATION) {
                approximation = __ffma2_rn(
                    values[LocalPair],
                    cubic_raw_a,
                    cubic_raw_b);
                approximation = __ffma2_rn(
                    approximation,
                    values[LocalPair],
                    cubic_raw_c);
                approximation = __ffma2_rn(
                    approximation,
                    values[LocalPair],
                    cubic_raw_d);
            } else {
                const float2 log_value =
                    __fadd2_rn(values[LocalPair], quant_bias);
                approximation = __ffma2_rn(
                    log_value,
                    float2{CUBIC_A, CUBIC_A},
                    float2{CUBIC_B, CUBIC_B});
                approximation = __ffma2_rn(
                    approximation,
                    log_value,
                    float2{CUBIC_C, CUBIC_C});
                approximation = __ffma2_rn(
                    approximation,
                    log_value,
                    float2{CUBIC_D, CUBIC_D});
            }
            if constexpr (C::HAO_DIRECT_NV_RELU_PACK) {
                values[LocalPair] = approximation;
            } else {
                values[LocalPair] = {
                    fmaxf(approximation.x, 0.0f),
                    fmaxf(approximation.y, 0.0f)};
            }
        }
    });
    constexpr bool USE_QUANTIZED_DENOM =
        C::HAO_DIRECT_NV_QUANTIZED_DENOM ||
        (C::HAO_DIRECT_NV_HYBRID_DENOM &&
         (ForceAffine || Quarter == 0));
    constexpr bool USE_SAMPLED_DENOM =
        C::HAO_DIRECT_NV_SAMPLED_DENOM;
    float scaled_sum = 16.0f;
    if constexpr (
        !C::HAO_DIRECT_FAKE_DENOM_CEILING &&
        !USE_QUANTIZED_DENOM &&
        !USE_SAMPLED_DENOM) {
        scaled_sum = hao_direct_sum8_pairs(
            values[0], values[1], values[2], values[3],
            values[4], values[5], values[6], values[7]);
    } else if constexpr (
        !C::HAO_DIRECT_FAKE_DENOM_CEILING &&
        USE_SAMPLED_DENOM) {
        constexpr int SAMPLE_PAIR = Quarter & 3;
        if constexpr (C::HAO_DIRECT_NV_NATIVE_PAIRS == 8) {
            constexpr int EXTRA_PAIR = (SAMPLE_PAIR + 2) & 3;
            const float2 sampled_sum = __fadd2_rn(
                __fadd2_rn(
                    values[SAMPLE_PAIR],
                    values[EXTRA_PAIR]),
                __fadd2_rn(
                    values[SAMPLE_PAIR + 4],
                    values[EXTRA_PAIR + 4]));
            scaled_sum =
                2.0f * (sampled_sum.x + sampled_sum.y);
        } else if constexpr (
            C::HAO_DIRECT_NV_NATIVE_PAIRS == 6 &&
            ((C::HAO_DIRECT_NV_NATIVE6_QUARTER_MASK >>
              Quarter) &
             1u)) {
            constexpr int EXTRA_PAIR = (SAMPLE_PAIR + 2) & 3;
            const float2 sampled_sum = __fadd2_rn(
                __fadd2_rn(
                    values[SAMPLE_PAIR],
                    values[EXTRA_PAIR]),
                values[4]);
            scaled_sum =
                (8.0f / 3.0f) *
                (sampled_sum.x + sampled_sum.y);
        } else {
            const float2 sampled_sum = __fadd2_rn(
                values[SAMPLE_PAIR], values[4]);
            scaled_sum =
                4.0f * (sampled_sum.x + sampled_sum.y);
        }
    }
    if constexpr (C::HAO_DIRECT_NV_RELU_PACK) {
        hao_direct_packed_float_to_e2m1_relu(
            values[0].x, values[0].y,
            values[1].x, values[1].y,
            values[2].x, values[2].y,
            values[3].x, values[3].y,
            word0);
        hao_direct_packed_float_to_e2m1_relu(
            values[4].x, values[4].y,
            values[5].x, values[5].y,
            values[6].x, values[6].y,
            values[7].x, values[7].y,
            word1);
    } else {
        fp4pv_packed_float_to_e2m1(
            values[0].x, values[0].y,
            values[1].x, values[1].y,
            values[2].x, values[2].y,
            values[3].x, values[3].y,
            word0);
        fp4pv_packed_float_to_e2m1(
            values[4].x, values[4].y,
            values[5].x, values[5].y,
            values[6].x, values[6].y,
            values[7].x, values[7].y,
            word1);
    }
    if constexpr (C::HAO_DIRECT_FAKE_DENOM_CEILING) {
        return 16.0f;
    } else if constexpr (USE_QUANTIZED_DENOM) {
        return 0.0f;
    } else {
        return C::HAO_DIRECT_NV_SCALE_SATFINITE
            ? fmaxf(scaled_sum, 6.0f)
            : scaled_sum;
    }
}

template <typename C>
__device__ __forceinline__ float2
hao_direct_nv_sampled_denom_value(float2 value) {
    if constexpr (
        C::HAO_DIRECT_NV_SCALE_SATFINITE &&
        C::HAO_DIRECT_NV_SHIFTLESS_SOFTMAX) {
        constexpr float E2M1_MAX = 6.0f;
        return {
            fminf(value.x, E2M1_MAX),
            fminf(value.y, E2M1_MAX)};
    } else {
        return value;
    }
}

struct hao_direct_noop_tail_hook {
    __device__ __forceinline__ void operator()() const {}
};

__device__ __forceinline__ float2
hao_direct_bf16_cubic_pair(
    float2 raw_score,
    float2 score_scale,
    float2 quant_bias,
    float a,
    float b,
    float c,
    float d
) {
    const float2 log_value =
        __ffma2_rn(raw_score, score_scale, quant_bias);
    const __nv_bfloat162 x =
        __floats2bfloat162_rn(log_value.x, log_value.y);
    __nv_bfloat162 approximation = __hfma2(
        x,
        __float2bfloat162_rn(a),
        __float2bfloat162_rn(b));
    approximation = __hfma2(
        approximation,
        x,
        __float2bfloat162_rn(c));
    approximation = __hfma2(
        approximation,
        x,
        __float2bfloat162_rn(d));
    const uint32_t packed =
        *reinterpret_cast<const uint32_t *>(&approximation);
    return {
        __uint_as_float(packed << 16),
        __uint_as_float(packed & 0xffff0000u)};
}

template <
    int Quarter,
    typename C,
    bool ForceAffine = false
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD != 0
    ,
    typename Hook = hao_direct_noop_tail_hook>
#else
    >
#endif
__device__ __forceinline__ float
hao_direct_quantize_nvfp4_quarter_log2_scheduled(
    score_quarter_regs &scores,
    float scale_log2,
    float quant_bias_scalar,
    uint32_t (&words)[4],
    int causal_local_row = -1
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD != 0
    ,
    Hook hook = {}
#endif
) {
    static_assert(
        C::HAO_DIRECT_NV_QUARTER_SCHEDULE_MODE >= 1 &&
        C::HAO_DIRECT_NV_QUARTER_SCHEDULE_MODE <= 2);
    static_assert(C::HAO_DIRECT_NV_PWL_EXP2_MODE == 9);

    const float2 score_scale = {scale_log2, scale_log2};
    const float2 quant_bias = {
        quant_bias_scalar, quant_bias_scalar};
    constexpr float CUBIC_A =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_A;
    constexpr float CUBIC_B =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_B;
    constexpr float CUBIC_C =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_C;
    constexpr float CUBIC_D =
        TK_HAO_DIRECT_FP4PV_NV_CUBIC_D;
    const float score_scale2 = scale_log2 * scale_log2;
    const float quant_bias2 =
        quant_bias_scalar * quant_bias_scalar;
    const float cubic_raw_a_scalar =
        CUBIC_A * score_scale2 * scale_log2;
    const float cubic_raw_b_scalar =
        score_scale2 * __fmaf_rn(
            3.0f * CUBIC_A,
            quant_bias_scalar,
            CUBIC_B);
    const float cubic_raw_c_scalar =
        scale_log2 * __fmaf_rn(
            3.0f * CUBIC_A,
            quant_bias2,
            __fmaf_rn(
                2.0f * CUBIC_B,
                quant_bias_scalar,
                CUBIC_C));
    const float cubic_raw_d_scalar = __fmaf_rn(
        CUBIC_A * quant_bias_scalar,
        quant_bias2,
        __fmaf_rn(
            CUBIC_B,
            quant_bias2,
            __fmaf_rn(
                CUBIC_C,
                quant_bias_scalar,
                CUBIC_D)));
    const float2 cubic_raw_a = {
        cubic_raw_a_scalar, cubic_raw_a_scalar};
    const float2 cubic_raw_b = {
        cubic_raw_b_scalar, cubic_raw_b_scalar};
    const float2 cubic_raw_c = {
        cubic_raw_c_scalar, cubic_raw_c_scalar};
    const float2 cubic_raw_d = {
        cubic_raw_d_scalar, cubic_raw_d_scalar};
    constexpr float AFFINE_A =
        TK_HAO_DIRECT_FP4PV_NV_AFFINE_A;
    constexpr float AFFINE_B =
        TK_HAO_DIRECT_FP4PV_NV_AFFINE_B;
    const float2 affine_raw_scale = {
        AFFINE_A * scale_log2,
        AFFINE_A * scale_log2};
    const float2 affine_raw_bias = {
        AFFINE_A * quant_bias_scalar + AFFINE_B,
        AFFINE_A * quant_bias_scalar + AFFINE_B};
    constexpr float HINGE_M =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_M;
    constexpr float HINGE_B =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_B;
    constexpr float HINGE_D =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_D;
    constexpr float HINGE_T =
        TK_HAO_DIRECT_FP4PV_NV_HINGE_T;
    constexpr float HINGE_LOW_M = HINGE_M - HINGE_D;
    constexpr float HINGE_LOW_B =
        HINGE_B + HINGE_D * HINGE_T;
    constexpr float HINGE_HIGH_M = HINGE_M + HINGE_D;
    constexpr float HINGE_HIGH_B =
        HINGE_B - HINGE_D * HINGE_T;
    const float2 hinge_low_raw_scale = {
        HINGE_LOW_M * scale_log2,
        HINGE_LOW_M * scale_log2};
    const float2 hinge_low_raw_bias = {
        HINGE_LOW_M * quant_bias_scalar + HINGE_LOW_B,
        HINGE_LOW_M * quant_bias_scalar + HINGE_LOW_B};
    const float2 hinge_high_raw_scale = {
        HINGE_HIGH_M * scale_log2,
        HINGE_HIGH_M * scale_log2};
    const float2 hinge_high_raw_bias = {
        HINGE_HIGH_M * quant_bias_scalar + HINGE_HIGH_B,
        HINGE_HIGH_M * quant_bias_scalar + HINGE_HIGH_B};
    constexpr float REFIT_CUBIC_A =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_A;
    constexpr float REFIT_CUBIC_B =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_B;
    constexpr float REFIT_CUBIC_C =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_C;
    constexpr float REFIT_CUBIC_D =
        TK_HAO_DIRECT_FP4PV_NV_REFIT_CUBIC_D;
    const float refit_cubic_raw_a_scalar =
        REFIT_CUBIC_A * score_scale2 * scale_log2;
    const float refit_cubic_raw_b_scalar =
        score_scale2 * __fmaf_rn(
            3.0f * REFIT_CUBIC_A,
            quant_bias_scalar,
            REFIT_CUBIC_B);
    const float refit_cubic_raw_c_scalar =
        scale_log2 * __fmaf_rn(
            3.0f * REFIT_CUBIC_A,
            quant_bias2,
            __fmaf_rn(
                2.0f * REFIT_CUBIC_B,
                quant_bias_scalar,
                REFIT_CUBIC_C));
    const float refit_cubic_raw_d_scalar = __fmaf_rn(
        REFIT_CUBIC_A * quant_bias_scalar,
        quant_bias2,
        __fmaf_rn(
            REFIT_CUBIC_B,
            quant_bias2,
            __fmaf_rn(
                REFIT_CUBIC_C,
                quant_bias_scalar,
                REFIT_CUBIC_D)));
    const float2 refit_cubic_raw_a = {
        refit_cubic_raw_a_scalar, refit_cubic_raw_a_scalar};
    const float2 refit_cubic_raw_b = {
        refit_cubic_raw_b_scalar, refit_cubic_raw_b_scalar};
    const float2 refit_cubic_raw_c = {
        refit_cubic_raw_c_scalar, refit_cubic_raw_c_scalar};
    const float2 refit_cubic_raw_d = {
        refit_cubic_raw_d_scalar, refit_cubic_raw_d_scalar};
    auto transform_pair = [&](auto pair_tag) {
        constexpr int Pair = decltype(pair_tag)::value;
        constexpr int sample_offset = Quarter & 3;
        constexpr int extra_offset = (sample_offset + 2) & 3;
        constexpr int local_word_pair = Pair & 3;
        constexpr bool four_pair_sample =
            Pair == sample_offset ||
            Pair == sample_offset + 8 ||
            Pair == 4 ||
            Pair == 12;
        constexpr bool six_pair_sample =
            four_pair_sample ||
            Pair == extra_offset ||
            Pair == extra_offset + 8;
        constexpr bool eight_pair_sample =
            local_word_pair == sample_offset ||
            local_word_pair == extra_offset;
        constexpr bool use_six_native =
            C::HAO_DIRECT_NV_NATIVE_PAIRS == 6 &&
            ((C::HAO_DIRECT_NV_NATIVE6_QUARTER_MASK >>
              Quarter) &
             1u);
        constexpr bool native_sample =
            (C::HAO_DIRECT_NV_FAST_APPROX_MODE == 2 &&
             Quarter == 0) ||
            (C::HAO_DIRECT_NV_NATIVE_PAIRS == 8
                ? eight_pair_sample
                : (use_six_native
                       ? six_pair_sample
                       : four_pair_sample));
        const float2 raw_score = (&scores.v0)[Pair];
        if constexpr (native_sample) {
            float2 log_value = __ffma2_rn(
                raw_score, score_scale, quant_bias);
            (&scores.v0)[Pair] = fp4pv_stage2_exp2_pair<
                16, 0, Quarter * 16 + Pair>(log_value);
        } else if constexpr (ForceAffine || Quarter == 0) {
            if constexpr (
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 0 ||
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 2) {
                static_assert(
                    C::HAO_DIRECT_NV_FAST_APPROX_MODE == 0 ||
                    C::HAO_DIRECT_NV_FAST_APPROX_MODE == 2);
                (&scores.v0)[Pair] = __ffma2_rn(
                    raw_score,
                    affine_raw_scale,
                    affine_raw_bias);
            } else if constexpr (
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 1) {
                static_assert(
                    C::HAO_DIRECT_NV_FAST_APPROX_MODE == 1);
                float2 approximation = __ffma2_rn(
                    raw_score,
                    refit_cubic_raw_a,
                    refit_cubic_raw_b);
                approximation = __ffma2_rn(
                    approximation,
                    raw_score,
                    refit_cubic_raw_c);
                (&scores.v0)[Pair] = __ffma2_rn(
                    approximation,
                    raw_score,
                    refit_cubic_raw_d);
            } else if constexpr (
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 4) {
                const float2 low_line = __ffma2_rn(
                    raw_score,
                    hinge_low_raw_scale,
                    hinge_low_raw_bias);
                const float2 high_line = __ffma2_rn(
                    raw_score,
                    hinge_high_raw_scale,
                    hinge_high_raw_bias);
                (&scores.v0)[Pair] = {
                    fmaxf(low_line.x, high_line.x),
                    fmaxf(low_line.y, high_line.y)};
            } else {
                static_assert(
                    C::HAO_DIRECT_NV_FAST_APPROX_MODE == 3);
                (&scores.v0)[Pair] = hao_direct_bf16_cubic_pair(
                    raw_score,
                    score_scale,
                    quant_bias,
                    REFIT_CUBIC_A,
                    REFIT_CUBIC_B,
                    REFIT_CUBIC_C,
                    REFIT_CUBIC_D);
            }
        } else {
            if constexpr (
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 4) {
                const float2 low_line = __ffma2_rn(
                    raw_score,
                    hinge_low_raw_scale,
                    hinge_low_raw_bias);
                const float2 high_line = __ffma2_rn(
                    raw_score,
                    hinge_high_raw_scale,
                    hinge_high_raw_bias);
                (&scores.v0)[Pair] = {
                    fmaxf(low_line.x, high_line.x),
                    fmaxf(low_line.y, high_line.y)};
            } else if constexpr (
                C::HAO_DIRECT_NV_FAST_APPROX_MODE == 3) {
                (&scores.v0)[Pair] = hao_direct_bf16_cubic_pair(
                    raw_score,
                    score_scale,
                    quant_bias,
                    CUBIC_A,
                    CUBIC_B,
                    CUBIC_C,
                    CUBIC_D);
            } else {
                float2 approximation = __ffma2_rn(
                    raw_score, cubic_raw_a, cubic_raw_b);
                approximation = __ffma2_rn(
                    approximation, raw_score, cubic_raw_c);
                (&scores.v0)[Pair] = __ffma2_rn(
                    approximation, raw_score, cubic_raw_d);
            }
        }
    };
    auto pack_word = [&]<int PairBase>(uint32_t &word) {
        const float2 *values = &scores.v0 + PairBase;
        hao_direct_packed_float_to_e2m1_relu(
            values[0].x, values[0].y,
            values[1].x, values[1].y,
            values[2].x, values[2].y,
            values[3].x, values[3].y,
            word);
    };
    constexpr int sample_offset = Quarter & 3;
    transform_pair(std::integral_constant<int, sample_offset>{});
    if constexpr (sample_offset != 0) {
        transform_pair(std::integral_constant<int, 0>{});
    }
    if constexpr (sample_offset != 1) {
        transform_pair(std::integral_constant<int, 1>{});
    }
    if constexpr (sample_offset != 2) {
        transform_pair(std::integral_constant<int, 2>{});
    }
    if constexpr (sample_offset != 3) {
        transform_pair(std::integral_constant<int, 3>{});
    }
    pack_word.template operator()<0>(words[0]);
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD == 1
    if constexpr (Quarter == 2) {
        hook();
    }
#endif

    transform_pair(std::integral_constant<int, 4>{});
    transform_pair(std::integral_constant<int, 5>{});
    transform_pair(std::integral_constant<int, 6>{});
    transform_pair(std::integral_constant<int, 7>{});
    pack_word.template operator()<4>(words[1]);
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD == 2
    if constexpr (Quarter == 2) {
        hook();
    }
#endif

    transform_pair(
        std::integral_constant<int, sample_offset + 8>{});
    if constexpr (sample_offset != 0) {
        transform_pair(std::integral_constant<int, 8>{});
    }
    if constexpr (sample_offset != 1) {
        transform_pair(std::integral_constant<int, 9>{});
    }
    if constexpr (sample_offset != 2) {
        transform_pair(std::integral_constant<int, 10>{});
    }
    if constexpr (sample_offset != 3) {
        transform_pair(std::integral_constant<int, 11>{});
    }
    pack_word.template operator()<8>(words[2]);
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD == 3
    if constexpr (Quarter == 2) {
        hook();
    }
#endif

    transform_pair(std::integral_constant<int, 12>{});
    transform_pair(std::integral_constant<int, 13>{});
    transform_pair(std::integral_constant<int, 14>{});
    transform_pair(std::integral_constant<int, 15>{});
    pack_word.template operator()<12>(words[3]);

    if constexpr (
        C::HAO_DIRECT_FAKE_DENOM_CEILING ||
        C::HAO_DIRECT_NV_DENOM_CORR_WG) {
        return 32.0f;
    } else if constexpr (C::HAO_DIRECT_NV_DENOM_SOURCE == 1) {
        int qsum_x2 = 0;
        bool sampled_max = false;
        if constexpr (C::HAO_DIRECT_NV_DENOM_WORDS == 4) {
            qsum_x2 = hao_direct_qsum_x2_packed_bytes(words);
        } else if constexpr (
            C::HAO_DIRECT_NV_DENOM_WORDS == 3) {
            constexpr int skipped_word = Quarter & 3;
            qsum_x2 =
                hao_direct_qsum_x2_packed_bytes3<skipped_word>(words);
            if constexpr (C::HAO_DIRECT_NV_DENOM_KNOWN_MAX) {
                if constexpr (skipped_word != 0) {
                    sampled_max |=
                        hao_direct_word_contains_e2m1_six(words[0]);
                }
                if constexpr (skipped_word != 1) {
                    sampled_max |=
                        hao_direct_word_contains_e2m1_six(words[1]);
                }
                if constexpr (skipped_word != 2) {
                    sampled_max |=
                        hao_direct_word_contains_e2m1_six(words[2]);
                }
                if constexpr (skipped_word != 3) {
                    sampled_max |=
                        hao_direct_word_contains_e2m1_six(words[3]);
                }
            }
        } else if constexpr (
            C::HAO_DIRECT_NV_DENOM_WORDS == 2) {
            constexpr int first_word = Quarter & 1;
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, words[first_word]);
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, words[first_word + 2]);
            if constexpr (C::HAO_DIRECT_NV_DENOM_KNOWN_MAX) {
                sampled_max =
                    hao_direct_word_contains_e2m1_six(
                        words[first_word]) ||
                    hao_direct_word_contains_e2m1_six(
                        words[first_word + 2]);
            }
        } else {
            constexpr int word = Quarter & 3;
            uint32_t sampled_word = words[word];
            if constexpr (C::HAO_DIRECT_CAUSAL_INTERLEAVED_KV) {
                if (causal_local_row >= 0) {
                    sampled_word = words[0];
                }
            }
            hao_direct_accumulate_qsum_x2_word(
                qsum_x2, sampled_word);
            if constexpr (C::HAO_DIRECT_NV_DENOM_KNOWN_MAX) {
                sampled_max =
                    hao_direct_word_contains_e2m1_six(sampled_word);
            }
        }
        if constexpr (C::HAO_DIRECT_NV_DENOM_KNOWN_MAX) {
            if constexpr (
                C::HAO_DIRECT_CAUSAL_INTERLEAVED_KV &&
                C::HAO_DIRECT_NV_DENOM_WORDS == 1) {
                if (causal_local_row >= 0) {
                    const int valid_values = max(
                        0,
                        min(32, (causal_local_row + 4 - Quarter) >> 2));
                    if (valid_values <= 8) {
                        return 0.5f * static_cast<float>(qsum_x2);
                    }
                    const float residual_scale =
                        static_cast<float>(valid_values - 1) *
                        (sampled_max ? (1.0f / 7.0f) : (1.0f / 8.0f));
                    const float sampled_residual =
                        static_cast<float>(qsum_x2) -
                        (sampled_max ? 12.0f : 0.0f);
                    return 0.5f *
                           __fmaf_rn(
                               residual_scale,
                               sampled_residual,
                               12.0f);
                }
            }
            constexpr float sampled_values =
                8.0f *
                static_cast<float>(C::HAO_DIRECT_NV_DENOM_WORDS);
            const float residual_scale =
                sampled_max
                    ? 31.0f / (sampled_values - 1.0f)
                    : 31.0f / sampled_values;
            const float sampled_residual =
                static_cast<float>(qsum_x2) -
                (sampled_max ? 12.0f : 0.0f);
            return 0.5f *
                   __fmaf_rn(
                       residual_scale,
                       sampled_residual,
                       12.0f);
        }
        constexpr float extrapolation =
            4.0f /
            static_cast<float>(C::HAO_DIRECT_NV_DENOM_WORDS);
        return (0.5f * extrapolation) *
               static_cast<float>(qsum_x2);
    } else if constexpr (
        C::HAO_DIRECT_NV_NATIVE_PAIRS == 6 &&
        ((C::HAO_DIRECT_NV_NATIVE6_QUARTER_MASK >> Quarter) & 1u)) {
        constexpr int extra_offset = (sample_offset + 2) & 3;
        const float2 sample0 = __fadd2_rn(
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[sample_offset]),
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[extra_offset]));
        const float2 sample1 = __fadd2_rn(
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[sample_offset + 8]),
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[extra_offset + 8]));
        const float2 sample01 = __fadd2_rn(sample0, sample1);
        const float2 sample23 = __fadd2_rn(
            hao_direct_nv_sampled_denom_value<C>(scores.v4),
            hao_direct_nv_sampled_denom_value<C>(scores.v12));
        const float2 sample = __fadd2_rn(sample01, sample23);
        return (sample.x + sample.y) * (8.0f / 3.0f);
    } else if constexpr (
        C::HAO_DIRECT_NV_QUARTER_SCHEDULE_MODE == 2) {
        const float2 sample = __fadd2_rn(
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[sample_offset]),
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[sample_offset + 8]));
        return (sample.x + sample.y) * 8.0f;
    } else {
        const float2 sample0 = __fadd2_rn(
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[sample_offset]),
            hao_direct_nv_sampled_denom_value<C>(scores.v4));
        const float2 sample1 = __fadd2_rn(
            hao_direct_nv_sampled_denom_value<C>(
                (&scores.v0)[sample_offset + 8]),
            hao_direct_nv_sampled_denom_value<C>(scores.v12));
        const float2 sample = __fadd2_rn(sample0, sample1);
        return (sample.x + sample.y) * 4.0f;
    }
}

struct hao_direct_sparse_word {
    uint16_t payload;
    uint8_t metadata;
};

__device__ __forceinline__ uint32_t
hao_direct_positive_e2m1_pair_score(uint32_t packed_byte) {
    const uint32_t lo = packed_byte & 0x7u;
    const uint32_t hi = (packed_byte >> 4) & 0x7u;
    return lo > hi ? lo : hi;
}

__device__ __forceinline__ hao_direct_sparse_word
hao_direct_compress_paired_4of8(uint32_t packed) {
    int best0 = 0;
    int best1 = 1;
    uint32_t score0 =
        hao_direct_positive_e2m1_pair_score(packed);
    uint32_t score1 =
        hao_direct_positive_e2m1_pair_score(packed >> 8);
    if (score1 > score0) {
        const int index_tmp = best0;
        best0 = best1;
        best1 = index_tmp;
        const uint32_t score_tmp = score0;
        score0 = score1;
        score1 = score_tmp;
    }
    #pragma unroll
    for (int index = 2; index < 4; ++index) {
        const uint32_t score =
            hao_direct_positive_e2m1_pair_score(
                packed >> (index * 8));
        if (score > score0) {
            best1 = best0;
            score1 = score0;
            best0 = index;
            score0 = score;
        } else if (score > score1) {
            best1 = index;
            score1 = score;
        }
    }
    const int first = best0 < best1 ? best0 : best1;
    const int second = best0 < best1 ? best1 : best0;
    const uint16_t payload =
        static_cast<uint16_t>((packed >> (first * 8)) & 0xffu) |
        static_cast<uint16_t>(
            ((packed >> (second * 8)) & 0xffu) << 8);
    const uint8_t metadata =
        static_cast<uint8_t>(first | (second << 2));
    return {payload, metadata};
}

__device__ __forceinline__ hao_direct_sparse_word
hao_direct_compress_paired_4of8_packed(uint32_t packed) {
    const uint32_t lo = packed & 0x07070707u;
    const uint32_t hi = (packed >> 4) & 0x07070707u;
    const uint32_t scores = __vmaxu4(lo, hi);
    // Each byte is ordered by (pair maximum, pair index), making ties
    // deterministic while retaining four independent SIMD lanes.
    const uint32_t ranked =
        (scores << 2) | 0x03020100u;
    const uint32_t paired =
        __byte_perm(ranked, 0, 0x2301);
    const uint32_t pair_winners =
        __vmaxu4(ranked, paired);
    const uint32_t pair_losers =
        __vminu4(ranked, paired);
    // Pack (loser, winner) for pair groups 01 and 23. Unsigned halfword
    // min/max then chooses the winning group and carries its loser with it.
    const uint32_t groups =
        __byte_perm(pair_losers, pair_winners, 0x6240);
    const uint32_t swapped_groups =
        __byte_perm(groups, 0, 0x1032);
    const uint32_t winning_group =
        __vmaxu2(groups, swapped_groups);
    const uint32_t losing_group =
        __vminu2(groups, swapped_groups);
    const uint32_t top = (winning_group >> 8) & 0xffu;
    const uint32_t runner_from_top_group =
        winning_group & 0xffu;
    const uint32_t runner_from_other_group =
        (losing_group >> 8) & 0xffu;
    const uint32_t runner =
        max(runner_from_top_group, runner_from_other_group);
    const uint32_t top_index = top & 0x3u;
    const uint32_t runner_index = runner & 0x3u;
    const uint32_t first =
        min(top_index, runner_index);
    const uint32_t second =
        max(top_index, runner_index);
    const uint32_t selected =
        __byte_perm(packed, 0, first | (second << 4));
    return {
        static_cast<uint16_t>(selected),
        static_cast<uint8_t>(first | (second << 2))};
}

__device__ __forceinline__ hao_direct_sparse_word
hao_direct_compress_paired_4of8_branchless(uint32_t packed) {
    const uint32_t score0 =
        max(packed & 0x7u, (packed >> 4) & 0x7u);
    const uint32_t score1 =
        max((packed >> 8) & 0x7u, (packed >> 12) & 0x7u);
    const uint32_t score2 =
        max((packed >> 16) & 0x7u, (packed >> 20) & 0x7u);
    const uint32_t score3 =
        max((packed >> 24) & 0x7u, (packed >> 28) & 0x7u);
    const uint32_t record0 = score0 << 2;
    const uint32_t record1 = (score1 << 2) | 1u;
    const uint32_t record2 = (score2 << 2) | 2u;
    const uint32_t record3 = (score3 << 2) | 3u;
    const uint32_t winner01 = max(record0, record1);
    const uint32_t loser01 = min(record0, record1);
    const uint32_t winner23 = max(record2, record3);
    const uint32_t loser23 = min(record2, record3);
    const bool first_group_wins = winner01 >= winner23;
    const uint32_t top =
        first_group_wins ? winner01 : winner23;
    const uint32_t paired_loser =
        first_group_wins ? loser01 : loser23;
    const uint32_t other_winner =
        first_group_wins ? winner23 : winner01;
    const uint32_t runner =
        max(paired_loser, other_winner);
    const uint32_t top_index = top & 0x3u;
    const uint32_t runner_index = runner & 0x3u;
    const uint32_t first =
        min(top_index, runner_index);
    const uint32_t second =
        max(top_index, runner_index);
    const uint32_t selected =
        __byte_perm(packed, 0, first | (second << 4));
    return {
        static_cast<uint16_t>(selected),
        static_cast<uint8_t>(first | (second << 2))};
}

__device__ __forceinline__ uint8_t
hao_direct_sparse_selector_lut_entry(uint32_t index) {
    const uint32_t record0 = (index & 0x3u) << 2;
    const uint32_t record1 =
        (((index >> 2) & 0x3u) << 2) | 1u;
    const uint32_t record2 =
        (((index >> 4) & 0x3u) << 2) | 2u;
    const uint32_t record3 =
        (((index >> 6) & 0x3u) << 2) | 3u;
    const uint32_t winner01 = max(record0, record1);
    const uint32_t loser01 = min(record0, record1);
    const uint32_t winner23 = max(record2, record3);
    const uint32_t loser23 = min(record2, record3);
    const bool first_group_wins = winner01 >= winner23;
    const uint32_t top =
        first_group_wins ? winner01 : winner23;
    const uint32_t runner = max(
        first_group_wins ? loser01 : loser23,
        first_group_wins ? winner23 : winner01);
    const uint32_t top_index = top & 0x3u;
    const uint32_t runner_index = runner & 0x3u;
    const uint32_t first =
        min(top_index, runner_index);
    const uint32_t second =
        max(top_index, runner_index);
    return static_cast<uint8_t>(first | (second << 2));
}

template <bool OrScore>
__device__ __forceinline__ hao_direct_sparse_word
hao_direct_compress_paired_4of8_lut(
    uint32_t packed,
    const hao_direct_sparse_selector_lut &lut
) {
    uint32_t index;
    if constexpr (OrScore) {
        const uint32_t two_bit_bytes =
            ((packed | (packed >> 4)) >> 1) &
            0x03030303u;
        index =
            (two_bit_bytes * 0x01041040u) >> 24;
    } else {
        const uint32_t score0 = max(
            (packed >> 1) & 0x3u,
            (packed >> 5) & 0x3u);
        const uint32_t score1 = max(
            (packed >> 9) & 0x3u,
            (packed >> 13) & 0x3u);
        const uint32_t score2 = max(
            (packed >> 17) & 0x3u,
            (packed >> 21) & 0x3u);
        const uint32_t score3 = max(
            (packed >> 25) & 0x3u,
            (packed >> 29) & 0x3u);
        index =
            score0 |
            (score1 << 2) |
            (score2 << 4) |
            (score3 << 6);
    }
    const uint32_t metadata = lut.data[index];
    const uint32_t first = metadata & 0x3u;
    const uint32_t second = metadata >> 2;
    const uint32_t selected =
        __byte_perm(packed, 0, first | (second << 4));
    return {
        static_cast<uint16_t>(selected),
        static_cast<uint8_t>(metadata)};
}

template <typename P>
__device__ __forceinline__ hao_direct_sparse_word
hao_direct_compress_paired_4of8_dispatch(
    uint32_t packed,
    const P &p
) {
    if constexpr (
        TK_HAO_DIRECT_FP4PV_SPARSE_FIXED_SELECTOR == 2) {
        return hao_direct_compress_paired_4of8_packed(packed);
    } else if constexpr (
        TK_HAO_DIRECT_FP4PV_SPARSE_FIXED_SELECTOR == 3) {
        return hao_direct_compress_paired_4of8_branchless(packed);
    } else if constexpr (
        TK_HAO_DIRECT_FP4PV_SPARSE_FIXED_SELECTOR == 4) {
        return hao_direct_compress_paired_4of8_lut<false>(
            packed, *p.selector_lut);
    } else if constexpr (
        TK_HAO_DIRECT_FP4PV_SPARSE_FIXED_SELECTOR == 5) {
        return hao_direct_compress_paired_4of8_lut<true>(
            packed, *p.selector_lut);
    } else {
        return hao_direct_compress_paired_4of8(packed);
    }
}

template <int Quarter, typename P>
__device__ __forceinline__ int hao_direct_store_p_nvfp4_quarter_tmem(
    P &p,
    int reader_warp,
    uint32_t word0,
    uint32_t word1,
    uint32_t word2,
    uint32_t word3
) {
    static_assert(Quarter >= 0 && Quarter < 8);
    if constexpr (hao_direct_sparse_p_type<P>) {
        uint32_t payload0;
        uint32_t payload1;
        uint16_t metadata;
        if constexpr (
            TK_HAO_DIRECT_FP4PV_SPARSE_FIXED_SELECTOR == 1) {
            payload0 =
                (word0 & 0xffffu) |
                ((word1 & 0xffffu) << 16);
            payload1 =
                (word2 & 0xffffu) |
                ((word3 & 0xffffu) << 16);
            metadata = 0x4444u;
        } else {
            const hao_direct_sparse_word sparse0 =
                hao_direct_compress_paired_4of8_dispatch(word0, p);
            const hao_direct_sparse_word sparse1 =
                hao_direct_compress_paired_4of8_dispatch(word1, p);
            const hao_direct_sparse_word sparse2 =
                hao_direct_compress_paired_4of8_dispatch(word2, p);
            const hao_direct_sparse_word sparse3 =
                hao_direct_compress_paired_4of8_dispatch(word3, p);
            payload0 =
                static_cast<uint32_t>(sparse0.payload) |
                (static_cast<uint32_t>(sparse1.payload) << 16);
            payload1 =
                static_cast<uint32_t>(sparse2.payload) |
                (static_cast<uint32_t>(sparse3.payload) << 16);
            metadata =
                static_cast<uint16_t>(sparse0.metadata) |
                (static_cast<uint16_t>(sparse1.metadata) << 4) |
                (static_cast<uint16_t>(sparse2.metadata) << 8) |
                (static_cast<uint16_t>(sparse3.metadata) << 12);
        }
        const int row =
            reader_warp * 32 + warp::laneid();
        int retained_qsum_x2 = 0;
        hao_direct_accumulate_qsum_x2_word(
            retained_qsum_x2, payload0);
        hao_direct_accumulate_qsum_x2_word(
            retained_qsum_x2, payload1);
        auto *payload =
            Quarter < 2 ? p.payload : p.tail_payload;
        const uint32_t payload_base =
            __cvta_generic_to_shared(&payload->data[0]);
        const uint32_t payload_addr =
            hao_direct_sparse_p_tile::idx(
                payload_base, {row, Quarter * 8});
        asm volatile(
            "st.shared.v2.b32 [%0], {%1, %2};"
            :: "r"(payload_addr), "r"(payload0), "r"(payload1));

        auto &metadata_half =
            p.metadata_halves[Quarter >> 1];
        const uint32_t metadata_smem_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(
                &metadata_half.data[row]));
        if constexpr ((Quarter & 1) == 0) {
            asm volatile(
                "st.shared.u16 [%0], %1;"
                :: "r"(metadata_smem_addr), "h"(metadata));
        } else {
            uint16_t first_metadata;
            asm volatile(
                "ld.shared.u16 %0, [%1];"
                : "=h"(first_metadata)
                : "r"(metadata_smem_addr));
            const uint32_t packed_metadata =
                static_cast<uint32_t>(first_metadata) |
                (static_cast<uint32_t>(metadata) << 16);
            const uint32_t metadata_base =
                Quarter < 2 ? p.addr : p.tail_addr;
            const uint32_t metadata_tmem_addr =
                metadata_base +
                (static_cast<uint32_t>(reader_warp * 32) << 16) +
                (Quarter >> 1);
            asm volatile(
                "{tcgen05.st.sync.aligned.32x32b.x1.b32 "
                "[%0], {%1};}"
                :: "r"(metadata_tmem_addr),
                   "r"(packed_metadata));
        }
        return retained_qsum_x2;
    } else {
        const uint32_t addr =
            p.addr + (reader_warp * 32 << 16) + Quarter * 4;
        asm volatile(
            "{tcgen05.st.sync.aligned.32x32b.x4.b32 "
            "[%0], {%1,%2,%3,%4};}"
            :: "r"(addr),
               "r"(word0),
               "r"(word1),
               "r"(word2),
               "r"(word3));
        return 0;
    }
}

template <int Quarter, typename PScale>
__device__ __forceinline__ void hao_direct_store_p_nvfp4_scales_smem(
    PScale &p_scale,
    int reader_warp,
    float scale0,
    float scale1
) {
    const fp8e4m3_2 packed =
        base_types::convertor<fp8e4m3_2, float2>::convert(
            float2{scale0, scale1});
    const uint16_t bits = std::bit_cast<uint16_t>(packed);
    const uint32_t base =
        __cvta_generic_to_shared(&p_scale.data[0]);
    const uint32_t offset =
        warp::laneid() * 16 +
        reader_warp * 4 +
        (Quarter & 1) * 2 +
        (Quarter >> 1) * 512;
    asm volatile(
        "st.shared.u16 [%0], %1;"
        :: "r"(base + offset), "h"(bits));
}

template <int Quarter, typename PScale>
__device__ __forceinline__ void
hao_direct_store_p_nvfp4_scale_bits_smem(
    PScale &p_scale,
    int reader_warp,
    uint8_t scale_bits
) {
    const uint16_t bits =
        static_cast<uint16_t>(scale_bits) |
        (static_cast<uint16_t>(scale_bits) << 8);
    const uint32_t base =
        __cvta_generic_to_shared(&p_scale.data[0]);
    const uint32_t offset =
        warp::laneid() * 16 +
        reader_warp * 4 +
        (Quarter & 1) * 2 +
        (Quarter >> 1) * 512;
    asm volatile(
        "st.shared.u16 [%0], %1;"
        :: "r"(base + offset), "h"(bits));
}

template <int Quarter, typename C, typename PScale>
__device__ __forceinline__ void
hao_direct_store_identity_p_scale(
    PScale &p_scale,
    int reader_warp
) {
    if constexpr (C::HAO_DIRECT_NVFP4_PV) {
        hao_direct_store_p_nvfp4_scales_smem<Quarter>(
            p_scale, reader_warp, 1.0f, 1.0f);
    } else {
        constexpr uint8_t E8M0_ONE = 127;
        const int row =
            reader_warp * 32 + warp::laneid();
        fp4pv_store_mxfp4_scale_byte_swizzled(
            p_scale, row, Quarter, E8M0_ONE);
    }
}

template <int Quarter, typename C, typename P, typename PScale>
__device__ __forceinline__ float
hao_direct_store_fixed_p_quarter(
    P &p,
    PScale &p_scale,
    int reader_warp
) {
    // Positive E2M1 code 0x2 is exactly 1.0.
    constexpr uint32_t P_ONES = 0x22222222u;
    hao_direct_store_identity_p_scale<Quarter, C>(
        p_scale, reader_warp);
    hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
        p,
        reader_warp,
        P_ONES,
        P_ONES,
        P_ONES,
        P_ONES);
    return 32.0f;
}

template <int Quarter, typename C, typename P, typename PScale>
__device__ __forceinline__ void
hao_direct_store_zero_mxfp4_p_quarter(
    P &p,
    PScale &p_scale,
    int reader_warp
) {
    static_assert(Quarter >= 0 && Quarter < 3);
    static_assert(C::HAO_DIRECT_MXFP4_PV);
    const int row = reader_warp * 32 + warp::laneid();
    fp4pv_store_mxfp4_scale_byte_swizzled(
        p_scale, row, Quarter, uint8_t{0});
    hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
        p, reader_warp, 0u, 0u, 0u, 0u);
}

template <int Quarter, typename C, typename P, typename PScale>
__device__ __forceinline__ float
hao_direct_pack_raw_score_quarter(
    P &p,
    PScale &p_scale,
    int reader_warp,
    score_quarter_regs &scores
) {
    uint32_t words[4];
    fp4pv_packed_float_to_e2m1(
        scores.v0.x, scores.v0.y,
        scores.v1.x, scores.v1.y,
        scores.v2.x, scores.v2.y,
        scores.v3.x, scores.v3.y,
        words[0]);
    fp4pv_packed_float_to_e2m1(
        scores.v4.x, scores.v4.y,
        scores.v5.x, scores.v5.y,
        scores.v6.x, scores.v6.y,
        scores.v7.x, scores.v7.y,
        words[1]);
    fp4pv_packed_float_to_e2m1(
        scores.v8.x, scores.v8.y,
        scores.v9.x, scores.v9.y,
        scores.v10.x, scores.v10.y,
        scores.v11.x, scores.v11.y,
        words[2]);
    fp4pv_packed_float_to_e2m1(
        scores.v12.x, scores.v12.y,
        scores.v13.x, scores.v13.y,
        scores.v14.x, scores.v14.y,
        scores.v15.x, scores.v15.y,
        words[3]);
    hao_direct_store_identity_p_scale<Quarter, C>(
        p_scale, reader_warp);
    hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
        p,
        reader_warp,
        words[0],
        words[1],
        words[2],
        words[3]);
    return 32.0f;
}

template <
    int Quarter,
    typename C,
    bool ForceAffine = false,
    bool StoreScaleSmem = true,
    bool CapturePackedWords = false,
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD != 0
    typename Hook = hao_direct_noop_tail_hook,
#endif
    typename P,
    typename PScale>
__device__ __forceinline__ float
hao_direct_transform_pack_nvfp4_quarter(
    P &p,
    PScale &p_scale,
    int reader_warp,
    score_quarter_regs &scores,
    float row_max,
    float scale_log2,
    float raw_group_max,
    uint16_t *scale_bits_out = nullptr,
    float *unscaled_sum_out = nullptr,
    uint32_t *packed_words_out = nullptr,
    int causal_local_row = -1
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD != 0
    ,
    Hook hook = {}
#endif
) {
    static_assert(
        sizeof(score_quarter_regs) == 16 * sizeof(float2));
    if constexpr (C::HAO_DIRECT_LOG2_QUANT) {
        uint32_t word0;
        uint32_t word1;
        uint32_t word2;
        uint32_t word3;
        float scale0;
        float scale1;
        float prepared_quant_bias = 0.0f;
        float prepared_scale = 0.0f;
        uint8_t prepared_scale_bits = 0;
        if constexpr (C::HAO_DIRECT_NV_QUARTER_SCALE) {
            constexpr float LOG2_FP4_MAX =
                2.584962500721156f;
            const float normalized_group_max =
                (raw_group_max - row_max) * scale_log2 +
                0.5f * static_cast<float>(
                    C::HAO_DIRECT_MX_MAX_SAMPLE_BIAS_X2);
            const float quant_log2_scale =
                fmaxf(normalized_group_max, -100.0f) -
                LOG2_FP4_MAX;
            const float stored_log2_scale =
                quant_log2_scale +
                C::HAO_DIRECT_NV_P_GLOBAL_LOG2;
            if constexpr (
                C::HAO_DIRECT_NV_SCALE_ENCODE_MODE == 1) {
                int scale_exponent =
                    __float2int_ru(stored_log2_scale);
                scale_exponent =
                    scale_exponent < -9
                        ? -9
                        : (scale_exponent > 8 ? 8 : scale_exponent);
                prepared_quant_bias =
                    -row_max * scale_log2 -
                    static_cast<float>(scale_exponent) +
                    C::HAO_DIRECT_NV_P_GLOBAL_LOG2;
                prepared_scale = __uint_as_float(
                    static_cast<uint32_t>(
                        scale_exponent + 127) << 23);
                prepared_scale_bits =
                    scale_exponent >= -6
                        ? static_cast<uint8_t>(
                              (scale_exponent + 7) << 3)
                        : static_cast<uint8_t>(
                              1u << (scale_exponent + 9));
            } else if constexpr (
                C::HAO_DIRECT_NV_SCALE_ENCODE_MODE >= 2 &&
                C::HAO_DIRECT_NV_SCALE_ENCODE_MODE <= 5) {
                constexpr float MAGIC = 12582912.0f;
                constexpr float MAGIC_PLUS_E4M3_ONE = MAGIC + 56.0f;
                float encoded_log2;
                if constexpr (
                    C::HAO_DIRECT_NV_SCALE_ENCODE_MODE == 4) {
                    int scale_code =
                        hao_direct_float_to_s32_rn_sat(
                            __fmaf_rn(
                                stored_log2_scale,
                                8.0f,
                                56.0f));
                    asm(
                        "max.s32 %0, %0, 8;\n\t"
                        "min.s32 %0, %0, 126;"
                        : "+r"(scale_code));
                    prepared_scale_bits =
                        static_cast<uint8_t>(scale_code);
                    encoded_log2 =
                        static_cast<float>(scale_code - 56) *
                        0.125f;
                } else {
                    float carrier;
                    if constexpr (
                        C::HAO_DIRECT_NV_SCALE_ENCODE_MODE == 3) {
                        // Express clamp(x, -6, 8.75) in a normalized
                        // coordinate so saturation and the affine map share
                        // an FMA.
                        constexpr float LOG2_RANGE = 14.75f;
                        constexpr float INV_LOG2_RANGE =
                            1.0f / LOG2_RANGE;
                        constexpr float UNIT_BIAS =
                            6.0f / LOG2_RANGE;
                        const float bounded_unit =
                            hao_direct_fma_sat_scalar(
                                stored_log2_scale,
                                INV_LOG2_RANGE,
                                UNIT_BIAS);
                        carrier = __fmaf_rn(
                            bounded_unit,
                            8.0f * LOG2_RANGE,
                            MAGIC_PLUS_E4M3_ONE - 48.0f);
                    } else {
                        const float encode_log2 =
                            C::HAO_DIRECT_NV_SCALE_SATFINITE
                                ? fminf(
                                      fmaxf(
                                          stored_log2_scale,
                                          -6.0f),
                                      8.75f)
                                : stored_log2_scale;
                        carrier = __fmaf_rn(
                            encode_log2,
                            8.0f,
                            MAGIC_PLUS_E4M3_ONE);
                    }
                    encoded_log2 =
                        (carrier - MAGIC_PLUS_E4M3_ONE) *
                        0.125f;
                    prepared_scale_bits = static_cast<uint8_t>(
                        __float_as_uint(carrier));
                }
                const float payload_log2_scale =
                    C::HAO_DIRECT_NV_SCALE_ENCODE_MODE == 5
                        ? stored_log2_scale
                        : encoded_log2;
                prepared_quant_bias =
                    -row_max * scale_log2 -
                    payload_log2_scale +
                    C::HAO_DIRECT_NV_P_GLOBAL_LOG2;
                const uint32_t fp32_scale_bits =
                    (static_cast<uint32_t>(prepared_scale_bits) << 20) +
                    (120u << 23);
                prepared_scale = __uint_as_float(fp32_scale_bits);
            } else {
                prepared_quant_bias =
                    -row_max * scale_log2 -
                    quant_log2_scale;
                prepared_scale =
                    hao_direct_exp2_native_scalar(
                        stored_log2_scale);
            }
        }
        if constexpr (
            C::HAO_DIRECT_NV_QUARTER_SCHEDULE_MODE != 0) {
            uint32_t scheduled_words[4];
            const float scaled_sum =
                hao_direct_quantize_nvfp4_quarter_log2_scheduled<
                    Quarter,
                    C,
                    ForceAffine>(
                        scores,
                        scale_log2,
                        prepared_quant_bias,
                        scheduled_words,
                        causal_local_row
#if TK_HAO_DIRECT_FP4PV_NV_TAIL_Q3_HOOK_WORD != 0
                        ,
                        hook);
#else
                        );
#endif
            const float represented_sum =
                C::HAO_DIRECT_CAUSAL &&
                        C::HAO_DIRECT_NV_DENOM_KNOWN_MAX &&
                        raw_group_max ==
                            base_types::constants<float>::neg_infty()
                    ? 0.0f
                    : scaled_sum;
            if constexpr (CapturePackedWords) {
                #pragma unroll
                for (int word = 0; word < 4; ++word) {
                    packed_words_out[word] = scheduled_words[word];
                }
            }
            if (unscaled_sum_out != nullptr) {
                *unscaled_sum_out = represented_sum;
            }
            if constexpr (StoreScaleSmem) {
                hao_direct_store_p_nvfp4_scale_bits_smem<Quarter>(
                    p_scale, reader_warp, prepared_scale_bits);
            } else {
                *scale_bits_out =
                    static_cast<uint16_t>(prepared_scale_bits) |
                    (static_cast<uint16_t>(
                         prepared_scale_bits) << 8);
            }
            const int retained_qsum_x2 =
                hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
                p,
                reader_warp,
                scheduled_words[0],
                scheduled_words[1],
                scheduled_words[2],
                scheduled_words[3]);
            if constexpr (C::HAO_DIRECT_SPARSE_PV) {
                return prepared_scale *
                       (0.5f * static_cast<float>(
                           retained_qsum_x2));
            }
            const float guarded_sum =
                C::HAO_DIRECT_NV_SCALE_SATFINITE &&
                        C::HAO_DIRECT_NV_DENOM_SOURCE == 0
                    ? fmaxf(represented_sum, 6.0f)
                    : represented_sum;
            return prepared_scale * guarded_sum;
        }
        const float sum0 =
            hao_direct_quantize_nvfp4_group_log2<
                Quarter, 0, C, ForceAffine>(
                    &scores.v0,
                    row_max,
                    scale_log2,
                    raw_group_max,
                    prepared_quant_bias,
                    prepared_scale,
                    word0,
                    word1,
                    scale0);
        const float sum1 =
            hao_direct_quantize_nvfp4_group_log2<
                Quarter, 8, C, ForceAffine>(
                    &scores.v8,
                    row_max,
                    scale_log2,
                    raw_group_max,
                    prepared_quant_bias,
                    prepared_scale,
                    word2,
                    word3,
                    scale1);
        if constexpr (
            C::HAO_DIRECT_NV_SCALE_ENCODE_MODE != 0) {
            if constexpr (StoreScaleSmem) {
                hao_direct_store_p_nvfp4_scale_bits_smem<Quarter>(
                    p_scale, reader_warp, prepared_scale_bits);
            } else {
                *scale_bits_out =
                    static_cast<uint16_t>(prepared_scale_bits) |
                    (static_cast<uint16_t>(prepared_scale_bits) << 8);
            }
        } else {
            if constexpr (StoreScaleSmem) {
                hao_direct_store_p_nvfp4_scales_smem<Quarter>(
                    p_scale, reader_warp, scale0, scale1);
            } else {
                const fp8e4m3_2 packed =
                    base_types::convertor<
                        fp8e4m3_2,
                        float2>::convert(float2{scale0, scale1});
                *scale_bits_out = std::bit_cast<uint16_t>(packed);
            }
        }
        hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
            p, reader_warp, word0, word1, word2, word3);
        constexpr bool USE_QUANTIZED_DENOM =
            C::HAO_DIRECT_NV_QUANTIZED_DENOM ||
            (C::HAO_DIRECT_NV_HYBRID_DENOM &&
             (ForceAffine || Quarter == 0));
        if constexpr (C::HAO_DIRECT_FAKE_DENOM_CEILING) {
            return sum0 + sum1;
        } else if constexpr (USE_QUANTIZED_DENOM) {
            int qsum0_x2 = 0;
            int qsum1_x2 = 0;
            hao_direct_accumulate_qsum_x2_word(qsum0_x2, word0);
            hao_direct_accumulate_qsum_x2_word(qsum0_x2, word1);
            hao_direct_accumulate_qsum_x2_word(qsum1_x2, word2);
            hao_direct_accumulate_qsum_x2_word(qsum1_x2, word3);
            if constexpr (C::HAO_DIRECT_NV_QUARTER_SCALE) {
                return prepared_scale *
                       (0.5f * static_cast<float>(
                           qsum0_x2 + qsum1_x2));
            } else {
                return 0.5f * (
                    scale0 * static_cast<float>(qsum0_x2) +
                    scale1 * static_cast<float>(qsum1_x2));
            }
        } else if constexpr (C::HAO_DIRECT_NV_QUARTER_SCALE) {
            return prepared_scale * (sum0 + sum1);
        } else {
            return scale0 * sum0 + scale1 * sum1;
        }
    }

    scores.v0 = hao_direct_exp2_nvfp4_pair<Quarter, 0, C>(
        scores.v0, row_max, scale_log2);
    scores.v1 = hao_direct_exp2_nvfp4_pair<Quarter, 1, C>(
        scores.v1, row_max, scale_log2);
    scores.v2 = hao_direct_exp2_nvfp4_pair<Quarter, 2, C>(
        scores.v2, row_max, scale_log2);
    scores.v3 = hao_direct_exp2_nvfp4_pair<Quarter, 3, C>(
        scores.v3, row_max, scale_log2);
    scores.v4 = hao_direct_exp2_nvfp4_pair<Quarter, 4, C>(
        scores.v4, row_max, scale_log2);
    scores.v5 = hao_direct_exp2_nvfp4_pair<Quarter, 5, C>(
        scores.v5, row_max, scale_log2);
    scores.v6 = hao_direct_exp2_nvfp4_pair<Quarter, 6, C>(
        scores.v6, row_max, scale_log2);
    scores.v7 = hao_direct_exp2_nvfp4_pair<Quarter, 7, C>(
        scores.v7, row_max, scale_log2);
    scores.v8 = hao_direct_exp2_nvfp4_pair<Quarter, 8, C>(
        scores.v8, row_max, scale_log2);
    scores.v9 = hao_direct_exp2_nvfp4_pair<Quarter, 9, C>(
        scores.v9, row_max, scale_log2);
    scores.v10 = hao_direct_exp2_nvfp4_pair<Quarter, 10, C>(
        scores.v10, row_max, scale_log2);
    scores.v11 = hao_direct_exp2_nvfp4_pair<Quarter, 11, C>(
        scores.v11, row_max, scale_log2);
    scores.v12 = hao_direct_exp2_nvfp4_pair<Quarter, 12, C>(
        scores.v12, row_max, scale_log2);
    scores.v13 = hao_direct_exp2_nvfp4_pair<Quarter, 13, C>(
        scores.v13, row_max, scale_log2);
    scores.v14 = hao_direct_exp2_nvfp4_pair<Quarter, 14, C>(
        scores.v14, row_max, scale_log2);
    scores.v15 = hao_direct_exp2_nvfp4_pair<Quarter, 15, C>(
        scores.v15, row_max, scale_log2);

    uint32_t word0;
    uint32_t word1;
    uint32_t word2;
    uint32_t word3;
    float scale0;
    float scale1;
    const float sum0 = hao_direct_quantize_nvfp4_group(
        scores.v0, scores.v1, scores.v2, scores.v3,
        scores.v4, scores.v5, scores.v6, scores.v7,
        word0, word1, scale0);
    const float sum1 = hao_direct_quantize_nvfp4_group(
        scores.v8, scores.v9, scores.v10, scores.v11,
        scores.v12, scores.v13, scores.v14, scores.v15,
        word2, word3, scale1);
    hao_direct_store_p_nvfp4_scales_smem<Quarter>(
        p_scale, reader_warp, scale0, scale1);
    hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
        p, reader_warp, word0, word1, word2, word3);
    return sum0 + sum1;
}

template <
    int Quarter,
    typename C,
    bool ForceAffine = false,
    bool CapturePackedWords = false,
    typename P,
    typename PScale>
__device__ __forceinline__ float
hao_direct_transform_pack_nvfp4_quarter_register_scale(
    P &p,
    PScale &p_scale,
    int reader_warp,
    score_quarter_regs &scores,
    float row_max,
    float scale_log2,
    float raw_group_max,
    uint16_t &scale_bits,
    float *unscaled_sum_out = nullptr,
    uint32_t *packed_words_out = nullptr,
    int causal_local_row = -1
) {
    static_assert(C::HAO_DIRECT_NVFP4_PV);
    static_assert(!C::HAO_DIRECT_ROWMAX_PACK_CEILING);
    return hao_direct_transform_pack_nvfp4_quarter<
        Quarter,
        C,
        ForceAffine,
        false,
        CapturePackedWords>(
            p,
            p_scale,
            reader_warp,
            scores,
            row_max,
            scale_log2,
            raw_group_max,
            &scale_bits,
            unscaled_sum_out,
            packed_words_out,
            causal_local_row);
}

__device__ __forceinline__ float
hao_direct_mxfp4_negative_integer_exp2(int exponent) {
    if (exponent < -126) {
        return 0.0f;
    }
    return __uint_as_float(
        static_cast<uint32_t>(exponent + 127) << 23);
}

// Accumulate positive mass carried on an E8M0 scale relative to the largest
// exponent observed in the row.  The mass can be either the represented
// E2M1 integer sum or the positive pre-quantization approximation.
__device__ __forceinline__ void
hao_direct_accumulate_mxfp4_scaled_mass_log_domain(
    float mass,
    int e8m0,
    int &max_e8m0,
    float &scaled_mass
) {
    if (!(mass > 0.0f) || !isfinite(mass) || e8m0 == 0) {
        return;
    }
    if (!(scaled_mass > 0.0f)) {
        max_e8m0 = e8m0;
        scaled_mass = mass;
        return;
    }
    if (e8m0 > max_e8m0) {
        const float old_scale =
            hao_direct_mxfp4_negative_integer_exp2(max_e8m0 - e8m0);
        scaled_mass = __fmaf_rn(scaled_mass, old_scale, mass);
        max_e8m0 = e8m0;
        return;
    }
    const float term_scale =
        hao_direct_mxfp4_negative_integer_exp2(e8m0 - max_e8m0);
    scaled_mass = __fmaf_rn(mass, term_scale, scaled_mass);
}

// The shared-P producer writes each 32-score quarter as one 16-byte
// aligned vector in the tile's native swizzle. Reload its trailing words
// through the identical row and column mapping after the PV handoff.
template <int Quarter, typename PTile>
__device__ __forceinline__ void hao_direct_reload_dense_p_upper_words(
    PTile &tile, uint32_t (&words)[4]
) {
    const uint32_t base = static_cast<uint32_t>(__cvta_generic_to_shared(&tile.data[0]));
    const uint32_t address = PTile::idx(base, {int(warpgroup::laneid()), 16 * Quarter});
    if constexpr (Quarter == 3) {
        asm volatile("ld.shared.b32 %0, [%1+12];"
                     : "=r"(words[3]) : "r"(address) : "memory");
    } else {
        asm volatile(
            "ld.shared.v2.b32 {%0, %1}, [%2+8];"
            : "=r"(words[2]), "=r"(words[3])
            : "r"(address)
            : "memory");
    }
}

struct hao_direct_dense_denom_quarter {
    uint32_t words[4];
    uint32_t scale_code;

    __device__ __forceinline__ float mass(uint32_t lower_weights) {
        // Keep the register-only reduction behind the tensor-core handoff.
        asm volatile("" : "+r"(words[0]), "+r"(words[1]),
                         "+r"(words[2]), "+r"(words[3]) :: "memory");
        // DP4A adds at most 32 * 12 to the integer bits of 2^23, where
        // one ULP is one. The FMA cancels the exact power-of-two-scaled
        // offset before rounding, giving RN(weight_x2 * (1/12)).
        constexpr float normalizer = 1.0f / 12.0f;
        const int encoded = hao_direct_qsum_x2_packed_bytes<0x4b000000>(words, lower_weights);
        const float normalized = __fmaf_rn(
            __int_as_float(encoded), normalizer, -(0x1p23f * normalizer));
        const float scale = __uint_as_float(scale_code << 23);
        return __fmul_rn(scale, normalized);
    }
};

template <int Half, typename P>
__device__ __forceinline__ void hao_direct_store_dense_p_half(
    const P &p, int reader_warp, const hao_direct_dense_denom_quarter (&quarters)[4]
) {
    static_assert(Half == 0 || Half == 1);
    const auto &first = quarters[2 * Half].words;
    const auto &second = quarters[2 * Half + 1].words;
    const uint32_t addr = p.addr + (reader_warp * 32 << 16) + Half * 8;
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "r"(addr), "r"(first[0]), "r"(first[1]), "r"(first[2]), "r"(first[3]),
           "r"(second[0]), "r"(second[1]), "r"(second[2]), "r"(second[3]));
}

template <typename P>
__device__ __forceinline__ void hao_direct_store_dense_p_row(
    const P &p, const hao_direct_dense_denom_quarter (&quarters)[4]
) {
    float2 packed[8];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const auto &w = quarters[q].words;
        packed[2 * q] = {__uint_as_float(w[0]), __uint_as_float(w[1])};
        packed[2 * q + 1] = {__uint_as_float(w[2]), __uint_as_float(w[3])};
    }
    hao_direct_restore_regs_x16_to_tmem_async(p.addr, packed);
}

template <typename C>
struct hao_direct_finite_p_scale_config : C {
    static constexpr bool HAO_DIRECT_FINITE_P_SCALE = true;
};

struct hao_direct_dense_mx_scale {
    int stored;
    float exponent;
    bool valid;
};

template <typename C>
__device__ __forceinline__ hao_direct_dense_mx_scale
hao_direct_select_dense_mx_scale(float group_max) {
    constexpr int Shift = C::HAO_DIRECT_MX_STORED_SCALE_SHIFT_LOG2;
    static_assert(Shift > 0 && Shift <= 120);
    static_assert(C::HAO_DIRECT_MX_SCALE_SELECT == 1);
    static_assert(C::HAO_DIRECT_MX_P_EFFECTIVE_MAX == 6);
    constexpr float floor_shift = 1.0f - 0.5849625007211562f;
    const float shifted = group_max + floor_shift;
    // The published selector floors to s32, adds 127 with signed wrap,
    // then clips the stored and working codes. Saturating to s8 preserves
    // the valid boundary (-126) and largest exponent (+127) in one step.
    int exponent;
    asm("cvt.rmi.sat.s8.f32 %0, %1;" : "=r"(exponent) : "f"(shifted));
    // A saturated positive s32 would wrap on adding 127. Both conversion
    // widths map NaN to zero, which yields the normal exponent-zero code.
    if constexpr (!C::HAO_DIRECT_FINITE_P_SCALE) {
        if (shifted >= 0x1p31f) exponent = -127;
    }
    const bool valid = C::HAO_DIRECT_FINITE_P_SCALE || exponent >= -126;
    const int working_exponent = max(exponent, Shift + 1 - 127);
    return {working_exponent + (127 - Shift), float(working_exponent), valid};
}

template <
    int Quarter,
    typename C,
    bool ForceAffine = false,
    bool CapturePackedWords = false,
    bool PreparedAnchorAffine = false,
    bool CaptureScaleByte = false,
    bool InterleaveExactMax = false,
    bool RebaseInterleavedScale = false,
    bool ProgressiveQ3Reuse = false,
    bool DeferDenomFinalize = false,
    typename P,
    typename PScale,
    typename PackedOutput = uint32_t *>
__device__ __forceinline__ float
hao_direct_transform_pack_mxfp4_quarter_log2(
    P &p,
    PScale &p_scale,
    int reader_warp,
    score_quarter_regs &scores,
    float row_max,
    float scale_log2,
    float raw_group_max,
    PackedOutput packed_output = nullptr,
    float prepared_quant_bias_base = 0.0f,
    float prepared_affine_scale = 0.0f,
    uint8_t *stored_e8m0_out = nullptr,
    uint8_t *pair_e8m0_io = nullptr,
    bool reuse_pair_scale_runtime = true,
    const score_quarter_regs *interleaved_max_scores = nullptr,
    float *interleaved_max_out = nullptr,
    uint32_t progressive_score_row_base = 0,
    int progressive_key_tile = 0,
    int progressive_query_tile = 0,
    uint32_t *deferred_denom_carrier_out = nullptr,
    float *lse_sum_out = nullptr,
    int *lse_max_e8m0_out = nullptr,
    float *lse_scaled_mass_out = nullptr
) {
    static_assert(
        sizeof(score_quarter_regs) == 16 * sizeof(float2));
    static_assert(
        !InterleaveExactMax || C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 8);
    static_assert(!RebaseInterleavedScale || InterleaveExactMax);
    static_assert(
        !RebaseInterleavedScale ||
        C::HAO_DIRECT_MX_PWL_EXP2_MODE == 23);
    static_assert(!ProgressiveQ3Reuse || Quarter == 0);
    static_assert(!ProgressiveQ3Reuse || !RebaseInterleavedScale);
    static_assert(!DeferDenomFinalize || !RebaseInterleavedScale);
    static_assert(
        !DeferDenomFinalize ||
        (C::HAO_DIRECT_MX_QUANTIZED_DENOM &&
         C::HAO_DIRECT_MX_DENOM_WORDS == 4 &&
         C::HAO_DIRECT_MX_DENOM_DECODE_MODE == 1 &&
         C::HAO_DIRECT_MX_LOCAL_DENOM_PIPELINE != 0 &&
         !C::HAO_DIRECT_DENOM_CORR_WG &&
         !C::HAO_DIRECT_FAKE_DENOM_CEILING));
    static_assert(
        !ProgressiveQ3Reuse ||
        (C::HAO_DIRECT_CAUSAL &&
         C::HAO_DIRECT_MX_PWL_EXP2_MODE == 23 &&
         C::HAO_DIRECT_MX_QUANTIZED_DENOM &&
         C::HAO_DIRECT_MX_DENOM_WORDS == 4 &&
         C::HAO_DIRECT_MX_DENOM_DECODE_MODE == 1 &&
         C::HAO_DIRECT_MX_LOCAL_DENOM_PIPELINE == 2 &&
         !C::HAO_DIRECT_MX_PWL_FOUR_SAMPLE_DENOM &&
         !C::HAO_DIRECT_MX_FULL_APPROX_DENOM));
    static_assert(
        !C::HAO_DIRECT_MX_DUAL_LSE_DENOM ||
        (C::Dqk == 128 && C::Dvo == 128 &&
         C::HAO_DIRECT_CAUSAL &&
         C::HAO_DIRECT_MX_LOG2_QUANT &&
         C::HAO_DIRECT_MX_GLOBAL_ANCHOR128 &&
         C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS &&
         !C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY &&
         !ProgressiveQ3Reuse));

    constexpr float LOG2_FP4_MAX = 2.584962500721156f;
    const float sample_bias =
        0.5f * static_cast<float>(
            C::HAO_DIRECT_MX_MAX_SAMPLE_BIAS_X2);
    const float group_max =
        C::HAO_DIRECT_MX_FIXED_ANCHOR_LOG2 != 0
            ? raw_group_max * scale_log2 -
                  static_cast<float>(
                      C::HAO_DIRECT_MX_FIXED_ANCHOR_LOG2) +
                  sample_bias
            : PreparedAnchorAffine
            ? __fmaf_rn(
                  raw_group_max,
                  scale_log2,
                  prepared_quant_bias_base - LOG2_FP4_MAX +
                      sample_bias)
            : (raw_group_max - row_max) * scale_log2 + sample_bias;
    constexpr bool reuse_pair_scale =
        (C::HAO_DIRECT_MX_PAIR_SCALE_REUSE &
         (1 << (Quarter >> 1))) != 0;
    constexpr bool DeferredDenseMass =
        std::is_same_v<PackedOutput, hao_direct_dense_denom_quarter *>;
    constexpr bool GroupStores = DeferredDenseMass && C::HAO_DIRECT_DENSE_GROUP_P_STORES;
    static_assert(!DeferredDenseMass ||
                  (!reuse_pair_scale && !CapturePackedWords && !PreparedAnchorAffine &&
                   !CaptureScaleByte && !InterleaveExactMax && !RebaseInterleavedScale &&
                   !ProgressiveQ3Reuse && !DeferDenomFinalize));
    hao_direct_dense_mx_scale dense_scale{};
    uint8_t e8m0 = 0;
    if constexpr (DeferredDenseMass) {
        dense_scale = hao_direct_select_dense_mx_scale<C>(group_max);
    } else if constexpr (reuse_pair_scale && (Quarter & 1)) {
        if (reuse_pair_scale_runtime) {
            e8m0 = *pair_e8m0_io;
            if constexpr (
                C::HAO_DIRECT_MX_PAIR_SCALE_DELTA != 0) {
                int adjusted =
                    static_cast<int>(e8m0) +
                    C::HAO_DIRECT_MX_PAIR_SCALE_DELTA;
                asm(
                    "max.s32 %0, %0, 0;\n\t"
                    "min.s32 %0, %0, 254;"
                    : "+r"(adjusted));
                e8m0 = static_cast<uint8_t>(adjusted);
            }
        } else {
            e8m0 = hao_direct_select_mxfp4_e8m0<
                C, C::HAO_DIRECT_MX_P_EFFECTIVE_MAX>(group_max);
        }
    } else {
        e8m0 = hao_direct_select_mxfp4_e8m0<
            C, C::HAO_DIRECT_MX_P_EFFECTIVE_MAX>(group_max);
        if constexpr (reuse_pair_scale) {
            *pair_e8m0_io = e8m0;
        }
    }
    int working_e8m0 = static_cast<int>(e8m0);
    if constexpr (
        C::HAO_DIRECT_MX_STORED_SCALE_SHIFT_LOG2 != 0 ||
        C::HAO_DIRECT_MX_SCALE_SELECT != 0 ||
        C::HAO_DIRECT_MX_DIRECT_LOG_CODE ||
        C::HAO_DIRECT_MX_LOG_LUT) {
        // The payload quantizer and the published E8M0 scale must differ by
        // the same fixed exponent shift that saved LSE restores.  Flooring
        // only the published code at one would otherwise under-shift every
        // raw code at or below the shift and amplify its payload relative to
        // normally represented groups.  Raising the working floor makes
        // working_e8m0 - stored_e8m0 exactly SHIFT for the full code domain;
        // a deployed fixed-shift route therefore also carries one consistent
        // row anchor so at least one causal group remains representable.
        constexpr int WORKING_E8M0_FLOOR =
            C::HAO_DIRECT_MX_STORED_SCALE_SHIFT_LOG2 + 1;
        asm(
            "max.s32 %0, %0, %1;"
            : "+r"(working_e8m0)
            : "n"(WORKING_E8M0_FLOOR));
    }
    const int scale_exponent = working_e8m0 - 127;
    if constexpr (C::HAO_DIRECT_DENSE_ONLINE_MX &&
                  C::HAO_DIRECT_MX_FIXED_ANCHOR_LOG2 == 0 && !PreparedAnchorAffine) {
        // Center before evaluating the code map. Folding a large common
        // score offset into the affine bias can erase even the winning P.
        const float2 neg_max = {-row_max, -row_max};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            (&scores.v0)[i] = __fadd2_rn((&scores.v0)[i], neg_max);
        }
        row_max = 0.0f;
    }
    const float2 score_scale = {scale_log2, scale_log2};
    const float quant_bias_base =
        C::HAO_DIRECT_MX_FIXED_ANCHOR_LOG2 != 0
            ? LOG2_FP4_MAX - static_cast<float>(
                  C::HAO_DIRECT_MX_FIXED_ANCHOR_LOG2)
            : PreparedAnchorAffine
            ? prepared_quant_bias_base
            : -row_max * scale_log2 + LOG2_FP4_MAX;
    const float quant_bias_scalar =
        quant_bias_base - (DeferredDenseMass ? dense_scale.exponent
                                             : static_cast<float>(scale_exponent));
    const float2 quant_bias = {
        quant_bias_scalar, quant_bias_scalar};

    uint32_t words[4] = {0, 0, 0, 0};
    constexpr int LOCAL_DENOM_PIPELINE =
        !RebaseInterleavedScale
            ? C::HAO_DIRECT_MX_LOCAL_DENOM_PIPELINE
            : 0;
    uint32_t local_qsum_pair0 = 0;
    uint32_t local_qsum_pair1 = 0;
    int local_qsum_scalar0 = 0;
    int local_qsum_scalar1 = 0;
    auto pipeline_local_denom_word = [&](auto word_tag) {
        constexpr int Word = decltype(word_tag)::value;
        static_assert(Word >= 0 && Word < 4);
        if constexpr (LOCAL_DENOM_PIPELINE != 0) {
            uint32_t packed_word = words[Word];
            if constexpr (!C::HAO_DIRECT_MX_SKIP_ZERO_SCALE_MASK) {
                packed_word &=
                    0u - static_cast<uint32_t>(e8m0 != 0);
            }
            uint32_t weights_lo;
            uint32_t weights_hi;
            hao_direct_decode_qsum_weight_bytes(
                packed_word, weights_lo, weights_hi);
            const uint32_t packed_weight_sum = weights_lo + weights_hi;
            if constexpr (Word == 0) {
                local_qsum_pair0 = packed_weight_sum;
            } else if constexpr (Word == 1) {
                local_qsum_pair0 += packed_weight_sum;
                asm(
                    "dp4a.s32.s32 %0, %1, 0x01010101, 0;"
                    : "=r"(local_qsum_scalar0)
                    : "r"(local_qsum_pair0));
            } else if constexpr (Word == 2) {
                local_qsum_pair1 = packed_weight_sum;
            } else {
                local_qsum_pair1 += packed_weight_sum;
                asm(
                    "dp4a.s32.s32 %0, %1, 0x01010101, 0;"
                    : "=r"(local_qsum_scalar1)
                    : "r"(local_qsum_pair1));
            }
        }
    };
    float scaled_sum = 0.0f;
    float full_approx_sum = 0.0f;
    int deferred_quantized_sum_x2 = 0;
    float interleaved_p0 = 0.0f;
    float interleaved_p1 = 0.0f;
    float interleaved_p2 = 0.0f;
    float interleaved_p3 = 0.0f;
    float interleaved_p4 = 0.0f;
    float interleaved_p5 = 0.0f;
    float interleaved_p6 = 0.0f;
    float interleaved_p7 = 0.0f;
    float interleaved_p8 = 0.0f;
    float interleaved_p9 = 0.0f;
    float interleaved_p10 = 0.0f;
    if constexpr (C::HAO_DIRECT_MX_LOG_LUT) {
        static_assert(C::HAO_DIRECT_MX_LOG_LUT_BITS == 4);
        const uint32_t valid_mask =
            0u - static_cast<uint32_t>(e8m0 != 0);
        constexpr float BIT_CODE_SCALE =
            C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 7
                ? 2.0f
                : 1.826841f;
        const float2 fused_bit_score_scale = __fmul2_rn(
            score_scale,
            float2{BIT_CODE_SCALE, BIT_CODE_SCALE});
        const float2 fused_bit_quant_bias = __ffma2_rn(
            quant_bias,
            float2{BIT_CODE_SCALE, BIT_CODE_SCALE},
            float2{12582914.0f, 12582914.0f});
        int quantized_sum_x2 = 0;
        fp4pv_stage2_static_for<0, 16>([&](auto pair_tag) {
            constexpr int Pair = decltype(pair_tag)::value;
            constexpr int Word = Pair / 4;
            constexpr int Shift = (Pair % 4) * 8;
            uint32_t packed_byte;
            if constexpr (
                C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 5 ||
                C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 7) {
                const float2 encoded = __ffma2_rn(
                    (&scores.v0)[Pair],
                    fused_bit_score_scale,
                    fused_bit_quant_bias);
                packed_byte =
                    hao_direct_pack_e2m1_pair_from_magic_encoded(
                        encoded);
            } else {
                const float2 log_value = __ffma2_rn(
                    (&scores.v0)[Pair],
                    score_scale,
                    quant_bias);
                if constexpr (
                    C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 0) {
                    packed_byte =
                        hao_direct_pack_e2m1_pair_from_log_lut16(
                            log_value);
                } else if constexpr (
                    C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 1) {
                    packed_byte =
                        hao_direct_pack_e2m1_pair_from_log_bits<1>(
                            log_value);
                } else if constexpr (
                    C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 2) {
                    packed_byte =
                        hao_direct_pack_e2m1_pair_from_log_bits<2>(
                            log_value);
                } else if constexpr (
                    C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 3) {
                    packed_byte =
                        hao_direct_pack_e2m1_pair_from_log_bits_simd(
                            log_value);
                } else {
                    static_assert(
                        C::HAO_DIRECT_MX_LOG_LUT_BIT_CODE_MODE == 4);
                    packed_byte =
                        hao_direct_pack_e2m1_pair_from_log_bits<0>(
                            log_value);
                }
            }
            words[Word] |= packed_byte << Shift;
        });
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            words[i] &= valid_mask;
            if constexpr (!C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                quantized_sum_x2 =
                    fp4pv_stage2_qsum_weights_from_word(
                        words[i], quantized_sum_x2);
            }
        }
        if constexpr (C::HAO_DIRECT_FAKE_DENOM_CEILING) {
            scaled_sum = 32.0f;
        } else {
            scaled_sum =
                static_cast<float>(quantized_sum_x2) * 0.5f;
        }
    } else if constexpr (C::HAO_DIRECT_MX_DIRECT_LOG_CODE) {
        const uint32_t valid_mask =
            0u - static_cast<uint32_t>(e8m0 != 0);
        int quantized_sum_x2 = 0;
        if constexpr (
            C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE <= 2) {
            hao_direct_pack_mxfp4_log_codes<C>(
                scores,
                score_scale,
                quant_bias,
                words);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                words[i] &= valid_mask;
                if constexpr (!C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                    quantized_sum_x2 =
                        fp4pv_stage2_qsum_weights_from_word(
                            words[i], quantized_sum_x2);
                }
            }
        } else {
            const auto result0 =
                hao_direct_pack_mxfp4_log_word_predicated<0, C>(
                    scores, score_scale, quant_bias);
            const auto result1 =
                hao_direct_pack_mxfp4_log_word_predicated<4, C>(
                    scores, score_scale, quant_bias);
            words[0] = result0.word & valid_mask;
            words[1] = result1.word & valid_mask;
            if constexpr (
                C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE == 3 &&
                !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                quantized_sum_x2 =
                    fp4pv_stage2_qsum_weights_from_word(
                        words[0], quantized_sum_x2);
            }

            const auto result2 =
                hao_direct_pack_mxfp4_log_word_predicated<8, C>(
                    scores, score_scale, quant_bias);
            words[2] = result2.word & valid_mask;
            if constexpr (
                C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE == 3 &&
                !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                quantized_sum_x2 =
                    fp4pv_stage2_qsum_weights_from_word(
                        words[1], quantized_sum_x2);
            }

            const auto result3 =
                hao_direct_pack_mxfp4_log_word_predicated<12, C>(
                    scores, score_scale, quant_bias);
            words[3] = result3.word & valid_mask;
            if constexpr (
                C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE == 3 &&
                !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                quantized_sum_x2 =
                    fp4pv_stage2_qsum_weights_from_word(
                        words[2], quantized_sum_x2);
                quantized_sum_x2 =
                    fp4pv_stage2_qsum_weights_from_word(
                        words[3], quantized_sum_x2);
            } else if constexpr (
                C::HAO_DIRECT_MX_DIRECT_LOG_CODE_MODE == 4 &&
                !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                const int pair_owned_sum =
                    (result0.pair_owned_qsum_x2 +
                     result1.pair_owned_qsum_x2) +
                    (result2.pair_owned_qsum_x2 +
                     result3.pair_owned_qsum_x2);
                quantized_sum_x2 =
                    e8m0 != 0 ? pair_owned_sum : 0;
            }
        }
        if constexpr (C::HAO_DIRECT_FAKE_DENOM_CEILING) {
            scaled_sum = 32.0f;
        } else {
            scaled_sum =
                static_cast<float>(quantized_sum_x2) * 0.5f;
        }
    } else {
        constexpr bool PWL_WEIGHT_TUNED =
            C::HAO_DIRECT_MX_PWL_EXP2_MODE == 7;
        constexpr bool PWL_EIGHTH_TUNED =
            C::HAO_DIRECT_MX_PWL_EXP2_MODE == 8;
        constexpr float PWL_LINEAR =
            PWL_EIGHTH_TUNED
                ? 0.47158433f
                : (PWL_WEIGHT_TUNED ? 0.48881574f : 0.5009f);
        constexpr float PWL_BIAS =
            PWL_EIGHTH_TUNED
                ? 1.0201012f
                : (PWL_WEIGHT_TUNED ? 1.0278957f : 1.1556f);
        constexpr float PWL_HIGH_SLOPE =
            PWL_EIGHTH_TUNED
                ? 2.1975632f
                : (PWL_WEIGHT_TUNED ? 2.2071569f : 2.4690f);
        constexpr float PWL_HINGE =
            PWL_HIGH_SLOPE - PWL_LINEAR;
        constexpr float PWL_THRESHOLD =
            PWL_EIGHTH_TUNED
                ? 0.8756810f
                : (PWL_WEIGHT_TUNED ? 0.8564587f : 1.0f);
        constexpr float CUBIC_A = C::HAO_DIRECT_MX_CUBIC_A;
        constexpr float CUBIC_B = C::HAO_DIRECT_MX_CUBIC_B;
        constexpr float CUBIC_C = C::HAO_DIRECT_MX_CUBIC_C;
        constexpr float CUBIC_D = C::HAO_DIRECT_MX_CUBIC_D;
        const float2 pwl_linear_scale = {
            PWL_LINEAR * scale_log2,
            PWL_LINEAR * scale_log2};
        const float2 pwl_hinge_scale = {
            PWL_HINGE * scale_log2,
            PWL_HINGE * scale_log2};
        const float pwl_threshold =
            (PWL_THRESHOLD - quant_bias_scalar) / scale_log2;
        const float pwl_linear_bias_scalar =
            (PWL_LINEAR + PWL_HINGE) * quant_bias_scalar +
            PWL_BIAS - PWL_HINGE * PWL_THRESHOLD;
        const float2 pwl_linear_bias = {
            pwl_linear_bias_scalar,
            pwl_linear_bias_scalar};
        const float cubic_score_scale2 =
            scale_log2 * scale_log2;
        const float cubic_quant_bias2 =
            quant_bias_scalar * quant_bias_scalar;
        const float cubic_raw_a_scalar =
            CUBIC_A * cubic_score_scale2 * scale_log2;
        const float cubic_raw_b_scalar =
            cubic_score_scale2 * __fmaf_rn(
                3.0f * CUBIC_A,
                quant_bias_scalar,
                CUBIC_B);
        const float cubic_raw_c_scalar =
            scale_log2 * __fmaf_rn(
                3.0f * CUBIC_A,
                cubic_quant_bias2,
                __fmaf_rn(
                    2.0f * CUBIC_B,
                    quant_bias_scalar,
                    CUBIC_C));
        const float cubic_raw_d_scalar = __fmaf_rn(
            CUBIC_A * quant_bias_scalar,
            cubic_quant_bias2,
            __fmaf_rn(
                CUBIC_B,
                cubic_quant_bias2,
                __fmaf_rn(
                    CUBIC_C,
                    quant_bias_scalar,
                    CUBIC_D)));
        const float2 cubic_raw_a = {
            cubic_raw_a_scalar, cubic_raw_a_scalar};
        const float2 cubic_raw_b = {
            cubic_raw_b_scalar, cubic_raw_b_scalar};
        const float2 cubic_raw_c = {
            cubic_raw_c_scalar, cubic_raw_c_scalar};
        const float2 cubic_raw_d = {
            cubic_raw_d_scalar, cubic_raw_d_scalar};
        constexpr float AFFINE_A = C::HAO_DIRECT_MX_AFFINE_A;
        constexpr float AFFINE_B = C::HAO_DIRECT_MX_AFFINE_B;
        const float affine_raw_scale_scalar =
            PreparedAnchorAffine
                ? prepared_affine_scale
                : AFFINE_A * scale_log2;
        const float2 affine_raw_scale = {
            affine_raw_scale_scalar,
            affine_raw_scale_scalar};
        const float2 affine_raw_bias = {
            AFFINE_A * quant_bias_scalar + AFFINE_B,
            AFFINE_A * quant_bias_scalar + AFFINE_B};
        auto transform_pair = [&](auto pair_tag) {
            constexpr int Pair = decltype(pair_tag)::value;
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 2) {
                const float2 raw_score = (&scores.v0)[Pair];
                float2 approximation;
                if constexpr (
                    C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 9) {
                    constexpr bool hybrid_native =
                        C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 12;
                    constexpr int local_pair = Pair & 3;
                    constexpr int packed_word = Pair >> 2;
                    constexpr bool scheduled_base4 =
                        C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 16 &&
                        C::HAO_DIRECT_MX_PWL_EXP2_MODE <= 23;
                    constexpr int sample_offset = Quarter & 3;
                    constexpr bool mode23_base_native =
                        Pair == sample_offset ||
                        Pair == sample_offset + 8 ||
                        Pair == 4 || Pair == 12;
                    constexpr bool mode23_opposite_native =
                        Pair == ((sample_offset + 2) & 3) ||
                        Pair == 4 + 2 ||
                        Pair == 8 + ((sample_offset + 2) & 3) ||
                        Pair == 12 + 2;
                    constexpr bool mode23_third_native =
                        Pair == ((sample_offset + 1) & 3) ||
                        Pair == 4 + 1 ||
                        Pair == 8 + ((sample_offset + 1) & 3) ||
                        Pair == 12 + 1;
                    constexpr bool mode23_native =
                        (C::HAO_DIRECT_MX_MODE23_NATIVE_QUARTER_MASK &
                         (1u << Quarter)) != 0 &&
                        (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 4 ||
                         (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 1 &&
                          mode23_base_native) ||
                         (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 2 &&
                          (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY2_QUARTER_MASK &
                           (1u << Quarter)) != 0 &&
                          mode23_opposite_native) ||
                         (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 3 &&
                          (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY3_QUARTER_MASK &
                           (1u << Quarter)) != 0 &&
                          mode23_third_native) ||
                         (C::HAO_DIRECT_MX_Q1_SELF_MAX == 4 &&
                          Quarter == 1 &&
                          (Pair == sample_offset || Pair == 4)));
                    constexpr bool native_sample =
                        hybrid_native &&
                        (C::HAO_DIRECT_MX_PWL_EXP2_MODE != 23
                             ?
                        ((scheduled_base4 &&
                          (Pair == sample_offset ||
                           Pair == sample_offset + 8 ||
                           Pair == 4 ||
                           Pair == 12)) ||
                         C::HAO_DIRECT_MX_PWL_EXP2_MODE == 15 ||
                         (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 14 &&
                          (local_pair == sample_offset ||
                           local_pair == ((sample_offset + 2) & 3))) ||
                         (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 13 &&
                          local_pair == sample_offset) ||
                         (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 12 &&
                          (Pair == sample_offset ||
                           Pair == sample_offset + 8)) ||
                         (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 20 &&
                          Quarter == 0 &&
                          (Pair == 6 || Pair == 14)))
                             : mode23_native);
                    if constexpr (
                        RebaseInterleavedScale && !native_sample) {
                        // Keep affine pairs raw until the interleaved max has
                        // selected the exact exponent. Native exp2 pairs issue
                        // early and are repaired by a power-of-two rescale.
                        return;
                    }
                    if constexpr (native_sample) {
                        const float2 log_value = __ffma2_rn(
                            raw_score,
                            score_scale,
                            quant_bias);
                        approximation = {
                            hao_direct_exp2_native_scalar(
                                log_value.x),
                            hao_direct_exp2_native_scalar(
                                log_value.y)};
                    } else if constexpr (
                        ForceAffine ||
                        (Quarter == 0 &&
                        (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 19 ||
                         C::HAO_DIRECT_MX_PWL_EXP2_MODE == 20 ||
                         C::HAO_DIRECT_MX_PWL_EXP2_MODE == 23 ||
                         (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 21 &&
                          packed_word == 0) ||
                         (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 22 &&
                          Pair == 3)))) {
                        approximation = __ffma2_rn(
                            raw_score,
                            affine_raw_scale,
                            affine_raw_bias);
                    } else {
                        approximation = __ffma2_rn(
                            raw_score,
                            cubic_raw_a,
                            cubic_raw_b);
                        approximation = __ffma2_rn(
                            approximation,
                            raw_score,
                            cubic_raw_c);
                        approximation = __ffma2_rn(
                            approximation,
                            raw_score,
                            cubic_raw_d);
                    }
                } else {
                    const float2 hinge_anchor = {
                        fmaxf(raw_score.x, pwl_threshold),
                        fmaxf(raw_score.y, pwl_threshold)};
                    approximation = __ffma2_rn(
                        raw_score,
                        pwl_linear_scale,
                        pwl_linear_bias);
                    approximation = __ffma2_rn(
                        hinge_anchor,
                        pwl_hinge_scale,
                        approximation);
                }
                if constexpr (C::HAO_DIRECT_MX_PWL_RELU_PACK) {
                    (&scores.v0)[Pair] = approximation;
                } else {
                    (&scores.v0)[Pair] = {
                        fmaxf(approximation.x, 0.0f),
                        fmaxf(approximation.y, 0.0f)};
                }
            } else {
                const float2 log_value = __ffma2_rn(
                    (&scores.v0)[Pair],
                    score_scale,
                    quant_bias);
                constexpr bool use_bit_exp2 =
                    Quarter >= 1 && Quarter < 3 &&
                    (C::HAO_DIRECT_MX_BIT_EXP2_MASK &
                        (uint32_t{1} << Pair)) != 0;
                if constexpr (C::HAO_DIRECT_MX_PWL_EXP2) {
                // Continuous two-segment fit to positive E2M1 rounding
                // boundaries in log2 space.
                    const float2 hinge = {
                        fmaxf(log_value.x - 1.0f, 0.0f),
                        fmaxf(log_value.y - 1.0f, 0.0f)};
                    float2 approximation = __ffma2_rn(
                        log_value,
                        float2{PWL_LINEAR, PWL_LINEAR},
                        float2{PWL_BIAS, PWL_BIAS});
                    approximation = __ffma2_rn(
                        hinge,
                        float2{PWL_HINGE, PWL_HINGE},
                        approximation);
                    (&scores.v0)[Pair] = {
                        fmaxf(approximation.x, 0.0f),
                        fmaxf(approximation.y, 0.0f)};
                } else if constexpr (use_bit_exp2) {
                    constexpr float BIT_SCALE = 8388608.0f;
                    constexpr float BIT_BIAS = 1065353216.0f;
                    const int x_bits = __float2int_rn(
                        __fmaf_rn(
                            log_value.x, BIT_SCALE, BIT_BIAS));
                    const int y_bits = __float2int_rn(
                        __fmaf_rn(
                            log_value.y, BIT_SCALE, BIT_BIAS));
                    (&scores.v0)[Pair] = {
                        __int_as_float(x_bits),
                        __int_as_float(y_bits)};
                } else {
                    constexpr uint32_t ex2_emu_mask =
                        Quarter == 1
                            ? C::HAO_DIRECT_MX_EX2_Q1_MASK
                            : (Quarter == 2
                                   ? C::HAO_DIRECT_MX_EX2_Q2_MASK
                                   : (Quarter == 3
                                          ? C::HAO_DIRECT_MX_EX2_Q3_MASK
                                          : 0));
                    (&scores.v0)[Pair] = fp4pv_stage2_exp2_pair<
                        16,
                        ex2_emu_mask,
                        Quarter * 16 + Pair>(log_value);
                }
            }
        };
        auto pack_word = [](
            const float2 &v0,
            const float2 &v1,
            const float2 &v2,
            const float2 &v3,
            uint32_t &word
        ) {
            if constexpr (C::HAO_DIRECT_MX_PWL_RELU_PACK) {
                hao_direct_packed_float_to_e2m1_relu(
                    v0.x, v0.y,
                    v1.x, v1.y,
                    v2.x, v2.y,
                    v3.x, v3.y,
                    word);
            } else {
                fp4pv_packed_float_to_e2m1(
                    v0.x, v0.y,
                    v1.x, v1.y,
                    v2.x, v2.y,
                    v3.x, v3.y,
                    word);
            }
        };
        auto sum_group = [](
            const float2 &v0,
            const float2 &v1,
            const float2 &v2,
            const float2 &v3
        ) {
            return __fadd2_rn(
                __fadd2_rn(v0, v1),
                __fadd2_rn(v2, v3));
        };
        auto denom_sum_group = [&](
            const float2 &v0,
            const float2 &v1,
            const float2 &v2,
            const float2 &v3
        ) {
            if constexpr (
                C::HAO_DIRECT_MX_FULL_APPROX_DENOM_MODE == 1) {
                const float2 p0 = {
                    fmaxf(v0.x, 0.0f), fmaxf(v0.y, 0.0f)};
                const float2 p1 = {
                    fmaxf(v1.x, 0.0f), fmaxf(v1.y, 0.0f)};
                const float2 p2 = {
                    fmaxf(v2.x, 0.0f), fmaxf(v2.y, 0.0f)};
                const float2 p3 = {
                    fmaxf(v3.x, 0.0f), fmaxf(v3.y, 0.0f)};
                return sum_group(p0, p1, p2, p3);
            } else {
                const float2 raw = sum_group(v0, v1, v2, v3);
                if constexpr (
                    C::HAO_DIRECT_MX_FULL_APPROX_DENOM_MODE == 2) {
                    return float2{
                        fmaxf(raw.x, 0.0f),
                        fmaxf(raw.y, 0.0f)};
                } else {
                    return raw;
                }
            }
        };

        float ilp_unquantized_sum = 0.0f;
        float2 full_approx_group0 = {0.0f, 0.0f};
        float2 full_approx_group1 = {0.0f, 0.0f};
        float2 full_approx_group2 = {0.0f, 0.0f};
        float2 full_approx_group3 = {0.0f, 0.0f};
        float interleaved_sampled_sum = 0.0f;
        float interleaved_sample0_sum = 0.0f;
        float interleaved_sample4_sum = 0.0f;
        float interleaved_sample8_sum = 0.0f;
        if constexpr (
            C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 8) {
            constexpr int sample_offset = Quarter & 3;
            constexpr bool early_mode23_native =
                C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE &&
                (C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_QUARTER_MASK &
                 (1 << Quarter));
            constexpr int early_native_lookahead =
                early_mode23_native
                    ? C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_LOOKAHEAD
                    : 0;
            static_assert(
                !early_mode23_native ||
                (early_native_lookahead >= 1 &&
                 early_native_lookahead <= 4));
            static_assert(
                C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_ORDER >= 0 &&
                C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_ORDER <= 2);
            static_assert(
                !early_mode23_native ||
                C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_ORDER == 0 ||
                early_native_lookahead == 4);
            if constexpr (InterleaveExactMax) {
                const auto &s = *interleaved_max_scores;
                if constexpr (C::HAO_DIRECT_MX_MAX3_WIDE_REDUCE) {
                    interleaved_p0 = hao_direct_max3_f32(
                        *interleaved_max_out, s.v0.x, s.v0.y);
                    interleaved_p1 = hao_direct_max3_f32(
                        s.v1.x, s.v1.y, s.v2.x);
                    interleaved_p2 = hao_direct_max3_f32(
                        s.v2.y, s.v3.x, s.v3.y);
                } else {
                    interleaved_p0 = hao_direct_max3_f32(
                        *interleaved_max_out, s.v0.x, s.v0.y);
                    interleaved_p1 = hao_direct_max3_f32(
                        *interleaved_max_out, s.v1.x, s.v1.y);
                    interleaved_p2 = hao_direct_max3_f32(
                        *interleaved_max_out, s.v2.x, s.v2.y);
                    interleaved_p3 = hao_direct_max3_f32(
                        *interleaved_max_out, s.v3.x, s.v3.y);
                }
            }
            if constexpr (C::HAO_DIRECT_MX_PWL_EXP2_MODE == 18) {
                transform_pair(
                    std::integral_constant<int, sample_offset>{});
                transform_pair(std::integral_constant<int, 4>{});
                transform_pair(std::integral_constant<
                    int, sample_offset + 8>{});
                transform_pair(std::integral_constant<int, 12>{});
            } else if constexpr (early_mode23_native) {
                transform_pair(
                    std::integral_constant<int, sample_offset>{});
                if constexpr (
                    early_native_lookahead == 4 &&
                    C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_ORDER == 1) {
                    transform_pair(std::integral_constant<
                        int, sample_offset + 8>{});
                    transform_pair(std::integral_constant<int, 4>{});
                    transform_pair(std::integral_constant<int, 12>{});
                } else if constexpr (
                    early_native_lookahead == 4 &&
                    C::HAO_DIRECT_MX_MODE23_EARLY_NATIVE_ORDER == 2) {
                    transform_pair(std::integral_constant<int, 4>{});
                    transform_pair(std::integral_constant<int, 12>{});
                    transform_pair(std::integral_constant<
                        int, sample_offset + 8>{});
                } else if constexpr (early_native_lookahead >= 2) {
                    transform_pair(std::integral_constant<int, 4>{});
                    if constexpr (early_native_lookahead >= 3) {
                        transform_pair(std::integral_constant<
                            int, sample_offset + 8>{});
                    }
                    if constexpr (early_native_lookahead >= 4) {
                        transform_pair(std::integral_constant<int, 12>{});
                    }
                }
            }
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE == 17 ||
                (C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 19 &&
                 !early_mode23_native)) {
                transform_pair(
                    std::integral_constant<int, sample_offset>{});
                if constexpr (sample_offset != 0) {
                    transform_pair(std::integral_constant<int, 0>{});
                }
                if constexpr (sample_offset != 1) {
                    transform_pair(std::integral_constant<int, 1>{});
                }
                if constexpr (sample_offset != 2) {
                    transform_pair(std::integral_constant<int, 2>{});
                }
                if constexpr (sample_offset != 3) {
                    transform_pair(std::integral_constant<int, 3>{});
                }
            } else if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE != 18 &&
                !early_mode23_native) {
                transform_pair(std::integral_constant<int, 0>{});
                transform_pair(std::integral_constant<int, 1>{});
                transform_pair(std::integral_constant<int, 2>{});
                transform_pair(std::integral_constant<int, 3>{});
            } else {
                if constexpr (sample_offset != 0) {
                    transform_pair(std::integral_constant<int, 0>{});
                }
                if constexpr (sample_offset != 1) {
                    transform_pair(std::integral_constant<int, 1>{});
                }
                if constexpr (sample_offset != 2) {
                    transform_pair(std::integral_constant<int, 2>{});
                }
                if constexpr (sample_offset != 3) {
                    transform_pair(std::integral_constant<int, 3>{});
                }
            }
            const float2 sample0_raw =
                (&scores.v0)[sample_offset];
            float2 sample0;
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 12) {
                sample0 = sample0_raw;
            } else {
                sample0 = {
                    fmaxf(sample0_raw.x, 0.0f),
                    fmaxf(sample0_raw.y, 0.0f)};
            }
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE == 10) {
                interleaved_sample0_sum =
                    sample0.x + sample0.y;
            } else if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE == 11) {
                interleaved_sampled_sum =
                    (sample0.x + sample0.y) * 16.0f;
            } else if constexpr (
                C::HAO_DIRECT_MX_PWL_FOUR_SAMPLE_DENOM) {
                interleaved_sample0_sum =
                    sample0.x + sample0.y;
            }
            if constexpr (C::HAO_DIRECT_MX_FULL_APPROX_DENOM) {
                full_approx_group0 = denom_sum_group(
                    scores.v0, scores.v1, scores.v2, scores.v3);
            }
            if constexpr (!RebaseInterleavedScale) {
                pack_word(
                    scores.v0, scores.v1, scores.v2, scores.v3,
                    words[0]);
                pipeline_local_denom_word(
                    std::integral_constant<int, 0>{});
            }
            if constexpr (InterleaveExactMax) {
                const auto &s = *interleaved_max_scores;
                if constexpr (C::HAO_DIRECT_MX_MAX3_WIDE_REDUCE) {
                    interleaved_p3 = hao_direct_max3_f32(
                        s.v4.x, s.v4.y, s.v5.x);
                    interleaved_p4 = hao_direct_max3_f32(
                        s.v5.y, s.v6.x, s.v6.y);
                    interleaved_p5 = hao_direct_max3_f32(
                        s.v7.x, s.v7.y, s.v8.x);
                } else {
                    interleaved_p0 = hao_direct_max3_f32(
                        interleaved_p0, s.v4.x, s.v4.y);
                    interleaved_p1 = hao_direct_max3_f32(
                        interleaved_p1, s.v5.x, s.v5.y);
                    interleaved_p2 = hao_direct_max3_f32(
                        interleaved_p2, s.v6.x, s.v6.y);
                    interleaved_p3 = hao_direct_max3_f32(
                        interleaved_p3, s.v7.x, s.v7.y);
                }
            }
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE != 18 &&
                (!early_mode23_native || early_native_lookahead < 2)) {
                transform_pair(std::integral_constant<int, 4>{});
            }
            transform_pair(std::integral_constant<int, 5>{});
            transform_pair(std::integral_constant<int, 6>{});
            transform_pair(std::integral_constant<int, 7>{});
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE == 10 ||
                C::HAO_DIRECT_MX_PWL_FOUR_SAMPLE_DENOM) {
                const float2 sample4_raw =
                    (&scores.v0)[sample_offset + 4];
                interleaved_sample4_sum =
                    fmaxf(sample4_raw.x, 0.0f) +
                    fmaxf(sample4_raw.y, 0.0f);
            }
            if constexpr (C::HAO_DIRECT_MX_FULL_APPROX_DENOM) {
                full_approx_group1 = denom_sum_group(
                    scores.v4, scores.v5, scores.v6, scores.v7);
            }
            if constexpr (!RebaseInterleavedScale) {
                pack_word(
                    scores.v4, scores.v5, scores.v6, scores.v7,
                    words[1]);
                if constexpr (ProgressiveQ3Reuse) {
                    upstream_load_score_quarter_half_x16<3, 0, C, false>(
                        scores,
                        progressive_score_row_base,
                        progressive_key_tile,
                        progressive_query_tile);
                }
                pipeline_local_denom_word(
                    std::integral_constant<int, 1>{});
            }
            if constexpr (InterleaveExactMax) {
                const auto &s = *interleaved_max_scores;
                if constexpr (C::HAO_DIRECT_MX_MAX3_WIDE_REDUCE) {
                    interleaved_p6 = hao_direct_max3_f32(
                        s.v8.y, s.v9.x, s.v9.y);
                    interleaved_p7 = hao_direct_max3_f32(
                        s.v10.x, s.v10.y, s.v11.x);
                    interleaved_p8 = hao_direct_max3_f32(
                        s.v11.y, s.v12.x, s.v12.y);
                } else {
                    interleaved_p0 = hao_direct_max3_f32(
                        interleaved_p0, s.v8.x, s.v8.y);
                    interleaved_p1 = hao_direct_max3_f32(
                        interleaved_p1, s.v9.x, s.v9.y);
                    interleaved_p2 = hao_direct_max3_f32(
                        interleaved_p2, s.v10.x, s.v10.y);
                    interleaved_p3 = hao_direct_max3_f32(
                        interleaved_p3, s.v11.x, s.v11.y);
                }
            }
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE == 17 ||
                (C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 19 &&
                 !early_mode23_native)) {
                transform_pair(std::integral_constant<
                    int, sample_offset + 8>{});
                if constexpr (sample_offset != 0) {
                    transform_pair(std::integral_constant<int, 8>{});
                }
                if constexpr (sample_offset != 1) {
                    transform_pair(std::integral_constant<int, 9>{});
                }
                if constexpr (sample_offset != 2) {
                    transform_pair(std::integral_constant<int, 10>{});
                }
                if constexpr (sample_offset != 3) {
                    transform_pair(std::integral_constant<int, 11>{});
                }
            } else if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE != 18 &&
                !early_mode23_native) {
                transform_pair(std::integral_constant<int, 8>{});
                transform_pair(std::integral_constant<int, 9>{});
                transform_pair(std::integral_constant<int, 10>{});
                transform_pair(std::integral_constant<int, 11>{});
            } else {
                if constexpr (
                    early_mode23_native && early_native_lookahead < 3) {
                    transform_pair(std::integral_constant<
                        int, sample_offset + 8>{});
                }
                if constexpr (sample_offset != 0) {
                    transform_pair(std::integral_constant<int, 8>{});
                }
                if constexpr (sample_offset != 1) {
                    transform_pair(std::integral_constant<int, 9>{});
                }
                if constexpr (sample_offset != 2) {
                    transform_pair(std::integral_constant<int, 10>{});
                }
                if constexpr (sample_offset != 3) {
                    transform_pair(std::integral_constant<int, 11>{});
                }
            }
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE != 11) {
                const float2 sample8_raw =
                    (&scores.v0)[sample_offset + 8];
                float2 sample8;
                if constexpr (
                    C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 12) {
                    sample8 = sample8_raw;
                } else {
                    sample8 = {
                        fmaxf(sample8_raw.x, 0.0f),
                        fmaxf(sample8_raw.y, 0.0f)};
                }
                if constexpr (
                    C::HAO_DIRECT_MX_PWL_EXP2_MODE == 10) {
                    interleaved_sample8_sum =
                        sample8.x + sample8.y;
                } else if constexpr (
                    C::HAO_DIRECT_MX_PWL_FOUR_SAMPLE_DENOM) {
                    interleaved_sample8_sum =
                        sample8.x + sample8.y;
                } else {
                    const float2 sample =
                        __fadd2_rn(sample0, sample8);
                    interleaved_sampled_sum =
                        (sample.x + sample.y) * 8.0f;
                }
            }
            if constexpr (C::HAO_DIRECT_MX_FULL_APPROX_DENOM) {
                full_approx_group2 = denom_sum_group(
                    scores.v8, scores.v9, scores.v10, scores.v11);
            }
            if constexpr (!RebaseInterleavedScale) {
                pack_word(
                    scores.v8, scores.v9, scores.v10, scores.v11,
                    words[2]);
                pipeline_local_denom_word(
                    std::integral_constant<int, 2>{});
            }
            if constexpr (InterleaveExactMax) {
                const auto &s = *interleaved_max_scores;
                if constexpr (C::HAO_DIRECT_MX_MAX3_WIDE_REDUCE) {
                    interleaved_p9 = hao_direct_max3_f32(
                        s.v13.x, s.v13.y, s.v14.x);
                    interleaved_p10 = hao_direct_max3_f32(
                        s.v14.y, s.v15.x, s.v15.y);
                    interleaved_p0 = hao_direct_max3_f32(
                        interleaved_p0,
                        interleaved_p1,
                        interleaved_p2);
                    interleaved_p3 = hao_direct_max3_f32(
                        interleaved_p3,
                        interleaved_p4,
                        interleaved_p5);
                    interleaved_p6 = hao_direct_max3_f32(
                        interleaved_p6,
                        interleaved_p7,
                        interleaved_p8);
                    interleaved_p0 = hao_direct_max3_f32(
                        interleaved_p0,
                        interleaved_p3,
                        interleaved_p6);
                    *interleaved_max_out = hao_direct_max3_f32(
                        interleaved_p0,
                        interleaved_p9,
                        interleaved_p10);
                } else {
                    interleaved_p0 = hao_direct_max3_f32(
                        interleaved_p0, s.v12.x, s.v12.y);
                    interleaved_p1 = hao_direct_max3_f32(
                        interleaved_p1, s.v13.x, s.v13.y);
                    interleaved_p2 = hao_direct_max3_f32(
                        interleaved_p2, s.v14.x, s.v14.y);
                    interleaved_p3 = hao_direct_max3_f32(
                        interleaved_p3, s.v15.x, s.v15.y);
                    interleaved_p0 = hao_direct_max3_f32(
                        interleaved_p0,
                        interleaved_p1,
                        interleaved_p2);
                    *interleaved_max_out = hao_direct_max3_f32(
                        *interleaved_max_out,
                        interleaved_p0,
                        interleaved_p3);
                }
            }
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE != 18 &&
                (!early_mode23_native || early_native_lookahead < 4)) {
                transform_pair(std::integral_constant<int, 12>{});
            }
            transform_pair(std::integral_constant<int, 13>{});
            transform_pair(std::integral_constant<int, 14>{});
            transform_pair(std::integral_constant<int, 15>{});
            if constexpr (
                C::HAO_DIRECT_MX_PWL_EXP2_MODE == 10 ||
                C::HAO_DIRECT_MX_PWL_FOUR_SAMPLE_DENOM) {
                const float2 sample12_raw =
                    (&scores.v0)[sample_offset + 12];
                const float interleaved_sample12_sum =
                    fmaxf(sample12_raw.x, 0.0f) +
                    fmaxf(sample12_raw.y, 0.0f);
                interleaved_sampled_sum =
                    ((interleaved_sample0_sum +
                      interleaved_sample4_sum) +
                     (interleaved_sample8_sum +
                      interleaved_sample12_sum)) * 4.0f;
            }
            if constexpr (C::HAO_DIRECT_MX_FULL_APPROX_DENOM) {
                full_approx_group3 = denom_sum_group(
                    scores.v12, scores.v13, scores.v14, scores.v15);
            }
            if constexpr (!RebaseInterleavedScale) {
                pack_word(
                    scores.v12, scores.v13, scores.v14, scores.v15,
                    words[3]);
                if constexpr (ProgressiveQ3Reuse) {
                    upstream_load_score_quarter_half_x16<3, 1, C, false>(
                        scores,
                        progressive_score_row_base,
                        progressive_key_tile,
                        progressive_query_tile);
                }
                pipeline_local_denom_word(
                    std::integral_constant<int, 3>{});
            }

            if constexpr (C::HAO_DIRECT_MX_FULL_APPROX_DENOM) {
                const float2 half0_raw = __fadd2_rn(
                    full_approx_group0, full_approx_group1);
                const float2 half1_raw = __fadd2_rn(
                    full_approx_group2, full_approx_group3);
                const float2 half0 =
                    C::HAO_DIRECT_MX_FULL_APPROX_DENOM_MODE == 3
                        ? float2{
                              fmaxf(half0_raw.x, 0.0f),
                              fmaxf(half0_raw.y, 0.0f)}
                        : half0_raw;
                const float2 half1 =
                    C::HAO_DIRECT_MX_FULL_APPROX_DENOM_MODE == 3
                        ? float2{
                              fmaxf(half1_raw.x, 0.0f),
                              fmaxf(half1_raw.y, 0.0f)}
                        : half1_raw;
                const float2 total = __fadd2_rn(half0, half1);
                const float raw_sum = total.x + total.y;
                full_approx_sum =
                    C::HAO_DIRECT_MX_FULL_APPROX_DENOM_MODE == 4
                        ? fmaxf(raw_sum, 0.0f)
                        : raw_sum;
            }
        } else if constexpr (C::HAO_DIRECT_P_ILP_PIPELINE) {
            transform_pair(std::integral_constant<int, 0>{});
            transform_pair(std::integral_constant<int, 1>{});
            transform_pair(std::integral_constant<int, 2>{});
            transform_pair(std::integral_constant<int, 3>{});

            transform_pair(std::integral_constant<int, 4>{});
            transform_pair(std::integral_constant<int, 5>{});
            transform_pair(std::integral_constant<int, 6>{});
            transform_pair(std::integral_constant<int, 7>{});

            pack_word(
                scores.v0, scores.v1, scores.v2, scores.v3,
                words[0]);
            pipeline_local_denom_word(
                std::integral_constant<int, 0>{});
            const float2 group0 = sum_group(
                scores.v0, scores.v1, scores.v2, scores.v3);

            transform_pair(std::integral_constant<int, 8>{});
            transform_pair(std::integral_constant<int, 9>{});
            transform_pair(std::integral_constant<int, 10>{});
            transform_pair(std::integral_constant<int, 11>{});

            pack_word(
                scores.v4, scores.v5, scores.v6, scores.v7,
                words[1]);
            pipeline_local_denom_word(
                std::integral_constant<int, 1>{});
            const float2 group1 = sum_group(
                scores.v4, scores.v5, scores.v6, scores.v7);
            const float2 half0 = __fadd2_rn(group0, group1);

            transform_pair(std::integral_constant<int, 12>{});
            transform_pair(std::integral_constant<int, 13>{});
            transform_pair(std::integral_constant<int, 14>{});
            transform_pair(std::integral_constant<int, 15>{});

            pack_word(
                scores.v8, scores.v9, scores.v10, scores.v11,
                words[2]);
            pipeline_local_denom_word(
                std::integral_constant<int, 2>{});
            const float2 group2 = sum_group(
                scores.v8, scores.v9, scores.v10, scores.v11);
            pack_word(
                scores.v12, scores.v13, scores.v14, scores.v15,
                words[3]);
            pipeline_local_denom_word(
                std::integral_constant<int, 3>{});
            const float2 group3 = sum_group(
                scores.v12, scores.v13, scores.v14, scores.v15);
            const float2 half1 = __fadd2_rn(group2, group3);
            const float half_sum0 = half0.x + half0.y;
            const float half_sum1 = half1.x + half1.y;
            ilp_unquantized_sum = half_sum0 + half_sum1;
        } else {
            fp4pv_stage2_static_for<0, 16>(transform_pair);
            pack_word(
                scores.v0, scores.v1, scores.v2, scores.v3,
                words[0]);
            pipeline_local_denom_word(
                std::integral_constant<int, 0>{});
            pack_word(
                scores.v4, scores.v5, scores.v6, scores.v7,
                words[1]);
            pipeline_local_denom_word(
                std::integral_constant<int, 1>{});
            pack_word(
                scores.v8, scores.v9, scores.v10, scores.v11,
                words[2]);
            pipeline_local_denom_word(
                std::integral_constant<int, 2>{});
            pack_word(
                scores.v12, scores.v13, scores.v14, scores.v15,
                words[3]);
            pipeline_local_denom_word(
                std::integral_constant<int, 3>{});
        }

        if constexpr (RebaseInterleavedScale) {
            const float exact_group_max =
                C::HAO_DIRECT_MX_FIXED_ANCHOR_LOG2 != 0
                    ? *interleaved_max_out * scale_log2 -
                          static_cast<float>(
                              C::HAO_DIRECT_MX_FIXED_ANCHOR_LOG2) +
                          sample_bias
                    : PreparedAnchorAffine
                    ? __fmaf_rn(
                          *interleaved_max_out,
                          scale_log2,
                          prepared_quant_bias_base - LOG2_FP4_MAX +
                              sample_bias)
                    : (*interleaved_max_out - row_max) * scale_log2 +
                          sample_bias;
            const uint8_t exact_e8m0 =
                hao_direct_select_mxfp4_e8m0<
                    C, C::HAO_DIRECT_MX_P_EFFECTIVE_MAX>(
                        exact_group_max);
            const int scale_delta =
                static_cast<int>(e8m0) -
                static_cast<int>(exact_e8m0);
            const float rebase_scalar =
                hao_direct_pow2_integer_scalar(scale_delta);
            const float2 rebase = {rebase_scalar, rebase_scalar};
            const float exact_affine_bias_scalar = __fmaf_rn(
                AFFINE_A,
                quant_bias_scalar + static_cast<float>(scale_delta),
                AFFINE_B);
            const float2 exact_affine_bias = {
                exact_affine_bias_scalar, exact_affine_bias_scalar};
            fp4pv_stage2_static_for<0, 16>([&](auto pair_tag) {
                constexpr int Pair = decltype(pair_tag)::value;
                constexpr int sample_offset = Quarter & 3;
                constexpr bool mode23_base_native =
                    Pair == sample_offset ||
                    Pair == sample_offset + 8 ||
                    Pair == 4 || Pair == 12;
                constexpr bool mode23_opposite_native =
                    Pair == ((sample_offset + 2) & 3) ||
                    Pair == 4 + 2 ||
                    Pair == 8 + ((sample_offset + 2) & 3) ||
                    Pair == 12 + 2;
                constexpr bool mode23_third_native =
                    Pair == ((sample_offset + 1) & 3) ||
                    Pair == 4 + 1 ||
                    Pair == 8 + ((sample_offset + 1) & 3) ||
                    Pair == 12 + 1;
                constexpr bool mode23_native =
                    (C::HAO_DIRECT_MX_MODE23_NATIVE_QUARTER_MASK &
                     (1u << Quarter)) != 0 &&
                    (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 4 ||
                     (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 1 &&
                      mode23_base_native) ||
                     (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 2 &&
                      (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY2_QUARTER_MASK &
                       (1u << Quarter)) != 0 &&
                      mode23_opposite_native) ||
                     (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY >= 3 &&
                      (C::HAO_DIRECT_MX_MODE23_NATIVE_DENSITY3_QUARTER_MASK &
                       (1u << Quarter)) != 0 &&
                      mode23_third_native) ||
                     (C::HAO_DIRECT_MX_Q1_SELF_MAX == 4 &&
                      Quarter == 1 &&
                      (Pair == sample_offset || Pair == 4)));
                if constexpr (mode23_native) {
                    (&scores.v0)[Pair] = __fmul2_rn(
                        (&scores.v0)[Pair], rebase);
                } else {
                    const float2 approximation = __ffma2_rn(
                        (&scores.v0)[Pair],
                        affine_raw_scale,
                        exact_affine_bias);
                    if constexpr (C::HAO_DIRECT_MX_PWL_RELU_PACK) {
                        (&scores.v0)[Pair] = approximation;
                    } else {
                        (&scores.v0)[Pair] = {
                            fmaxf(approximation.x, 0.0f),
                            fmaxf(approximation.y, 0.0f)};
                    }
                }
            });
            pack_word(
                scores.v0, scores.v1, scores.v2, scores.v3,
                words[0]);
            pack_word(
                scores.v4, scores.v5, scores.v6, scores.v7,
                words[1]);
            pack_word(
                scores.v8, scores.v9, scores.v10, scores.v11,
                words[2]);
            pack_word(
                scores.v12, scores.v13, scores.v14, scores.v15,
                words[3]);
            if constexpr (!C::HAO_DIRECT_DENOM_CORR_WG) {
                constexpr int sample_offset = Quarter & 3;
                auto positive_pair = [&](int pair) {
                    const float2 value = (&scores.v0)[pair];
                    return float2{
                        fmaxf(value.x, 0.0f),
                        fmaxf(value.y, 0.0f)};
                };
                const float2 sample0 = positive_pair(sample_offset);
                const float2 sample8 = positive_pair(sample_offset + 8);
                if constexpr (
                    C::HAO_DIRECT_MX_PWL_FOUR_SAMPLE_DENOM) {
                    const float2 sample4 = positive_pair(4);
                    const float2 sample12 = positive_pair(12);
                    const float2 sample04 =
                        __fadd2_rn(sample0, sample4);
                    const float2 sample812 =
                        __fadd2_rn(sample8, sample12);
                    const float2 sample =
                        __fadd2_rn(sample04, sample812);
                    interleaved_sampled_sum =
                        (sample.x + sample.y) * 4.0f;
                } else {
                    const float2 sample =
                        __fadd2_rn(sample0, sample8);
                    interleaved_sampled_sum =
                        (sample.x + sample.y) * 8.0f;
                }
            }
            e8m0 = exact_e8m0;
        }

        // With finite QK and nonnegative scaling, the centered score times
        // the decode is below -126 in every lane of an invalid quarter. The
        // clamped working scale gives a log bias below 121. Both native
        // exp2 and the qualified affine map therefore round to positive zero.
        if constexpr (C::HAO_DIRECT_MX_SKIP_ZERO_SCALE_MASK || C::HAO_DIRECT_FINITE_P_SCALE) {
            // The E8M0 scale determines whether this payload contributes.
        } else if constexpr (GroupStores && C::HAO_DIRECT_DENSE_SM103_READER) {
            // Keep the ordinary packed words on their direct path to the P store.
            if (!dense_scale.valid) [[unlikely]] {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    words[i] = 0;
                }
            }
        } else if constexpr (C::HAO_DIRECT_MX_SCALE_SELECT == 0) {
            if (e8m0 == 0) {
                words[0] = 0;
                words[1] = 0;
                words[2] = 0;
                words[3] = 0;
            }
        } else {
            const uint32_t valid_mask =
                0u - static_cast<uint32_t>(DeferredDenseMass ? dense_scale.valid : e8m0 != 0);
            words[0] &= valid_mask;
            words[1] &= valid_mask;
            words[2] &= valid_mask;
            words[3] &= valid_mask;
        }

        if constexpr (C::HAO_DIRECT_FAKE_DENOM_CEILING) {
            scaled_sum = 32.0f;
        } else if constexpr (C::HAO_DIRECT_MX_QUANTIZED_DENOM) {
            int quantized_sum_x2;
            bool sampled_max = false;
            if constexpr (
                C::HAO_DIRECT_MX_DENOM_WORDS == 4 &&
                C::HAO_DIRECT_MX_DENOM_DECODE_MODE == 1) {
                if constexpr (LOCAL_DENOM_PIPELINE != 0) {
                    quantized_sum_x2 =
                        local_qsum_scalar0 + local_qsum_scalar1;
                } else if constexpr (DeferredDenseMass) {
                    quantized_sum_x2 = 0;
                } else {
                    quantized_sum_x2 =
                        hao_direct_qsum_x2_packed_bytes(words);
                }
            } else {
                quantized_sum_x2 = 0;
                if constexpr (
                    C::HAO_DIRECT_MX_DENOM_SAMPLE_LAYOUT == 1) {
                    static_assert(C::HAO_DIRECT_MX_DENOM_WORDS == 1);
                    constexpr int byte_shift = (Quarter & 3) * 8;
                    const uint32_t sampled_pairs =
                        ((words[0] >> byte_shift) & 0xffu) |
                        (((words[1] >> byte_shift) & 0xffu) << 8) |
                        (((words[2] >> byte_shift) & 0xffu) << 16) |
                        (((words[3] >> byte_shift) & 0xffu) << 24);
                    quantized_sum_x2 =
                        fp4pv_stage2_qsum_weights_from_word(
                            sampled_pairs, quantized_sum_x2);
                    if constexpr (C::HAO_DIRECT_MX_DENOM_KNOWN_MAX) {
                        sampled_max =
                            hao_direct_word_contains_e2m1_six(
                                sampled_pairs);
                    }
                } else {
                    constexpr int word0 = Quarter & 3;
                    quantized_sum_x2 =
                        fp4pv_stage2_qsum_weights_from_word(
                            words[word0], quantized_sum_x2);
                    if constexpr (C::HAO_DIRECT_MX_DENOM_KNOWN_MAX) {
                        sampled_max =
                            hao_direct_word_contains_e2m1_six(words[word0]);
                    }
                    if constexpr (C::HAO_DIRECT_MX_DENOM_WORDS >= 2) {
                        constexpr int word1 = (word0 + 2) & 3;
                        quantized_sum_x2 =
                            fp4pv_stage2_qsum_weights_from_word(
                                words[word1], quantized_sum_x2);
                        if constexpr (C::HAO_DIRECT_MX_DENOM_KNOWN_MAX) {
                            sampled_max =
                                sampled_max ||
                                hao_direct_word_contains_e2m1_six(
                                    words[word1]);
                        }
                    }
                    if constexpr (C::HAO_DIRECT_MX_DENOM_WORDS >= 3) {
                        constexpr int word2 = (word0 + 1) & 3;
                        quantized_sum_x2 =
                            fp4pv_stage2_qsum_weights_from_word(
                                words[word2], quantized_sum_x2);
                        if constexpr (C::HAO_DIRECT_MX_DENOM_KNOWN_MAX) {
                            sampled_max =
                                sampled_max ||
                                hao_direct_word_contains_e2m1_six(
                                    words[word2]);
                        }
                    }
                    if constexpr (C::HAO_DIRECT_MX_DENOM_WORDS >= 4) {
                        constexpr int word3 = (word0 + 3) & 3;
                        quantized_sum_x2 =
                            fp4pv_stage2_qsum_weights_from_word(
                                words[word3], quantized_sum_x2);
                    }
                }
            }
            if constexpr (DeferDenomFinalize) {
                scaled_sum = 0.0f;
            } else if constexpr (
                C::HAO_DIRECT_MX_DENOM_KNOWN_MAX &&
                C::HAO_DIRECT_MX_DENOM_WORDS < 4) {
                constexpr float sampled_values =
                    8.0f * static_cast<float>(
                        C::HAO_DIRECT_MX_DENOM_WORDS);
                const float residual_scale =
                    sampled_max
                        ? 31.0f / (sampled_values - 1.0f)
                        : 31.0f / sampled_values;
                const float sampled_residual =
                    static_cast<float>(quantized_sum_x2) -
                    (sampled_max ? 12.0f : 0.0f);
                scaled_sum =
                    e8m0 == 0
                        ? 0.0f
                        : 0.5f * __fmaf_rn(
                              residual_scale,
                              sampled_residual,
                              12.0f);
            } else {
                scaled_sum =
                    static_cast<float>(quantized_sum_x2) *
                    (2.0f / static_cast<float>(
                        C::HAO_DIRECT_MX_DENOM_WORDS));
            }
            if constexpr (DeferDenomFinalize) {
                deferred_quantized_sum_x2 = quantized_sum_x2;
            }
        } else if constexpr (C::HAO_DIRECT_MX_FULL_APPROX_DENOM) {
            scaled_sum = full_approx_sum;
        } else if constexpr (
            C::HAO_DIRECT_MX_PWL_EXP2_MODE == 4) {
            constexpr int sample_offset = Quarter & 1;
            auto positive_sample_pair = [&](auto pair_tag) {
                constexpr int Pair = decltype(pair_tag)::value;
                const float2 value = (&scores.v0)[Pair];
                return float2{
                    fmaxf(value.x, 0.0f),
                    fmaxf(value.y, 0.0f)};
            };
            const float2 sample0 = positive_sample_pair(
                std::integral_constant<int, sample_offset>{});
            const float2 sample2 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 2>{});
            const float2 sample4 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 4>{});
            const float2 sample6 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 6>{});
            const float2 sample8 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 8>{});
            const float2 sample10 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 10>{});
            const float2 sample12 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 12>{});
            const float2 sample14 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 14>{});
            const float2 sample02 = __fadd2_rn(sample0, sample2);
            const float2 sample46 = __fadd2_rn(sample4, sample6);
            const float2 sample810 = __fadd2_rn(sample8, sample10);
            const float2 sample1214 = __fadd2_rn(sample12, sample14);
            const float2 sample06 = __fadd2_rn(sample02, sample46);
            const float2 sample814 = __fadd2_rn(sample810, sample1214);
            const float2 sample =
                __fadd2_rn(sample06, sample814);
            scaled_sum = (sample.x + sample.y) * 2.0f;
        } else if constexpr (
            C::HAO_DIRECT_MX_PWL_EXP2_MODE == 5 ||
            C::HAO_DIRECT_MX_PWL_EXP2_MODE == 7) {
            constexpr int sample_offset = Quarter & 3;
            auto positive_sample_pair = [&](auto pair_tag) {
                constexpr int Pair = decltype(pair_tag)::value;
                const float2 value = (&scores.v0)[Pair];
                return float2{
                    fmaxf(value.x, 0.0f),
                    fmaxf(value.y, 0.0f)};
            };
            const float2 sample0 = positive_sample_pair(
                std::integral_constant<int, sample_offset>{});
            const float2 sample4 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 4>{});
            const float2 sample8 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 8>{});
            const float2 sample12 = positive_sample_pair(
                std::integral_constant<int, sample_offset + 12>{});
            const float2 sample04 = __fadd2_rn(sample0, sample4);
            const float2 sample812 = __fadd2_rn(sample8, sample12);
            const float2 sample = __fadd2_rn(sample04, sample812);
            scaled_sum = (sample.x + sample.y) * 4.0f;
        } else if constexpr (
            C::HAO_DIRECT_MX_PWL_EXP2_MODE >= 8) {
            scaled_sum = interleaved_sampled_sum;
        } else if constexpr (
            C::HAO_DIRECT_MX_PWL_EXP2_MODE == 6) {
            constexpr int sample_word = Quarter & 3;
            const int sample_sum_x2 =
                fp4pv_stage2_qsum_weights_from_word(
                    words[sample_word], 0);
            scaled_sum =
                static_cast<float>(sample_sum_x2) * 2.0f;
        } else if constexpr (C::HAO_DIRECT_P_ILP_PIPELINE) {
            scaled_sum = ilp_unquantized_sum;
        } else if constexpr (
            C::HAO_DIRECT_MX_DENOM_SAMPLE_STRIDE == 2) {
            constexpr int sample_offset = Quarter & 1;
            const float2 sample02 =
                __fadd2_rn(
                    (&scores.v0)[sample_offset],
                    (&scores.v0)[sample_offset + 2]);
            const float2 sample46 =
                __fadd2_rn(
                    (&scores.v0)[sample_offset + 4],
                    (&scores.v0)[sample_offset + 6]);
            const float2 sample810 =
                __fadd2_rn(
                    (&scores.v0)[sample_offset + 8],
                    (&scores.v0)[sample_offset + 10]);
            const float2 sample1214 =
                __fadd2_rn(
                    (&scores.v0)[sample_offset + 12],
                    (&scores.v0)[sample_offset + 14]);
            const float2 sample06 =
                __fadd2_rn(sample02, sample46);
            const float2 sample814 =
                __fadd2_rn(sample810, sample1214);
            const float2 sample =
                __fadd2_rn(sample06, sample814);
            scaled_sum = (sample.x + sample.y) * 2.0f;
        } else if constexpr (
            C::HAO_DIRECT_MX_DENOM_SAMPLE_STRIDE == 4) {
            const float2 sample04 =
                __fadd2_rn(scores.v0, scores.v4);
            const float2 sample812 =
                __fadd2_rn(scores.v8, scores.v12);
            const float2 sample =
                __fadd2_rn(sample04, sample812);
            scaled_sum = (sample.x + sample.y) * 4.0f;
        } else {
            scaled_sum =
                hao_direct_sum8_pairs(
                    scores.v0, scores.v1, scores.v2, scores.v3,
                    scores.v4, scores.v5, scores.v6, scores.v7) +
                hao_direct_sum8_pairs(
                    scores.v8, scores.v9, scores.v10, scores.v11,
                    scores.v12, scores.v13, scores.v14, scores.v15);
        }
    }

    const int row =
        reader_warp * 32 + warp::laneid();
    std::conditional_t<DeferredDenseMass, int, uint8_t> stored_e8m0 = e8m0;
    if constexpr (DeferredDenseMass) {
        stored_e8m0 = dense_scale.stored;
    } else if constexpr (C::HAO_DIRECT_MX_STORED_SCALE_SHIFT_LOG2 != 0) {
        constexpr int SHIFT =
            C::HAO_DIRECT_MX_STORED_SCALE_SHIFT_LOG2;
        stored_e8m0 = e8m0 > SHIFT
            ? static_cast<uint8_t>(e8m0 - SHIFT)
            : uint8_t{1};
    }
    if constexpr (CaptureScaleByte) {
        *stored_e8m0_out = stored_e8m0;
    } else if constexpr (C::HAO_DIRECT_MX_DIRECT_SCALE_SCRATCH) {
        hao_direct_store_mxfp4_scale_byte_linear(
            p_scale, row, Quarter, stored_e8m0);
    } else if constexpr (!GroupStores || C::HAO_DIRECT_ANCHORED_TMEM_P) {
        fp4pv_store_mxfp4_scale_byte_swizzled(
            p_scale, row, Quarter, stored_e8m0);
    }
    if constexpr (CapturePackedWords) {
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            packed_output[word] = words[word];
        }
    }
    if constexpr (!GroupStores) {
        hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
            p, reader_warp, words[0], words[1], words[2], words[3]);
    }
    const float group_scale =
        __uint_as_float(static_cast<uint32_t>(stored_e8m0) << 23);
    if constexpr (DeferredDenseMass) {
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            packed_output->words[word] = words[word];
        }
        packed_output->scale_code = stored_e8m0;
        return 0.0f;
    }
    if constexpr (C::HAO_DIRECT_MX_DUAL_LSE_DENOM) {
        // The output keeps using the represented E2M1 payload sum below.
        // Saved LSE instead accumulates the positive pre-quantization
        // approximation on the identical E8M0 scale.  In the stable policy,
        // double the approximation so the common carrier finalizer's /12
        // exactly reproduces the ordinary full-approx /6 normalization.
        if constexpr (C::HAO_DIRECT_MX_STABLE_LSE_LOGSUM) {
            hao_direct_accumulate_mxfp4_scaled_mass_log_domain(
                __fmul_rn(full_approx_sum, 2.0f),
                static_cast<int>(stored_e8m0),
                *lse_max_e8m0_out,
                *lse_scaled_mass_out);
        } else {
            const float normalized_lse_sum =
                __fmul_rn(full_approx_sum, 1.0f / 6.0f);
            *lse_sum_out += __fmul_rn(group_scale, normalized_lse_sum);
        }
    }
    if constexpr (DeferDenomFinalize) {
        *deferred_denom_carrier_out =
            (static_cast<uint32_t>(deferred_quantized_sum_x2) << 8) |
            static_cast<uint32_t>(stored_e8m0);
        return 0.0f;
    }
    if constexpr (C::HAO_DIRECT_DENOM_CORR_WG) {
        // Exact represented-sum correction owns normalization. The softmax
        // reader only needs to publish P and its scale in this mode.
        return 0.0f;
    }
    if constexpr (C::HAO_DIRECT_FAKE_DENOM_CEILING) {
        return 32.0f;
    }
    if constexpr (C::HAO_DIRECT_MX_SCALE_SELECT == 0 &&
                  !C::HAO_DIRECT_MX_DIRECT_LOG_CODE) {
        if (e8m0 == 0) {
            return 0.0f;
        }
    }
    // Keep the E8M0 scale normal until the represented payload sum has
    // supplied the E2M1 factor.  At the minimum normal E8M0 code,
    // pre-dividing the scale by six flushes a valid winning block to zero.
    const float normalized_sum = __fmul_rn(scaled_sum, 1.0f / 6.0f);
    return __fmul_rn(group_scale, normalized_sum);
}

template <typename C>
__device__ __forceinline__ void
hao_direct_pack_mxfp4_local_log_codes(
    score_quarter_regs &scores,
    float scale_log2,
    float local_max,
    uint32_t (&words)[4]
) {
    constexpr float LOG2_FP4_MAX = 2.584962500721156f;
    const float2 score_scale = {scale_log2, scale_log2};
    const float2 quant_bias = {
        -local_max * scale_log2 + LOG2_FP4_MAX,
        -local_max * scale_log2 + LOG2_FP4_MAX};
    words[0] = 0;
    words[1] = 0;
    words[2] = 0;
    words[3] = 0;
    hao_direct_pack_mxfp4_log_codes<C>(
        scores,
        score_scale,
        quant_bias,
        words);
}

template <int Quarter, typename C, typename P>
__device__ __forceinline__ int
hao_direct_store_mxfp4_local_log_quarter(
    P &p,
    int reader_warp,
    score_quarter_regs &scores,
    float scale_log2,
    float local_max
) {
    uint32_t words[4];
    hao_direct_pack_mxfp4_local_log_codes<C>(
        scores, scale_log2, local_max, words);
    hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
        p,
        reader_warp,
        words[0],
        words[1],
        words[2],
        words[3]);
    int quantized_sum_x2 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        quantized_sum_x2 =
            fp4pv_stage2_qsum_weights_from_word(
                words[i], quantized_sum_x2);
    }
    return quantized_sum_x2;
}

template <int Quarter, typename C, typename P>
__device__ __forceinline__ float
hao_direct_store_mxfp4_local_native_quarter(
    P &p,
    int reader_warp,
    score_quarter_regs &scores,
    float scale_log2,
    float local_max,
    int &absolute_e8m0
) {
    constexpr float LOG2_FP4_MAX = 2.584962500721156f;
    const uint8_t e8m0 =
        hao_direct_select_mxfp4_e8m0<C>(
            local_max * scale_log2);
    absolute_e8m0 = static_cast<int>(e8m0);
    int working_e8m0 = absolute_e8m0;
    asm(
        "max.s32 %0, %0, 1;"
        : "+r"(working_e8m0));
    const int scale_exponent = working_e8m0 - 127;
    const float2 score_scale = {scale_log2, scale_log2};
    const float2 quant_bias = {
        LOG2_FP4_MAX - static_cast<float>(scale_exponent),
        LOG2_FP4_MAX - static_cast<float>(scale_exponent)};

    fp4pv_stage2_static_for<0, 16>([&](auto pair_tag) {
        constexpr int Pair = decltype(pair_tag)::value;
        constexpr uint32_t ex2_emu_mask =
            Quarter >= 1 && Quarter < 3
                ? C::ONLINE_STAGE2_EX2_EMU_MASK
                : 0;
        const float2 local_log = __ffma2_rn(
            (&scores.v0)[Pair],
            score_scale,
            quant_bias);
        (&scores.v0)[Pair] = fp4pv_stage2_exp2_pair<
            16,
            ex2_emu_mask,
            Quarter * 16 + Pair>(local_log);
    });

    const float local_scaled_sum =
        hao_direct_sum8_pairs(
            scores.v0, scores.v1, scores.v2, scores.v3,
            scores.v4, scores.v5, scores.v6, scores.v7) +
        hao_direct_sum8_pairs(
            scores.v8, scores.v9, scores.v10, scores.v11,
            scores.v12, scores.v13, scores.v14, scores.v15);
    uint32_t words[4];
    fp4pv_packed_float_to_e2m1(
        scores.v0.x, scores.v0.y,
        scores.v1.x, scores.v1.y,
        scores.v2.x, scores.v2.y,
        scores.v3.x, scores.v3.y,
        words[0]);
    fp4pv_packed_float_to_e2m1(
        scores.v4.x, scores.v4.y,
        scores.v5.x, scores.v5.y,
        scores.v6.x, scores.v6.y,
        scores.v7.x, scores.v7.y,
        words[1]);
    fp4pv_packed_float_to_e2m1(
        scores.v8.x, scores.v8.y,
        scores.v9.x, scores.v9.y,
        scores.v10.x, scores.v10.y,
        scores.v11.x, scores.v11.y,
        words[2]);
    fp4pv_packed_float_to_e2m1(
        scores.v12.x, scores.v12.y,
        scores.v13.x, scores.v13.y,
        scores.v14.x, scores.v14.y,
        scores.v15.x, scores.v15.y,
        words[3]);
    const uint32_t valid_mask =
        0u - static_cast<uint32_t>(e8m0 != 0);
    words[0] &= valid_mask;
    words[1] &= valid_mask;
    words[2] &= valid_mask;
    words[3] &= valid_mask;
    hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
        p,
        reader_warp,
        words[0],
        words[1],
        words[2],
        words[3]);
    return e8m0 != 0 ? local_scaled_sum : 0.0f;
}

template <int Quarter, typename C, typename PScale>
__device__ __forceinline__ float
hao_direct_store_mxfp4_scale_and_quantized_sum(
    PScale &p_scale,
    int reader_warp,
    float local_max,
    float row_max,
    float scale_log2,
    int quantized_sum_x2
) {
    const float log2_group_amplitude =
        (local_max - row_max) * scale_log2;
    const uint8_t e8m0 =
        hao_direct_select_mxfp4_e8m0<C>(
            log2_group_amplitude);
    const int row =
        reader_warp * 32 + warp::laneid();
    fp4pv_store_mxfp4_scale_byte_swizzled(
        p_scale, row, Quarter, e8m0);
    const float group_amplitude =
        __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
    return group_amplitude *
        static_cast<float>(quantized_sum_x2) *
        (1.0f / 12.0f);
}

template <int Quarter, typename C, typename PScale>
__device__ __forceinline__ float
hao_direct_store_mxfp4_scale_and_local_sum(
    PScale &p_scale,
    int reader_warp,
    int absolute_e8m0,
    int row_anchor_log2,
    float local_scaled_sum
) {
    int relative_e8m0 = absolute_e8m0 - row_anchor_log2;
    asm(
        "{\n\t"
        ".reg .pred valid;\n\t"
        "setp.ne.s32 valid, %1, 0;\n\t"
        "max.s32 %0, %0, 0;\n\t"
        "min.s32 %0, %0, 254;\n\t"
        "selp.s32 %0, %0, 0, valid;\n\t"
        "}\n"
        : "+r"(relative_e8m0)
        : "r"(absolute_e8m0));
    const uint8_t e8m0 =
        static_cast<uint8_t>(relative_e8m0);
    const int row =
        reader_warp * 32 + warp::laneid();
    fp4pv_store_mxfp4_scale_byte_swizzled(
        p_scale, row, Quarter, e8m0);
    const float group_amplitude =
        __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
    return group_amplitude * local_scaled_sum * (1.0f / 6.0f);
}

template <
    int Quarter,
    typename C,
    bool ForceAffine = false,
    bool CapturePackedWords = false,
    bool PreparedAnchorAffine = false,
    bool CaptureScaleByte = false,
    bool InterleaveExactMax = false,
    bool RebaseInterleavedScale = false,
    bool ProgressiveQ3Reuse = false,
    bool DeferDenomFinalize = false,
    typename P,
    typename PScale>
__device__ __forceinline__ float
hao_direct_transform_pack_mxfp4_quarter(
    P &p,
    PScale &p_scale,
    int reader_warp,
    score_quarter_regs &scores,
    float row_max,
    float scale_log2,
    float raw_group_max,
    uint32_t *packed_words_out = nullptr,
    float prepared_quant_bias_base = 0.0f,
    float prepared_affine_scale = 0.0f,
    uint8_t *stored_e8m0_out = nullptr,
    uint8_t *pair_e8m0_io = nullptr,
    bool reuse_pair_scale_runtime = true,
    const score_quarter_regs *interleaved_max_scores = nullptr,
    float *interleaved_max_out = nullptr,
    uint32_t progressive_score_row_base = 0,
    int progressive_key_tile = 0,
    int progressive_query_tile = 0,
    uint32_t *deferred_denom_carrier_out = nullptr,
    float *lse_sum_out = nullptr,
    int *lse_max_e8m0_out = nullptr,
    float *lse_scaled_mass_out = nullptr
) {
    static_assert(
        sizeof(score_quarter_regs) == 16 * sizeof(float2));
    if constexpr (C::HAO_DIRECT_MX_LOG2_QUANT) {
        return hao_direct_transform_pack_mxfp4_quarter_log2<
            Quarter,
            C,
            ForceAffine,
            CapturePackedWords,
            PreparedAnchorAffine,
            CaptureScaleByte,
            InterleaveExactMax,
            RebaseInterleavedScale,
            ProgressiveQ3Reuse,
            DeferDenomFinalize>(
                p,
                p_scale,
                reader_warp,
                scores,
                row_max,
                scale_log2,
                raw_group_max,
                packed_words_out,
                prepared_quant_bias_base,
                prepared_affine_scale,
                stored_e8m0_out,
                pair_e8m0_io,
                reuse_pair_scale_runtime,
                interleaved_max_scores,
                interleaved_max_out,
                progressive_score_row_base,
                progressive_key_tile,
                progressive_query_tile,
                deferred_denom_carrier_out,
                lse_sum_out,
                lse_max_e8m0_out,
                lse_scaled_mass_out);
    }

    scores.v0 = hao_direct_exp2_nvfp4_pair<Quarter, 0, C>(
        scores.v0, row_max, scale_log2);
    scores.v1 = hao_direct_exp2_nvfp4_pair<Quarter, 1, C>(
        scores.v1, row_max, scale_log2);
    scores.v2 = hao_direct_exp2_nvfp4_pair<Quarter, 2, C>(
        scores.v2, row_max, scale_log2);
    scores.v3 = hao_direct_exp2_nvfp4_pair<Quarter, 3, C>(
        scores.v3, row_max, scale_log2);
    scores.v4 = hao_direct_exp2_nvfp4_pair<Quarter, 4, C>(
        scores.v4, row_max, scale_log2);
    scores.v5 = hao_direct_exp2_nvfp4_pair<Quarter, 5, C>(
        scores.v5, row_max, scale_log2);
    scores.v6 = hao_direct_exp2_nvfp4_pair<Quarter, 6, C>(
        scores.v6, row_max, scale_log2);
    scores.v7 = hao_direct_exp2_nvfp4_pair<Quarter, 7, C>(
        scores.v7, row_max, scale_log2);
    scores.v8 = hao_direct_exp2_nvfp4_pair<Quarter, 8, C>(
        scores.v8, row_max, scale_log2);
    scores.v9 = hao_direct_exp2_nvfp4_pair<Quarter, 9, C>(
        scores.v9, row_max, scale_log2);
    scores.v10 = hao_direct_exp2_nvfp4_pair<Quarter, 10, C>(
        scores.v10, row_max, scale_log2);
    scores.v11 = hao_direct_exp2_nvfp4_pair<Quarter, 11, C>(
        scores.v11, row_max, scale_log2);
    scores.v12 = hao_direct_exp2_nvfp4_pair<Quarter, 12, C>(
        scores.v12, row_max, scale_log2);
    scores.v13 = hao_direct_exp2_nvfp4_pair<Quarter, 13, C>(
        scores.v13, row_max, scale_log2);
    scores.v14 = hao_direct_exp2_nvfp4_pair<Quarter, 14, C>(
        scores.v14, row_max, scale_log2);
    scores.v15 = hao_direct_exp2_nvfp4_pair<Quarter, 15, C>(
        scores.v15, row_max, scale_log2);

    const float sum =
        hao_direct_sum8_pairs(
            scores.v0, scores.v1, scores.v2, scores.v3,
            scores.v4, scores.v5, scores.v6, scores.v7) +
        hao_direct_sum8_pairs(
            scores.v8, scores.v9, scores.v10, scores.v11,
            scores.v12, scores.v13, scores.v14, scores.v15);
    uint32_t words[4];
    uint8_t e8m0;
    fp4pv_quantize_mxfp4_scores_group_rte(
        &scores.v0, words, e8m0);
    const int row =
        reader_warp * 32 + warp::laneid();
    if constexpr (CaptureScaleByte) {
        *stored_e8m0_out = e8m0;
    } else {
        fp4pv_store_mxfp4_scale_byte_swizzled(
            p_scale, row, Quarter, e8m0);
    }
    if constexpr (CapturePackedWords) {
        #pragma unroll
        for (int word = 0; word < 4; ++word) {
            packed_words_out[word] = words[word];
        }
    }
    hao_direct_store_p_nvfp4_quarter_tmem<Quarter>(
        p,
        reader_warp,
        words[0],
        words[1],
        words[2],
        words[3]);
    return sum;
}

template <
    int Quarter,
    typename C,
    bool ForceAffine = false,
    bool CapturePackedWords = false,
    bool PreparedAnchorAffine = false,
    bool CaptureScaleByte = false,
    bool InterleaveExactMax = false,
    bool RebaseInterleavedScale = false,
    bool ProgressiveQ3Reuse = false,
    bool DeferDenomFinalize = false,
    typename P,
    typename PScale>
__device__ __forceinline__ float
hao_direct_transform_pack_fp4_quarter(
    P &p,
    PScale &p_scale,
    int reader_warp,
    score_quarter_regs &scores,
    float row_max,
    float scale_log2,
    float raw_group_max,
    uint32_t *packed_words_out = nullptr,
    float prepared_quant_bias_base = 0.0f,
    float prepared_affine_scale = 0.0f,
    uint8_t *stored_e8m0_out = nullptr,
    uint8_t *pair_e8m0_io = nullptr,
    bool reuse_pair_scale_runtime = true,
    const score_quarter_regs *interleaved_max_scores = nullptr,
    float *interleaved_max_out = nullptr,
    uint32_t progressive_score_row_base = 0,
    int progressive_key_tile = 0,
    int progressive_query_tile = 0,
    uint32_t *deferred_denom_carrier_out = nullptr,
    float *lse_sum_out = nullptr,
    int *lse_max_e8m0_out = nullptr,
    float *lse_scaled_mass_out = nullptr
) {
    static_assert(
        !CapturePackedWords || C::HAO_DIRECT_MXFP4_PV);
    static_assert(
        !PreparedAnchorAffine || C::HAO_DIRECT_MXFP4_PV);
    static_assert(
        !CaptureScaleByte || C::HAO_DIRECT_MXFP4_PV);
    static_assert(
        !InterleaveExactMax || C::HAO_DIRECT_MXFP4_PV);
    static_assert(
        !RebaseInterleavedScale || C::HAO_DIRECT_MXFP4_PV);
    static_assert(
        !ProgressiveQ3Reuse || C::HAO_DIRECT_MXFP4_PV);
    static_assert(
        !DeferDenomFinalize || C::HAO_DIRECT_MXFP4_PV);
    if constexpr (C::HAO_DIRECT_ROWMAX_PACK_CEILING) {
        return hao_direct_pack_raw_score_quarter<Quarter, C>(
            p,
            p_scale,
            reader_warp,
            scores);
    }
    if constexpr (C::HAO_DIRECT_NVFP4_PV) {
        return hao_direct_transform_pack_nvfp4_quarter<
            Quarter, C, ForceAffine>(
                p,
                p_scale,
                reader_warp,
                scores,
                row_max,
                scale_log2,
                raw_group_max);
    } else {
        return hao_direct_transform_pack_mxfp4_quarter<
            Quarter,
            C,
            ForceAffine,
            CapturePackedWords,
            PreparedAnchorAffine,
            CaptureScaleByte,
            InterleaveExactMax,
            RebaseInterleavedScale,
            ProgressiveQ3Reuse,
            DeferDenomFinalize>(
                p,
                p_scale,
                reader_warp,
                scores,
                row_max,
                scale_log2,
                raw_group_max,
                packed_words_out,
                prepared_quant_bias_base,
                prepared_affine_scale,
                stored_e8m0_out,
                pair_e8m0_io,
                reuse_pair_scale_runtime,
                interleaved_max_scores,
                interleaved_max_out,
                progressive_score_row_base,
                progressive_key_tile,
                progressive_query_tile,
                deferred_denom_carrier_out,
                lse_sum_out,
                lse_max_e8m0_out,
                lse_scaled_mass_out);
    }
}

__device__ __forceinline__ float
hao_direct_finalize_mxfp4_denom_carrier(uint32_t carrier) {
    const int quantized_sum_x2 = static_cast<int>(carrier >> 8);
    const uint32_t scale_bits = (carrier & 0xffu) << 23;
    const float group_scale = __uint_as_float(scale_bits);
    const float quantized_sum = static_cast<float>(quantized_sum_x2);
    return __fmul_rn(
        group_scale,
        quantized_sum * (1.0f / 12.0f));
}

// A represented MXFP4 quarter contributes
// quantized_sum_x2 * 2^(stored_e8m0 - 127) / 12.  Feed that existing carrier
// into the generic exponent-relative accumulator used by stable saved LSE.
__device__ __forceinline__ void
hao_direct_accumulate_mxfp4_denom_carrier_log_domain(
    uint32_t carrier,
    int &max_e8m0,
    float &scaled_quantized_sum_x2
) {
    const int quantized_sum_x2 = static_cast<int>(carrier >> 8);
    const int e8m0 = static_cast<int>(carrier & 0xffu);
    // E8M0 code zero represents a zero group scale even if a stale payload
    // word happened to leave a nonzero integer sum behind.
    if (quantized_sum_x2 == 0 || e8m0 == 0) {
        return;
    }
    hao_direct_accumulate_mxfp4_scaled_mass_log_domain(
        static_cast<float>(quantized_sum_x2),
        e8m0,
        max_e8m0,
        scaled_quantized_sum_x2);
}

__device__ __forceinline__ float
hao_direct_finalize_mxfp4_denom_carrier_log2(
    int max_e8m0,
    float scaled_quantized_sum_x2
) {
    if (!(scaled_quantized_sum_x2 > 0.0f) ||
        !isfinite(scaled_quantized_sum_x2)) {
        return __uint_as_float(0xff800000u);
    }
    float log2_scaled_sum;
    asm("lg2.approx.ftz.f32 %0, %1;"
        : "=f"(log2_scaled_sum)
        : "f"(scaled_quantized_sum_x2));
    constexpr float LOG2_12 = 3.584962500721156f;
    return log2_scaled_sum +
        static_cast<float>(max_e8m0 - 127) - LOG2_12;
}

template <typename C, typename PScale>
__device__ __forceinline__ void
hao_direct_publish_d4all_p_scale_word(
    const globals_fp4pv_hao_direct<C> &g,
    PScale &p_scale,
    int batch,
    int head,
    int query_tile,
    int key_tile,
    int reader_warp
) {
    static_assert(C::HAO_DIRECT_MX_D4ALL_P_SCALE_PUBLICATION);
    static_assert(
        static_cast<int64_t>(C::BATCH) * C::HEADS * C::SEQ_LEN *
                C::N_TILES <=
            0x7fffffffLL,
        "compact probability-scale output must fit a signed int index");
    if (g.p_scale_output == nullptr) {
        return;
    }
    const int row = reader_warp * 32 + warp::laneid();
    const int query_row = query_tile * C::Mb + row;
    const int offset =
        (((batch * C::HEADS + head) * C::N_TILES + key_tile) *
             C::SEQ_LEN +
         query_row);
    // Preserve the exact four stored bytes (Q0 in bits 0..7 through Q3 in
    // bits 24..31); do not decode or rebias their E8M0 exponents here.
    g.p_scale_output[offset] =
        fp4pv_load_mxfp4_scale_word_swizzled(p_scale, row);
}

template <typename C, bool FiniteScale = false>
__cluster_dims__(C::CLUSTER_SIZE, 1, 1)
__launch_bounds__(
    512,
    TK_HAO_DIRECT_FP4PV_TWO_RESIDENT_D128 ? 2 : 1)
__global__ void kernel_fp4pv_hao_direct_fp4pv(
    const __grid_constant__ globals_fp4pv_hao_direct<C> g) {
    if constexpr (C::HAO_DIRECT_CHECK_DENSE_QK_SCALES) {
        // Both entry points read the preceding same-stream scan. Every CTA
        // agrees on which entry point performs the complete attention pass.
        static_assert(HaoDirectScaleScanBlocks <= C::NUM_THREADS);
        const bool bad = threadIdx.x < HaoDirectScaleScanBlocks && g.dense_qk_scale_flags[threadIdx.x];
        if ((!__syncthreads_or(bad)) != FiniteScale) return;
    }
    static_assert(C::HAO_DIRECT_PIPELINE);
    static_assert(C::NUM_THREADS == 512);
    static_assert(C::NUM_WARPS == 16);
    static_assert(
        C::CLUSTER_SIZE ==
            (C::HAO_DIRECT_SM103_GROUP2 ? 2 : 1));
    static_assert(
        C::Mb == 128 &&
        (C::Nb == 128 ||
         (C::HAO_DIRECT_N96 && C::Nb == 96) ||
         (C::HAO_DIRECT_SM103_N256 &&
          (C::Nb == 192 || C::Nb == 256))));
    static_assert(
        (C::Dqk == 64 || C::Dqk == 128) &&
        C::Dvo == C::Dqk);
    static_assert(
        C::QK_SCALE_CHUNKS == 1 ||
        C::QK_SCALE_CHUNKS == 2);
    static_assert(
        C::KV_STAGES >= 4 &&
        C::KV_STAGES <= (C::Dqk == 64 ? 32 : 13));
    static_assert(C::P_FIRST_CHUNKS == 1);
    static_assert(
        !C::HAO_DIRECT_MX_EARLY_P ||
        C::HAO_DIRECT_MXFP4_PV);
    static_assert(
        !C::HAO_DIRECT_CAUSAL ||
        (C::Mb == 128 && C::Nb == 128 &&
         C::QUERY_STAGES == 2 &&
         C::HAO_DIRECT_NVFP4_QK &&
         !C::HAO_DIRECT_DENOM_CORR_WG &&
         !C::HAO_DIRECT_MX_DUAL_ISSUER &&
         !C::HAO_DIRECT_MX_QK_SCALE_OFFLOAD &&
         !C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY &&
         !C::HAO_DIRECT_SM103_GROUP2 &&
         !C::HAO_DIRECT_SM103_N256 &&
         !C::HAO_DIRECT_N96 &&
         ((C::HAO_DIRECT_MXFP4_PV &&
           C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) ||
          (C::HAO_DIRECT_NVFP4_PV &&
           !C::HAO_DIRECT_CAUSAL_STAGE0_TAIL_SKIP &&
           !C::HAO_DIRECT_CAUSAL_DIAGONAL_MASK))),
        "causal extension requires a supported NV/MX or NV/NV topology");

    if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
    if (threadIdx.x == 0) {
        hao_direct_n96_lifecycle_stamp<C>(g, 59, 1);
        hao_direct_group2_trap<C>(g, 0);
    }
    }
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        if (g.group2_trap_stage == -2) {
            return;
        }
    }

    using G = globals_fp4pv_hao_direct<C>;
    using Score = tt<float, 128, C::Nb>;
    using Output = tt<float, 128, C::Dvo>;
    using DenseP = tt<fp4e2m1_2, 128, C::Nb / 2>;
    using QKScale = full_tt_fp8e4m3<16>;
    using P = std::conditional_t<
        C::HAO_DIRECT_SPARSE_PV,
        hao_direct_sparse_p,
        DenseP>;
    constexpr int S0 = 0;
    constexpr int S1 =
        C::QUERY_STAGES == 1 ||
                C::HAO_DIRECT_SM103_N256_DUAL_QUERY
            ? S0
            : 128;
    constexpr int O0 =
        C::HAO_DIRECT_TWO_RESIDENT_D128
            ? 96
            : (C::HAO_DIRECT_SM103_N256
                   ? C::Nb
                   : (C::HAO_DIRECT_SM103_GROUP2 &&
                       C::QUERY_STAGES == 1
                   ? 128
                   : 256));
    constexpr int O1 =
        C::QUERY_STAGES == 1 ||
                C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
            ? O0
            : O0 + C::Dvo;
    constexpr int P0 =
        C::HAO_DIRECT_D64_DETACHED_P
            ? 384
            : C::HAO_DIRECT_SM103_N192_DEDICATED_P0
            ? 448
            : (C::HAO_DIRECT_TWO_RESIDENT_D128 ? S0 : S0 + 64);
    constexpr int P1 =
        C::HAO_DIRECT_D64_DETACHED_P
            ? (C::HAO_DIRECT_D64_COMPACT_P ? 400 : 448)
            : C::HAO_DIRECT_SM103_N192_DEDICATED_P0
            ? S0 + 64
            : (C::QUERY_STAGES == 1 ||
               C::HAO_DIRECT_SM103_N256_DUAL_QUERY)
            ? P0
            : S1 + 64;
    constexpr int DOUBLE_SCORE_SCALE0 = 384;
    constexpr int DOUBLE_SCORE_SCALE1 = 448;
    constexpr int D64_P2 = 416;
    constexpr int D64_SHARED_V_SCALE = 432;
    constexpr int D64_P_SCALE0 = 448;
    constexpr int D64_P_SCALE1 = 480;
    static_assert(
        (C::HAO_DIRECT_D64_DETACHED_P && P0 == 384) ||
        (C::HAO_DIRECT_SM103_N192_DEDICATED_P0 && P0 == 448) ||
        (C::HAO_DIRECT_TWO_RESIDENT_D128 && P0 == 0) ||
        (!C::HAO_DIRECT_SM103_N192_DEDICATED_P0 &&
         !C::HAO_DIRECT_TWO_RESIDENT_D128 && P0 == 64));
    static_assert(
        (C::HAO_DIRECT_D64_DETACHED_P &&
         P1 == (C::HAO_DIRECT_D64_COMPACT_P ? 400 : 448)) ||
        (C::QUERY_STAGES == 1 && P1 == P0) ||
        (C::HAO_DIRECT_SM103_N192_DEDICATED_P0 && P1 == 64) ||
        (C::HAO_DIRECT_SM103_N256_DUAL_QUERY && P1 == P0) ||
        (C::QUERY_STAGES == 2 && P1 == 192));
    static_assert(
        C::HAO_DIRECT_TWO_RESIDENT_D128 ||
        C::HAO_DIRECT_D64_DETACHED_P || S0 + 48 <= P0);
    static_assert(
        C::HAO_DIRECT_TWO_RESIDENT_D128 ||
        C::HAO_DIRECT_D64_DETACHED_P || S1 + 48 <= P1);
    static_assert(O0 + C::Dvo <= C::TMEM_COLUMNS);
    static_assert(
        !C::HAO_DIRECT_SM103_GROUP2 ||
        ((C::QUERY_STAGES == 1 &&
          O0 == 128 && O0 + C::Dvo == 256) ||
         (C::QUERY_STAGES == 2 &&
          O0 == 256 && O1 + C::Dvo == 512)));
    static_assert(
        !C::HAO_DIRECT_TWO_RESIDENT_D128 ||
        (O0 + C::Dvo == 224 && 224 + 32 == C::TMEM_COLUMNS));
    static_assert(
        !C::HAO_DIRECT_SM103_N256 ||
        (S0 == 0 &&
         (C::HAO_DIRECT_SM103_N192_DEDICATED_P0
              ? P0 == 448
              : P0 == 64) &&
         O0 == C::Nb &&
         O0 + C::Dvo == C::Nb + 128 &&
         ((!C::HAO_DIRECT_SM103_N256_DUAL_QUERY &&
           C::Nb + 128 + 24 <= C::TMEM_COLUMNS) ||
          (C::HAO_DIRECT_SM103_N256_DUAL_QUERY &&
           S1 == S0 &&
           (C::HAO_DIRECT_SM103_N192_DEDICATED_P0
                ? P1 == 64
                : P1 == P0) &&
           O1 == C::Nb + 128 &&
           O1 + C::Dvo <= C::TMEM_COLUMNS))));
    static_assert(
        !C::HAO_DIRECT_SM103_N192_DEDICATED_P0 ||
        (C::Nb == 192 && O1 + C::Dvo == P0 &&
         P0 + 24 + 16 + 16 <= C::TMEM_COLUMNS));
    static_assert(
        !C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY ||
        (S0 == 0 && S1 == 128 &&
         P0 == 64 && P1 == 192 &&
         O0 == 256 && O1 == O0 &&
         DOUBLE_SCORE_SCALE0 == 384 &&
         DOUBLE_SCORE_SCALE1 == 448 &&
         DOUBLE_SCORE_SCALE1 + 64 == C::TMEM_COLUMNS));
    static_assert(
        !C::HAO_DIRECT_D64_DETACHED_P ||
        ((!C::HAO_DIRECT_D64_COMPACT_P &&
          P0 == DOUBLE_SCORE_SCALE0 &&
          P1 == DOUBLE_SCORE_SCALE1 &&
          P0 + 64 == P1 &&
          P1 + 64 == C::TMEM_COLUMNS) ||
         (C::HAO_DIRECT_D64_COMPACT_P &&
          P0 == 384 && P1 == 400 && D64_P2 == 416 &&
          D64_SHARED_V_SCALE == 432 &&
          D64_P_SCALE0 == 448 && D64_P_SCALE1 == 480 &&
          D64_P_SCALE1 + 32 == C::TMEM_COLUMNS)));
    static_assert(
        C::QUERY_STAGES == 1 ||
        O1 + C::Dvo <= C::TMEM_COLUMNS);
    static_assert(
        hao_direct_pipeline_smem_layout<C>::bytes() <=
        (C::HAO_DIRECT_TWO_RESIDENT_D128 ? 114 : 227) * 1024);

    // Group2 TMEM provisioning is collective across the CTA pair. Align the
    // cluster before either rank enters tcgen05.alloc.cta_group::2.
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        fp4pv_cluster_sync<C>();
        if (g.group2_trap_stage == -5) {
            return;
        }
    }
    tensor_allocator<
        C::HAO_DIRECT_TWO_RESIDENT_D128 ? 2 : 1,
        C::CLUSTER_SIZE> tm{};
    Score score0 = tm.template allocate<Score>(S0);
    Score score1 = tm.template allocate<Score>(S1);
    Output output0 = tm.template allocate<Output>(O0);
    Output output1 = tm.template allocate<Output>(O1);
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        if (g.group2_trap_stage == -3) {
            return;
        }
    }

    extern __shared__ int shm[];
    tma_swizzle_allocator al(shm);
    using SharedP = st_fp4e2m1_2<128, 64>;
    SharedP *shared_p = nullptr;
    if constexpr (C::HAO_DIRECT_SHARED_P_LOOKAHEAD) {
        shared_p = &al.allocate<SharedP, C::QUERY_STAGES>()[0];
    }
    typename G::q_tile (&q_smem)[C::QUERY_STAGES] =
        al.allocate<typename G::q_tile, C::QUERY_STAGES>();
    typename G::q_sc_tile (&q_sc_smem)[C::QUERY_STAGES] =
        al.allocate<typename G::q_sc_tile, C::QUERY_STAGES>();
    hao_direct_fp4_kv_payload_slot<C>
        (&kv_payload)[C::KV_STAGES] =
            al.allocate<
                hao_direct_fp4_kv_payload_slot<C>,
                C::KV_STAGES>();
    hao_direct_fp4_kv_scale_slot<C>
        (&kv_scale)[C::KV_STAGES] =
            al.allocate<
                hao_direct_fp4_kv_scale_slot<C>,
                C::KV_STAGES>();
    hao_direct_sparse_p_tile *sparse_p_payload = nullptr;
    sv_hf<C::Mb> *sparse_p_metadata = nullptr;
    hao_direct_sparse_selector_lut *sparse_selector_lut = nullptr;
    if constexpr (C::HAO_DIRECT_SPARSE_PV) {
        constexpr int SPARSE_PAYLOADS =
            C::HAO_DIRECT_SPARSE_SPLIT_K128 ? 4 : 2;
        auto &payload_storage =
            al.allocate<hao_direct_sparse_p_tile, SPARSE_PAYLOADS>();
        sparse_p_payload = &payload_storage[0];
        auto &metadata_storage =
            al.allocate<sv_hf<C::Mb>, 4>();
        sparse_p_metadata = &metadata_storage[0];
        if constexpr (
            C::HAO_DIRECT_SPARSE_SELECTOR_MODE >= 4) {
            sparse_selector_lut =
                &al.allocate<hao_direct_sparse_selector_lut>();
        }
    }
    typename G::o_tile (&o_smem)[C::QUERY_STAGES] =
        al.allocate<typename G::o_tile, C::QUERY_STAGES>();
    typename G::p_sc_tile (&p_sc_smem)[C::QUERY_STAGES] =
        al.allocate<typename G::p_sc_tile, C::QUERY_STAGES>();
    sv_fl<128> (&row_max_smem)[C::QUERY_STAGES] =
        al.allocate<sv_fl<128>, C::QUERY_STAGES>();
    sv_fl<128> (&row_sum_smem)[C::QUERY_STAGES] =
        al.allocate<sv_fl<128>, C::QUERY_STAGES>();
    sv_fl<128> *lse_sum_smem = nullptr;
    if constexpr (C::HAO_DIRECT_MX_ALTERNATE_LSE_STAT) {
        auto &lse_sum_storage =
            al.allocate<sv_fl<128>, C::QUERY_STAGES>();
        lse_sum_smem = &lse_sum_storage[0];
    }
    sv_fl<128> (&correction_smem)[2] =
        al.allocate<sv_fl<128>, 2>();
    hao_direct_nv_first_payload_smem *nv_first_payload_smem =
        nullptr;
    if constexpr (
        C::HAO_DIRECT_NV_DENOM_SMEM_HANDOFF ||
        C::HAO_DIRECT_MX_DENOM_EARLY_SMEM) {
        auto &storage = al.allocate<
            hao_direct_nv_first_payload_smem,
            C::QUERY_STAGES>();
        nv_first_payload_smem = &storage[0];
    }
    hao_direct_mx_denom_payload_smem *mx_denom_payload_smem = nullptr;
    if constexpr (C::HAO_DIRECT_MX_DENOM_PAYLOAD_SMEM) {
        auto &storage = al.allocate<
            hao_direct_mx_denom_payload_smem,
            C::QUERY_STAGES>();
        mx_denom_payload_smem = &storage[0];
    }
    hao_direct_q3_smem_slot<C> *q3_stage_smem = nullptr;
    if constexpr (C::HAO_DIRECT_MX_DUAL_Q3_SMEM_WG) {
        auto &q3_stage_storage = al.allocate<
            hao_direct_q3_smem_slot<C>,
            C::QUERY_STAGES>();
        q3_stage_smem = &q3_stage_storage[0];
    }
    hao_direct_n256_output_prefix_smem *n256_output_prefix_smem =
        nullptr;
    if constexpr (
        C::HAO_DIRECT_SM103_N256_DUAL_QUERY &&
        C::Nb == 256 &&
        !C::HAO_DIRECT_SM103_N256_PREFIX_REGS) {
        n256_output_prefix_smem =
            &al.allocate<hao_direct_n256_output_prefix_smem>();
    }
    P p0 = [&]() {
        if constexpr (C::HAO_DIRECT_SPARSE_PV) {
            return P{
                P0,
                &sparse_p_payload[0],
                P0 + (C::HAO_DIRECT_SPARSE_SPLIT_K128 ? 2 : 0),
                &sparse_p_payload[
                    C::HAO_DIRECT_SPARSE_SPLIT_K128 ? 1 : 0],
                &sparse_p_metadata[0],
                sparse_selector_lut};
        } else {
            return tm.template allocate<DenseP>(P0);
        }
    }();
    P p1 = [&]() {
        if constexpr (C::QUERY_STAGES == 1) {
            return p0;
        }
        if constexpr (C::HAO_DIRECT_SPARSE_PV) {
            return P{
                P1,
                &sparse_p_payload[
                    C::HAO_DIRECT_SPARSE_SPLIT_K128 ? 2 : 1],
                P1 + (C::HAO_DIRECT_SPARSE_SPLIT_K128 ? 2 : 0),
                &sparse_p_payload[
                    C::HAO_DIRECT_SPARSE_SPLIT_K128 ? 3 : 1],
                &sparse_p_metadata[2],
                sparse_selector_lut};
        } else {
            return tm.template allocate<DenseP>(P1);
        }
    }();
    DenseP d64_p2 = tm.template allocate<DenseP>(D64_P2);
    auto *bypass_semaphores = reinterpret_cast<semaphore *>(
        &correction_smem[1]);
    semaphore (&output_empty)[2] =
        *reinterpret_cast<semaphore (*)[2]>(bypass_semaphores);
    semaphore &q3_sum_full = bypass_semaphores[2];
    semaphore &q3_sum_empty = bypass_semaphores[3];

    __shared__ semaphore q_full[2];
#if TK_HAO_DIRECT_FP4PV_SM103_GROUP2
    // TCGEN group-2 multicast completion barriers require 16-byte alignment.
    alignas(16) __shared__ semaphore q_empty[2];
#else
    __shared__ semaphore q_empty[2];
#endif
    __shared__ semaphore kv_full[C::KV_STAGES];
#if TK_HAO_DIRECT_FP4PV_TWO_RESIDENT_D128 && \
    TK_HAO_DIRECT_N96_SPLIT_KV_TMA
    __shared__ semaphore kv_scale_full[C::KV_STAGES];
#else
    semaphore *kv_scale_full = kv_full;
#endif
    static constexpr int KV_EMPTY_STRIDE =
        C::HAO_DIRECT_SM103_GROUP2 ? 2 : 1;
#if TK_HAO_DIRECT_FP4PV_SM103_GROUP2
    alignas(16) __shared__ semaphore
        kv_empty[C::KV_STAGES * KV_EMPTY_STRIDE];
#else
    __shared__ semaphore kv_empty[C::KV_STAGES];
#endif
    __shared__ semaphore p_first_o_rescaled[2];
    __shared__ semaphore p_tail[2];
    __shared__ semaphore shared_p_pv_done[2];
    __shared__ semaphore shared_p_scores_read[2];
    __shared__ semaphore d64_p_first_reusable[2];
    __shared__ semaphore d64_p_tail_reusable[2];
#if TK_HAO_DIRECT_FP4PV_SM103_GROUP2
    alignas(16) __shared__ semaphore score_full[2];
#else
    __shared__ semaphore score_full[2];
#endif
#if TK_HAO_DIRECT_FP4PV_TWO_RESIDENT_D128 || \
    TK_HAO_DIRECT_FP4PV_SM103_N256
    __shared__ semaphore n96_mma_finished;
#else
    semaphore &n96_mma_finished = score_full[0];
#endif
    __shared__ semaphore q1_scale_full[2];
    __shared__ hao_direct_q1_scale_slot q1_scale_smem[2];
#if TK_HAO_DIRECT_FP4PV_SM103_GROUP2
    alignas(16) __shared__ semaphore output_full[2];
#else
    __shared__ semaphore output_full[2];
#endif
    // One reader warpgroup and the correction warpgroup meet here per key tile.
    constexpr int DenseFactorBarrierBase = 14;
    __shared__ semaphore softmax_corr_full[2];
    __shared__ semaphore softmax_corr_empty[2];
    __shared__ semaphore nv_denom_loaded[2];
    __shared__ semaphore nv_denom_done[2];
    __shared__ semaphore corr_epi_full[2];
    __shared__ semaphore corr_epi_empty[2];
    __shared__ semaphore sfqk_load[2];
    alignas(16) __shared__ semaphore
        group2_pv_reuse[C::KV_STAGES * 2];
    __shared__ semaphore global_anchor_full[2];
    __shared__ semaphore dual_q3_sum_full[2];
    __shared__ semaphore dual_q3_sum_empty[2];
    __shared__ semaphore dual_q2_ready[2];
    __shared__ semaphore dual_q3_staged[2];
    __shared__ semaphore dual_q3_checkpoint_empty[2];
    static constexpr int QK_SCALE_READY_SLOTS =
        C::HAO_DIRECT_MX_QK_SCALE_OFFLOAD && C::N_TILES > 1
            ? C::N_TILES - 1
            : 1;
    __shared__ semaphore qk_scale_ready[2][QK_SCALE_READY_SLOTS];
    __shared__ semaphore n256_prefix_save_ready[2];
    __shared__ semaphore n256_prefix_saved[2];
    __shared__ semaphore tmem_dealloc;

    auto kv_empty_at = [&](int stage) -> semaphore & {
        return kv_empty[stage * KV_EMPTY_STRIDE];
    };
    auto group2_pv_reuse_at = [&](int stage) -> semaphore & {
        return group2_pv_reuse[stage * 2];
    };

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int stage = 0; stage < 2; ++stage) {
            init_semaphore(q_full[stage], 0, 1);
            init_semaphore(q_empty[stage], 0, 1);
            // Each reader lane publishes P and each correction lane releases
            // the factor slot. At job boundaries, leaders supply bulk credits.
            constexpr int p_arrivals = C::HAO_DIRECT_DENSE_COMBINED_P
                ? 2 * C::Mb
                : (C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS ? 4 : 8) *
                    (C::HAO_DIRECT_SM103_GROUP2 ? 2 : 1);
            init_semaphore(
                p_first_o_rescaled[stage],
                0,
                C::HAO_DIRECT_SM103_GROUP2 &&
                        g.group2_trap_stage == -41
                    ? (stage == 0 ? 4 : 2) : p_arrivals);
            init_semaphore(
                p_tail[stage],
                0,
                4 * (C::HAO_DIRECT_SM103_GROUP2 ? 2 : 1));
            if constexpr (
                C::HAO_DIRECT_D64_TRIPLE_P &&
                !C::HAO_DIRECT_D64_TRIPLE_P_KV_RELEASE &&
                !C::HAO_DIRECT_D64_TRIPLE_P_NO_RELEASE) {
                init_semaphore(d64_p_first_reusable[stage], 0, 1);
                init_semaphore(d64_p_tail_reusable[stage], 0, 1);
            }
            init_semaphore(score_full[stage], 0, 1);
            if constexpr (C::HAO_DIRECT_SHARED_P_LOOKAHEAD) {
                init_semaphore(shared_p_pv_done[stage], 0, 1);
                init_semaphore(shared_p_scores_read[stage], 0, 4);
            }
            init_semaphore(q1_scale_full[stage], 0, 4);
            init_semaphore(output_full[stage], 0, 1);
            constexpr int correction_arrivals =
                (C::HAO_DIRECT_DENSE_ONLINE_MX || C::HAO_DIRECT_SHIFTLESS_ROW_STATS) ? C::Mb : 4;
            init_semaphore(
                softmax_corr_full[stage], 0, correction_arrivals);
            init_semaphore(
                softmax_corr_empty[stage], 0, correction_arrivals);
            if constexpr (C::HAO_DIRECT_DENOM_CORR_WG) {
                init_semaphore(nv_denom_loaded[stage], 0, 4);
                init_semaphore(nv_denom_done[stage], 0, 4);
            }
            if constexpr (
                C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                init_semaphore(
                    output_empty[stage],
                    0,
                    4 * (C::HAO_DIRECT_SM103_GROUP2 ? 2 : 1));
            }
            init_semaphore(corr_epi_full[stage], 0, 4);
            init_semaphore(corr_epi_empty[stage], 0, 1);
            init_semaphore(
                sfqk_load[stage],
                0,
                (C::HAO_DIRECT_MX_DUAL_Q3_CORR_WG ||
                 C::HAO_DIRECT_MX_Q1_SCALE_OFFLOAD)
                    ? 8 * (C::HAO_DIRECT_SM103_GROUP2 ? 2 : 1)
                    : 4 * (C::HAO_DIRECT_SM103_GROUP2 ? 2 : 1));
            if constexpr (
                C::HAO_DIRECT_NV_GLOBAL_ANCHOR_CORR_WG) {
                init_semaphore(global_anchor_full[stage], 0, 4);
            }
            if constexpr (
                C::HAO_DIRECT_MX_Q3_CORR_WG ||
                C::HAO_DIRECT_MX_DUAL_Q3_CORR_WG ||
                C::HAO_DIRECT_MX_DUAL_Q3_SMEM_WG ||
                C::HAO_DIRECT_MX_DUAL_Q3_TMEM_WG ||
                C::HAO_DIRECT_NV_Q01_CORR_WG) {
                init_semaphore(dual_q3_sum_full[stage], 0, 4);
                init_semaphore(dual_q3_sum_empty[stage], 0, 4);
                init_semaphore(dual_q2_ready[stage], 0, 4);
            }
            if constexpr (
                C::HAO_DIRECT_MX_DUAL_Q3_SMEM_WG ||
                C::HAO_DIRECT_MX_DUAL_Q3_TMEM_WG) {
                init_semaphore(dual_q3_staged[stage], 0, 4);
            }
            if constexpr (C::HAO_DIRECT_MX_DUAL_Q3_TMEM_WG) {
                init_semaphore(
                    dual_q3_checkpoint_empty[stage], 0, 4);
            }
            if constexpr (
                C::HAO_DIRECT_MX_QK_SCALE_OFFLOAD) {
                #pragma unroll 1
                for (int slot = 0;
                     slot < QK_SCALE_READY_SLOTS;
                     ++slot) {
                    init_semaphore(
                        qk_scale_ready[stage][slot], 0, 1);
                }
            }
        }
        if constexpr (
            C::HAO_DIRECT_TWO_RESIDENT_D128 ||
            C::HAO_DIRECT_SM103_N256) {
            init_semaphore(n96_mma_finished, 0, 1);
        }
        if constexpr (C::HAO_DIRECT_SM103_N256_DUAL_QUERY) {
            #pragma unroll
            for (int stage = 0; stage < 2; ++stage) {
                init_semaphore(n256_prefix_save_ready[stage], 0, 1);
                init_semaphore(n256_prefix_saved[stage], 0, 4);
            }
        }
        if constexpr (
            C::HAO_DIRECT_MX_Q3_CORR_WG ||
            C::HAO_DIRECT_NV_Q01_CORR_WG) {
            init_semaphore(q3_sum_full, 0, 4);
            init_semaphore(q3_sum_empty, 0, 4);
        }
        #pragma unroll
        for (int stage = 0; stage < C::KV_STAGES; ++stage) {
            init_semaphore(kv_full[stage], 0, 1);
            if constexpr (C::HAO_DIRECT_N96_SPLIT_KV_TMA) {
                init_semaphore(kv_scale_full[stage], 0, 1);
            }
            init_semaphore(
                kv_empty_at(stage),
                0,
                C::HAO_DIRECT_MX_DUAL_ISSUER ? 2 : 1);
        }
        if constexpr (!C::HAO_DIRECT_DENSE_SM103_READER) {
            init_semaphore(tmem_dealloc, 0, 12);
        }
        if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
            #pragma unroll
            for (int stage = 0; stage < C::KV_STAGES; ++stage) {
                init_semaphore(group2_pv_reuse_at(stage), 0, 1);
            }
        }
    }
    if constexpr (C::HAO_DIRECT_SPARSE_SELECTOR_MODE >= 4) {
        if (threadIdx.x < 256) {
            sparse_selector_lut->data[threadIdx.x] =
                hao_direct_sparse_selector_lut_entry(threadIdx.x);
        }
    }
    if constexpr (C::HAO_DIRECT_SPARSE_SPLIT_K128) {
        constexpr int SPARSE_PAYLOADS = 4;
        constexpr int PAYLOAD_WORDS =
            SPARSE_PAYLOADS *
            int(sizeof(hao_direct_sparse_p_tile)) /
            int(sizeof(uint32_t));
        auto *payload_words =
            reinterpret_cast<uint32_t *>(sparse_p_payload);
        for (int word = int(threadIdx.x);
             word < PAYLOAD_WORDS;
             word += C::NUM_THREADS) {
            payload_words[word] = 0;
        }

        const int init_warp = int(threadIdx.x) >> 5;
        if (init_warp < 8) {
            const int reader_warp = init_warp & 3;
            auto &p_owned = init_warp < 4 ? p0 : p1;
            const uint32_t row_base =
                static_cast<uint32_t>(reader_warp * 32) << 16;
            const uint32_t first_zero_tail =
                p_owned.addr + row_base + 1;
            const uint32_t tail_zero_first =
                p_owned.tail_addr + row_base;
            constexpr uint32_t ZERO_METADATA = 0x44444444u;
            asm volatile(
                "{tcgen05.st.sync.aligned.32x32b.x1.b32 "
                "[%0], {%2};\n\t"
                "tcgen05.st.sync.aligned.32x32b.x1.b32 "
                "[%1], {%2};}"
                :: "r"(first_zero_tail),
                   "r"(tail_zero_first),
                   "r"(ZERO_METADATA));
        }
    }
    if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
    if (threadIdx.x == 0) {
        hao_direct_n96_lifecycle_stamp<C>(g, 60, 1);
        hao_direct_group2_trap<C>(g, 2);
    }
    }
    fp4pv_cluster_sync<C>();
    if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
    if (threadIdx.x == 0) {
        hao_direct_n96_lifecycle_stamp<C>(g, 60, 2);
        hao_direct_group2_trap<C>(g, 1);
    }
    }
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        if (g.group2_trap_stage == -4) {
            return;
        }
        if (g.group2_trap_stage <= -10 &&
            g.group2_trap_stage >= -14) {
            if (threadIdx.x == 0 && cluster_ctarank() == 0) {
                const hao_direct_task task =
                    hao_direct_decode_task<C>(
                        hao_direct_logical_job_start<C>());
                const int probe = g.group2_trap_stage;
                const uint32_t expected_bytes =
                    probe == -10 || probe == -11
                        ? sizeof(typename G::q_tile)
                        : probe == -12 || probe == -13
                            ? sizeof(typename G::q_sc_tile)
                            : 2 * (sizeof(typename G::q_tile) +
                                   sizeof(typename G::q_sc_tile));
                fp4pv_expect_bytes<C>(q_full[0], expected_bytes);
                if (probe == -10 || probe == -14) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_smem[0],
                        g.q,
                        coord<typename G::q_tile>{
                            task.batch, task.head, task.qtile0, 0},
                        q_full[0],
                        0x1,
                        0);
                }
                if (probe == -11 || probe == -14) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_smem[0],
                        g.q,
                        coord<typename G::q_tile>{
                            task.batch, task.head, task.qtile0 + 1, 0},
                        q_full[0],
                        0x2,
                        0);
                }
                if (probe == -12 || probe == -14) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_sc_smem[0],
                        g.q_sc,
                        coord<typename G::q_sc_tile>{
                            task.batch, task.qtile0, task.head, 0},
                        q_full[0],
                        0x1,
                        0);
                }
                if (probe == -13 || probe == -14) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_sc_smem[0],
                        g.q_sc,
                        coord<typename G::q_sc_tile>{
                            task.batch, task.qtile0 + 1, task.head, 0},
                        q_full[0],
                        0x2,
                        0);
                }
                hao_direct_fp4pv_wait(q_full[0], 0);
            }
            fp4pv_cluster_sync<C>();
            return;
        }
        if (g.group2_trap_stage <= -20 &&
            g.group2_trap_stage >= -25) {
            if (threadIdx.x == 0 && cluster_ctarank() == 0) {
                const hao_direct_task task =
                    hao_direct_decode_task<C>(
                        hao_direct_logical_job_start<C>());
                const int probe = g.group2_trap_stage;
                const bool issue_full_qk = probe == -25;
                if (issue_full_qk) {
                    fp4pv_expect_bytes<C>(
                        q_full[0],
                        2 * (sizeof(typename G::q_tile) +
                             sizeof(typename G::q_sc_tile)));
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_smem[0],
                        g.q,
                        coord<typename G::q_tile>{
                            task.batch, task.head, task.qtile0, 0},
                        q_full[0],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_smem[0],
                        g.q,
                        coord<typename G::q_tile>{
                            task.batch, task.head, task.qtile0 + 1, 0},
                        q_full[0],
                        0x2,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_sc_smem[0],
                        g.q_sc,
                        coord<typename G::q_sc_tile>{
                            task.batch, task.qtile0, task.head, 0},
                        q_full[0],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_sc_smem[0],
                        g.q_sc,
                        coord<typename G::q_sc_tile>{
                            task.batch, task.qtile0 + 1, task.head, 0},
                        q_full[0],
                        0x2,
                        0);
                }

                const uint32_t expected_k_bytes =
                    probe == -20 || probe == -21
                        ? sizeof(typename G::k_tile)
                        : probe == -22 || probe == -23
                            ? sizeof(typename G::k_sc_tile)
                            : 2 * (sizeof(typename G::k_tile) +
                                   sizeof(typename G::k_sc_tile));
                fp4pv_expect_bytes<C>(
                    kv_full[0], expected_k_bytes);
                if (probe == -20 || probe == -24 || issue_full_qk) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_payload[0].k,
                        g.k,
                        coord<typename G::k_tile>{
                            task.batch, task.kv_head, 0, 0},
                        kv_full[0],
                        0x1,
                        0);
                }
                if (probe == -21 || probe == -24 || issue_full_qk) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_payload[0].k,
                        g.k,
                        coord<typename G::k_tile>{
                            task.batch, task.kv_head, 1, 0},
                        kv_full[0],
                        0x2,
                        0);
                }
                if (probe == -22 || probe == -24 || issue_full_qk) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_scale[0].k,
                        g.k_sc,
                        coord<typename G::k_sc_tile>{
                            task.batch, 0, task.kv_head, 0},
                        kv_full[0],
                        0x1,
                        0);
                }
                if (probe == -23 || probe == -24 || issue_full_qk) {
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_scale[0].k,
                        g.k_sc,
                        coord<typename G::k_sc_tile>{
                            task.batch, 1, task.kv_head, 0},
                        kv_full[0],
                        0x2,
                        0);
                }
                if (issue_full_qk) {
                    hao_direct_fp4pv_wait(q_full[0], 0);
                }
                hao_direct_fp4pv_wait(kv_full[0], 0);
                if (issue_full_qk) {
                    QKScale q_sc(256);
                    QKScale k_sc(272);
                    fp4pv_issue_qk_chunked_cluster<C>(
                        score0,
                        q_smem[0],
                        kv_payload[0].k,
                        q_sc_smem[0],
                        kv_scale[0].k,
                        q_sc,
                        k_sc,
                        score_full[0]);
                    hao_direct_fp4pv_wait(score_full[0], 0);
                }
            }
            fp4pv_cluster_sync<C>();
            return;
        }
    }
    if constexpr (C::HAO_DIRECT_SPARSE_SPLIT_K128) {
        fp4pv_shared_async_proxy_fence_cta();
        tensor_before_thread_sync();
        __syncthreads();
    }

    constexpr bool guarded_producer_registers =
        C::HAO_DIRECT_DENSE_COMBINED_P && C::SOFTMAX_STAGE0_REGS == 160 &&
        C::SOFTMAX_REGS == 160 && C::CORRECTION_ACTIVE_REGS == 128;
    constexpr bool software_guarded_producer_registers =
        C::HAO_DIRECT_DENSE_COMBINED_P && C::HAO_DIRECT_DENSE_SOFTWARE_MAX &&
        C::SOFTMAX_STAGE0_REGS == 192 && C::SOFTMAX_REGS == 192 &&
        C::CORRECTION_ACTIVE_REGS == 80;
    constexpr bool shiftless_producer_registers =
        TK_HAO_DIRECT_DENSE_SHIFTLESS_PRESET && !C::HAO_DIRECT_MX_DUAL_ISSUER &&
        ((C::SOFTMAX_STAGE0_REGS == 200 && C::SOFTMAX_REGS == 208 &&
          C::CORRECTION_ACTIVE_REGS == 56) ||
         (C::SOFTMAX_STAGE0_REGS == 184 && C::SOFTMAX_REGS == 184 &&
          C::CORRECTION_ACTIVE_REGS == 96));
    constexpr bool use_dense_producer_registers =
        C::PRODUCER_REGS == 48 &&
        (guarded_producer_registers || software_guarded_producer_registers || shiftless_producer_registers);
    // The shared-P producer can use 40 registers per thread from correction
    // while both score readers keep their 160-register allotments. The
    // longer strict-only schedules use those registers in correction.
    constexpr bool shared_p_registers =
        TK_HAO_DIRECT_DENSE_SHARED_P_REGISTERS && C::HAO_DIRECT_SHARED_P_LOOKAHEAD &&
        (C::SEQ_LEN <= 16384 || C::HAO_DIRECT_CHECK_DENSE_QK_SCALES) &&
        guarded_producer_registers && use_dense_producer_registers;
    constexpr int producer_group_registers =
        shared_p_registers ? 104 : (guarded_producer_registers ? 64 : 48);
    constexpr int correction_group_registers =
        shared_p_registers ? 88 : C::CORRECTION_ACTIVE_REGS;
    static_assert(!use_dense_producer_registers ||
        C::SOFTMAX_STAGE0_REGS + C::SOFTMAX_REGS +
        correction_group_registers + producer_group_registers <= 512,
        "four warpgroup register quotas must fit the CTA register file");
    // Two successive K/V tiles expose independent issuer and correction work
    // in short, ordinary dense loops.
    constexpr int dense_key_loop_unroll =
        C::HAO_DIRECT_DENSE_SM103_READER && !C::HAO_DIRECT_GLOBAL_ANCHOR &&
        C::SEQ_LEN >= 1536 && C::SEQ_LEN < 4096 ? 2 : 1;
    // Give ptxas a warp-uniform role index while keeping the physical warp numbering.
    const int warp_id = use_dense_producer_registers
        ? __shfl_sync(0xffffffffu, int(threadIdx.x) >> 5, 0)
        : (int(threadIdx.x) >> 5);
    const int cta_rank =
        C::HAO_DIRECT_SM103_GROUP2 ? cluster_ctarank() : 0;
    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
        if (g.group2_trap_stage == -45) {
            if (warp_id == 0 && warp::elect_leader()) {
                tma::cluster::arrive(
                    p_first_o_rescaled[0], 0, 4);
            } else if (warp_id == 12 && cta_rank == 0 &&
                       warp::elect_leader()) {
                hao_direct_fp4pv_wait(
                    p_first_o_rescaled[0], 0);
            }
            __syncthreads();
            fp4pv_cluster_sync<C>();
            return;
        }
        if (g.group2_trap_stage <= -30 &&
            g.group2_trap_stage >= -44) {
            const bool issue_qk_probe =
                g.group2_trap_stage <= -31;
            const bool load_score_probe =
                g.group2_trap_stage <= -32;
            const bool pack_score_probe =
                g.group2_trap_stage <= -33;
            const bool publish_p_probe =
                g.group2_trap_stage <= -34;
            const int p_probe_step = publish_p_probe
                ? -g.group2_trap_stage - 34
                : -1;
            const hao_direct_task task =
                hao_direct_decode_task<C>(
                    hao_direct_logical_job_start<C>());
            if (issue_qk_probe && warp_id < 4 &&
                warp::elect_leader()) {
                hao_direct_arrive_rank0<C>(sfqk_load[0]);
            }
            if (warp_id == 14 && cta_rank == 0 &&
                warp::elect_leader()) {
                fp4pv_expect_bytes<C>(
                    q_full[0],
                    2 * (sizeof(typename G::q_tile) +
                         sizeof(typename G::q_sc_tile)));
                fp4pv_load_async<dim::ROW, cache_policy::NORMAL, C>(
                    q_smem[0],
                    g.q,
                    coord<typename G::q_tile>{
                        task.batch, task.head, task.qtile0, 0},
                    q_full[0],
                    0x1,
                    0);
                fp4pv_load_async<dim::ROW, cache_policy::NORMAL, C>(
                    q_smem[0],
                    g.q,
                    coord<typename G::q_tile>{
                        task.batch, task.head, task.qtile0 + 1, 0},
                    q_full[0],
                    0x2,
                    0);
                fp4pv_load_async<dim::ROW, cache_policy::NORMAL, C>(
                    q_sc_smem[0],
                    g.q_sc,
                    coord<typename G::q_sc_tile>{
                        task.batch, task.qtile0, task.head, 0},
                    q_full[0],
                    0x1,
                    0);
                fp4pv_load_async<dim::ROW, cache_policy::NORMAL, C>(
                    q_sc_smem[0],
                    g.q_sc,
                    coord<typename G::q_sc_tile>{
                        task.batch, task.qtile0 + 1, task.head, 0},
                    q_full[0],
                    0x2,
                    0);
                if (issue_qk_probe) {
                    fp4pv_expect_bytes<C>(
                        kv_full[0],
                        2 * (sizeof(typename G::k_tile) +
                             sizeof(typename G::k_sc_tile)));
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                            kv_payload[0].k,
                            g.k,
                            coord<typename G::k_tile>{
                                task.batch, task.kv_head, 0, 0},
                            kv_full[0],
                            0x1,
                            0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                            kv_payload[0].k,
                            g.k,
                            coord<typename G::k_tile>{
                                task.batch, task.kv_head, 1, 0},
                            kv_full[0],
                            0x2,
                            0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                            kv_scale[0].k,
                            g.k_sc,
                            coord<typename G::k_sc_tile>{
                                task.batch, 0, task.kv_head, 0},
                            kv_full[0],
                            0x1,
                            0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                            kv_scale[0].k,
                            g.k_sc,
                            coord<typename G::k_sc_tile>{
                                task.batch, 1, task.kv_head, 0},
                            kv_full[0],
                            0x2,
                            0);
                }
            } else if (warp_id == 12 && cta_rank == 0 &&
                       warp::elect_leader()) {
                hao_direct_fp4pv_wait(q_full[0], 0);
                if (issue_qk_probe) {
                    hao_direct_fp4pv_wait(kv_full[0], 0);
                    hao_direct_fp4pv_wait(sfqk_load[0], 0);
                    QKScale q_sc(256);
                    QKScale k_sc(272);
                    fp4pv_issue_qk_chunked_cluster<C>(
                        score0,
                        q_smem[0],
                        kv_payload[0].k,
                        q_sc_smem[0],
                        kv_scale[0].k,
                        q_sc,
                        k_sc,
                        score_full[0]);
                    if (p_probe_step >= 10) {
                        hao_direct_fp4pv_wait(p_tail[0], 0);
                    }
                }
            }
            if (issue_qk_probe && warp_id < 4) {
                hao_direct_fp4pv_wait(score_full[0], 0);
                if (load_score_probe) {
                    tensor_after_thread_sync();
                    score_quarter_regs probe_scores;
                    const uint32_t score_row_base =
                        score0.addr +
                        ((warp_id & 3) * 32 << 16);
                    upstream_load_score_quarter_x32<0, C>(
                        probe_scores,
                        score_row_base,
                        0,
                        task.qtile0 + cta_rank);
                    if (pack_score_probe) {
                        float quarter_max0 =
                            base_types::constants<float>::neg_infty();
                        upstream_reduce_score_quarter<C>(
                            probe_scores, quarter_max0);
                        const float scale_log2 = qk_scale_log2(
                            g, task.batch, task.head, task.kv_head);
                        if (publish_p_probe) {
                            float quarter_max1 =
                                base_types::constants<float>::neg_infty();
                            float quarter_max2 =
                                base_types::constants<float>::neg_infty();
                            float quarter_max3 =
                                base_types::constants<float>::neg_infty();
                            upstream_load_score_quarter_x32<1, C>(
                                probe_scores,
                                score_row_base,
                                0,
                                task.qtile0 + cta_rank);
                            upstream_reduce_score_quarter<C>(
                                probe_scores, quarter_max1);
                            upstream_load_score_quarter_x32<3, C>(
                                probe_scores,
                                score_row_base,
                                0,
                                task.qtile0 + cta_rank);
                            upstream_reduce_score_quarter<C>(
                                probe_scores, quarter_max3);
                            upstream_load_score_quarter_x32<2, C>(
                                probe_scores,
                                score_row_base,
                                0,
                                task.qtile0 + cta_rank);
                            upstream_reduce_score_quarter<C>(
                                probe_scores, quarter_max2);
                            const float row_max = fmaxf(
                                fmaxf(quarter_max0, quarter_max1),
                                fmaxf(quarter_max2, quarter_max3));
                            if (p_probe_step >= 1) {
                                (void)hao_direct_transform_pack_fp4_quarter<
                                    2, C>(
                                        p0,
                                        p_sc_smem[0],
                                        warp_id & 3,
                                        probe_scores,
                                        row_max,
                                        scale_log2,
                                        quarter_max2);
                                tensor_store_wait();
                            }
                            if (p_probe_step >= 2) {
                                upstream_load_score_quarter_x32<0, C>(
                                    probe_scores,
                                    score_row_base,
                                    0,
                                    task.qtile0 + cta_rank);
                            }
                            if (p_probe_step >= 3) {
                                tensor_before_thread_sync();
                                if (warp::elect_leader()) {
                                    hao_direct_arrive_rank0<C>(
                                        sfqk_load[0]);
                                }
                            }
                            if (p_probe_step >= 4) {
                                (void)hao_direct_transform_pack_fp4_quarter<
                                    0, C>(
                                        p0,
                                        p_sc_smem[0],
                                        warp_id & 3,
                                        probe_scores,
                                        row_max,
                                        scale_log2,
                                        quarter_max0);
                            }
                            if (p_probe_step >= 5) {
                                upstream_load_score_quarter_x32<1, C>(
                                    probe_scores,
                                    score_row_base,
                                    0,
                                    task.qtile0 + cta_rank);
                                (void)hao_direct_transform_pack_fp4_quarter<
                                    1, C>(
                                        p0,
                                        p_sc_smem[0],
                                        warp_id & 3,
                                        probe_scores,
                                        row_max,
                                        scale_log2,
                                        quarter_max1);
                            }
                            if (p_probe_step >= 6) {
                                hao_direct_store_mxfp4_p_scale_half_direct<0>(
                                    score0.addr + 32,
                                    p_sc_smem[0],
                                    warp_id & 3);
                            }
                            if (p_probe_step >= 8) {
                                upstream_load_score_quarter_x32<3, C>(
                                    probe_scores,
                                    score_row_base,
                                    0,
                                    task.qtile0 + cta_rank);
                                (void)hao_direct_transform_pack_fp4_quarter<
                                    3, C>(
                                        p0,
                                        p_sc_smem[0],
                                        warp_id & 3,
                                        probe_scores,
                                        row_max,
                                        scale_log2,
                                        quarter_max3);
                            }
                            if (p_probe_step >= 9) {
                                hao_direct_store_mxfp4_p_scale_half_direct<1>(
                                    score0.addr + 48,
                                    p_sc_smem[0],
                                    warp_id & 3);
                            }
                            if (p_probe_step >= 10) {
                                if (warp::elect_leader()) {
                                    detail::tcgen05::commit<2>(
                                        p_tail[0], 0x1);
                                }
                            }
                        } else {
                            (void)hao_direct_transform_pack_fp4_quarter<
                                0, C>(
                                    p0,
                                    p_sc_smem[0],
                                    warp_id & 3,
                                    probe_scores,
                                    quarter_max0,
                                    scale_log2,
                                    quarter_max0);
                        }
                    }
                }
            }
            __syncthreads();
#if TK_HAO_DIRECT_N96_LIFECYCLE_DEBUG
            if (p_probe_step >= 7 && threadIdx.x == 0 &&
                g.lifecycle_debug != nullptr) {
                reinterpret_cast<volatile int *>(
                    g.lifecycle_debug)[42 + cta_rank] =
                        try_wait(p_first_o_rescaled[0], 0) ? 1 : -1;
                const uint64_t raw =
                    *reinterpret_cast<volatile uint64_t *>(
                        &p_first_o_rescaled[0]);
                reinterpret_cast<volatile int *>(
                    g.lifecycle_debug)[44 + 2 * cta_rank] =
                        static_cast<int>(raw);
                reinterpret_cast<volatile int *>(
                    g.lifecycle_debug)[45 + 2 * cta_rank] =
                        static_cast<int>(raw >> 32);
                __threadfence_system();
            }
#endif
            if (p_probe_step >= 7 && threadIdx.x == 0) {
                arrive(p_first_o_rescaled[0], 4);
            }
            __syncthreads();
            if (issue_qk_probe && p_probe_step >= 7 &&
                warp_id == 12 && warp::elect_leader()) {
#if TK_HAO_DIRECT_N96_LIFECYCLE_DEBUG
                if (g.lifecycle_debug != nullptr) {
                    reinterpret_cast<volatile int *>(
                        g.lifecycle_debug)[48 + cta_rank] = 1;
                    __threadfence_system();
                }
#endif
                hao_direct_fp4pv_wait(p_first_o_rescaled[0], 0);
#if TK_HAO_DIRECT_N96_LIFECYCLE_DEBUG
                if (g.lifecycle_debug != nullptr) {
                    reinterpret_cast<volatile int *>(
                        g.lifecycle_debug)[48 + cta_rank] = 2;
                    __threadfence_system();
                }
#endif
                tma::cluster::arrive(p_first_o_rescaled[1], 0);
                if (cta_rank == 0) {
                    hao_direct_fp4pv_wait(
                        p_first_o_rescaled[1], 0);
                }
            }
            __syncthreads();
            fp4pv_cluster_sync<C>();
            return;
        }
    }
    // All four producer warps donate at the same setmaxnreg before taking their roles.
    if constexpr (use_dense_producer_registers) {
        if (warp_id >= 12) {
            warpgroup::decrease_registers<producer_group_registers>();
        }
    }
    if (warp_id == 14 &&
        (!C::HAO_DIRECT_SM103_GROUP2 || cta_rank == 0)) {
        if constexpr (!use_dense_producer_registers) {
            warpgroup::decrease_registers<C::AUXILIARY_REGS>();
        }
        const bool leader = warp::elect_leader();
        int q_producer_phase = 1;
        int kv_producer_item = 0;
        bool q_producer_initialized[2] = {false, false};

        auto load_k = [&](const hao_direct_task<C> &task, int n) {
            const int slot =
                kv_producer_item % C::KV_STAGES;
            const int producer_phase =
                1 ^ ((kv_producer_item / C::KV_STAGES) & 1);
            if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                if (kv_producer_item >= C::KV_STAGES) {
                    tma::cluster::wait(
                        kv_empty_at(slot), producer_phase);
                }
            } else {
                wait(kv_empty_at(slot), producer_phase);
            }
            if (leader &&
                (!C::HAO_DIRECT_KV_REUSE_CEILING ||
                 kv_producer_item < C::KV_STAGES)) {
                if constexpr (C::HAO_DIRECT_SM103_N256) {
                    fp4pv_expect_bytes<C>(
                        kv_full[slot],
                        sizeof(typename G::k_tile) +
                            2 * sizeof(typename G::k_sc_tile));
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_payload[slot].k,
                        g.k,
                        {task.batch, task.kv_head, n, 0},
                        kv_full[slot]);
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_scale[slot].k.half[0],
                        g.k_sc,
                        {task.batch, 2 * n, task.kv_head, 0},
                        kv_full[slot]);
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_scale[slot].k.half[1],
                        g.k_sc,
                        {task.batch, 2 * n + 1, task.kv_head, 0},
                        kv_full[slot]);
                } else if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    fp4pv_expect_bytes<C>(
                        kv_full[slot],
                        2 * (sizeof(typename G::k_tile) +
                             sizeof(typename G::k_sc_tile)));
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_payload[slot].k,
                        g.k,
                        coord<typename G::k_tile>{
                            task.batch, task.kv_head, 2 * n, 0},
                        kv_full[slot],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_payload[slot].k,
                        g.k,
                        coord<typename G::k_tile>{
                            task.batch, task.kv_head, 2 * n + 1, 0},
                        kv_full[slot],
                        0x2,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_scale[slot].k,
                        g.k_sc,
                        coord<typename G::k_sc_tile>{
                            task.batch, 2 * n, task.kv_head, 0},
                        kv_full[slot],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_scale[slot].k,
                        g.k_sc,
                        coord<typename G::k_sc_tile>{
                            task.batch, 2 * n + 1, task.kv_head, 0},
                        kv_full[slot],
                        0x2,
                        0);
                } else if constexpr (C::HAO_DIRECT_N96_SPLIT_KV_TMA) {
                    fp4pv_expect_bytes<C>(
                        kv_full[slot], sizeof(typename G::k_tile));
                    fp4pv_expect_bytes<C>(
                        kv_scale_full[slot],
                        sizeof(typename G::k_sc_tile));
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_payload[slot].k,
                        g.k,
                        {task.batch, task.kv_head, n, 0},
                        kv_full[slot]);
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_scale[slot].k,
                        g.k_sc,
                        {task.batch, 2 * n, task.kv_head, 0},
                        kv_scale_full[slot]);
                } else {
                    fp4pv_expect_bytes<C>(
                        kv_full[slot],
                        sizeof(typename G::k_tile) +
                            sizeof(typename G::k_sc_tile));
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_payload[slot].k,
                        g.k,
                        {task.batch, task.kv_head, n, 0},
                        kv_full[slot]);
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_scale[slot].k,
                        g.k_sc,
                        {task.batch, 2 * n, task.kv_head, 0},
                        kv_full[slot]);
                }
            } else if (leader) {
                arrive(kv_full[slot]);
            }
            ++kv_producer_item;
            hao_direct_n96_lifecycle_stamp<C>(
                g, 34, kv_producer_item);
        };
        auto load_v = [&](const hao_direct_task<C> &task, int n) {
            const int slot =
                kv_producer_item % C::KV_STAGES;
            const int producer_phase =
                1 ^ ((kv_producer_item / C::KV_STAGES) & 1);
            if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                if (kv_producer_item >= C::KV_STAGES) {
                    if constexpr (C::QUERY_STAGES == 1) {
                        hao_direct_fp4pv_wait(
                            group2_pv_reuse_at(slot),
                            producer_phase);
                    } else {
                        tma::cluster::wait(
                            kv_empty_at(slot), producer_phase);
                    }
                }
            } else {
                wait(kv_empty_at(slot), producer_phase);
            }
            if (leader &&
                (!C::HAO_DIRECT_KV_REUSE_CEILING ||
                 kv_producer_item < C::KV_STAGES)) {
                if constexpr (C::HAO_DIRECT_SM103_N256) {
                    if constexpr (
                        C::HAO_DIRECT_SM103_N256_COMPACT_V) {
                        fp4pv_expect_bytes<C>(
                            kv_full[slot],
                            sizeof(typename G::v_fp4_compact_tile) +
                                C::HAO_DIRECT_SM103_WIDE_SEGMENTS *
                                    sizeof(typename G::v_sc_tile));
                        tma::load_async<
                            dim::ROW, cache_policy::NORMAL>(
                            kv_payload[slot].v.tile,
                            g.v_fp4,
                            {task.batch, task.kv_head, 0, n},
                            kv_full[slot]);
                    } else {
                        fp4pv_expect_bytes<C>(
                            kv_full[slot],
                            C::HAO_DIRECT_SM103_WIDE_SEGMENTS *
                                (sizeof(typename G::v_fp4_tile) +
                                 sizeof(typename G::v_sc_tile)));
                        #pragma unroll
                        for (int segment = 0;
                             segment < C::HAO_DIRECT_SM103_WIDE_SEGMENTS;
                             ++segment) {
                            tma::load_async<
                                dim::ROW, cache_policy::NORMAL>(
                                kv_payload[slot].v.segment[segment],
                                g.v_fp4,
                                {task.batch,
                                 task.kv_head,
                                 0,
                                 C::HAO_DIRECT_SM103_WIDE_SEGMENTS * n +
                                     segment},
                                kv_full[slot]);
                        }
                    }
                    #pragma unroll
                    for (int segment = 0;
                         segment < C::HAO_DIRECT_SM103_WIDE_SEGMENTS;
                         ++segment) {
                        tma::load_async<
                            dim::ROW, cache_policy::NORMAL>(
                            kv_scale[slot].v.segment[segment],
                            g.v_sc,
                            {task.batch,
                             C::HAO_DIRECT_SM103_WIDE_SEGMENTS * n +
                                 segment,
                             task.kv_head,
                             0},
                            kv_full[slot]);
                    }
                } else if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    fp4pv_expect_bytes<C>(
                        kv_full[slot],
                        2 * (sizeof(typename G::v_fp4_tile) +
                             sizeof(typename G::v_sc_tile)));
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_payload[slot].v,
                        g.v_fp4,
                        coord<typename G::v_fp4_tile>{
                            task.batch, task.kv_head, 0, n},
                        kv_full[slot],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_payload[slot].v,
                        g.v_fp4,
                        coord<typename G::v_fp4_tile>{
                            task.batch, task.kv_head, 1, n},
                        kv_full[slot],
                        0x2,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_scale[slot].v,
                        g.v_sc,
                        coord<typename G::v_sc_tile>{
                            task.batch, n, task.kv_head, 0},
                        kv_full[slot],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        kv_scale[slot].v,
                        g.v_sc,
                        coord<typename G::v_sc_tile>{
                            task.batch, n, task.kv_head, 0},
                        kv_full[slot],
                        0x2,
                        0);
                } else if constexpr (C::HAO_DIRECT_N96_SPLIT_KV_TMA) {
                    fp4pv_expect_bytes<C>(
                        kv_full[slot],
                        sizeof(typename G::v_fp4_tile));
                    fp4pv_expect_bytes<C>(
                        kv_scale_full[slot],
                        sizeof(typename G::v_sc_tile));
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_payload[slot].v,
                        g.v_fp4,
                        {task.batch, task.kv_head, 0, n},
                        kv_full[slot]);
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_scale[slot].v,
                        g.v_sc,
                        {task.batch, n, task.kv_head, 0},
                        kv_scale_full[slot]);
                } else {
                    fp4pv_expect_bytes<C>(
                        kv_full[slot],
                        sizeof(typename G::v_fp4_tile) +
                            sizeof(typename G::v_sc_tile));
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_payload[slot].v,
                        g.v_fp4,
                        {task.batch, task.kv_head, 0, n},
                        kv_full[slot]);
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        kv_scale[slot].v,
                        g.v_sc,
                        {task.batch, n, task.kv_head, 0},
                        kv_full[slot]);
                }
            } else if (leader) {
                arrive(kv_full[slot]);
            }
            ++kv_producer_item;
            hao_direct_n96_lifecycle_stamp<C>(
                g, 34, kv_producer_item);
        };
        auto load_q = [&](
            const hao_direct_task<C> &task,
            int stage,
            int qtile) {
            if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                if (q_producer_initialized[stage]) {
                    tma::cluster::wait(
                        q_empty[stage], q_producer_phase);
                }
                q_producer_initialized[stage] = true;
            } else if constexpr (C::HAO_DIRECT_SHARED_P_LOOKAHEAD) {
                hao_direct_fp4pv_wait(q_empty[stage], q_producer_phase);
                __syncwarp();
            } else {
                wait(q_empty[stage], q_producer_phase);
            }
            if (leader) {
                if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    const int qtile_base =
                        task.qtile0 + stage * C::CLUSTER_SIZE;
                    fp4pv_expect_bytes<C>(
                        q_full[stage],
                        2 * (sizeof(typename G::q_tile) +
                             sizeof(typename G::q_sc_tile)));
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_smem[stage],
                        g.q,
                        coord<typename G::q_tile>{
                            task.batch, task.head, qtile_base, 0},
                        q_full[stage],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_smem[stage],
                        g.q,
                        coord<typename G::q_tile>{
                            task.batch, task.head, qtile_base + 1, 0},
                        q_full[stage],
                        0x2,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_sc_smem[stage],
                        g.q_sc,
                        coord<typename G::q_sc_tile>{
                            task.batch, qtile_base, task.head, 0},
                        q_full[stage],
                        0x1,
                        0);
                    fp4pv_load_async<
                        dim::ROW, cache_policy::NORMAL, C>(
                        q_sc_smem[stage],
                        g.q_sc,
                        coord<typename G::q_sc_tile>{
                            task.batch, qtile_base + 1, task.head, 0},
                        q_full[stage],
                        0x2,
                        0);
                } else {
                    fp4pv_expect_bytes<C>(
                        q_full[stage],
                        sizeof(typename G::q_tile) +
                            sizeof(typename G::q_sc_tile));
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        q_smem[stage],
                        g.q,
                        {task.batch, task.head, qtile, 0},
                        q_full[stage]);
                    tma::load_async<
                        dim::ROW, cache_policy::NORMAL>(
                        q_sc_smem[stage],
                        g.q_sc,
                        {task.batch, qtile, task.head, 0},
                        q_full[stage]);
                }
            }
        };

        for (int logical_job = hao_direct_logical_job_start<C>();
             logical_job < C::LOGICAL_JOBS;
             logical_job += hao_direct_logical_job_stride<C>()) {
            const hao_direct_task task =
                hao_direct_decode_task<C>(logical_job);
            const int key_tiles =
                hao_direct_key_tiles<C>(task);
            if (leader) {
                hao_direct_n96_lifecycle_stamp<C>(g, 62, 10);
                hao_direct_group2_trap<C>(g, 10);
            }
            hao_direct_n96_lifecycle_stamp<C>(
                g, 36, logical_job + 1);
            hao_direct_n96_lifecycle_stamp<C>(g, 0, 1);
            load_q(task, 0, task.qtile0);
            if (leader) {
                hao_direct_n96_lifecycle_stamp<C>(g, 62, 11);
                hao_direct_group2_trap<C>(g, 11);
            }
            hao_direct_n96_lifecycle_stamp<C>(g, 0, 2);
            load_k(task, 0);
            if (leader) {
                hao_direct_n96_lifecycle_stamp<C>(g, 62, 12);
                hao_direct_group2_trap<C>(g, 12);
            }
            hao_direct_n96_lifecycle_stamp<C>(g, 0, 3);
            if constexpr (
                C::QUERY_STAGES == 2 &&
                !C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY) {
                load_q(task, 1, task.qtile1);
            }
            q_producer_phase ^= 1;
            load_v(task, 0);
            if (leader) {
                hao_direct_n96_lifecycle_stamp<C>(g, 62, 13);
                hao_direct_group2_trap<C>(g, 13);
            }
            hao_direct_n96_lifecycle_stamp<C>(g, 0, 4);
            #pragma unroll 1
            for (int n = 1; n < key_tiles; ++n) {
                load_k(task, n);
                load_v(task, n);
            }
            hao_direct_n96_lifecycle_stamp<C>(g, 0, 5);
            if (leader) {
                hao_direct_n96_lifecycle_stamp<C>(g, 62, 14);
                hao_direct_group2_trap<C>(g, 14);
            }
        }
    } else if ((warp_id == 12 ||
                (C::HAO_DIRECT_MX_DUAL_ISSUER && warp_id == 15)) &&
               (!C::HAO_DIRECT_SM103_GROUP2 || cta_rank == 0)) {
        if (warp::elect_leader()) {
            hao_direct_n96_lifecycle_stamp<C>(g, 55, 18);
        }
        if constexpr (!use_dense_producer_registers) {
            warpgroup::decrease_registers<C::PRODUCER_REGS>();
        }
        const bool leader = warp::elect_leader();
        if (leader) {
            hao_direct_n96_lifecycle_stamp<C>(g, 55, 19);
        }
        int q_consumer_phase = 0;
        int kv_consumer_item = 0;
        int p_phase = 0;
        int sfqk_phase = 0;
        int qk_scale_phase = 0;
        int group2_qk_issues = 0;
        int group2_output_phase = 0;
        int output_empty_phase = 1;
        int n96_mma_phase = 0;
        int d64_v_overwrite_phase = 0;
        const uint32_t issue_scale_base0 =
            C::HAO_DIRECT_D64_COMPACT_P
                ? static_cast<uint32_t>(D64_P_SCALE0 - 32)
                : (C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY ||
                   C::HAO_DIRECT_D64_DETACHED_P)
                ? static_cast<uint32_t>(DOUBLE_SCORE_SCALE0)
                : C::HAO_DIRECT_SM103_N256
                ? score0.addr +
                      (C::HAO_DIRECT_SM103_N192_DEDICATED_P0
                           ? 488
                           : (C::Nb == 192 ? 448 : 384))
                : (C::HAO_DIRECT_N96_DUAL_QUERY
                       ? static_cast<uint32_t>(S0 + 96)
                       : (C::HAO_DIRECT_TWO_RESIDENT_D128
                              ? score0.addr + 224
                              : static_cast<uint32_t>(S0)));
        const uint32_t issue_scale_base1 =
            C::HAO_DIRECT_D64_COMPACT_P
                ? static_cast<uint32_t>(D64_P_SCALE1 - 32)
                : (C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY ||
                   C::HAO_DIRECT_D64_DETACHED_P)
                ? static_cast<uint32_t>(DOUBLE_SCORE_SCALE1)
                : C::HAO_DIRECT_N96_DUAL_QUERY
                ? static_cast<uint32_t>(S1 + 96)
                : C::HAO_DIRECT_TWO_RESIDENT_D128
                ? score1.addr + 224
                : static_cast<uint32_t>(S1);

        auto wait_kv_item = [&](int item) {
            const int slot = item % C::KV_STAGES;
            const int phase =
                (item / C::KV_STAGES) & 1;
            if (leader) {
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 38, 1000 + item);
                if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    tma::cluster::wait(kv_full[slot], phase);
                } else {
                    hao_direct_fp4pv_wait(kv_full[slot], phase);
                }
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 38, 2000 + item);
                if constexpr (C::HAO_DIRECT_N96_SPLIT_KV_TMA) {
                    if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                        tma::cluster::wait(
                            kv_scale_full[slot], phase);
                    } else {
                        hao_direct_fp4pv_wait(
                            kv_scale_full[slot], phase);
                    }
                }
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 38, 3000 + item);
            }
            return slot;
        };
        auto issue_qk = [&]<int Stage>(
            int k_slot, int sf_phase) {
            if (leader) {
                if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    // Diagnostic -50 keeps the complete software lifecycle
                    // but replaces reused-score QK with a completion token.
                    if (group2_qk_issues != 0 &&
                        (g.group2_trap_stage == -50 ||
                         g.group2_trap_stage == -52)) {
                        detail::tcgen05::commit<2>(score_full[Stage]);
                        ++group2_qk_issues;
                        return;
                    }
                }
                if constexpr (
                    !C::HAO_DIRECT_N96_DUAL_QUERY &&
                    !C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY) {
                    hao_direct_fp4pv_wait(
                        sfqk_load[Stage], sf_phase);
                }
                if constexpr (
                    (C::HAO_DIRECT_SCALE_COPY_CEILING_MASK & 1) != 0) {
                    if constexpr (Stage == 0) {
                        hao_direct_issue_qk_nvfp4_no_scale_copy_ceiling<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            S1,
                            score_full[0]);
                    } else {
                        hao_direct_issue_qk_nvfp4_no_scale_copy_ceiling<C>(
                            score1,
                            q_smem[1],
                            kv_payload[k_slot].k,
                            S0,
                            score_full[1]);
                    }
                } else if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    constexpr uint32_t ScaleBase =
                        C::QUERY_STAGES == 1
                            ? 256
                            : (Stage == 0 ? S1 : S0);
                    QKScale q_sc(ScaleBase);
                    QKScale k_sc(ScaleBase + 16);
                    fp4pv_issue_qk_chunked_cluster<C>(
                        Stage == 0 ? score0 : score1,
                        q_smem[Stage],
                        kv_payload[k_slot].k,
                        q_sc_smem[Stage],
                        kv_scale[k_slot].k,
                        q_sc,
                        k_sc,
                        score_full[Stage]);
                } else if constexpr (Stage == 0) {
                    if constexpr (C::HAO_DIRECT_N96_DUAL_QUERY) {
                        hao_direct_issue_qk_nvfp4_n96<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            q_sc_smem[0],
                            kv_scale[k_slot].k,
                            issue_scale_base0,
                            score_full[0]);
                    } else if constexpr (C::Dqk == 64) {
                        static_assert(C::HAO_DIRECT_NVFP4_QK);
                        QKScale q_sc(S1);
                        QKScale k_sc(S1 + 16);
                        fp4pv_issue_qk_chunked_ranklocal<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            q_sc_smem[0],
                            kv_scale[k_slot].k,
                            q_sc,
                            k_sc,
                            score_full[0]);
                    } else if constexpr (C::HAO_DIRECT_NVFP4_QK) {
                        hao_direct_issue_qk_nvfp4_compact_scales<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            q_sc_smem[0],
                            kv_scale[k_slot].k,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? issue_scale_base0
                                : static_cast<uint32_t>(S1),
                            score_full[0]);
                    } else {
                        hao_direct_issue_qk_mxfp4_compact_scales<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            q_sc_smem[0],
                            kv_scale[k_slot].k,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? issue_scale_base0
                                : static_cast<uint32_t>(S1),
                            score_full[0]);
                    }
                } else {
                    if constexpr (C::HAO_DIRECT_N96_DUAL_QUERY) {
                        hao_direct_issue_qk_nvfp4_n96<C>(
                            score1,
                            q_smem[1],
                            kv_payload[k_slot].k,
                            q_sc_smem[1],
                            kv_scale[k_slot].k,
                            issue_scale_base1,
                            score_full[1]);
                    } else if constexpr (C::Dqk == 64) {
                        static_assert(C::HAO_DIRECT_NVFP4_QK);
                        QKScale q_sc(S0);
                        QKScale k_sc(S0 + 16);
                        fp4pv_issue_qk_chunked_ranklocal<C>(
                            score1,
                            q_smem[1],
                            kv_payload[k_slot].k,
                            q_sc_smem[1],
                            kv_scale[k_slot].k,
                            q_sc,
                            k_sc,
                            score_full[1]);
                    } else if constexpr (C::HAO_DIRECT_NVFP4_QK) {
                        hao_direct_issue_qk_nvfp4_compact_scales<C>(
                            score1,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? q_smem[0]
                                : q_smem[1],
                            kv_payload[k_slot].k,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? q_sc_smem[0]
                                : q_sc_smem[1],
                            kv_scale[k_slot].k,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? issue_scale_base1
                                : issue_scale_base0,
                            score_full[1]);
                    } else {
                        hao_direct_issue_qk_mxfp4_compact_scales<C>(
                            score1,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? q_smem[0]
                                : q_smem[1],
                            kv_payload[k_slot].k,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? q_sc_smem[0]
                                : q_sc_smem[1],
                            kv_scale[k_slot].k,
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? issue_scale_base1
                                : static_cast<uint32_t>(S0),
                            score_full[1]);
                    }
                }
                if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    ++group2_qk_issues;
                }
            }
        };
        auto preload_qk_scales = [&]<int Stage>(
            int k_slot, int sf_phase, int scale_slot) {
            if constexpr (
                C::HAO_DIRECT_MX_QK_SCALE_PRELOAD &&
                (C::HAO_DIRECT_MX_QK_SCALE_PRELOAD_MASK &
                 (1 << Stage))) {
                if (leader) {
                    if constexpr (
                        C::HAO_DIRECT_MX_QK_SCALE_OFFLOAD) {
                        hao_direct_fp4pv_wait(
                            qk_scale_ready[Stage][scale_slot],
                            qk_scale_phase);
                    } else {
                        hao_direct_fp4pv_wait(
                            sfqk_load[Stage], sf_phase);
                        if constexpr (
                            (C::HAO_DIRECT_SCALE_COPY_CEILING_MASK & 1) != 0) {
                            // Preserve the lifetime wait while removing only
                            // the TMEM scale-copy commands.
                        } else if constexpr (Stage == 0) {
                            hao_direct_preload_qk_nvfp4_compact_scales<C>(
                                q_sc_smem[0],
                                kv_scale[k_slot].k,
                                S1);
                        } else {
                            hao_direct_preload_qk_nvfp4_compact_scales<C>(
                                q_sc_smem[1],
                                kv_scale[k_slot].k,
                                S0);
                        }
                    }
                }
            }
        };
        auto issue_qk_preloaded = [&]<int Stage>(int k_slot) {
            if constexpr (
                (C::HAO_DIRECT_SCALE_COPY_CEILING_MASK & 1) != 0) {
                if (leader) {
                    if constexpr (Stage == 0) {
                        hao_direct_issue_qk_nvfp4_no_scale_copy_ceiling<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            S1,
                            score_full[0]);
                    } else {
                        hao_direct_issue_qk_nvfp4_no_scale_copy_ceiling<C>(
                            score1,
                            q_smem[1],
                            kv_payload[k_slot].k,
                            S0,
                            score_full[1]);
                    }
                }
            } else if constexpr (
                C::HAO_DIRECT_MX_QK_SCALE_PRELOAD &&
                (C::HAO_DIRECT_MX_QK_SCALE_PRELOAD_MASK &
                 (1 << Stage))) {
                if (leader) {
                    if constexpr (Stage == 0) {
                        hao_direct_issue_qk_nvfp4_preloaded_scales<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            q_sc_smem[0],
                            kv_scale[k_slot].k,
                            issue_scale_base1,
                            score_full[0]);
                    } else {
                        hao_direct_issue_qk_nvfp4_preloaded_scales<C>(
                            score1,
                            q_smem[1],
                            kv_payload[k_slot].k,
                            q_sc_smem[1],
                            kv_scale[k_slot].k,
                            S0,
                            score_full[1]);
                    }
                }
            } else {
                issue_qk.template operator()<Stage>(
                    k_slot, sfqk_phase);
            }
        };
        auto wait_nv_denom_loaded = [&](int stage) {
            if constexpr (C::HAO_DIRECT_DENOM_CORR_WG) {
                if (leader) {
                    hao_direct_fp4pv_wait(
                        nv_denom_loaded[stage], p_phase);
                }
            }
        };
        auto issue_pv = [&]<int Stage>(
            int v_slot,
            bool accumulate,
            int p_item = 0,
            bool release_overwrite = false) {
            if (leader) {
                P p_issue = Stage == 0 ? p0 : p1;
                if constexpr (
                    C::HAO_DIRECT_D64_TRIPLE_P &&
                    C::HAO_DIRECT_D64_TRIPLE_P_STAGE == Stage) {
                    if ((p_item & 1) != 0) {
                        p_issue = d64_p2;
                    }
                }
                if constexpr (
                    C::HAO_DIRECT_NV_ISSUER_V_SCALE_PREFETCH_MASK != 0) {
                    constexpr uint32_t VScaleBase =
                        Stage == 0 ? S0 : S1;
                    if constexpr (
                        (C::HAO_DIRECT_NV_ISSUER_V_SCALE_PREFETCH_MASK &
                         0x1) != 0) {
                        hao_direct_load_nvfp4_scale_ranklocal<0>(
                            VScaleBase + 8,
                            kv_scale[v_slot].v);
                    }
                    if constexpr (
                        (C::HAO_DIRECT_NV_ISSUER_V_SCALE_PREFETCH_MASK &
                         0x2) != 0) {
                        hao_direct_load_nvfp4_scale_ranklocal<1>(
                            VScaleBase + 12,
                            kv_scale[v_slot].v);
                    }
                }
                hao_direct_fp4pv_wait(
                    p_first_o_rescaled[Stage],
                    p_phase);
                if constexpr (C::HAO_DIRECT_DENSE_COMBINED_P) {
                    // tcgen05.cp reads the P scales through the async proxy.
                    fp4pv_publish_shared_backing_proxy_only();
                }
                if constexpr (
                    C::HAO_DIRECT_MXFP4_PV ||
                    ((C::HAO_DIRECT_NV_SOFTMAX_V_SCALE_PREFETCH_MASK |
                      C::HAO_DIRECT_MX_SOFTMAX_V_SCALE_PREFETCH_MASK) &
                     (1 << Stage)) != 0) {
                    tensor_after_thread_sync();
                }
                if constexpr (C::HAO_DIRECT_SM103_GROUP2) {
                    // Diagnostic -51 preserves publication and output
                    // lifetimes while suppressing the native group2 PV.
                    if (g.group2_trap_stage != -51 &&
                        g.group2_trap_stage != -52) {
                        hao_direct_issue_pv_mxfp4_group2_n128<C>(
                            Stage == 0 ? output0 : output1,
                            Stage == 0 ? p0 : p1,
                            kv_payload[v_slot].v,
                            p_sc_smem[Stage],
                            kv_scale[v_slot].v,
                            Stage == 0
                                ? issue_scale_base0
                                : issue_scale_base1,
                            p_tail[Stage],
                            p_phase,
                            accumulate);
                    }
                } else if constexpr (Stage == 0) {
                    if constexpr (C::HAO_DIRECT_N96_DUAL_QUERY) {
                        hao_direct_issue_pv_mxfp4_k96<
                            C, -1, false>(
                                output0,
                                p0,
                                kv_payload[v_slot].v,
                                p_sc_smem[0],
                                kv_scale[v_slot].v,
                                issue_scale_base0,
                                score_full[0],
                                accumulate);
                    } else if constexpr (C::HAO_DIRECT_SPARSE_PV) {
                        hao_direct_issue_pv_sparse_nvfp4_n128<C>(
                            output0,
                            p0,
                            kv_payload[v_slot].v,
                            kv_scale[v_slot].v,
                            S0 + 32,
                            S0 + 48,
                            p_tail[0],
                            p_phase,
                            accumulate);
                    } else if constexpr (C::HAO_DIRECT_NVFP4_PV) {
                        hao_direct_issue_pv_nvfp4_n128<C, 0>(
                            output0,
                            p0,
                            kv_payload[v_slot].v,
                            p_sc_smem[0],
                            kv_scale[v_slot].v,
                            S0,
                            S0,
                            p_tail[0],
                            p_phase,
                            accumulate);
                    } else {
                        hao_direct_issue_pv_mxfp4_n128<C, 0>(
                            output0,
                            p_issue,
                            kv_payload[v_slot].v,
                            p_sc_smem[0],
                            kv_scale[v_slot].v,
                            issue_scale_base0,
                            C::HAO_DIRECT_D64_COMPACT_P
                                ? static_cast<uint32_t>(D64_SHARED_V_SCALE)
                                : issue_scale_base0 + 16,
                            p_tail[0],
                            p_phase,
                            d64_p_first_reusable[0],
                            d64_p_tail_reusable[0],
                            accumulate,
                            false);
                    }
                } else {
                    if constexpr (C::HAO_DIRECT_N96_DUAL_QUERY) {
                        hao_direct_issue_pv_mxfp4_k96<
                            C, -1, false>(
                                output1,
                                p1,
                                kv_payload[v_slot].v,
                                p_sc_smem[1],
                                kv_scale[v_slot].v,
                                issue_scale_base1,
                                score_full[1],
                                accumulate);
                    } else if constexpr (C::HAO_DIRECT_SPARSE_PV) {
                        hao_direct_issue_pv_sparse_nvfp4_n128<C>(
                            output1,
                            p1,
                            kv_payload[v_slot].v,
                            kv_scale[v_slot].v,
                            S1 + 32,
                            S1 + 48,
                            p_tail[1],
                            p_phase,
                            accumulate);
                    } else if constexpr (C::HAO_DIRECT_NVFP4_PV) {
                        hao_direct_issue_pv_nvfp4_n128<C, 1>(
                            output1,
                            p1,
                            kv_payload[v_slot].v,
                            p_sc_smem[1],
                            kv_scale[v_slot].v,
                            S1,
                            C::HAO_DIRECT_NV_REUSE_V_SCALE ? S0 : S1,
                            p_tail[1],
                            p_phase,
                            accumulate);
                        if constexpr (
                            C::HAO_DIRECT_NV_REUSE_V_SCALE) {
                            tensor_before_thread_sync();
                        }
                    } else {
                        if constexpr (
                            C::HAO_DIRECT_D64_V1_OVERWRITE_SYNC) {
                            if (release_overwrite) {
                                hao_direct_fp4pv_wait(
                                    d64_p_first_reusable[0],
                                    d64_v_overwrite_phase);
                                tensor_after_thread_sync();
                                d64_v_overwrite_phase ^= 1;
                            }
                        }
                        hao_direct_issue_pv_mxfp4_n128<C, 1>(
                            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY
                                ? output0
                                : output1,
                            p_issue,
                            kv_payload[v_slot].v,
                            p_sc_smem[1],
                            kv_scale[v_slot].v,
                            issue_scale_base1,
                            C::HAO_DIRECT_D64_V1_OVERWRITE_P0_SCALE
                                ? (C::HAO_DIRECT_D64_V1_OVERWRITE_SYNC &&
                                           !release_overwrite
                                       ? static_cast<uint32_t>(
                                             D64_SHARED_V_SCALE)
                                       : static_cast<uint32_t>(
                                             D64_P_SCALE0 +
                                             C::HAO_DIRECT_D64_V1_OVERWRITE_OFFSET))
                                : C::HAO_DIRECT_D64_TEMPORAL_V1_SCALE
                                ? static_cast<uint32_t>(S1)
                                : C::HAO_DIRECT_D64_COMPACT_P
                                ? static_cast<uint32_t>(D64_SHARED_V_SCALE)
                                : issue_scale_base1 + 16,
                            p_tail[1],
                            p_phase,
                            d64_p_first_reusable[
                                C::HAO_DIRECT_D64_V1_OVERWRITE_P0_SCALE
                                    ? 0
                                    : 1],
                            d64_p_tail_reusable[
                                C::HAO_DIRECT_D64_V1_OVERWRITE_P0_SCALE
                                    ? 0
                                    : 1],
                            accumulate,
                            release_overwrite);
                    }
                }
            }
        };
        auto issue_pv_first = [&]<int Stage>(
            int v_slot, bool accumulate) {
            if (leader) {
                hao_direct_fp4pv_wait(
                    p_first_o_rescaled[Stage],
                    p_phase);
                if constexpr (
                    (C::HAO_DIRECT_MX_SOFTMAX_V_SCALE_PREFETCH_MASK &
                     (1 << Stage)) != 0) {
                    tensor_after_thread_sync();
                }
                if constexpr (Stage == 0) {
                    hao_direct_issue_pv_mxfp4_first<C, 0>(
                        output0,
                        p0,
                        kv_payload[v_slot].v,
                        p_sc_smem[0],
                        kv_scale[v_slot].v,
                        issue_scale_base0,
                        accumulate);
                } else {
                    hao_direct_issue_pv_mxfp4_first<C, 1>(
                        output1,
                        p1,
                        kv_payload[v_slot].v,
                        p_sc_smem[1],
                        kv_scale[v_slot].v,
                        issue_scale_base1,
                        accumulate);
                }
            }
        };
        auto issue_pv_tail = [&]<int Stage>(int v_slot) {
            if (leader) {
                if constexpr (Stage == 0) {
                    hao_direct_issue_pv_mxfp4_tail<C>(
                        output0,
                        p0,
                        kv_payload[v_slot].v,
                        p_sc_smem[0],
                        issue_scale_base0,
                        p_tail[0],
                        p_phase);
                } else {
                    hao_direct_issue_pv_mxfp4_tail<C>(
                        output1,
                        p1,
                        kv_payload[v_slot].v,
                        p_sc_smem[1],
                        issue_scale_base1,
                        p_tail[1],
                        p_phase);
                }
            }
        };

        if constexpr (C::HAO_DIRECT_SHARED_P_LOOKAHEAD) {
            int scores_read_phase[2] = {0, 0};
            auto wait_for_scores = [&]<int Stage>() {
                if (leader) {
                    hao_direct_fp4pv_wait(shared_p_scores_read[Stage], scores_read_phase[Stage]);
                }
                scores_read_phase[Stage] ^= 1;
            };
            auto issue_shared_pv = [&]<int Stage, bool OppositeScaleBank>(int v_slot, int n) {
                if (leader) {
                    hao_direct_fp4pv_wait(p_first_o_rescaled[Stage], p_phase);
                    tensor_after_thread_sync();
                    constexpr uint32_t ScaleBase = ((Stage == 0) ^ OppositeScaleBank) ? S0 : S1;
                    hao_direct_issue_pv_shared_mxfp4_n128<C>(
                        Stage == 0 ? output0 : output1, shared_p[Stage], kv_payload[v_slot].v,
                        p_sc_smem[Stage], kv_scale[v_slot].v, ScaleBase, n != 0);
                    detail::tcgen05::commit<1>(shared_p_pv_done[Stage]);
                }
            };
            for (int job = hao_direct_logical_job_start<C>(); job < C::LOGICAL_JOBS;
                 job += hao_direct_logical_job_stride<C>()) {
                const int first_k = wait_kv_item(kv_consumer_item++);
                if (leader) hao_direct_fp4pv_wait(q_full[0], q_consumer_phase);
                issue_qk.template operator()<0>(first_k, sfqk_phase);
                if (leader) hao_direct_fp4pv_wait(q_full[1], q_consumer_phase);
                issue_qk.template operator()<1>(first_k, sfqk_phase);
                if (leader) detail::tcgen05::commit<1>(kv_empty_at(first_k));
                q_consumer_phase ^= 1;
                sfqk_phase ^= 1;

                for (int n = 0; n + 1 < C::N_TILES; ++n) {
                    const int v_slot = wait_kv_item(kv_consumer_item);
                    const int next_k = wait_kv_item(kv_consumer_item + 1);
                    // All raw scores are in registers; the next QK can overwrite
                    // this score bank while software completes the current SMEM P.
                    wait_for_scores.template operator()<0>();
                    issue_qk.template operator()<0>(next_k, sfqk_phase);
                    issue_shared_pv.template operator()<0, true>(v_slot, n);
                    wait_for_scores.template operator()<1>();
                    issue_qk.template operator()<1>(next_k, sfqk_phase);
                    issue_shared_pv.template operator()<1, true>(v_slot, n);
                    if (leader) {
                        detail::tcgen05::commit<1>(kv_empty_at(v_slot));
                        detail::tcgen05::commit<1>(kv_empty_at(next_k));
                    }
                    kv_consumer_item += 2;
                    sfqk_phase ^= 1;
                    p_phase ^= 1;
                }

                const int last_v = wait_kv_item(kv_consumer_item++);
                wait_for_scores.template operator()<0>();
                issue_shared_pv.template operator()<0, false>(last_v, C::N_TILES - 1);
                if (leader) detail::tcgen05::commit<1>(output_full[0]);
                wait_for_scores.template operator()<1>();
                issue_shared_pv.template operator()<1, false>(last_v, C::N_TILES - 1);
                if (leader) {
                    detail::tcgen05::commit<1>(output_full[1]);
                    detail::tcgen05::commit<1>(kv_empty_at(last_v));
                    // Do not allow the persistent producer to install the next
                    // query pair until every QK that references this pair retired.
                    hao_direct_fp4pv_wait(shared_p_pv_done[1], p_phase);
                    tensor_after_thread_sync();
                    arrive(q_empty[0]);
                    arrive(q_empty[1]);
                }
                p_phase ^= 1;
            }
        } else if constexpr (
            C::HAO_DIRECT_SM103_GROUP2 &&
            C::QUERY_STAGES == 1) {
            static_assert(!C::HAO_DIRECT_DENOM_CORR_WG);
            for (int logical_job = hao_direct_logical_job_start<C>();
                 logical_job < C::LOGICAL_JOBS;
                 logical_job += hao_direct_logical_job_stride<C>()) {
                if (leader) {
                    hao_direct_n96_lifecycle_stamp<C>(g, 61, 20);
                    hao_direct_group2_trap<C>(g, 20);
                }
                if (leader) {
                    tma::cluster::wait(
                        q_full[0], q_consumer_phase);
                    hao_direct_n96_lifecycle_stamp<C>(g, 61, 21);
                    hao_direct_group2_trap<C>(g, 21);
                }
                const int first_k_slot =
                    wait_kv_item(kv_consumer_item);
                if (leader) {
                    hao_direct_n96_lifecycle_stamp<C>(g, 61, 22);
                    hao_direct_group2_trap<C>(g, 22);
                }
                issue_qk.template operator()<0>(
                    first_k_slot, sfqk_phase);
                if (leader) {
                    hao_direct_n96_lifecycle_stamp<C>(g, 61, 23);
                    hao_direct_group2_trap<C>(g, 23);
                }
                if (leader) {
                    hao_direct_fp4pv_wait(
                        score_full[0], sfqk_phase);
                    arrive(kv_empty_at(first_k_slot));
                }
                ++kv_consumer_item;
                q_consumer_phase ^= 1;
                sfqk_phase ^= 1;

                #pragma unroll 1
                for (int n = 0; n + 1 < C::N_TILES; ++n) {
                    const int v_slot =
                        wait_kv_item(kv_consumer_item);
                    hao_direct_group2_trap<C>(g, 120);
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[0],
                                output_empty_phase);
                        }
                    }
                    hao_direct_group2_trap<C>(g, 121);
                    issue_pv.template operator()<0>(
                        v_slot, n != 0);
                    hao_direct_group2_trap<C>(g, 122);
                    if (leader) {
                        detail::tcgen05::commit<2>(
                            group2_pv_reuse_at(v_slot));
                        hao_direct_fp4pv_wait(
                            group2_pv_reuse_at(v_slot), p_phase);
                        arrive(kv_empty_at(v_slot));
                    }

                    const int k_slot =
                        wait_kv_item(kv_consumer_item + 1);
                    hao_direct_group2_trap<C>(g, 123);
                    issue_qk.template operator()<0>(
                        k_slot, sfqk_phase);
                    hao_direct_group2_trap<C>(g, 124);
                    if (leader) {
                        hao_direct_fp4pv_wait(
                            score_full[0], sfqk_phase);
                        arrive(kv_empty_at(k_slot));
                    }
                    hao_direct_group2_trap<C>(g, 125);
                    kv_consumer_item += 2;
                    p_phase ^= 1;
                    sfqk_phase ^= 1;
                }

                if (leader) {
                    arrive(q_empty[0]);
                }
                hao_direct_group2_trap<C>(g, 126);
                const int final_v_slot =
                    wait_kv_item(kv_consumer_item);
                hao_direct_group2_trap<C>(g, 127);
                if constexpr (
                    C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS &&
                    C::N_TILES == 1) {
                    if (leader) {
                        hao_direct_fp4pv_wait(
                            output_empty[0], output_empty_phase);
                    }
                }
                hao_direct_group2_trap<C>(g, 128);
                issue_pv.template operator()<0>(
                    final_v_slot, C::N_TILES != 1);
                hao_direct_group2_trap<C>(g, 129);
                if (leader) {
                    hao_direct_n96_lifecycle_stamp<C>(g, 61, 24);
                    hao_direct_group2_trap<C>(g, 24);
                }
                if (leader) {
                    detail::tcgen05::commit<2>(output_full[0]);
                    hao_direct_fp4pv_wait(
                        output_full[0], group2_output_phase);
                    arrive(group2_pv_reuse_at(final_v_slot));
                }
                group2_output_phase ^= 1;
                hao_direct_group2_trap<C>(g, 130);
                ++kv_consumer_item;
                p_phase ^= 1;
                if constexpr (
                    C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                    output_empty_phase ^= 1;
                }
                if (leader) {
                    hao_direct_n96_lifecycle_stamp<C>(g, 61, 25);
                    hao_direct_group2_trap<C>(g, 25);
                }
            }
        } else if constexpr (
            C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY) {
            static_assert(C::QUERY_STAGES == 2);
            static_assert(C::HAO_DIRECT_FIXED_P_CEILING);
            static_assert(C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS);
            int p_stage_phase[2] = {0, 0};

            for (int logical_job = hao_direct_logical_job_start<C>();
                 logical_job < C::LOGICAL_JOBS;
                 logical_job += hao_direct_logical_job_stride<C>()) {
                if (leader) {
                    hao_direct_fp4pv_wait(
                        q_full[0], q_consumer_phase);
                    hao_direct_fp4pv_wait(
                        output_empty[0], output_empty_phase);
                }

                const int first_k_slot =
                    wait_kv_item(kv_consumer_item);
                issue_qk.template operator()<0>(first_k_slot, 0);
                if (leader) {
                    detail::tcgen05::commit<1>(
                        kv_empty_at(first_k_slot));
                }
                ++kv_consumer_item;

                #pragma unroll 1
                for (int n = 0; n + 1 < C::N_TILES; ++n) {
                    const int v_slot =
                        wait_kv_item(kv_consumer_item);
                    const int next_k_slot =
                        wait_kv_item(kv_consumer_item + 1);
                    const int stage = n & 1;

                    // Queue the other score before consuming this P. On the
                    // next iteration, score reuse is ordered behind the PV
                    // command that consumed the previous contents.
                    if (stage == 0) {
                        issue_qk.template operator()<1>(
                            next_k_slot, 0);
                        p_phase = p_stage_phase[0];
                        issue_pv.template operator()<0>(
                            v_slot, n != 0);
                    } else {
                        issue_qk.template operator()<0>(
                            next_k_slot, 0);
                        p_phase = p_stage_phase[1];
                        issue_pv.template operator()<1>(
                            v_slot, true);
                    }
                    if (leader) {
                        detail::tcgen05::commit<1>(
                            kv_empty_at(v_slot));
                        detail::tcgen05::commit<1>(
                            kv_empty_at(next_k_slot));
                    }
                    p_stage_phase[stage] ^= 1;
                    kv_consumer_item += 2;
                }

                const int final_stage = (C::N_TILES - 1) & 1;
                const int final_v_slot =
                    wait_kv_item(kv_consumer_item);
                if (final_stage == 0) {
                    p_phase = p_stage_phase[0];
                    issue_pv.template operator()<0>(
                        final_v_slot, C::N_TILES != 1);
                } else {
                    p_phase = p_stage_phase[1];
                    issue_pv.template operator()<1>(
                        final_v_slot, true);
                }
                if (leader) {
                    detail::tcgen05::commit<1>(output_full[0]);
                    detail::tcgen05::commit<1>(
                        kv_empty_at(final_v_slot));
                    detail::tcgen05::commit<1>(q_empty[0]);
                }
                p_stage_phase[final_stage] ^= 1;
                ++kv_consumer_item;
                q_consumer_phase ^= 1;
                output_empty_phase ^= 1;
            }
        } else if constexpr (C::HAO_DIRECT_SM103_N256) {
            static_assert(!C::HAO_DIRECT_DENOM_CORR_WG);
            int n256_prefix_saved_phase[2] = {0, 0};
            for (int logical_job = hao_direct_logical_job_start<C>();
                 logical_job < C::LOGICAL_JOBS;
                 logical_job += hao_direct_logical_job_stride<C>()) {
                if (leader) {
                    hao_direct_fp4pv_wait(
                        q_full[0], q_consumer_phase);
                    if constexpr (
                        C::HAO_DIRECT_SM103_N256_DUAL_QUERY) {
                        hao_direct_fp4pv_wait(
                            q_full[1], q_consumer_phase);
                    }
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        hao_direct_fp4pv_wait(
                            output_empty[0], output_empty_phase);
                        if constexpr (
                            C::HAO_DIRECT_SM103_N256_DUAL_QUERY) {
                            hao_direct_fp4pv_wait(
                                output_empty[1], output_empty_phase);
                        }
                    }
                }

                #pragma unroll 1
                for (int n = 0; n < C::N_TILES; ++n) {
                    if constexpr (
                        C::HAO_DIRECT_SM103_N256_DUAL_QUERY) {
                        if (C::Nb == 256 && n != 0 && leader) {
                            constexpr int PrefixStage =
                                C::HAO_DIRECT_SM103_N256_SPLIT_OUTPUT_SCALES
                                    ? 0
                                    : 1;
                            hao_direct_fp4pv_wait(
                                n256_prefix_saved[PrefixStage],
                                n256_prefix_saved_phase[PrefixStage]);
                            n256_prefix_saved_phase[PrefixStage] ^= 1;
                        }
                    }
                    const int k_slot =
                        wait_kv_item(kv_consumer_item);
                    if (leader) {
                        if constexpr (
                            C::HAO_DIRECT_SM103_N256_DUAL_QUERY) {
                            hao_direct_issue_qk_nvfp4_n256_folded<C>(
                                score0,
                                q_smem[0],
                                kv_payload[k_slot].k,
                                q_sc_smem[0],
                                kv_scale[k_slot].k,
                                C::Nb == 192
                                    ? issue_scale_base0
                                    : (C::HAO_DIRECT_SM103_N256_SPLIT_OUTPUT_SCALES
                                           ? output0.addr
                                           : output1.addr),
                                score_full[0]);
                        } else {
                            hao_direct_issue_qk_nvfp4_n256<C>(
                                score0,
                                q_smem[0],
                                kv_payload[k_slot].k,
                                q_sc_smem[0],
                                kv_scale[k_slot].k,
                                issue_scale_base0,
                                score_full[0]);
                            detail::tcgen05::commit<1>(
                                kv_empty_at(k_slot));
                        }
                    }
                    ++kv_consumer_item;

                    const int v_slot =
                        wait_kv_item(kv_consumer_item);
                    if (leader) {
                        if constexpr (
                            C::HAO_DIRECT_SM103_N192_EARLY_K96 &&
                            !C::HAO_DIRECT_SM103_N192_DEDICATED_P0) {
                            hao_direct_fp4pv_wait(
                                p_first_o_rescaled[0], p_phase);
                        } else {
                            // Dedicated P0 frees score0 only after all six
                            // quarters have moved into the tail. Stage 1 can
                            // still use early K96 once QK1 owns score1.
                            hao_direct_fp4pv_wait(
                                p_tail[0], p_phase);
                        }
                        tensor_after_thread_sync();
                        if constexpr (
                            !C::HAO_DIRECT_SM103_N192_DEDICATED_P0) {
                            hao_direct_issue_pv_mxfp4_n256<C>(
                                output0,
                                p0,
                                kv_payload[v_slot].v,
                                kv_scale[v_slot].v,
                                C::HAO_DIRECT_SM103_N256_DUAL_QUERY
                                    ? score0.addr + 96
                                    : issue_scale_base0,
                                p_tail[0],
                                p_phase,
                                C::HAO_DIRECT_SM103_N256_SPLIT_OUTPUT_SCALES
                                    ? n256_prefix_save_ready[0]
                                    : n96_mma_finished,
                                n != 0);
                            if constexpr (
                                !C::HAO_DIRECT_SM103_N256_CHAIN_QK1) {
                                hao_direct_fp4pv_wait(
                                    n96_mma_finished,
                                    C::HAO_DIRECT_SM103_N256_DIRECT_PV_HANDOFF
                                        ? (n & 1)
                                        : n96_mma_phase);
                                if constexpr (
                                    !C::HAO_DIRECT_SM103_N256_DIRECT_PV_HANDOFF) {
                                    n96_mma_phase ^= 1;
                                }
                            }
                        }
                    }

                    if constexpr (
                        C::HAO_DIRECT_SM103_N256_DUAL_QUERY) {
                        if (leader) {
                            if constexpr (
                                C::HAO_DIRECT_SM103_N256_SPLIT_OUTPUT_SCALES) {
                                if (n != 0) {
                                    hao_direct_fp4pv_wait(
                                        n256_prefix_saved[1],
                                        n256_prefix_saved_phase[1]);
                                    n256_prefix_saved_phase[1] ^= 1;
                                }
                            }
                            hao_direct_issue_qk_nvfp4_n256_folded<C>(
                                score1,
                                q_smem[1],
                                kv_payload[k_slot].k,
                                q_sc_smem[1],
                                kv_scale[k_slot].k,
                                C::Nb == 192
                                    ? issue_scale_base0
                                    : output1.addr,
                                score_full[1]);
                            detail::tcgen05::commit<1>(
                                kv_empty_at(k_slot));
                            if constexpr (
                                C::HAO_DIRECT_SM103_N192_DEDICATED_P0) {
                                // Stage 0 has finished reading score0 and its
                                // packed P lives in the tail. Put QK1 ahead of
                                // PV0 so stage-1 softmax can overlap PV0.
                                hao_direct_issue_pv_mxfp4_n256<C>(
                                    output0,
                                    p0,
                                    kv_payload[v_slot].v,
                                    kv_scale[v_slot].v,
                                    p0.addr + 24,
                                    p_tail[0],
                                    p_phase,
                                    n96_mma_finished,
                                    n != 0);
                            }
                            if constexpr (
                                C::HAO_DIRECT_SM103_N192_EARLY_K96) {
                                hao_direct_fp4pv_wait(
                                    p_first_o_rescaled[1], p_phase);
                            } else {
                                hao_direct_fp4pv_wait(
                                    p_tail[1], p_phase);
                            }
                            if constexpr (
                                C::HAO_DIRECT_SM103_N256_CHAIN_QK1 &&
                                !C::HAO_DIRECT_SM103_N256_SPLIT_OUTPUT_SCALES) {
                                // Stage 1 now has useful score work. Retire
                                // PV0 before reusing the completion phase for
                                // PV1; the TCGEN order depends on the layout.
                                hao_direct_fp4pv_wait(
                                    n96_mma_finished,
                                    C::HAO_DIRECT_SM103_N256_DIRECT_PV_HANDOFF
                                        ? (n & 1)
                                        : n96_mma_phase);
                                if constexpr (
                                    !C::HAO_DIRECT_SM103_N256_DIRECT_PV_HANDOFF) {
                                    n96_mma_phase ^= 1;
                                }
                            }
                            tensor_after_thread_sync();
                            if constexpr (
                                C::HAO_DIRECT_SM103_N256_DIRECT_PV_HANDOFF) {
                                hao_direct_issue_pv_mxfp4_n256<C>(
                                    output1,
                                    p1,
                                    kv_payload[v_slot].v,
                                    kv_scale[v_slot].v,
                                    score1.addr + 96,
                                    p_tail[1],
                                    p_phase,
                                    n256_prefix_save_ready[1],
                                    n != 0);
                            } else {
                                hao_direct_issue_pv_mxfp4_n256<C>(
                                    output1,
                                    p1,
                                    kv_payload[v_slot].v,
                                    kv_scale[v_slot].v,
                                    score1.addr + 96,
                                    p_tail[1],
                                    p_phase,
                                    n96_mma_finished,
                                    n != 0);
                            }
                            detail::tcgen05::commit<1>(
                                kv_empty_at(v_slot));
                            if constexpr (
                                C::HAO_DIRECT_SM103_N256_DIRECT_PV_HANDOFF) {
                                if (n + 1 == C::N_TILES) {
                                    hao_direct_fp4pv_wait(
                                        n256_prefix_save_ready[1],
                                        n & 1);
                                }
                            } else {
                                hao_direct_fp4pv_wait(
                                    n96_mma_finished,
                                    n96_mma_phase);
                                n96_mma_phase ^= 1;
                                if (n + 1 < C::N_TILES) {
                                    arrive(n256_prefix_save_ready[1]);
                                }
                            }
                        }
                    } else if (leader) {
                        detail::tcgen05::commit<1>(
                            kv_empty_at(v_slot));
                    }
                    ++kv_consumer_item;
                    p_phase ^= 1;
                }

                if (leader) {
                    arrive(q_empty[0]);
                    arrive(output_full[0]);
                    if constexpr (
                        C::HAO_DIRECT_SM103_N256_DUAL_QUERY) {
                        arrive(q_empty[1]);
                        arrive(output_full[1]);
                    }
                }
                q_consumer_phase ^= 1;
                if constexpr (
                    C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                    output_empty_phase ^= 1;
                }
            }
        } else if constexpr (C::HAO_DIRECT_TWO_RESIDENT_D128) {
            static_assert(!C::HAO_DIRECT_DENOM_CORR_WG);
            if constexpr (C::HAO_DIRECT_N96_STAGGER_NS > 0) {
                if (int(blockIdx.x) >= C::NUM_SM) {
                    __nanosleep(C::HAO_DIRECT_N96_STAGGER_NS);
                }
            }
            for (int logical_job = hao_direct_logical_job_start<C>();
                 logical_job < C::LOGICAL_JOBS;
                 logical_job += hao_direct_logical_job_stride<C>()) {
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 37, logical_job + 1);
                hao_direct_n96_lifecycle_stamp<C>(g, 1, 1);
                if (leader) {
                    hao_direct_fp4pv_wait(
                        q_full[0], q_consumer_phase);
                    hao_direct_n96_lifecycle_stamp<C>(g, 1, 2);
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        hao_direct_fp4pv_wait(
                            output_empty[0],
                            output_empty_phase);
                        hao_direct_n96_lifecycle_stamp<C>(g, 1, 3);
                    }
                }

                #pragma unroll 1
                for (int n = 0; n < C::N_TILES; ++n) {
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 8 + n, 1);
                    const int k_slot =
                        wait_kv_item(kv_consumer_item);
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 8 + n, 2);
                    if (leader) {
                        hao_direct_issue_qk_nvfp4_n96<C>(
                            score0,
                            q_smem[0],
                            kv_payload[k_slot].k,
                            q_sc_smem[0],
                            kv_scale[k_slot].k,
                            issue_scale_base0,
                            score_full[0]);
                        // Tie slot ownership to the TCGEN operation that
                        // consumes K. This matches the working N128
                        // pipeline and avoids a delayed issuer-side release
                        // being reused as a TMA full-barrier generation.
                        detail::tcgen05::commit<1>(
                            kv_empty_at(k_slot));
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 8 + n, 3);
                        hao_direct_fp4pv_wait(
                            score_full[0], p_phase);
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 8 + n, 4);
                    }
                    ++kv_consumer_item;
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 35, kv_consumer_item);

                    const int v_slot =
                        wait_kv_item(kv_consumer_item);
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 8 + n, 5);
                    if (leader) {
                        hao_direct_fp4pv_wait(
                            p_tail[0], p_phase);
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 8 + n, 6);
                        if (n == 0) {
                            hao_direct_issue_pv_mxfp4_k96<
                                C, 0>(
                                    output0,
                                    p0,
                                    kv_payload[v_slot].v,
                                    p_sc_smem[0],
                                    kv_scale[v_slot].v,
                                    issue_scale_base0,
                                    n96_mma_finished);
                        } else {
                            hao_direct_issue_pv_mxfp4_k96<
                                C, 1>(
                                    output0,
                                    p0,
                                    kv_payload[v_slot].v,
                                    p_sc_smem[0],
                                    kv_scale[v_slot].v,
                                    issue_scale_base0,
                                    n96_mma_finished);
                        }
                        // As above, release V from the TCGEN completion
                        // stream rather than after a second warp-side wait.
                        detail::tcgen05::commit<1>(
                            kv_empty_at(v_slot));
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 8 + n, 7);
                        hao_direct_fp4pv_wait(
                            n96_mma_finished, n96_mma_phase);
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 8 + n, 8);
                    }
                    ++kv_consumer_item;
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 35, kv_consumer_item);
                    p_phase ^= 1;
                    n96_mma_phase ^= 1;
                }

                if (leader) {
                    arrive(q_empty[0]);
                    arrive(output_full[0]);
                }
                hao_direct_n96_lifecycle_stamp<C>(g, 1, 4);
                q_consumer_phase ^= 1;
                if constexpr (
                    C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                    output_empty_phase ^= 1;
                }
            }
        } else {
        if constexpr (C::HAO_DIRECT_MX_DUAL_ISSUER) {
            auto run_stage_issuer = [&]<int Stage>() {
                for (int logical_job = hao_direct_logical_job_start<C>();
                     logical_job < C::LOGICAL_JOBS;
                     logical_job += hao_direct_logical_job_stride<C>()) {
                    if (leader) {
                        hao_direct_fp4pv_wait(
                            q_full[Stage], q_consumer_phase);
                    }

                    const int first_k_slot =
                        wait_kv_item(kv_consumer_item);
                    issue_qk.template operator()<Stage>(
                        first_k_slot, sfqk_phase);
                    if (leader) {
                        detail::tcgen05::commit<1>(
                            kv_empty_at(first_k_slot));
                    }
                    ++kv_consumer_item;
                    q_consumer_phase ^= 1;
                    sfqk_phase ^= 1;

                    #pragma unroll 1
                    for (int n = 0; n + 1 < C::N_TILES; ++n) {
                        const int v_slot =
                            wait_kv_item(kv_consumer_item);
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[Stage],
                                output_empty_phase);
                        }

                        int k_slot;
                        if constexpr (Stage == 0) {
                            const int next_k_item =
                                kv_consumer_item + 1;
                            k_slot = wait_kv_item(next_k_item);
                            preload_qk_scales.template operator()<0>(
                                k_slot, sfqk_phase, n);
                            issue_pv_first.template operator()<0>(
                                v_slot, n != 0);
                            issue_pv_tail.template operator()<0>(v_slot);
                            issue_qk_preloaded.template operator()<0>(
                                k_slot);
                        } else {
                            // Stage 1 can consume P while stage 0 is waiting
                            // for or preloading the next QK scale page. Its QK
                            // helper still waits for stage 0's score-bank lease.
                            issue_pv_first.template operator()<1>(
                                v_slot, n != 0);
                            issue_pv_tail.template operator()<1>(v_slot);
                            const int next_k_item =
                                kv_consumer_item + 1;
                            k_slot = wait_kv_item(next_k_item);
                            issue_qk_preloaded.template operator()<1>(
                                k_slot);
                        }

                        if (leader) {
                            detail::tcgen05::commit<1>(
                                kv_empty_at(v_slot));
                            detail::tcgen05::commit<1>(
                                kv_empty_at(k_slot));
                        }
                        kv_consumer_item += 2;
                        p_phase ^= 1;
                        sfqk_phase ^= 1;
                    }

                    if (leader) {
                        detail::tcgen05::commit<1>(q_empty[Stage]);
                    }

                    const int final_v_slot =
                        wait_kv_item(kv_consumer_item);
                    if constexpr (C::N_TILES == 1) {
                        if (leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[Stage],
                                output_empty_phase);
                        }
                    }
                    issue_pv.template operator()<Stage>(
                        final_v_slot, C::N_TILES != 1);
                    if (leader) {
                        detail::tcgen05::commit<1>(
                            output_full[Stage]);
                        detail::tcgen05::commit<1>(
                            kv_empty_at(final_v_slot));
                    }
                    ++kv_consumer_item;
                    p_phase ^= 1;
                    output_empty_phase ^= 1;
                }
            };

            if (warp_id == 12) {
                run_stage_issuer.template operator()<0>();
            } else {
                run_stage_issuer.template operator()<1>();
            }
        } else {
        for (int logical_job = hao_direct_logical_job_start<C>();
             logical_job < C::LOGICAL_JOBS;
             logical_job += hao_direct_logical_job_stride<C>()) {
            const hao_direct_task task =
                hao_direct_decode_task<C>(logical_job);
            const int key_tiles =
                hao_direct_key_tiles<C>(task);
            const bool direct_stage0_tail_handoff =
                C::N_TILES > 2 &&
                (C::Dqk == 64 || key_tiles > 2);
            hao_direct_n96_lifecycle_stamp<C>(g, 40, 1);
            if (leader) {
                hao_direct_fp4pv_wait(
                    q_full[0], q_consumer_phase);
            }
            hao_direct_n96_lifecycle_stamp<C>(g, 40, 2);
            const int first_k_slot =
                wait_kv_item(kv_consumer_item);
            hao_direct_n96_lifecycle_stamp<C>(g, 40, 3);
            issue_qk.template operator()<0>(
                first_k_slot, sfqk_phase);
            hao_direct_n96_lifecycle_stamp<C>(g, 40, 4);
            if (leader) {
                hao_direct_fp4pv_wait(
                    q_full[1], q_consumer_phase);
            }
            hao_direct_n96_lifecycle_stamp<C>(g, 40, 5);
            issue_qk.template operator()<1>(
                first_k_slot, sfqk_phase);
            hao_direct_n96_lifecycle_stamp<C>(g, 40, 6);
            if (leader) {
                if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
                    detail::tcgen05::commit<C::CLUSTER_SIZE>(
                        kv_empty_at(first_k_slot));
                }
            }
            ++kv_consumer_item;
            q_consumer_phase ^= 1;
            sfqk_phase ^= 1;

            #pragma unroll (dense_key_loop_unroll)
            for (int n = 0; n + 1 < key_tiles; ++n) {
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 41, 100 * n + 1);
                const int v_slot =
                    wait_kv_item(kv_consumer_item);
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 41, 100 * n + 2);
                if constexpr (
                    C::HAO_DIRECT_MX_QK_SCALE_PRELOAD) {
                    const bool skip_stage0_tail_qk =
                        C::HAO_DIRECT_CAUSAL_STAGE0_TAIL_SKIP &&
                        n + 2 == key_tiles;
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[0], output_empty_phase);
                        }
                    }
                    int k_slot;
                    if constexpr (
                        C::HAO_DIRECT_MX_QK_SCALE_PRELOAD_BEFORE_P) {
                        const int next_k_item =
                            kv_consumer_item + 1;
                        k_slot = wait_kv_item(next_k_item);
                        if (skip_stage0_tail_qk) {
                            if (leader) {
                                hao_direct_fp4pv_wait(
                                    sfqk_load[0], sfqk_phase);
                            }
                        } else {
                            preload_qk_scales.template operator()<0>(
                                k_slot, sfqk_phase, n);
                        }
                    }
                    issue_pv_first.template operator()<0>(
                        v_slot, n != 0);

                    if constexpr (
                        !C::HAO_DIRECT_MX_QK_SCALE_PRELOAD_BEFORE_P) {
                        const int next_k_item =
                            kv_consumer_item + 1;
                        k_slot = wait_kv_item(next_k_item);
                        preload_qk_scales.template operator()<0>(
                            k_slot, sfqk_phase, n);
                    }
                    issue_pv_tail.template operator()<0>(v_slot);
                    if (skip_stage0_tail_qk) {
                        if (leader) {
                            if (direct_stage0_tail_handoff) {
                                arrive(sfqk_load[1], 4);
                                arrive(p_first_o_rescaled[0], 4);
                                arrive(p_tail[0], 4);
                            } else {
                                arrive(score_full[0]);
                            }
                        }
                    } else {
                        issue_qk_preloaded.template operator()<0>(k_slot);
                    }

                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[1], output_empty_phase);
                        }
                    }
                    issue_pv_first.template operator()<1>(
                        v_slot, n != 0);
                    preload_qk_scales.template operator()<1>(
                        k_slot, sfqk_phase, n);
                    issue_pv_tail.template operator()<1>(v_slot);
                    issue_qk_preloaded.template operator()<1>(k_slot);
                    if (leader) {
                        if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
                            detail::tcgen05::commit<C::CLUSTER_SIZE>(
                                kv_empty_at(v_slot));
                            detail::tcgen05::commit<C::CLUSTER_SIZE>(
                                kv_empty_at(k_slot));
                        }
                    }
                } else if constexpr (
                    C::HAO_DIRECT_MX_SPLIT_STAGE_PV) {
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[0], output_empty_phase);
                        }
                    }
                    issue_pv_first.template operator()<0>(
                        v_slot, n != 0);
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[1], output_empty_phase);
                        }
                    }
                    issue_pv_first.template operator()<1>(
                        v_slot, n != 0);
                    issue_pv_tail.template operator()<0>(v_slot);

                    const int next_k_item =
                        kv_consumer_item + 1;
                    const int k_slot =
                        wait_kv_item(next_k_item);
                    wait_nv_denom_loaded(0);
                    issue_qk.template operator()<0>(
                        k_slot, sfqk_phase);
                    if (leader) {
                        full_tt_fp8e8m0<16> stage1_v_sc(S1 + 16);
                        hao_direct_load_mxfp4_scale_ranklocal(
                            stage1_v_sc,
                            kv_scale[v_slot].v);
                    }
                    issue_pv_tail.template operator()<1>(v_slot);
                    wait_nv_denom_loaded(1);
                    issue_qk.template operator()<1>(
                        k_slot, sfqk_phase);
                    if (leader) {
                        if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
                            detail::tcgen05::commit<C::CLUSTER_SIZE>(
                                kv_empty_at(v_slot));
                            detail::tcgen05::commit<C::CLUSTER_SIZE>(
                                kv_empty_at(k_slot));
                        }
                    }
                } else {
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[0], output_empty_phase);
                        }
                    }
                    // Detached P permits PV to wait for K/denom and issue
                    // immediately beside the next QK without aliasing S.
                    if constexpr (!C::HAO_DIRECT_D64_DETACHED_P) {
                        issue_pv.template operator()<0>(
                            v_slot, n != 0);
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 41, 100 * n + 3);
                    }
                    const int next_k_item =
                        kv_consumer_item + 1;
                    const int k_slot =
                        wait_kv_item(next_k_item);
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 41, 100 * n + 4);
                    wait_nv_denom_loaded(0);
                    if (C::HAO_DIRECT_CAUSAL_STAGE0_TAIL_SKIP &&
                        n + 2 == key_tiles) {
                        if constexpr (C::HAO_DIRECT_D64_DETACHED_P) {
                            issue_pv.template operator()<0>(
                                v_slot, n != 0, n);
                        }
                        if (leader) {
                            hao_direct_fp4pv_wait(
                                sfqk_load[0], sfqk_phase);
                            if (direct_stage0_tail_handoff) {
                                arrive(sfqk_load[1], 4);
                                arrive(p_first_o_rescaled[0], 4);
                                arrive(p_tail[0], 4);
                            } else {
                                arrive(score_full[0]);
                            }
                        }
                    } else {
                        if constexpr (C::HAO_DIRECT_D64_DETACHED_P) {
                            if constexpr (
                                C::HAO_DIRECT_D64_TRIPLE_P_QK_FIRST &&
                                C::HAO_DIRECT_D64_TRIPLE_P_STAGE == 0) {
                                issue_qk.template operator()<0>(
                                    k_slot, sfqk_phase);
                                issue_pv.template operator()<0>(
                                    v_slot, n != 0, n);
                            } else {
                                issue_pv.template operator()<0>(
                                    v_slot, n != 0, n);
                                issue_qk.template operator()<0>(
                                    k_slot, sfqk_phase);
                            }
                        } else {
                            issue_qk.template operator()<0>(
                                k_slot, sfqk_phase);
                        }
                    }
                    if constexpr (C::HAO_DIRECT_D64_DETACHED_P) {
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 41, 100 * n + 3);
                    }
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 41, 100 * n + 5);

                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        if (n == 0 && leader) {
                            hao_direct_fp4pv_wait(
                                output_empty[1], output_empty_phase);
                        }
                    }
                    if constexpr (!C::HAO_DIRECT_D64_DETACHED_P) {
                        issue_pv.template operator()<1>(
                            v_slot, n != 0);
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 41, 100 * n + 6);
                    }
                    wait_nv_denom_loaded(1);
                    if constexpr (C::HAO_DIRECT_D64_DETACHED_P) {
                        if constexpr (
                            C::HAO_DIRECT_D64_TRIPLE_P_QK_FIRST &&
                            C::HAO_DIRECT_D64_TRIPLE_P_STAGE == 1) {
                            issue_qk.template operator()<1>(
                                k_slot, sfqk_phase);
                            issue_pv.template operator()<1>(
                                v_slot, n != 0, n, true);
                        } else {
                            issue_pv.template operator()<1>(
                                v_slot, n != 0, n, true);
                            issue_qk.template operator()<1>(
                                k_slot, sfqk_phase);
                        }
                    } else {
                        issue_qk.template operator()<1>(
                            k_slot, sfqk_phase);
                    }
                    if constexpr (C::HAO_DIRECT_D64_DETACHED_P) {
                        hao_direct_n96_lifecycle_stamp<C>(
                            g, 41, 100 * n + 6);
                    }
                    hao_direct_n96_lifecycle_stamp<C>(
                        g, 41, 100 * n + 7);
                    if (leader) {
                        if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
                            detail::tcgen05::commit<C::CLUSTER_SIZE>(
                                kv_empty_at(v_slot));
                            detail::tcgen05::commit<C::CLUSTER_SIZE>(
                                kv_empty_at(k_slot));
                        }
                    }
                }

                kv_consumer_item += 2;
                p_phase ^= 1;
                sfqk_phase ^= 1;
            }

            if (leader) {
                if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
                    detail::tcgen05::commit<C::CLUSTER_SIZE>(q_empty[0]);
                    detail::tcgen05::commit<C::CLUSTER_SIZE>(q_empty[1]);
                }
            }

            const int final_v_slot =
                wait_kv_item(kv_consumer_item);
            if (C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS &&
                key_tiles == 1) {
                if (leader) {
                    hao_direct_fp4pv_wait(
                        output_empty[0], output_empty_phase);
                }
            }
            if constexpr (C::HAO_DIRECT_MX_SPLIT_STAGE_PV) {
                issue_pv_first.template operator()<0>(
                    final_v_slot, key_tiles != 1);
                if (C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS &&
                    key_tiles == 1) {
                    if (leader) {
                        hao_direct_fp4pv_wait(
                            output_empty[1], output_empty_phase);
                    }
                }
                issue_pv_first.template operator()<1>(
                    final_v_slot, key_tiles != 1);
                issue_pv_tail.template operator()<0>(final_v_slot);
                if (leader) {
                    detail::tcgen05::commit<C::CLUSTER_SIZE>(
                        output_full[0]);
                }
                issue_pv_tail.template operator()<1>(final_v_slot);
                if (leader) {
                    detail::tcgen05::commit<C::CLUSTER_SIZE>(
                        output_full[1]);
                    if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
                        detail::tcgen05::commit<C::CLUSTER_SIZE>(
                            kv_empty_at(final_v_slot));
                    }
                }
            } else {
                if constexpr (
                    C::HAO_DIRECT_CAUSAL_STAGE0_TAIL_SKIP) {
                    if (leader) {
                        hao_direct_fp4pv_wait(
                            p_first_o_rescaled[0], p_phase);
                        hao_direct_fp4pv_wait(p_tail[0], p_phase);
                    }
                } else {
                    issue_pv.template operator()<0>(
                        final_v_slot, key_tiles != 1, key_tiles - 1);
                }
                if (leader) {
                    detail::tcgen05::commit<C::CLUSTER_SIZE>(
                        output_full[0]);
                }
                if (C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS &&
                    key_tiles == 1) {
                    if (leader) {
                        hao_direct_fp4pv_wait(
                            output_empty[1], output_empty_phase);
                    }
                }
                issue_pv.template operator()<1>(
                    final_v_slot,
                    key_tiles != 1,
                    key_tiles - 1,
                    !C::HAO_DIRECT_CAUSAL_STAGE0_TAIL_SKIP);
                if (leader) {
                    detail::tcgen05::commit<C::CLUSTER_SIZE>(
                        output_full[1]);
                    if constexpr (!C::HAO_DIRECT_SM103_GROUP2) {
                        detail::tcgen05::commit<C::CLUSTER_SIZE>(
                            kv_empty_at(final_v_slot));
                    }
                }
            }
            if constexpr (C::HAO_DIRECT_DENOM_CORR_WG) {
                if (leader) {
                    hao_direct_fp4pv_wait(
                        nv_denom_loaded[0], p_phase);
                    hao_direct_fp4pv_wait(
                        nv_denom_loaded[1], p_phase);
                }
            }
            ++kv_consumer_item;
            p_phase ^= 1;
            if constexpr (C::HAO_DIRECT_MX_QK_SCALE_OFFLOAD) {
                qk_scale_phase ^= 1;
            }
            if constexpr (
                C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                output_empty_phase ^= 1;
            }
        }
        }
        }

        if (leader) {
            hao_direct_n96_lifecycle_stamp<C>(g, 61, 26);
            hao_direct_group2_trap<C>(g, 26);
        }
        if (!C::HAO_DIRECT_DENSE_SM103_READER &&
            (!C::HAO_DIRECT_MX_DUAL_ISSUER || warp_id == 12)) {
            hao_direct_n96_lifecycle_stamp<C>(g, 33, 1);
            hao_direct_fp4pv_wait(tmem_dealloc, 0);
            hao_direct_n96_lifecycle_stamp<C>(g, 33, 2);
        }
        if (leader) {
            hao_direct_n96_lifecycle_stamp<C>(g, 61, 27);
            hao_direct_group2_trap<C>(g, 27);
        }
    } else if (warp_id < 4) {
        warpgroup::increase_registers<C::SOFTMAX_STAGE0_REGS>();
#define HAO_DIRECT_SOFTMAX_STAGE 0
#include "hao_direct_fp4pv_softmax_reader.inc"
#undef HAO_DIRECT_SOFTMAX_STAGE
    } else if (warp_id < 8) {
        if constexpr (C::QUERY_STAGES == 2) {
            warpgroup::increase_registers<C::SOFTMAX_REGS>();
#define HAO_DIRECT_SOFTMAX_STAGE 1
#include "hao_direct_fp4pv_softmax_reader.inc"
#undef HAO_DIRECT_SOFTMAX_STAGE
        } else {
            warpgroup::decrease_registers<C::EMPTY_REGS>();
            if (warp::elect_leader()) {
                arrive(tmem_dealloc);
            }
        }
    } else if (warp_id >= 8 && warp_id < 12) {
        warpgroup::decrease_registers<correction_group_registers>();
        const int row_group = warp_id - 8;
        int softmax_consumer_phase = 0;
        int output_consumer_phase = 0;
        int epi_producer_phase = 1;
        int q3_score_phase = 0;
        int q3_empty_phase = 1;
        int q3_sfqk_phase = 0;
        int dual_q3_score_phase = 0;
        int dual_q2_phase = 0;
        int dual_q3_empty_phase = 1;
        int q01_score_phase = 0;
        int q01_ready_phase = 0;
        int q01_empty_phase = 1;
        int global_anchor_score_phase = 0;
        int nv_denom_consumer_phase = 0;
        int q1_scale_score_phase = 0;

        // On job boundaries there is no factor read to release. Each elected
        // warp leader supplies the output-ready credit for its 32 rows.
        auto release_initial_output = [&](int stage) {
            if constexpr (C::HAO_DIRECT_DENSE_COMBINED_P) {
                arrive(p_first_o_rescaled[stage], WARP_THREADS);
            } else {
                hao_direct_arrive_rank0<C>(p_first_o_rescaled[stage]);
            }
        };

        // The first PV overwrites empty output accumulators.  These arrivals
        // provide the output-ready half of the first combined P/O barrier.
        if constexpr (
            !C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
            if (warp::elect_leader()) {
                release_initial_output(0);
                release_initial_output(1);
            }
        }
        if constexpr (C::HAO_DIRECT_MX_DUAL_Q3_CORR_WG) {
            // Stage-0 QK initially borrows the still-empty stage-1 score
            // bank. Match stage-1 softmax's bootstrap lease contribution.
            if (warp::elect_leader()) {
                hao_direct_arrive_rank0<C>(sfqk_load[0]);
            }
        }
        if constexpr (C::HAO_DIRECT_MX_Q1_SCALE_OFFLOAD) {
            // Stage-0 QK borrows the not-yet-live stage-1 score bank for its
            // scales. Match the stage-1 reader's bootstrap contribution.
            if (warp::elect_leader()) {
                hao_direct_arrive_rank0<C>(sfqk_load[0]);
            }
        }

        for (int logical_job = hao_direct_logical_job_start<C>();
             logical_job < C::LOGICAL_JOBS;
             logical_job += hao_direct_logical_job_stride<C>()) {
            const hao_direct_task task =
                hao_direct_decode_task<C>(logical_job);
            const int key_tiles =
                hao_direct_key_tiles<C>(task);
            hao_direct_n96_lifecycle_stamp<C>(
                g, 24 + row_group, 1);

            if constexpr (
                C::HAO_DIRECT_NV_GLOBAL_ANCHOR_CORR_WG) {
                hao_direct_fp4pv_wait(
                    score_full[0], global_anchor_score_phase);
                tensor_after_thread_sync();
                score_quarter_regs q1_scores;
                upstream_load_score_quarter_x32<1, C, false>(
                    q1_scores,
                    score0.addr + (row_group * 32 << 16),
                    0,
                    hao_direct_query_tile<C>(task, 0));
                tensor_load_wait();
                float q1_max =
                    base_types::constants<float>::neg_infty();
                upstream_reduce_score_quarter<C>(
                    q1_scores, q1_max);
                stats_store(
                    row_max_smem[0],
                    warpgroup::laneid(),
                    q1_max);
                __threadfence_block();
                if (warp::elect_leader()) {
                    arrive(global_anchor_full[0]);
                }
                global_anchor_score_phase ^=
                    C::N_TILES & 1;
            }

            if constexpr (C::HAO_DIRECT_DENOM_CORR_WG) {
                float represented_row_sum[2] = {
                    C::HAO_DIRECT_FAKE_DENOM_CEILING ? 1.0f : 0.0f,
                    C::HAO_DIRECT_FAKE_DENOM_CEILING ? 1.0f : 0.0f};
                if constexpr (
                    C::HAO_DIRECT_MX_DENOM_SPLIT_PREFETCH) {
                    #pragma unroll 1
                    for (int n = 0; n < C::N_TILES; ++n) {
                        hao_direct_nv_denom_half_snapshot first0;
                        hao_direct_nv_denom_half_snapshot first1;
                        hao_direct_nv_denom_half_snapshot tail0;
                        hao_direct_nv_denom_half_snapshot tail1;

                        hao_direct_fp4pv_wait(
                            p_first_o_rescaled[0],
                            nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<0, C>(
                            first0, p0, S0, row_group);
                        hao_direct_fp4pv_wait(
                            p_tail[0], nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<1, C>(
                            tail0, p0, S0, row_group);
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            arrive(nv_denom_loaded[0]);
                        }
                        hao_direct_accumulate_mx_denom_snapshot_pair<C>(
                            represented_row_sum[0], first0, tail0);

                        hao_direct_fp4pv_wait(
                            p_first_o_rescaled[1],
                            nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<0, C>(
                            first1, p1, S1, row_group);
                        hao_direct_fp4pv_wait(
                            p_tail[1], nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<1, C>(
                            tail1, p1, S1, row_group);
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            arrive(nv_denom_loaded[1]);
                        }
                        hao_direct_accumulate_mx_denom_snapshot_pair<C>(
                            represented_row_sum[1], first1, tail1);

                        if (n + 1 == C::N_TILES) {
                            const int row =
                                row_group * 32 + warp::laneid();
                            stats_store(
                                row_sum_smem[0],
                                row,
                                hao_direct_finalize_mx_denom<C>(
                                    represented_row_sum[0]));
                            stats_store(
                                row_sum_smem[1],
                                row,
                                hao_direct_finalize_mx_denom<C>(
                                    represented_row_sum[1]));
                            __threadfence_block();
                            if (warp::elect_leader()) {
                                arrive(nv_denom_done[0]);
                                arrive(nv_denom_done[1]);
                            }
                        }
                        nv_denom_consumer_phase ^= 1;
                    }
                } else if constexpr (
                    C::HAO_DIRECT_MX_DENOM_EARLY_SPLIT) {
                    #pragma unroll 1
                    for (int n = 0; n < C::N_TILES; ++n) {
                        hao_direct_nv_denom_half_snapshot first0;
                        hao_direct_nv_denom_half_snapshot first1;
                        hao_direct_nv_denom_half_snapshot tail0;
                        hao_direct_nv_denom_half_snapshot tail1;

                        hao_direct_fp4pv_wait(
                            p_first_o_rescaled[0],
                            nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<0, C>(
                            first0, p0, S0, row_group);
                        tensor_load_wait();
                        represented_row_sum[0] +=
                            hao_direct_sum_mx_denom_snapshot<0, C>(
                                first0);

                        hao_direct_fp4pv_wait(
                            p_tail[0], nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<1, C>(
                            tail0, p0, S0, row_group);
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            arrive(nv_denom_loaded[0]);
                        }
                        represented_row_sum[0] +=
                            hao_direct_sum_mx_denom_snapshot<2, C>(
                                tail0);

                        hao_direct_fp4pv_wait(
                            p_first_o_rescaled[1],
                            nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<0, C>(
                            first1, p1, S1, row_group);
                        tensor_load_wait();
                        represented_row_sum[1] +=
                            hao_direct_sum_mx_denom_snapshot<0, C>(
                                first1);

                        hao_direct_fp4pv_wait(
                            p_tail[1], nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot<1, C>(
                            tail1, p1, S1, row_group);
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            arrive(nv_denom_loaded[1]);
                        }
                        represented_row_sum[1] +=
                            hao_direct_sum_mx_denom_snapshot<2, C>(
                                tail1);

                        if (n + 1 == C::N_TILES) {
                            const int row =
                                row_group * 32 + warp::laneid();
                            stats_store(
                                row_sum_smem[0],
                                row,
                                hao_direct_finalize_mx_denom<C>(
                                    represented_row_sum[0]));
                            stats_store(
                                row_sum_smem[1],
                                row,
                                hao_direct_finalize_mx_denom<C>(
                                    represented_row_sum[1]));
                            __threadfence_block();
                            if (warp::elect_leader()) {
                                arrive(nv_denom_done[0]);
                                arrive(nv_denom_done[1]);
                            }
                        }
                        nv_denom_consumer_phase ^= 1;
                    }
                } else if constexpr (
                    C::HAO_DIRECT_MX_DENOM_PIPELINED_SUM &&
                    !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                    hao_direct_nv_denom_half_snapshot first0;
                    hao_direct_nv_denom_half_snapshot first1;
                    hao_direct_nv_denom_half_snapshot tail0;
                    hao_direct_nv_denom_half_snapshot tail1;

                    // Prime stage 0. Each later load carries arithmetic from
                    // the preceding stage in its TMEM latency window.
                    hao_direct_fp4pv_wait(
                        p_tail[0], nv_denom_consumer_phase);
                    tensor_after_thread_sync();
                    hao_direct_load_mx_denom_snapshot_pair<C>(
                        first0, tail0, p0, p_sc_smem[0], S0, row_group);
                    tensor_load_wait();
                    tensor_before_thread_sync();
                    if (warp::elect_leader()) {
                        arrive(nv_denom_loaded[0]);
                    }

                    #pragma unroll 1
                    for (int n = 0; n < C::N_TILES; ++n) {
                        hao_direct_fp4pv_wait(
                            p_tail[1], nv_denom_consumer_phase);
                        tensor_after_thread_sync();
                        hao_direct_load_mx_denom_snapshot_pair<C>(
                            first1, tail1, p1, p_sc_smem[1], S1, row_group);
                        hao_direct_accumulate_mx_denom_snapshot_pair<C>(
                            represented_row_sum[0], first0, tail0);
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            arrive(nv_denom_loaded[1]);
                        }

                        const bool has_next = n + 1 < C::N_TILES;
                        if (has_next) {
                            nv_denom_consumer_phase ^= 1;
                            hao_direct_fp4pv_wait(
                                p_tail[0], nv_denom_consumer_phase);
                            tensor_after_thread_sync();
                            hao_direct_load_mx_denom_snapshot_pair<C>(
                                first0,
                                tail0,
                                p0,
                                p_sc_smem[0],
                                S0,
                                row_group);
                        }
                        hao_direct_accumulate_mx_denom_snapshot_pair<C>(
                            represented_row_sum[1], first1, tail1);
                        if (has_next) {
                            tensor_load_wait();
                            tensor_before_thread_sync();
                            if (warp::elect_leader()) {
                                arrive(nv_denom_loaded[0]);
                            }
                        }
                    }
                    nv_denom_consumer_phase ^= 1;

                    const int row =
                        row_group * 32 + warp::laneid();
                    stats_store(
                        row_sum_smem[0],
                        row,
                        hao_direct_finalize_mx_denom<C>(
                            represented_row_sum[0]));
                    stats_store(
                        row_sum_smem[1],
                        row,
                        hao_direct_finalize_mx_denom<C>(
                            represented_row_sum[1]));
                    __threadfence_block();
                    if (warp::elect_leader()) {
                        arrive(nv_denom_done[0]);
                        arrive(nv_denom_done[1]);
                    }
                } else {
                #pragma unroll 1
                for (int n = 0; n < C::N_TILES; ++n) {
                    if constexpr (
                        C::HAO_DIRECT_MX_Q1_SCALE_OFFLOAD) {
                        auto publish_q1_scale = [&]<int ScaleStage>(
                            const Score &score,
                            int query_tile
                        ) {
                            hao_direct_fp4pv_wait(
                                score_full[ScaleStage],
                                q1_scale_score_phase);
                            tensor_after_thread_sync();

                            score_quarter_regs q1_scores;
                            upstream_load_score_quarter_x32<1, C, false>(
                                q1_scores,
                                score.addr +
                                    (row_group * 32 << 16),
                                n,
                                query_tile);
                            tensor_load_wait();
                            tensor_before_thread_sync();
                            if (warp::elect_leader()) {
                                hao_direct_arrive_rank0<C>(sfqk_load[1 - ScaleStage]);
                            }

                            float q1_max =
                                base_types::constants<float>::neg_infty();
                            upstream_reduce_score_quarter<C>(
                                q1_scores, q1_max);
                            q1_scale_smem[ScaleStage].raw_max[
                                row_group * 32 + warp::laneid()] = q1_max;
                            __threadfence_block();
                            if (warp::elect_leader()) {
                                arrive(q1_scale_full[ScaleStage]);
                            }
                        };
                        publish_q1_scale.template operator()<0>(
                            score0, hao_direct_query_tile<C>(task, 0));
                        publish_q1_scale.template operator()<1>(
                            score1, hao_direct_query_tile<C>(task, 1));
                        q1_scale_score_phase ^= 1;
                    }
                    hao_direct_nv_denom_half_snapshot first0;
                    hao_direct_nv_denom_half_snapshot first1;
                    hao_direct_nv_denom_half_snapshot tail0;
                    hao_direct_nv_denom_half_snapshot tail1;
                    hao_direct_fp4pv_wait(
                        p_tail[0], nv_denom_consumer_phase);
                    if constexpr (
                        !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                        if constexpr (
                            C::HAO_DIRECT_MX_DENOM_PAYLOAD_SMEM) {
                            hao_direct_load_mx_denom_payload_smem(
                                first0,
                                tail0,
                                mx_denom_payload_smem[0],
                                row_group);
                            const int row =
                                row_group * 32 + warp::laneid();
                            const uint32_t packed_scale =
                                fp4pv_load_mxfp4_scale_word_swizzled(
                                    p_sc_smem[0], row);
                            first0.scale_half = packed_scale;
                            tail0.scale_half = packed_scale;
                        } else {
                            tensor_after_thread_sync();
                            if constexpr (
                            C::HAO_DIRECT_NV_DENOM_SMEM_HANDOFF) {
                                hao_direct_load_nv_first_scale(
                                    first0,
                                    S0,
                                    row_group);
                            } else if constexpr (
                                C::HAO_DIRECT_MX_DENOM_CORR_WG) {
                                hao_direct_load_mx_denom_snapshot_pair<C>(
                                    first0,
                                    tail0,
                                    p0,
                                    p_sc_smem[0],
                                    S0,
                                    row_group);
                            } else {
                                hao_direct_load_nv_denom_snapshot<0>(
                                    first0, p0, S0, row_group);
                            }
                            if constexpr (
                                !C::HAO_DIRECT_MX_DENOM_CORR_WG) {
                                hao_direct_load_nv_denom_snapshot<1>(
                                    tail0, p0, S0, row_group);
                            }
                            tensor_load_wait();
                            tensor_before_thread_sync();
                            if constexpr (
                            C::HAO_DIRECT_NV_DENOM_SMEM_HANDOFF) {
                                // This release also permits the producer to overwrite
                                // the mirrored Q0/Q1 payload on the next score tile.
                                hao_direct_load_nv_first_payload_smem(
                                    first0,
                                    nv_first_payload_smem[0],
                                    row_group);
                            }
                        }
                    }
                    if (warp::elect_leader()) {
                        arrive(nv_denom_loaded[0]);
                    }

                    hao_direct_fp4pv_wait(
                        p_tail[1], nv_denom_consumer_phase);
                    if constexpr (
                        !C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                        if constexpr (
                            C::HAO_DIRECT_MX_DENOM_PAYLOAD_SMEM) {
                            hao_direct_load_mx_denom_payload_smem(
                                first1,
                                tail1,
                                mx_denom_payload_smem[1],
                                row_group);
                            const int row =
                                row_group * 32 + warp::laneid();
                            const uint32_t packed_scale =
                                fp4pv_load_mxfp4_scale_word_swizzled(
                                    p_sc_smem[1], row);
                            first1.scale_half = packed_scale;
                            tail1.scale_half = packed_scale;
                        } else {
                            tensor_after_thread_sync();
                            if constexpr (
                            C::HAO_DIRECT_NV_DENOM_SMEM_HANDOFF) {
                                hao_direct_load_nv_first_scale(
                                    first1,
                                    S1,
                                    row_group);
                            } else if constexpr (
                                C::HAO_DIRECT_MX_DENOM_CORR_WG) {
                                hao_direct_load_mx_denom_snapshot_pair<C>(
                                    first1,
                                    tail1,
                                    p1,
                                    p_sc_smem[1],
                                    S1,
                                    row_group);
                            } else {
                                hao_direct_load_nv_denom_snapshot<0>(
                                    first1, p1, S1, row_group);
                            }
                            if constexpr (
                                !C::HAO_DIRECT_MX_DENOM_CORR_WG) {
                                hao_direct_load_nv_denom_snapshot<1>(
                                    tail1, p1, S1, row_group);
                            }
                            if constexpr (
                                C::HAO_DIRECT_MX_DENOM_PAIR_OVERLAP) {
                                represented_row_sum[0] +=
                                    hao_direct_sum_mx_denom_snapshot<0, C>(
                                        first0);
                                represented_row_sum[0] +=
                                    hao_direct_sum_mx_denom_snapshot<2, C>(
                                        tail0);
                            }
                            tensor_load_wait();
                            tensor_before_thread_sync();
                            if constexpr (
                            C::HAO_DIRECT_NV_DENOM_SMEM_HANDOFF) {
                                hao_direct_load_nv_first_payload_smem(
                                    first1,
                                    nv_first_payload_smem[1],
                                    row_group);
                            }
                        }
                    }
                    if (warp::elect_leader()) {
                        arrive(nv_denom_loaded[1]);
                    }
                    if constexpr (
                        C::HAO_DIRECT_FAKE_DENOM_CEILING) {
                    } else if constexpr (
                        C::HAO_DIRECT_MX_DENOM_CORR_WG) {
                        if constexpr (
                            !C::HAO_DIRECT_MX_DENOM_PAIR_OVERLAP) {
                            hao_direct_accumulate_mx_denom_snapshot_pair<C>(
                                represented_row_sum[0], first0, tail0);
                        }
                        hao_direct_accumulate_mx_denom_snapshot_pair<C>(
                            represented_row_sum[1], first1, tail1);
                    } else {
                        represented_row_sum[0] +=
                            hao_direct_sum_nv_denom_snapshot<
                                0,
                                C::HAO_DIRECT_NV_DENOM_WORDS,
                                C::HAO_DIRECT_NV_DENOM_KNOWN_MAX>(first0);
                        represented_row_sum[0] +=
                            hao_direct_sum_nv_denom_snapshot<
                                2,
                                C::HAO_DIRECT_NV_DENOM_WORDS,
                                C::HAO_DIRECT_NV_DENOM_KNOWN_MAX>(tail0);
                        represented_row_sum[1] +=
                            hao_direct_sum_nv_denom_snapshot<
                                0,
                                C::HAO_DIRECT_NV_DENOM_WORDS,
                                C::HAO_DIRECT_NV_DENOM_KNOWN_MAX>(first1);
                        represented_row_sum[1] +=
                            hao_direct_sum_nv_denom_snapshot<
                                2,
                                C::HAO_DIRECT_NV_DENOM_WORDS,
                                C::HAO_DIRECT_NV_DENOM_KNOWN_MAX>(tail1);
                    }
                    if (n + 1 == C::N_TILES) {
                        const int row =
                            row_group * 32 + warp::laneid();
                        stats_store(
                            row_sum_smem[0],
                            row,
                            hao_direct_finalize_mx_denom<C>(
                                represented_row_sum[0]));
                        stats_store(
                            row_sum_smem[1],
                            row,
                            hao_direct_finalize_mx_denom<C>(
                                represented_row_sum[1]));
                        __threadfence_block();
                        if (warp::elect_leader()) {
                            arrive(nv_denom_done[0]);
                            arrive(nv_denom_done[1]);
                        }
                    }
                    nv_denom_consumer_phase ^= 1;
                }
                }
            }

            if constexpr (C::HAO_DIRECT_NV_Q01_CORR_WG) {
                const float scale_log2 =
                    qk_scale_log2(
                        g, task.batch, task.head, task.kv_head);
                hao_direct_fp4pv_wait(
                    q3_sum_empty,
                    q01_empty_phase);
                q01_empty_phase ^= 1;

                float q01_row_sum = 0.0f;
                #pragma unroll 1
                for (int n = 0; n < C::N_TILES; ++n) {
                    hao_direct_fp4pv_wait(
                        score_full[0],
                        q01_score_phase);
                    tensor_after_thread_sync();

                    score_quarter_regs q0_scores;
                    score_quarter_regs q1_scores;
                    upstream_load_score_quarter_x32<0, C, false>(
                        q0_scores,
                        score0.addr + (row_group * 32 << 16),
                        n,
                        hao_direct_query_tile<C>(task, 0));
                    upstream_load_score_quarter_x32<1, C, false>(
                        q1_scores,
                        score0.addr + (row_group * 32 << 16),
                        n,
                        hao_direct_query_tile<C>(task, 0));
                    tensor_load_wait();

                    // The borrowed scale area may be reused once Q0/Q1 are
                    // resident. P cannot overlay Q2 until its owner confirms
                    // that both tail quarters have also been retained.
                    tensor_before_thread_sync();
                    if (warp::elect_leader()) {
                        hao_direct_arrive_rank0<C>(sfqk_load[1]);
                    }
                    hao_direct_fp4pv_wait(
                        dual_q2_ready[0],
                        q01_ready_phase);

                    float quarter_max =
                        base_types::constants<float>::neg_infty();
                    upstream_reduce_score_quarter<C>(
                        q0_scores, quarter_max);
                    float q01_sum =
                        hao_direct_transform_pack_fp4_quarter<
                            0,
                            C,
                            (C::HAO_DIRECT_STAGE0_AFFINE_MASK &
                             0x1u) != 0>(
                                p0,
                                p_sc_smem[0],
                                row_group,
                                q0_scores,
                                0.0f,
                                scale_log2,
                                quarter_max);

                    quarter_max =
                        base_types::constants<float>::neg_infty();
                    upstream_reduce_score_quarter<C>(
                        q1_scores, quarter_max);
                    q01_sum +=
                        hao_direct_transform_pack_fp4_quarter<
                            1,
                            C,
                            (C::HAO_DIRECT_STAGE0_AFFINE_MASK &
                             0x2u) != 0>(
                                p0,
                                p_sc_smem[0],
                                row_group,
                                q1_scores,
                                0.0f,
                                scale_log2,
                                quarter_max);
                    hao_direct_store_nvfp4_p_scale_half_direct<0>(
                        score0.addr + 32,
                        p_sc_smem[0],
                        row_group);
                    tensor_before_thread_sync();
                    if (warp::elect_leader()) {
                        hao_direct_arrive_rank0<C>(p_first_o_rescaled[0]);
                    }

                    q01_row_sum += q01_sum;
                    q01_score_phase ^= 1;
                    q01_ready_phase ^= 1;
                }

                stats_store(
                    correction_smem[0],
                    warpgroup::laneid(),
                    q01_row_sum);
                __threadfence_block();
                if (warp::elect_leader()) {
                    arrive(q3_sum_full);
                }
            }

            if constexpr (
                C::HAO_DIRECT_MX_DUAL_Q3_CORR_WG ||
                C::HAO_DIRECT_MX_DUAL_Q3_SMEM_WG ||
                C::HAO_DIRECT_MX_DUAL_Q3_TMEM_WG) {
                const float scale_log2 =
                    qk_scale_log2(
                        g, task.batch, task.head, task.kv_head);
                hao_direct_fp4pv_wait(
                    dual_q3_sum_empty[0],
                    dual_q3_empty_phase);
                hao_direct_fp4pv_wait(
                    dual_q3_sum_empty[1],
                    dual_q3_empty_phase);
                dual_q3_empty_phase ^= 1;

                float q3_row_sum0 = 0.0f;
                float q3_row_sum1 = 0.0f;
                #pragma unroll 1
                for (int n = 0; n < C::N_TILES; ++n) {
                    score_quarter_regs q3_scores;
                    float q3_max =
                        base_types::constants<float>::neg_infty();
                    if constexpr (
                        C::HAO_DIRECT_MX_DUAL_Q3_SMEM_WG) {
                        hao_direct_fp4pv_wait(
                            dual_q3_staged[0],
                            dual_q3_score_phase);
                        hao_direct_load_q3_fp8_smem<C>(
                            q3_scores,
                            q3_stage_smem[0],
                            row_group);
                    } else if constexpr (
                        C::HAO_DIRECT_MX_DUAL_Q3_TMEM_WG) {
                        hao_direct_fp4pv_wait(
                            dual_q3_staged[0],
                            dual_q3_score_phase);
                        tensor_after_thread_sync();
                        hao_direct_q3_fp8_words packed_q3;
                        hao_direct_load_q3_fp8_tmem(
                            packed_q3, p0, row_group);
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            arrive(dual_q3_checkpoint_empty[0]);
                        }
                        hao_direct_unpack_q3_fp8_words(
                            q3_scores, packed_q3);
                    } else {
                        hao_direct_fp4pv_wait(
                            score_full[0],
                            dual_q3_score_phase);
                        tensor_after_thread_sync();
                        upstream_load_score_quarter_x32<3, C, false>(
                            q3_scores,
                            score0.addr + (row_group * 32 << 16),
                            n,
                            hao_direct_query_tile<C>(task, 0));
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            hao_direct_arrive_rank0<C>(sfqk_load[1]);
                        }
                    }
                    upstream_reduce_score_quarter<C>(
                        q3_scores,
                        q3_max);
                    q3_row_sum0 +=
                        hao_direct_transform_pack_fp4_quarter<3, C>(
                            p0,
                            p_sc_smem[0],
                            row_group,
                            q3_scores,
                            0.0f,
                            scale_log2,
                            q3_max);

                    q3_max =
                        base_types::constants<float>::neg_infty();
                    if constexpr (
                        C::HAO_DIRECT_MX_DUAL_Q3_SMEM_WG) {
                        hao_direct_fp4pv_wait(
                            dual_q3_staged[1],
                            dual_q3_score_phase);
                        hao_direct_load_q3_fp8_smem<C>(
                            q3_scores,
                            q3_stage_smem[1],
                            row_group);
                    } else if constexpr (
                        C::HAO_DIRECT_MX_DUAL_Q3_TMEM_WG) {
                        hao_direct_fp4pv_wait(
                            dual_q3_staged[1],
                            dual_q3_score_phase);
                        tensor_after_thread_sync();
                        hao_direct_q3_fp8_words packed_q3;
                        hao_direct_load_q3_fp8_tmem(
                            packed_q3, p1, row_group);
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            arrive(dual_q3_checkpoint_empty[1]);
                        }
                        hao_direct_unpack_q3_fp8_words(
                            q3_scores, packed_q3);
                    } else {
                        hao_direct_fp4pv_wait(
                            score_full[1],
                            dual_q3_score_phase);
                        tensor_after_thread_sync();
                        upstream_load_score_quarter_x32<3, C, false>(
                            q3_scores,
                            score1.addr + (row_group * 32 << 16),
                            n,
                            hao_direct_query_tile<C>(task, 1));
                        tensor_load_wait();
                        tensor_before_thread_sync();
                        if (warp::elect_leader()) {
                            hao_direct_arrive_rank0<C>(sfqk_load[0]);
                        }
                    }

                    // Both score leases are now released. Publish stage 0's
                    // tail before spending the independent arithmetic window
                    // on the already-resident stage-1 Q3.
                    hao_direct_fp4pv_wait(
                        dual_q2_ready[0],
                        dual_q2_phase);
                    hao_direct_store_mxfp4_p_scale_half_direct<
                        1,
                        !C::HAO_DIRECT_MX_EARLY_ASYNC_SCALE,
                        C::HAO_DIRECT_MX_DIRECT_SCALE_SCRATCH>(
                            score0.addr + 48,
                            p_sc_smem[0],
                            row_group);
                    tensor_before_thread_sync();
                    if (warp::elect_leader()) {
                        hao_direct_arrive_rank0<C>(p_tail[0]);
                    }

                    upstream_reduce_score_quarter<C>(
                        q3_scores,
                        q3_max);
                    q3_row_sum1 +=
                        hao_direct_transform_pack_fp4_quarter<3, C>(
                            p1,
                            p_sc_smem[1],
                            row_group,
                            q3_scores,
                            0.0f,
                            scale_log2,
                            q3_max);

                    hao_direct_fp4pv_wait(
                        dual_q2_ready[1],
                        dual_q2_phase);
                    hao_direct_store_mxfp4_p_scale_half_direct<
                        1,
                        !C::HAO_DIRECT_MX_EARLY_ASYNC_SCALE,
                        C::HAO_DIRECT_MX_DIRECT_SCALE_SCRATCH>(
                            score1.addr + 48,
                            p_sc_smem[1],
                            row_group);
                    tensor_before_thread_sync();
                    if (warp::elect_leader()) {
                        hao_direct_arrive_rank0<C>(p_tail[1]);
                    }

                    dual_q3_score_phase ^= 1;
                    dual_q2_phase ^= 1;
                }

                stats_store(
                    row_sum_smem[0],
                    warpgroup::laneid(),
                    q3_row_sum0);
                stats_store(
                    row_sum_smem[1],
                    warpgroup::laneid(),
                    q3_row_sum1);
                __threadfence_block();
                if (warp::elect_leader()) {
                    arrive(dual_q3_sum_full[0]);
                    arrive(dual_q3_sum_full[1]);
                }
            }

            if constexpr (C::HAO_DIRECT_MX_Q3_CORR_WG) {
                const float scale_log2 =
                    qk_scale_log2(
                        g, task.batch, task.head, task.kv_head);
                hao_direct_fp4pv_wait(
                    q3_sum_empty,
                    q3_empty_phase);
                q3_empty_phase ^= 1;
                float q3_row_sum = 0.0f;
                #pragma unroll 1
                for (int n = 0; n < C::N_TILES; ++n) {
                    hao_direct_fp4pv_wait(
                        score_full[0],
                        q3_score_phase);
                    tensor_after_thread_sync();

                    score_quarter_regs q3_scores;
                    float q3_max =
                        base_types::constants<float>::neg_infty();
                    const uint32_t score_row_base =
                        score0.addr + (row_group * 32 << 16);
                    upstream_load_score_quarter_x32<3, C>(
                        q3_scores,
                        score_row_base,
                        n,
                        hao_direct_query_tile<C>(task, 0));
                    upstream_reduce_score_quarter<C>(
                        q3_scores,
                        q3_max);
                    const float q3_sum =
                        hao_direct_transform_pack_fp4_quarter<3, C>(
                            p0,
                            p_sc_smem[0],
                            row_group,
                            q3_scores,
                            0.0f,
                            scale_log2,
                            q3_max);
                    q3_row_sum += q3_sum;

                    hao_direct_fp4pv_wait(
                        sfqk_load[1],
                        q3_sfqk_phase);
                    hao_direct_store_mxfp4_p_scale_half_direct<
                        1,
                        !C::HAO_DIRECT_MX_EARLY_ASYNC_SCALE,
                        C::HAO_DIRECT_MX_DIRECT_SCALE_SCRATCH>(
                            score0.addr + 48,
                            p_sc_smem[0],
                            row_group);
                    tensor_before_thread_sync();
                    if (warp::elect_leader()) {
                        hao_direct_arrive_rank0<C>(p_tail[0]);
                    }
                    q3_score_phase ^= 1;
                    q3_sfqk_phase ^= 1;
                }
                stats_store(
                    correction_smem[0],
                    warpgroup::laneid(),
                    q3_row_sum);
                __threadfence_block();
                if (warp::elect_leader()) {
                    arrive(q3_sum_full);
                }
            }

            if constexpr (
                !C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                int factor_phase = softmax_consumer_phase;
                auto wait_for_factor = [&](int stage) {
                    if constexpr (C::HAO_DIRECT_DENSE_COMBINED_P) {
                        asm volatile(
                            "barrier.cta.sync %0, %1;"
                            :: "r"(DenseFactorBarrierBase + stage), "n"(2 * C::Mb)
                            : "memory");
                    } else {
                        hao_direct_fp4pv_wait(softmax_corr_full[stage], factor_phase);
                    }
                };
                wait_for_factor(0);
                if (C::HAO_DIRECT_DENSE_ONLINE_MX || warp::elect_leader()) {
                    arrive(softmax_corr_empty[0]);
                }
                wait_for_factor(1);
                // The first PV overwrites O. Both stages can release their
                // first correction slots as soon as their notifications arrive.
                if constexpr (C::HAO_DIRECT_DENSE_ONLINE_MX) {
                    arrive(softmax_corr_empty[1]);
                }
                factor_phase ^= 1;

                #pragma unroll (dense_key_loop_unroll)
                for (int n = 0; n + 1 < key_tiles; ++n) {
                    #pragma unroll
                    for (int stage = 0; stage < 2; ++stage) {
                        wait_for_factor(stage);
                        const int row =
                            row_group * 32 + warp::laneid();
                        const float correction = stats_load(
                            correction_smem[stage], row);
                        const bool should_rescale =
                            __any_sync(
                                0xffffffffu,
                                correction < 1.0f);
                        if constexpr (C::HAO_DIRECT_DENSE_COMBINED_P) {
                            // The reader next publishes final row statistics.
                            if (n + 2 == key_tiles) {
                                arrive(softmax_corr_empty[stage]);
                            }
                        }
                        if (should_rescale) {
                            tensor_after_thread_sync();
                            if (stage == 0) {
                                hao_direct_correct_output_stripe<C>(
                                    output0,
                                    row_group,
                                    correction);
                            } else {
                                hao_direct_correct_output_stripe<C>(
                                    output1,
                                    row_group,
                                    correction);
                            }
                        }
                        if constexpr (C::HAO_DIRECT_DENSE_COMBINED_P) {
                            arrive(p_first_o_rescaled[stage]);
                        } else {
                            if (warp::elect_leader()) {
                                hao_direct_arrive_rank0<C>(
                                    p_first_o_rescaled[stage]);
                                if constexpr (!C::HAO_DIRECT_DENSE_ONLINE_MX) {
                                    arrive(softmax_corr_empty[1 - stage]);
                                }
                            }
                            if constexpr (C::HAO_DIRECT_DENSE_ONLINE_MX) {
                                arrive(softmax_corr_empty[stage]);
                            }
                        }
                    }
                    factor_phase ^= 1;
                }

                if constexpr (!C::HAO_DIRECT_DENSE_COMBINED_P) {
                    softmax_consumer_phase = factor_phase;
                }
                if constexpr (!C::HAO_DIRECT_DENSE_ONLINE_MX) {
                    if (warp::elect_leader()) {
                        arrive(softmax_corr_empty[1]);
                    }
                }
            }

            if constexpr (
                C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY) {
                hao_direct_fp4pv_wait(
                    softmax_corr_full[0],
                    softmax_consumer_phase);
                hao_direct_fp4pv_wait(
                    softmax_corr_full[1],
                    softmax_consumer_phase);
                if (warp::elect_leader()) {
                    arrive(softmax_corr_empty[0]);
                    arrive(softmax_corr_empty[1]);
                }
                hao_direct_fp4pv_wait(
                    output_full[0], output_consumer_phase);
                hao_direct_fp4pv_wait(
                    corr_epi_empty[0], epi_producer_phase);
                tensor_after_thread_sync();

                const int row =
                    row_group * 32 + warp::laneid();
                const float combined_sum =
                    stats_load(row_sum_smem[0], row) +
                    stats_load(row_sum_smem[1], row);
                stats_store(
                    row_sum_smem[0], row, combined_sum);
                __threadfence_block();
                upstream_store_output_row_group_owned_fp8<C>(
                    output0,
                    o_smem[0],
                    g,
                    task.batch,
                    task.qtile0,
                    task.head,
                    row_max_smem[0],
                    row_sum_smem[0],
                    row_group,
                    task.kv_head);
                if (warp::elect_leader()) {
                    arrive(corr_epi_full[0]);
                    hao_direct_arrive_rank0<C>(output_empty[0]);
                }
            } else {
            #pragma unroll
            for (int stage = 0; stage < C::QUERY_STAGES; ++stage) {
                hao_direct_fp4pv_wait(
                    softmax_corr_full[stage],
                    softmax_consumer_phase);
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 24 + row_group, 2);
                // Online readers can publish their next correction factor here.
                // They acquire a later empty phase before publishing final statistics.
                if constexpr (!C::HAO_DIRECT_SHIFTLESS_ROW_STATS) {
                    if (C::HAO_DIRECT_DENSE_ONLINE_MX || warp::elect_leader()) {
                        arrive(softmax_corr_empty[stage]);
                    }
                }
                hao_direct_fp4pv_wait(
                    output_full[stage],
                    output_consumer_phase);
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 24 + row_group, 3);
                hao_direct_fp4pv_wait(
                    corr_epi_empty[stage],
                    epi_producer_phase);
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 24 + row_group, 4);
                tensor_after_thread_sync();
                const int query_tile =
                    hao_direct_query_tile<C>(task, stage);
                if (stage == 0) {
                    upstream_store_output_row_group_owned_fp8<C>(
                        output0,
                        o_smem[0],
                        g,
                        task.batch,
                        query_tile,
                        task.head,
                        row_max_smem[0],
                        row_sum_smem[0],
                        row_group,
                        task.kv_head,
                        C::HAO_DIRECT_MX_ALTERNATE_LSE_STAT
                            ? &lse_sum_smem[0]
                            : nullptr,
                        C::HAO_DIRECT_SHIFTLESS_ROW_STATS ? &softmax_corr_empty[stage] : nullptr);
                } else {
                    upstream_store_output_row_group_owned_fp8<C>(
                        output1,
                        o_smem[1],
                        g,
                        task.batch,
                        query_tile,
                        task.head,
                        row_max_smem[1],
                        row_sum_smem[1],
                        row_group,
                        task.kv_head,
                        C::HAO_DIRECT_MX_ALTERNATE_LSE_STAT
                            ? &lse_sum_smem[1]
                            : nullptr,
                        C::HAO_DIRECT_SHIFTLESS_ROW_STATS ? &softmax_corr_empty[stage] : nullptr);
                }
                if (warp::elect_leader()) {
                    arrive(corr_epi_full[stage]);
                    if constexpr (
                        C::HAO_DIRECT_MX_SHIFTLESS_CORR_BYPASS) {
                        hao_direct_arrive_rank0<C>(output_empty[stage]);
                    } else {
                        release_initial_output(stage);
                    }
                }
                hao_direct_n96_lifecycle_stamp<C>(
                    g, 24 + row_group, 5);
            }
            }

            output_consumer_phase ^= 1;
            softmax_consumer_phase ^= 1;
            epi_producer_phase ^= 1;
        }

        if constexpr (!C::HAO_DIRECT_DENSE_SM103_READER) {
            if (warp::elect_leader()) {
                arrive(tmem_dealloc);
            }
        }
    } else if (warp_id == 13) {
        if constexpr (!use_dense_producer_registers) {
            warpgroup::decrease_registers<C::AUXILIARY_REGS>();
        }
        int epi_consumer_phase = 0;
        for (int logical_job = hao_direct_logical_job_start<C>();
             logical_job < C::LOGICAL_JOBS;
             logical_job += hao_direct_logical_job_stride<C>()) {
            const hao_direct_task task =
                hao_direct_decode_task<C>(logical_job);
            hao_direct_n96_lifecycle_stamp<C>(g, 32, 1);
            hao_direct_fp4pv_wait(
                corr_epi_full[0], epi_consumer_phase);
            hao_direct_n96_lifecycle_stamp<C>(g, 32, 2);
            upstream_store_output_tma_one_warp(
                o_smem[0],
                g,
                task.batch,
                hao_direct_query_tile<C>(task, 0),
                task.head);
            hao_direct_n96_lifecycle_stamp<C>(g, 32, 3);
            if (warp::elect_leader()) {
                arrive(corr_epi_empty[0]);
            }
            hao_direct_n96_lifecycle_stamp<C>(g, 32, 4);
            if constexpr (
                C::QUERY_STAGES == 2 &&
                !C::HAO_DIRECT_DOUBLE_SCORE_SINGLE_QUERY) {
                hao_direct_fp4pv_wait(
                    corr_epi_full[1], epi_consumer_phase);
                upstream_store_output_tma_one_warp(
                    o_smem[1],
                    g,
                    task.batch,
                    hao_direct_query_tile<C>(task, 1),
                    task.head);
                if (warp::elect_leader()) {
                    arrive(corr_epi_empty[1]);
                }
            }
            epi_consumer_phase ^= 1;
        }
    } else if (
        warp_id == 15 &&
        C::HAO_DIRECT_MX_QK_SCALE_OFFLOAD) {
        if constexpr (!use_dense_producer_registers) {
            warpgroup::decrease_registers<C::EMPTY_REGS>();
        }
        const bool leader = warp::elect_leader();
        int kv_scale_item = 0;
        int sfqk_scale_phase = 0;

        for (int logical_job = hao_direct_logical_job_start<C>();
             logical_job < C::LOGICAL_JOBS;
             logical_job += hao_direct_logical_job_stride<C>()) {
            // The issuer consumes the first K tile with its bootstrap QKs.
            // Future K tiles can be prepared once the opposite score-bank
            // leases advance to their next generation.
            ++kv_scale_item;
            sfqk_scale_phase ^= 1;

            #pragma unroll 1
            for (int n = 0; n + 1 < C::N_TILES; ++n) {
                const int next_k_item = kv_scale_item + 1;
                const int k_slot = next_k_item % C::KV_STAGES;
                const int k_phase =
                    (next_k_item / C::KV_STAGES) & 1;
                if (leader) {
                    hao_direct_fp4pv_wait(kv_full[k_slot], k_phase);

                    // Stage 0 borrows score bank 1 for its scale pages.
                    hao_direct_fp4pv_wait(
                        sfqk_load[0], sfqk_scale_phase);
                    hao_direct_preload_qk_nvfp4_compact_scales<C>(
                        q_sc_smem[0],
                        kv_scale[k_slot].k,
                        S1);
                    detail::tcgen05::commit<1>(qk_scale_ready[0][n]);

                    // The stage-0 reader publishes this generation only after
                    // the new QK result has vacated score bank 0. This keeps
                    // stage-1 scale publication from racing QK stage 0.
                    hao_direct_fp4pv_wait(
                        sfqk_load[1], sfqk_scale_phase);
                    hao_direct_preload_qk_nvfp4_compact_scales<C>(
                        q_sc_smem[1],
                        kv_scale[k_slot].k,
                        S0);
                    detail::tcgen05::commit<1>(qk_scale_ready[1][n]);
                }

                kv_scale_item += 2;
                sfqk_scale_phase ^= 1;
            }

            // Account for the final V tile, which has no following QK scales.
            ++kv_scale_item;
        }
    } else if (
        warp_id == 15 &&
        C::HAO_DIRECT_SM103_GROUP2 &&
        C::QUERY_STAGES == 2 &&
        cta_rank == 0) {
        if constexpr (!use_dense_producer_registers) {
            warpgroup::decrease_registers<C::EMPTY_REGS>();
        }
        const bool leader = warp::elect_leader();
        int release_item = 0;
        int score_release_phase = 0;
        int output_release_phase = 0;

        for (int logical_job = hao_direct_logical_job_start<C>();
             logical_job < C::LOGICAL_JOBS;
             logical_job += hao_direct_logical_job_stride<C>()) {
            const int first_k_slot =
                release_item % C::KV_STAGES;
            if (leader) {
                hao_direct_fp4pv_wait(
                    score_full[1], score_release_phase);
                arrive(kv_empty_at(first_k_slot));
            }
            ++release_item;
            score_release_phase ^= 1;

            #pragma unroll 1
            for (int n = 0; n + 1 < C::N_TILES; ++n) {
                const int v_slot =
                    release_item % C::KV_STAGES;
                const int k_slot =
                    (release_item + 1) % C::KV_STAGES;
                if (leader) {
                    hao_direct_fp4pv_wait(
                        score_full[1], score_release_phase);
                    arrive(kv_empty_at(v_slot));
                    arrive(kv_empty_at(k_slot));
                }
                release_item += 2;
                score_release_phase ^= 1;
            }

            if (leader) {
                arrive(q_empty[0]);
                arrive(q_empty[1]);
            }

            const int final_v_slot =
                release_item % C::KV_STAGES;
            if (leader) {
                hao_direct_fp4pv_wait(
                    output_full[1], output_release_phase);
                arrive(kv_empty_at(final_v_slot));
            }
            ++release_item;
            output_release_phase ^= 1;
        }
    } else {
        if constexpr (!use_dense_producer_registers) {
            warpgroup::decrease_registers<C::EMPTY_REGS>();
        }
    }
    // Warp 0 frees TMEM when its allocator goes out of scope. All correction
    // warps must finish reading the last job's output before that happens.
    constexpr bool dense_shiftless =
        C::HAO_DIRECT_NONCAUSAL && C::Dqk == 128 && C::Dvo == 128 &&
        C::HAO_DIRECT_NVFP4_QK && C::HAO_DIRECT_MXFP4_PV && C::HAO_DIRECT_MX_SHIFTLESS_SOFTMAX;
    if constexpr (C::HAO_DIRECT_DENSE_SM103_READER) {
        // The eight reader and four correction warps drain their last TMEM
        // operations. Correction acquired the final PV commit before reading
        // its output. Warp 0 owns the allocation and waits for all 12 warps.
        constexpr int TmemReleaseBarrier = 10;
        constexpr int TmemUsers = 12 * WARP_THREADS;
        if (warp_id < 12) {
            tensor_load_wait();
            tensor_store_wait();
            tensor_before_thread_sync();
            if (warp_id != 0) {
                asm volatile(
                    "barrier.cta.arrive %0, %1;"
                    :: "n"(TmemReleaseBarrier), "n"(TmemUsers) : "memory");
            }
        }
        if (warp_id == 0) {
            asm volatile(
                "barrier.cta.sync %0, %1;"
                :: "n"(TmemReleaseBarrier), "n"(TmemUsers) : "memory");
            tensor_after_thread_sync();
        }
    } else if constexpr (C::HAO_DIRECT_SM103_GROUP2 || C::HAO_DIRECT_DENSE_ONLINE_MX || dense_shiftless) {
        tensor_load_wait();
        tensor_store_wait();
        tensor_before_thread_sync();
        __syncthreads();
    }
}
