#pragma once
// GpuProfile (Pascal port step 2, 21 Dec 2026): one place for the per-device hardware facts and the feature gates that
// were spelled `cc == 520`, `sm == 24`, `gridT2 == 72 && nsm == 24`, `dim3(24, 2)` across the occamy code.
//
// Every former hardware gate now asks ggml_cuda_occamy_has()/ggml_cuda_occamy_allows() for one feature bit. The cc 520
// profile ("maxwell-cert") enables every feature and keeps q2_cohort_x == nsm == 24 on the M40/M6000, so grids, kernels
// and admission checks there are exactly the pre-profile ones. Other cc 5.x devices keep the pre-profile behaviour (the
// ungated fused kernels and Maxwell knobs, none of the cc 520 paths). Non-Maxwell devices (sm_61 GTX 1080 Ti, ...) start
// without any occamy kernel; GGML_CUDA_OCCAMY_PASCAL=1 releases the arch-neutral ones there.
//
// Environment (read once, when the first gate is evaluated):
//   GGML_CUDA_OCCAMY_PASCAL=1               release the arch-neutral occamy paths on non-Maxwell devices (default 0)
//   GGML_CUDA_OCCAMY_DEV<n>_FEATURES=list   per-device override, <n> = ggml CUDA device index (CUDA<n>):
//                                           "+name,-name" adds/removes, "name,name" or "0x..." replaces, "all"/"none";
//                                           features the compiled code cannot run on that device are dropped (logged)
//   GGML_CUDA_OCCAMY_DEV<n>_Q2X=N           blocks per token cohort of the Q2 MoE kernels (default nsm)
//   GGML_CUDA_OCCAMY_LOG_REJECT=0           silence the once-per-device window rejection and engagement lines (default on)
// One "occamy-profile: device ..." line per device is printed when the profiles are built.
//
// Qwen4 tree (R3 + qwen4exp): the bit table is the one of the R3 tree plus hc_up, so masks and overrides carry over.
// The Qwen4 paths are covered by: moe (also the HC MoE window, GGML_CUDA_OCCAMY_MOE_HC), gdn (also the GDN_Q4 window,
// 1..4 sequences and the GDN_T2 verify window), fa (also KVQ8), fa_gemm (also the n_kv_max sparse hint,
// GGML_CUDA_FA_MAXWELL_GEMM_SPARSE) and hc_up (GGML_CUDA_OCCAMY_HC_UP_FUSE). moe_q4 gates the Qwen4 MoE window of
// GGML_CUDA_OCCAMY_MOE_Q4 (1 token and the 2-token MTP verify); on non-Maxwell devices GGML_CUDA_OCCAMY_PASCAL=1 releases it.

#include <cstddef>
#include <cstdint>

enum : uint32_t {
    GGML_CUDA_OCCAMY_F_MOE              = 1u <<  0, // fused MoE window (moe_v2 / moe_v3)               GGML_CUDA_OCCAMY_FUSED
    GGML_CUDA_OCCAMY_F_GDN              = 1u <<  1, // fused GDN window (gdn_fused*, gdn_fused2<0|1>)    GGML_CUDA_OCCAMY_GDN
    GGML_CUDA_OCCAMY_F_FA               = 1u <<  2, // occamy decode FA (split-K, MROW, FA2, 2CALL, KVQ8)GGML_CUDA_OCCAMY_FA(_MROW)
    GGML_CUDA_OCCAMY_F_Q2_COHORT        = 1u <<  3, // moe_q2_cohorts / moe_q2_down4, grid dim3(q2x, 2)   ..._MOE_Q2_COHORTS
    GGML_CUDA_OCCAMY_F_GDN_Q8           = 1u <<  4, // gdn_fused2<2|3> (Q8A / Q8C, XMAD dot)              ..._GDN_T2_Q8A/Q8C
    GGML_CUDA_OCCAMY_F_STATE_DIRECT     = 1u <<  5, // two-sequence direct GDN state                      ..._GDN_STATE_DIRECT
    GGML_CUDA_OCCAMY_F_FA_SPARSE        = 1u <<  6, // sparse decode FA from 8192 keys                    ..._FA_SPARSE
    GGML_CUDA_OCCAMY_F_FA_GEMM          = 1u <<  7, // GEMM prefill FA (cuBLAS SGEMM)                     GGML_CUDA_FA_MAXWELL_GEMM
    GGML_CUDA_OCCAMY_F_COMPACT          = 1u <<  8, // 16-byte argmax readback                            LLAMA_OCCAMY_COMPACT_*
    GGML_CUDA_OCCAMY_F_HEAD_ROWPACK     = 1u <<  9, // row-packed vocabulary head (stock Q4_0 dot)        GGML_CUDA_HEAD_ROWPACK_SM52
    GGML_CUDA_OCCAMY_F_XMAD_MMVQ        = 1u << 10, // XMAD Q4_0 MMVQ + XMAD head (Maxwell knob, cc 5.x)  GGML_CUDA_MMVQ_SM52, ..._N1_XMAD_SM52
    GGML_CUDA_OCCAMY_F_XMAD_MMQ         = 1u << 11, // XMAD MMQ + token-Q8 MMQ (needs sm_52 SASS)         GGML_CUDA_MMQ_XMAD_SM52
    GGML_CUDA_OCCAMY_F_MMQ_COMPACT      = 1u << 12, // compact expert tiles / tails (prefill)             GGML_CUDA_MMQ_COMPACT_SM52
    GGML_CUDA_OCCAMY_F_MAXWELL_FUSION   = 1u << 13, // MMVQ fusion on cc <= Pascal                       GGML_CUDA_MAXWELL_FUSION
    GGML_CUDA_OCCAMY_F_GATE_COPY        = 1u << 14, // packed attention gate extraction (exact copy)      GGML_CUDA_GATE_COPY
    GGML_CUDA_OCCAMY_F_GATE_Q8X2        = 1u << 15, // two-row q8_1 output of the smallfuse gate          GGML_CUDA_GATE_Q8X2
    GGML_CUDA_OCCAMY_F_ROUTE8           = 1u << 16, // top-8 routing helper (prefill MMQ)                 GGML_CUDA_MMQ_ROUTE8_SM52
    GGML_CUDA_OCCAMY_F_GDN_SMEM_PREFILL = 1u << 17, // shared-memory GDN prefill tiles                    GGML_CUDA_GDN_SMEM_PREFILL_TILE8
    GGML_CUDA_OCCAMY_F_HC_UP            = 1u << 18, // Qwen4 hc_*_up Q8_0 matvec fused into DSV4_HC_PRE   GGML_CUDA_OCCAMY_HC_UP_FUSE
    GGML_CUDA_OCCAMY_F_MOE_Q4           = 1u << 19, // Qwen4 MoE window, 1-2 tokens (moe_v3/q2 <HC>)     GGML_CUDA_OCCAMY_MOE_Q4
    GGML_CUDA_OCCAMY_F_COUNT_           = 20,
};

struct ggml_cuda_occamy_profile {
    int      device               = -1;    // ggml CUDA device index (CUDA<n>)
    int      physical_device      = -1;
    int      cc                   = 0;     // compute capability, 100*major + 10*minor
    int      sass                 = 0;     // ggml_cuda_highest_compiled_arch(cc): the code that actually runs
    int      nsm                  = 0;
    int      regs_per_sm          = 0;
    int      regs_per_block       = 0;
    size_t   smem_per_sm          = 0;
    size_t   smem_per_block       = 0;
    size_t   smem_per_block_optin = 0;
    int      l2_bytes             = 0;
    int      max_threads_per_sm   = 0;
    int      max_blocks_per_sm    = 0;
    bool     dp4a                 = false; // native __dp4a (cc >= 610)
    bool     fast_fp16            = false;
    bool     maxwell              = false; // NVIDIA cc 5.x: the Maxwell-only knobs may act
    bool     certified            = false; // cc 520: the author's measured configuration, every feature on
    uint32_t allowed              = 0;     // features the compiled code can run on this device
    uint32_t features             = 0;     // effective features (default table, env override, & allowed)
    int      q2_cohort_x          = 0;     // blocks per token cohort of moe_q2_cohorts/down4 (M40: 24 = nsm)
    char     name[96]             = {};
};

const ggml_cuda_occamy_profile & ggml_cuda_occamy_get_profile(int device);

// true if every bit of `features` is enabled on `device`
bool ggml_cuda_occamy_has(int device, uint32_t features);

// like ggml_cuda_occamy_has(), but a request blocked by the profile is logged once per (device, feature):
// "occamy-profile: device <n> cc <cc>: <what> blocked (feature <name> off ...)". Call it only once the env switch of
// the path is known to be on, so that only real requests are reported.
bool ggml_cuda_occamy_allows(int device, uint32_t features, const char * what);

// once per (tag, device, reason): "<tag>: window rejected: <why> (device <n>)", independent of GGML_CUDA_OCCAMY_DEBUG.
// Used for windows that are real MoE/GDN blocks but cannot be fused (wrong buffer, layout, occupancy ...).
void ggml_cuda_occamy_log_reject(const char * tag, int device, const char * why);

// once per (what, device): "occamy-profile: device <n>: <what> engaged". `what` must be a string literal.
// Shows without GGML_CUDA_OCCAMY_DEBUG which fused paths run on which card (two-card layer split).
void ggml_cuda_occamy_log_engaged(const char * what, int device);

int ggml_cuda_occamy_pascal_mode();   // GGML_CUDA_OCCAMY_PASCAL (0 = default)
