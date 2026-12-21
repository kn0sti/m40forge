#pragma once
// native-occamy Track G (13 Oct 2026): fused qwen35moe GDN (gated delta net) layer decode segment for sm_52.
// Window = attn_norm RMS_NORM .. attention residual ADD (qkv/gate/alpha/beta GEMV, conv1d(4) + state, l2norm,
// softplus/exp gate, sigmoid beta, delta rule state update, gated rmsnorm * silu(z), ssm_out GEMV + residual).
// Env-gated: GGML_CUDA_OCCAMY_GDN=1 (default off). n_tokens == 1, n_seqs == 1, n_rs == 1 only; mismatch -> normal path.
//   GGML_CUDA_OCCAMY_GDN_3L=1     3-launch variant (no grid barrier)
//   GGML_CUDA_OCCAMY_DEBUG=1      log the first fused window, rejected GDN windows (with the op list once) and counters
//   GGML_CUDA_OCCAMY_GDN_CHECK=N  on the first N fused windows also run the stock ops and print max abs/rel diff
//                                 of the layer output, the written SSM state and the written conv state
#include "common.cuh"

struct ggml_cuda_occamy_gdn_match {
    int n_nodes = 0;
    int n_seqs = 1;
    int q4 = 0;                              // Q4-O1: 1 = Qwen4 window (kernel G=1), set by the Qwen4 matcher branch
    size_t gate_offs = 0, alpha_offs = 0, beta_offs = 0;   // Q4-O1: byte offsets into merged qkv_gate / beta_alpha weights
    int nt = 1;                              // GDN2 (GGML_CUDA_OCCAMY_GDN_T2=1): 2 = two-token single-sequence MTP1 verify window; GDN-T4: 3/4
    const ggml_tensor *gr_ssm=nullptr,*gdn=nullptr,*cpy_ssm=nullptr;
    const ggml_tensor * h = nullptr;         // residual stream in [2048]
    const ggml_tensor * norm_w = nullptr;    // attn_norm [2048]
    float eps_attn = 1e-6f, eps_l2 = 1e-6f / 128, scale_l2 = 0.088388f, eps_gated = 1e-6f;
    const ggml_tensor * wqkv = nullptr, * wgate = nullptr, * walpha = nullptr, * wbeta = nullptr, * wout = nullptr; // Q4_0
    const ggml_tensor * conv_w = nullptr;    // f32 [4, 8192]
    const ggml_tensor * dt_bias = nullptr;   // f32 [32]
    const ggml_tensor * ssm_a = nullptr;     // f32 [32]
    const ggml_tensor * ssm_norm = nullptr;  // f32 [128]
    const ggml_tensor * s_copy = nullptr;    // I32 [1] source row of both recurrent states
    const float * conv_base = nullptr; size_t conv_stride = 0;   // get_rows source (row = s_copy[0]) and row stride in floats
    const float * ssm_base  = nullptr; size_t ssm_stride  = 0;
    float * conv_out = nullptr;              // cpy destination of the new conv state [3, 8192]
    float * state_out = nullptr;             // cpy destination of the new SSM state [128,128,32]
    float * conv_out1 = nullptr;             // GDN2: rollback snapshot plane 1 (state after token 1); conv_out/state_out = after token 2
    float * state_out1 = nullptr;
    float * conv_tok[4] = {};                // GDN-T4: plane of the state after token j+1 (conv_tok/state_tok[nt-1] = conv_out/state_out)
    float * state_tok[4] = {};
    float * zero_conv = nullptr;             // build_rs state_zero rows (rs_zero >= 0): zeroed before the kernel reads the states
    float * zero_ssm = nullptr;
    ggml_tensor * out = nullptr;             // residual ADD output [2048]
};

bool ggml_cuda_occamy_gdn_enabled();
int  ggml_cuda_occamy_gdn_check_budget();   // remaining CHECK windows (decrements)
bool ggml_cuda_occamy_gdn_q4();   // Q4-O1: GGML_CUDA_OCCAMY_GDN_Q4 (default ON in cert, =0 opts out)
bool ggml_cuda_occamy_gdn_match_window(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, ggml_cuda_occamy_gdn_match & m);
void ggml_cuda_occamy_gdn_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_gdn_match & m, float * out_override);
// D1b (GGML_CUDA_OCCAMY_N2SPLIT=1): two-sequence window as two n=1 fused launches after a general host-decided state gather.
// Returns false (caller keeps the STATE_DIRECT path) when the layout is not covered.
// D1BF (GGML_CUDA_OCCAMY_N2GDN=1, needs N2SPLIT=1 and the REPACK path): the two n=1 launches become one gdn_fused2 launch
// (weights read once, per-sequence arithmetic unchanged); falls back to two launches when its occupancy grid is too small.
// Q4-N8: also the Qwen4 window (m.q4) with 2..4 sequences (pairs -> gdn_fused2<1>, odd row -> n=1 G=1 launch); with
// GGML_CUDA_OCCAMY_GDN_Q4=1 it needs neither N2SPLIT nor STATE_DIRECT. out_override (CHECK only) replaces the [H, ns] output.
bool ggml_cuda_occamy_gdn_split2(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_gdn_match & m, float * out_override = nullptr);
void ggml_cuda_occamy_gdn_graph_begin();
// GDN2 (GGML_CUDA_OCCAMY_GDN_T2=1, REPACK path): two-token single-sequence verify window (m.nt == 2) as one
// gdn_fused2<1> launch; token 2 continues from token 1's conv/recurrent state, both snapshot planes written.
// Returns false when the kernel is unavailable (caller runs the window's nodes unfused).
// Q4-T2: the Qwen4 window (m.q4) takes gdn_fused2<1, 1> (G=1) on its own grid; on with GDN_T2=1 and GDN_Q4 (default on),
// GGML_CUDA_OCCAMY_GDN_Q4_T2=0 opts out. A single-token window with K=2 snapshots is not fused (stock nodes).
bool ggml_cuda_occamy_gdn_t2(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_gdn_match & m);
// GDN-T4 (GGML_CUDA_OCCAMY_GDN_T4=1, REPACK path, Qwen4 window only): verify window of one sequence with 3 or 4 tokens
// (gated_delta_net K = 3/4) as one gdn_fusedT<3|4> launch; per token the arithmetic of the n=1 G=1 kernel run as a chain.
// Returns false when the kernel is unavailable (caller runs the window's nodes unfused). out_override (CHECK only).
bool ggml_cuda_occamy_gdn_t4(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_gdn_match & m, float * out_override = nullptr);
// GDN-T4 CHECK reference: nt chained n=1 launches; conv_chain/ssm_chain row 0 = source state (caller), row j = after token j.
bool ggml_cuda_occamy_gdn_t4_ref(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_gdn_match & m, float * out, float * conv_chain, float * ssm_chain);
