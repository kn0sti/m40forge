#pragma once
#include "common.cuh"

// GGML_CUDA_OCCAMY_HC_FRONT=1 (opt-in): the front half of a Qwen4 hyper-connection mixer at batch 1..2
//   RMS_NORM(x [n_embd, hc, nt]) -> MUL(w_norm [n_embd, hc]) -> [RESHAPE] -> MUL_MAT(w_down Q8_0 [hc*n_embd, R]) -> SCALE
//   -> [VIEW lo, VIEW inject] -> UNARY SILU(lo)
// as one kernel. It writes the three tensors the rest of the graph reads (the MUL output = normalized streams for
// DSV4_HC_PRE, the SCALE output = lo + inject, the SILU output = input of hc_*_up). The normalized activation is kept
// in F16 shared memory for the matvec (finer than the stock Q8_1 requant); the RMS sums run in F32.
struct ggml_cuda_occamy_hcfront_match {
    ggml_tensor * post  = nullptr;   // optional DSV4_HC_POST of the previous combine (with SIGMOID -> SCALE folded in)
    ggml_tensor * sig   = nullptr;   // its SIGMOID node (source = the inject logits)
    float post_scale    = 2.0f;
    ggml_tensor * norm  = nullptr;   // RMS_NORM
    ggml_tensor * mul   = nullptr;   // MUL (written)
    ggml_tensor * mm    = nullptr;   // MUL_MAT (not written)
    ggml_tensor * scale = nullptr;   // SCALE (written)
    ggml_tensor * silu  = nullptr;   // UNARY SILU (written)
    int last = -1;                   // index of the SILU node
};

bool ggml_cuda_occamy_hcfront_enabled();
// GGML_CUDA_OCCAMY_HC_FRONT=2 also folds the preceding SIGMOID -> SCALE -> DSV4_HC_POST (the previous combine) into the kernel
int  ggml_cuda_occamy_hcfront_mode();
bool ggml_cuda_occamy_hcfront_match_bridge(const ggml_cgraph * cgraph, int i, ggml_cuda_occamy_hcfront_match & m);
bool ggml_cuda_occamy_hcfront_match_window(const ggml_cgraph * cgraph, int i, ggml_cuda_occamy_hcfront_match & m);
void ggml_cuda_occamy_hcfront(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_hcfront_match & m);
