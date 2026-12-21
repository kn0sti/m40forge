// native-occamy Track D (12 Oct 2026): fused qwen35moe MoE-block DECODE kernel (batch 1), sm_52.
// Kernel = native-occamy/decode/moe_fused.cu moe_v2 (d2): coalesced uint4 loads staged through per-warp smem.
//   A: rmsnorm(h)*w (per block) + router logits 256x2048 F32 and the shared-expert gate scalar, quarter-row partials
//   B: softmax + top-8 + renormalise (per block, redundant); shexp gate/up + 8x512 routed gate/up rows -> silu*mul
//   C: per output row: 8 routed down rows weighted + shared down row * sigmoid(gate) + residual h
// One persistent launch with an occupancy-sized grid and a bounded-spin grid barrier (__trap on timeout),
// or 3 launches (GGML_CUDA_OCCAMY_3L=1). Activations stay fp32 (no q8_1 requantisation).
#include "occamy-fused.cuh"
#include "unary.cuh"
#include "occamy-profile.cuh"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>

namespace occamy {

constexpr int H = 2048, NE = 256, TOPK = 8, FF = 512, FFS = 512;
constexpr int QB = 18;
constexpr int QB8 = 34;
constexpr int ROW_GU = H / 32 * QB;    // 1152 B
constexpr int ROW_D  = FF / 32 * QB;   // 288 B
constexpr int ROW_GU_Q8 = H / 32 * QB8;   // 2176 B
constexpr int ROW_D_Q8  = FFS / 32 * QB8; // 544 B
constexpr int NT = 256, NW = NT / 32;
constexpr int CH = 68;
constexpr int NQ = 4, QK = H / NQ;
constexpr int NTA = NQ * (NE + 1), NTB = FFS + TOPK * FF;
constexpr int STW = 648;
constexpr int SMEM_FLOATS  = (TOPK * FF + FFS) / 64 * CH + (TOPK * FF + FFS) / 32 * 2 / 2 * 2 + 64;
constexpr int SMEM2_FLOATS = SMEM_FLOATS + NW * STW;
constexpr unsigned SPIN_LIMIT = 1u << 26;   // ~seconds of spinning -> a non-co-resident grid traps instead of hanging

struct Layer {
    const float * gate_inp;
    const float * gate_inp_sh;
    const uint8_t * gate_exps, * up_exps, * down_exps;
    const uint8_t * gate_sh, * up_sh, * down_sh;
};
struct Scratch {
    float logits[NE];
    float h_sh[FFS];
    float gsh;
    float h_exp[TOPK * FF];
    float lpart[NQ][NE], gpart[NQ];
    unsigned bar_count, bar_gen;
};
struct Params {
    Layer L;
    const float * h;
    const float * norm;
    float * out;
    Scratch * s;
    float eps;   // rms_norm eps; HC windows (no norm): expert weight scale
};

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void grid_barrier(Scratch * s) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned * genp = &s->bar_gen;
        unsigned gen = *genp;
        __threadfence();
        if (atomicAdd(&s->bar_count, 1) == gridDim.x - 1) {
            s->bar_count = 0;
            __threadfence();
            atomicAdd(&s->bar_gen, 1);
        } else {
            unsigned k = 0;
            while (*genp == gen) {
                if (++k > SPIN_LIMIT) { __trap(); }
            }
        }
        __threadfence();
    }
    __syncthreads();
}
__device__ __forceinline__ float nib(unsigned v, int k) {
    return __int_as_float(__byte_perm(v, 0x3F000000u, 0x7044u | (k << 8)));
}
struct Q9 { unsigned w[9]; };
__device__ __forceinline__ Q9 lds9(const unsigned * p) { Q9 q;
#pragma unroll
    for (int i = 0; i < 9; ++i) q.w[i] = p[i];
    return q; }
// MOE1 (GGML_CUDA_MOE_LOP3=1, DX bit 16): nibble unpack (v & 0x0F0F0F0F) | 0x80808080 as one LOP3 instead of
// AND + OR (LOP32I x2). Same bits -> same nibble floats, same FMA order -> bit-identical.
__device__ __forceinline__ unsigned unpk(unsigned v) {
    unsigned r;
    asm("lop3.b32 %0, %1, 0x0F0F0F0F, 0x80808080, 0xEA;" : "=r"(r) : "r"(v));
    return r;
}
// EX (MOE2 tail only): the main-loop contraction fma(d0, P, d1 * Q), P/Q = fma(a, 128, -136 * sx) (from PTX+SASS), spelled out
// so a different call site cannot contract the same expression the other way round.
template <bool L3 = false, bool EX = false, bool Q8 = false>
__device__ __forceinline__ float dot2c(const Q9 & q, const float * xc, float2 sx) {
    const unsigned w0 = q.w[0], w1 = q.w[1], w2 = q.w[2], w3 = q.w[3], w4 = q.w[4];
    float d0 = __half2float(__ushort_as_half((unsigned short)(w0 & 0xFFFF)));
    float d1 = __half2float(__ushort_as_half((unsigned short)(w4 >> 16)));
    unsigned q0[4] = { __byte_perm(w0, w1, 0x5432), __byte_perm(w1, w2, 0x5432), __byte_perm(w2, w3, 0x5432), __byte_perm(w3, w4, 0x5432) };
    unsigned q1[4] = { q.w[5], q.w[6], q.w[7], q.w[8] };
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned lo = L3 ? unpk(q0[i]) : (q0[i] & 0x0F0F0F0Fu) | 0x80808080u, hi = L3 ? unpk(q0[i] >> 4) : ((q0[i] >> 4) & 0x0F0F0F0Fu) | 0x80808080u;
        float4 xl = *(const float4 *)(xc + 4 * i), xh = *(const float4 *)(xc + 16 + 4 * i);
        a0 = fmaf(nib(lo, 0), xl.x, a0); a0 = fmaf(nib(lo, 1), xl.y, a0); a0 = fmaf(nib(lo, 2), xl.z, a0); a0 = fmaf(nib(lo, 3), xl.w, a0);
        a0 = fmaf(nib(hi, 0), xh.x, a0); a0 = fmaf(nib(hi, 1), xh.y, a0); a0 = fmaf(nib(hi, 2), xh.z, a0); a0 = fmaf(nib(hi, 3), xh.w, a0);
        lo = L3 ? unpk(q1[i]) : (q1[i] & 0x0F0F0F0Fu) | 0x80808080u; hi = L3 ? unpk(q1[i] >> 4) : ((q1[i] >> 4) & 0x0F0F0F0Fu) | 0x80808080u;
        xl = *(const float4 *)(xc + 32 + 4 * i); xh = *(const float4 *)(xc + 48 + 4 * i);
        a1 = fmaf(nib(lo, 0), xl.x, a1); a1 = fmaf(nib(lo, 1), xl.y, a1); a1 = fmaf(nib(lo, 2), xl.z, a1); a1 = fmaf(nib(lo, 3), xl.w, a1);
        a1 = fmaf(nib(hi, 0), xh.x, a1); a1 = fmaf(nib(hi, 1), xh.y, a1); a1 = fmaf(nib(hi, 2), xh.z, a1); a1 = fmaf(nib(hi, 3), xh.w, a1);
    }
    if (Q8) {
        // With integral activations the nibble FMA accumulates exactly. Remove the 128 offset
        // before applying the half-rounded Q8_1 scale and the original-input sum correction.
        const float dot0 = __fmaf_rn(a0, 128.f, -sx.x);
        const float dot1 = __fmaf_rn(a1, 128.f, -sx.y);
        return __fmaf_rn(d0, __fmaf_rn(dot0, xc[64], -8.f * xc[65]), d1 * __fmaf_rn(dot1, xc[66], -8.f * xc[67]));
    }
    if (EX) return __fmaf_rn(d0, __fmaf_rn(a0, 128.f, -__fmul_rn(sx.x, 136.f)), __fmul_rn(d1, __fmaf_rn(a1, 128.f, -__fmul_rn(sx.y, 136.f))));
    return d0 * (128.f * a0 - 136.f * sx.x) + d1 * (128.f * a1 - 136.f * sx.y);
}
__device__ __forceinline__ void load_norm(float * xs, float2 * sums, const float * h, const float * w, float * red, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += NT) { float v = h[i]; xs[(i >> 6) * CH + (i & 63)] = v; ss += v * v; }
    ss = wsum(ss);
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) tot += red[i];
    const float sc = rsqrtf(tot / H + eps);
    for (int i = threadIdx.x; i < H; i += NT) xs[(i >> 6) * CH + (i & 63)] *= sc * __ldg(w + i);
    __syncthreads();
    for (int b = warp; b < H / 32; b += NW) {
        float s = wsum(xs[(b >> 1) * CH + (b & 1) * 32 + lane]);
        if (lane == 0) ((float *)sums)[b] = s;
    }
    __syncthreads();
}
template <int THREADS, bool SUMS = true>
__device__ __forceinline__ void load_hc(float * xs, float2 * sums, const float * h) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < H; i += THREADS) {
        xs[(i >> 6) * CH + (i & 63)] = h[i];
    }
    __syncthreads();
    if (SUMS) {
        for (int b = warp; b < H / 32; b += THREADS / 32) {
            float s = wsum(xs[(b >> 1) * CH + (b & 1) * 32 + lane]);
            if (lane == 0) ((float *)sums)[b] = s;
        }
        __syncthreads();
    }
}
__device__ __forceinline__ void ldA(const Layer & L, int t, int lane, float4 * w) {
    const int row = t >> 2, q = t & 3;
    const float4 * p = (const float4 *)((row < NE ? L.gate_inp + (size_t)row * H : L.gate_inp_sh) + q * QK);
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = __ldg(p + lane + 32 * i);
}
__device__ __forceinline__ void rowB(const Layer & L, const int * sel, int t, const uint8_t *& g, const uint8_t *& u) {
    if (t < FFS) { g = L.gate_sh + (size_t)t * ROW_GU; u = L.up_sh + (size_t)t * ROW_GU; }
    else { const int k = (t - FFS) / FF, r = (t - FFS) % FF; const size_t off = ((size_t)sel[k] * FF + r) * ROW_GU; g = L.gate_exps + off; u = L.up_exps + off; }
}
__device__ __forceinline__ void ldB(const uint8_t * g, const uint8_t * u, int lane, uint4 * v) {
    const uint4 * g4 = (const uint4 *)g, * u4 = (const uint4 *)u;
    v[0] = __ldg(g4 + lane); v[1] = __ldg(g4 + lane + 32); v[3] = __ldg(u4 + lane); v[4] = __ldg(u4 + lane + 32);
    if (lane < 8) { v[2] = __ldg(g4 + lane + 64); v[5] = __ldg(u4 + lane + 64); }
}
__device__ __forceinline__ void route(const Scratch * s, int lane, int * sel, float * selw) {
    float v[NE / 32];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) {
        float a = 0.f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) a += __ldcg(&s->lpart[q][lane + 32 * i]);
        v[i] = a; m = fmaxf(m, a);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) { v[i] = expf(v[i] - m); sum += v[i]; }
    sum = wsum(sum);
    const float inv = 1.f / sum;
#pragma unroll
    for (int i = 0; i < NE / 32; ++i) v[i] *= inv;
    float ws = 0.f;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -1.f; int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < NE / 32; ++i) if (v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o); int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
#pragma unroll
        for (int i = 0; i < NE / 32; ++i) if (bi == lane + 32 * i) v[i] = -2.f;
        if (lane == 0) { sel[k] = bi; selw[k] = bv; }
        ws += bv;
    }
    ws = fmaxf(ws, 6.103515625e-5f);
    __syncwarp();
    if (lane < TOPK) selw[lane] /= ws;
}

// DX (GGML_CUDA_MOE_DOWNX=1): down prologue reordered so the L2-resident activations (h_exp/h_sh/gpart) are
// requested before the first down rows (DRAM), instead of queueing behind them; group sums straight from
// registers (same lanes, same butterfly) -> one __syncthreads instead of two (bit 1).
// Bit 2: down rows dealt warp-major (row = warp * grid + block + k * W) so the partial last row wave
// (2048 rows over 384 warps) is spread over every block/SM instead of the first 16 blocks.
// Rows are independent and each row's arithmetic is unchanged -> bit-identical output.
// C07 (GGML_CUDA_MOE_DOWNH, default off; fused PHASE 0 only):
// bit 4 (DOWNH=1): selected-expert down row bases cb[] (sel valid since route+__syncthreads in phase B) and the
//   shexp gate gpart -> gl -> sigmoid (gpart final since barrier 1) are formed before barrier 2, not after it.
// bit 8 (DOWNH=2, needs bit 4): the first down row of each warp (read-only weights, DRAM) is also issued before
//   barrier 2, so its latency overlaps the barrier wait instead of the activation prologue.
// No added global traffic, no added barrier/__syncthreads; same loads, same sum order, same FP32 ops.
template <int PHASE, int DX = 0>
__global__ void __launch_bounds__(NT, 2) moe_v2(Params P) {
    extern __shared__ float smem[];
    __shared__ int sel[TOPK];
    __shared__ float selw[TOPK];
    __shared__ float red[NW];
    float * xs = smem;
    float2 * sums = (float2 *)(smem + (TOPK * FF + FFS) / 64 * CH);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned * stg = (unsigned *)(smem + SMEM_FLOATS) + warp * STW;
    uint4 * stg4 = (uint4 *)stg;
    const int gw = blockIdx.x * NW + warp, W = gridDim.x * NW;
    Scratch * s = P.s;
    const Layer & L = P.L;

    if (PHASE == 0 || PHASE == 1) {
        float4 cw[4], nw[4];
        int t = gw;
        if (t < NTA) ldA(L, t, lane, cw);
        load_norm(xs, sums, P.h, P.norm, red, P.eps);
        for (; t < NTA; t += W) {
            const int tn = t + W;
            if (tn < NTA) ldA(L, tn, lane, nw);
            const int row = t >> 2, q = t & 3;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = q * (QK / 4) + lane + 32 * i;
                const float4 xv = *(const float4 *)(xs + ((4 * e) >> 6) * CH + ((4 * e) & 63));
                a = fmaf(cw[i].x, xv.x, a); a = fmaf(cw[i].y, xv.y, a); a = fmaf(cw[i].z, xv.z, a); a = fmaf(cw[i].w, xv.w, a);
            }
            a = wsum(a);
            if (lane == 0) { if (row < NE) s->lpart[q][row] = a; else s->gpart[q] = a; }
#pragma unroll
            for (int i = 0; i < 4; ++i) cw[i] = nw[i];
        }
    }
    if (PHASE == 0) grid_barrier(s);
    if (PHASE == 0 || PHASE == 2) {
        uint4 cv[6];
        bool have = false;
        const uint8_t * g, * u;
        if (gw < FFS) { rowB(L, sel, gw, g, u); ldB(g, u, lane, cv); have = true; }
        if (PHASE == 2) load_norm(xs, sums, P.h, P.norm, red, P.eps);
        if (warp == 0) route(s, lane, sel, selw);
        __syncthreads();
        const float * xc = xs + lane * CH; const float2 sx = sums[lane];
        for (int t = gw; t < NTB; t += W) {
            if (!have) { rowB(L, sel, t, g, u); ldB(g, u, lane, cv); }
            stg4[lane] = cv[0]; stg4[lane + 32] = cv[1]; stg4[72 + lane] = cv[3]; stg4[104 + lane] = cv[4];
            if (lane < 8) { stg4[lane + 64] = cv[2]; stg4[136 + lane] = cv[5]; }
            __syncwarp();
            const int tn = t + W; have = tn < NTB;
            if (have) { rowB(L, sel, tn, g, u); ldB(g, u, lane, cv); }
            float gg = wsum(dot2c<(DX & 16) != 0>(lds9(stg + lane * 9), xc, sx));
            float uu = wsum(dot2c<(DX & 16) != 0>(lds9(stg + 288 + lane * 9), xc, sx));
            if (lane == 0) { if (t < FFS) s->h_sh[t] = silu(gg) * uu; else s->h_exp[t - FFS] = silu(gg) * uu; }
            __syncwarp();
        }
    }
    constexpr bool HS = PHASE == 0 && (DX & 4), PF = HS && (DX & 8);
    const uint8_t * cb[6];
    uint4 cv[6];
    float gl = 0.f;
    int r = 0;
    if (HS) {
        r = (DX & 2) ? warp * gridDim.x + blockIdx.x : gw;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int uidx = lane + 32 * i, m = uidx / 18, w = uidx % 18;
            cb[i] = (m < TOPK ? L.down_exps + (size_t)sel[m < TOPK ? m : 0] * H * ROW_D : L.down_sh) + w * 16;
        }
        if (PF && r < H) {
#pragma unroll
            for (int i = 0; i < 5; ++i) cv[i] = __ldg((const uint4 *)(cb[i] + (size_t)r * ROW_D));
            if (lane < 2) cv[5] = __ldg((const uint4 *)(cb[5] + (size_t)r * ROW_D));
        }
        float gp[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) gp[q] = __ldcg(&s->gpart[q]);
#pragma unroll
        for (int q = 0; q < NQ; ++q) gl += gp[q];
    }
    if (PHASE == 0) grid_barrier(s);
    if (PHASE == 0 || PHASE == 3) {
        if (PHASE == 3) { if (warp == 0) route(s, lane, sel, selw); __syncthreads(); }
        constexpr int NX = (TOPK * FF + FFS) / NT, NXE = TOPK * FF / NT;
        float hv[(DX & 1) ? NX : 1], gp[NQ];
        if (DX & 1) {
#pragma unroll
            for (int j = 0; j < NX; ++j) {
                const int i = threadIdx.x + NT * j;
                hv[j] = j < NXE ? __ldcg(&s->h_exp[i]) : __ldcg(&s->h_sh[i - TOPK * FF]);
            }
#pragma unroll
            if (!HS) for (int q = 0; q < NQ; ++q) gp[q] = __ldcg(&s->gpart[q]);
        }
        if (!HS) {
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int uidx = lane + 32 * i, m = uidx / 18, w = uidx % 18;
            cb[i] = (m < TOPK ? L.down_exps + (size_t)sel[m < TOPK ? m : 0] * H * ROW_D : L.down_sh) + w * 16;
        }
        }
        if (!HS) r = (DX & 2) ? warp * gridDim.x + blockIdx.x : gw;
        if (!PF && r < H) {
#pragma unroll
            for (int i = 0; i < 5; ++i) cv[i] = __ldg((const uint4 *)(cb[i] + (size_t)r * ROW_D));
            if (lane < 2) cv[5] = __ldg((const uint4 *)(cb[5] + (size_t)r * ROW_D));
        }
        if (DX & 1) {
            // thread (warp, lane) slot j holds element 256j + 32warp + lane = group 8j + warp, lane position lane
#pragma unroll
            for (int j = 0; j < NX; ++j) {
                const int i = threadIdx.x + NT * j;
                xs[(i >> 6) * CH + (i & 63)] = hv[j];
                const float sm = wsum(hv[j]);
                if (lane == 0) ((float *)sums)[NW * j + warp] = sm;
            }
            __syncthreads();
            if (!HS) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) gl += gp[q];
            }
        } else {
        for (int i = threadIdx.x; i < TOPK * FF + FFS; i += NT) {
            float val = i < TOPK * FF ? __ldcg(&s->h_exp[i]) : __ldcg(&s->h_sh[i - TOPK * FF]);
            xs[(i >> 6) * CH + (i & 63)] = val;
        }
        __syncthreads();
        for (int b = warp; b < (TOPK * FF + FFS) / 32; b += NW) {
            float sm = wsum(xs[(b >> 1) * CH + (b & 1) * 32 + lane]);
            if (lane == 0) ((float *)sums)[b] = sm;
        }
        __syncthreads();
            if (!HS) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) gl += __ldcg(&s->gpart[q]);
            }
        }
        const float gs = 1.f / (1.f + expf(-gl));
        const float w0 = selw[lane >> 3], w1 = selw[(lane >> 3) + 4];
        // MOE2 bit 32 (GGML_CUDA_MOE_TAILBAL): rows >= HF (the partial last wave) are dealt block-wise instead of to
        // the first blocks' warps; their loads take the last main-loop prefetch slot (same bytes, no extra traffic).
        constexpr bool TB = (DX & 32) != 0;
#ifndef MOE2_DBG
#define MOE2_DBG 0
#endif
        const int HF = TB && !MOE2_DBG ? (H / W) * W : H;
        const int TT = H - (H / W) * W, tper = TT / (int)gridDim.x, tex = TT % (int)gridDim.x, bx = blockIdx.x;
        const int tn = TB ? tper + (bx < tex) : 0, tbase = (H / W) * W + bx * tper + min(bx, tex);
        for (; r < HF; r += W) {
#pragma unroll
            for (int i = 0; i < 5; ++i) stg4[lane + 32 * i] = cv[i];
            if (lane < 2) stg4[160 + lane] = cv[5];
            __syncwarp();
            const int rn = r + W;
            if (rn < HF) {
#pragma unroll
                for (int i = 0; i < 5; ++i) cv[i] = __ldg((const uint4 *)(cb[i] + (size_t)rn * ROW_D));
                if (lane < 2) cv[5] = __ldg((const uint4 *)(cb[5] + (size_t)rn * ROW_D));
            } else if (TB) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int k = threadIdx.x + NT * i;
                    if (k < tn * 162) {
                        const int j = k / 162, u = k % 162, m = u / 18, w = u % 18;
                        const uint8_t * b = (m < TOPK ? L.down_exps + (size_t)sel[m < TOPK ? m : 0] * H * ROW_D : L.down_sh) + w * 16;
                        cv[i] = __ldg((const uint4 *)(b + (size_t)(tbase + j) * ROW_D));
                    }
                }
            }
            float acc = w0 * dot2c<(DX & 16) != 0>(lds9(stg + lane * 9), xs + lane * CH, sums[lane])
                      + w1 * dot2c<(DX & 16) != 0>(lds9(stg + (lane + 32) * 9), xs + (lane + 32) * CH, sums[lane + 32]);
            if (lane < 8) acc += gs * dot2c<(DX & 16) != 0>(lds9(stg + (lane + 64) * 9), xs + (lane + 64) * CH, sums[lane + 64]);
            acc = wsum(acc);
            if (lane == 0) P.out[r] = P.h[r] + acc;
            __syncwarp();
        }
        if (TB && MOE2_DBG) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int k = threadIdx.x + NT * i;
                    if (k < tn * 162) {
                        const int j = k / 162, u = k % 162, m = u / 18, w = u % 18;
                        const uint8_t * b = (m < TOPK ? L.down_exps + (size_t)sel[m < TOPK ? m : 0] * H * ROW_D : L.down_sh) + w * 16;
                        cv[i] = __ldg((const uint4 *)(b + (size_t)(tbase + j) * ROW_D));
                    }
                }
        }
        if (TB && tn > 0) {   // tn is block-uniform -> barriers are uniform
            unsigned * bst = (unsigned *)(smem + SMEM_FLOATS);
            float * dts = (float *)(bst + 3 * STW);
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 2; ++i) { const int k = threadIdx.x + NT * i; if (k < tn * 162) ((uint4 *)bst)[k] = cv[i]; }
            __syncthreads();
            if (threadIdx.x < tn * 72) {
                const int j = threadIdx.x / 72, q = threadIdx.x % 72;
                dts[threadIdx.x] = dot2c<(DX & 16) != 0, true>(lds9(bst + j * STW + q * 9), xs + q * CH, sums[q]);
            }
            __syncthreads();
            if (warp < tn) {
                const float * dw = dts + warp * 72;
                float acc = __fmaf_rn(w0, dw[lane], __fmul_rn(w1, dw[lane + 32]));
                if (lane < 8) acc = __fmaf_rn(gs, dw[lane + 64], acc);
                acc = wsum(acc);
                if (lane == 0) P.out[tbase + warp] = P.h[tbase + warp] + acc;
            }
        }
    }
}

// WP4 moe_v3 (GGML_CUDA_MOE_V3=1, default off): occupancy rework of moe_v2<0, 61>.
// 512-thread blocks share one activation copy (xs/sums) across 16 warps, and each warp stages 1152 B instead of
// 2592 B: a gate/up row is staged as two 72-uint4 chunks (gate, then up), a down row as three chunks (experts 0-3,
// experts 4-7, shared expert). Target: <=64 regs, ~39 KB smem -> 2 x 512 threads = 32 warps/SM (was 16).
// Bit-identity with moe_v2<0, 61>: every row keeps its lane -> unit mapping, dot2c form (LOP3), butterfly order
// and the EX combine of the MOE2 tail; load_norm keeps the 256-thread sum-of-squares split; activation group sums
// are per 32-element group as before. Only the grid / warp -> row assignment and the staging granularity change.
constexpr int NT3 = 512, NW3 = NT3 / 32;
constexpr int STW3 = 72 * 4;
constexpr int SMEM3_FLOATS = SMEM_FLOATS + NW3 * STW3;

__device__ __forceinline__ void load_norm3(float * xs, float2 * sums, const float * h, const float * w, float * red, float eps) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < NT) {   // the first 256 threads reproduce moe_v2's per-thread / per-warp sum-of-squares split
        float ss = 0.f;
        for (int i = threadIdx.x; i < H; i += NT) { float v = h[i]; xs[(i >> 6) * CH + (i & 63)] = v; ss += v * v; }
        ss = wsum(ss);
        if (lane == 0) red[warp] = ss;
    }
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i) tot += red[i];
    const float sc = rsqrtf(tot / H + eps);
    for (int i = threadIdx.x; i < H; i += NT3) xs[(i >> 6) * CH + (i & 63)] *= sc * __ldg(w + i);
    __syncthreads();
    for (int b = warp; b < H / 32; b += NW3) {
        float s = wsum(xs[(b >> 1) * CH + (b & 1) * 32 + lane]);
        if (lane == 0) ((float *)sums)[b] = s;
    }
    __syncthreads();
}
// Match quantize_q8_1. Each pair of 32-value blocks has four padding floats for its scales and input sums.
__device__ __forceinline__ void stage_q8_block(float v, float * xs, float2 * sums, int block, int lane) {
    const float amax = warp_reduce_max<WARP_SIZE>(fabsf(v));
    const float sum = warp_reduce_sum<WARP_SIZE>(v);
    const float d = amax / 127.f;
    const float q = amax == 0.f ? 0.f : roundf(v / d);
    const float qsum = warp_reduce_sum<WARP_SIZE>(q);
    float * x = xs + (block >> 1) * CH;
    x[(block & 1) * 32 + lane] = q;
    if (lane == 0) {
        x[64 + 2 * (block & 1)] = __half2float(__float2half(d));
        x[65 + 2 * (block & 1)] = __half2float(__float2half(sum));
        ((float *)sums)[block] = 128.f * qsum;
    }
}

// one 72-uint4 chunk (a 1152 B gate or up row) per warp: lane holds uint4 lane, lane+32 and (lane < 8) lane+64
__device__ __forceinline__ void ld72(const uint8_t * p, int lane, uint4 * v) {
    const uint4 * p4 = (const uint4 *)p;
    v[0] = __ldg(p4 + lane); v[1] = __ldg(p4 + lane + 32);
    if (lane < 8) v[2] = __ldg(p4 + lane + 64);
}
__device__ __forceinline__ void st72(uint4 * stg4, int lane, const uint4 * v) {
    stg4[lane] = v[0]; stg4[lane + 32] = v[1];
    if (lane < 8) stg4[lane + 64] = v[2];
}
// down chunk c of row r: c < 2 -> selected experts 4c..4c+3 (72 uint4, = moe_v2 units 32c..32c+31),
// c == 2 -> shared-expert row (18 uint4 in lanes < 18, = moe_v2 units 64..71)
__device__ __forceinline__ void ldD(const Layer & L, const int * sel, int r, int c, int lane, uint4 * v) {
    if (c < 2) {
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int k = lane + 32 * i;
            if (i < 2 || lane < 8) {
                const int m = 4 * c + k / 18, w = k % 18;
                v[i] = __ldg((const uint4 *)(L.down_exps + ((size_t)sel[m] * H + r) * ROW_D) + w);
            }
        }
    } else if (lane < 18) {
        v[0] = __ldg((const uint4 *)(L.down_sh + (size_t)r * ROW_D) + lane);
    }
}

__device__ __forceinline__ float dot_q8_1blk(const unsigned short * sp, const float * x32) {
    const float d = __half2float(__ushort_as_half(sp[0]));
    float acc = 0.f;
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const unsigned u = (unsigned)sp[1 + 2 * i] | ((unsigned)sp[2 + 2 * i] << 16);
        const float4 xv = *(const float4 *)(x32 + 4 * i);
        acc = fmaf((float)(int8_t)(u & 0xFFu),         xv.x, acc);
        acc = fmaf((float)(int8_t)((u >> 8) & 0xFFu),  xv.y, acc);
        acc = fmaf((float)(int8_t)((u >> 16) & 0xFFu), xv.z, acc);
        acc = fmaf((float)(int8_t)((u >> 24) & 0xFFu), xv.w, acc);
    }
    return d * acc;
}
__device__ __forceinline__ void ld68(const uint8_t * p, int lane, uint4 * v) {
    const uint4 * p4 = (const uint4 *)p;
    v[0] = __ldg(p4 + lane); v[1] = __ldg(p4 + lane + 32);
    if (lane < 4) v[2] = __ldg(p4 + lane + 64);
}
__device__ __forceinline__ void st68(uint4 * stg4, int lane, const uint4 * v) {
    stg4[lane] = v[0]; stg4[lane + 32] = v[1];
    if (lane < 4) stg4[lane + 64] = v[2];
}
template <bool SH_Q8>
__device__ __forceinline__ void ldD_v3(const Layer & L, const int * sel, int r, int c, int lane, uint4 * v) {
    if (!SH_Q8 || c < 2) {
        ldD(L, sel, r, c, lane, v);
    } else {
        const uint4 * p4 = (const uint4 *)(L.down_sh + (size_t)r * ROW_D_Q8);
        v[0] = __ldg(p4 + lane);
        if (lane < 2) v[1] = __ldg(p4 + lane + 32);
    }
}

// Q4-C5 (GGML_CUDA_OCCAMY_MOE_HC): HC = 1 hyper-connection window (input pre-mixed by DSV4_HC_PRE, no norm, output =
// acc without a residual, HC_POST stays outside), HC = 2 the same with Q8_1-rounded activations (GGML_CUDA_OCCAMY_MOE_HC_Q8).
// HC = 0 is the Qwen3.6 kernel unchanged.
template <bool L3, bool SH_Q8 = false, int HC = 0>
__global__ void __launch_bounds__(NT3, 2) moe_v3(Params P) {
    static_assert(!(SH_Q8 && HC), "the HC window keeps a Q4_0 shared expert");
    constexpr bool Q8 = HC == 2;
    extern __shared__ float smem[];
    __shared__ int sel[TOPK];
    __shared__ float selw[TOPK];
    __shared__ float red[NW];
    float * xs = smem;
    float2 * sums = (float2 *)(smem + (TOPK * FF + FFS) / 64 * CH);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned * stg = (unsigned *)(smem + SMEM_FLOATS) + warp * STW3;
    uint4 * stg4 = (uint4 *)stg;
    const int gw = blockIdx.x * NW3 + warp, W = gridDim.x * NW3;
    Scratch * s = P.s;
    const Layer & L = P.L;

    // A: rmsnorm + router logits / shexp-gate quarter-row partials (per task identical to moe_v2)
    {
        float4 cw[4];
        int t = gw;
        if (t < NTA) ldA(L, t, lane, cw);
        if constexpr (HC != 0) { load_hc<NT3, !Q8>(xs, sums, P.h); }
        else                   { load_norm3(xs, sums, P.h, P.norm, red, P.eps); }
        for (; t < NTA; t += W) {
            const int row = t >> 2, q = t & 3;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = q * (QK / 4) + lane + 32 * i;
                const float4 xv = *(const float4 *)(xs + ((4 * e) >> 6) * CH + ((4 * e) & 63));
                a = fmaf(cw[i].x, xv.x, a); a = fmaf(cw[i].y, xv.y, a); a = fmaf(cw[i].z, xv.z, a); a = fmaf(cw[i].w, xv.w, a);
            }
            a = wsum(a);
            if (lane == 0) { if (row < NE) s->lpart[q][row] = a; else s->gpart[q] = a; }
            if (t + W < NTA) ldA(L, t + W, lane, cw);
        }
    }
    grid_barrier(s);
    // B: route; gate row chunk, then up row chunk, per row
    {
        uint4 cv[3];
        bool have = false;
        const uint8_t * g, * u;
        if (gw < FFS) {
            if constexpr (SH_Q8) {
                g = L.gate_sh + (size_t)gw * ROW_GU_Q8;
                ld68(g, lane, cv);
            } else {
                rowB(L, sel, gw, g, u); ld72(g, lane, cv);
            }
            have = true;
        }
        if (warp == 0) {
            route(s, lane, sel, selw);
            if constexpr (HC != 0) { if (lane < TOPK) selw[lane] *= P.eps; }
        }
        __syncthreads();
        if constexpr (Q8) {
            for (int b = warp; b < H / 32; b += NW3) {
                stage_q8_block(xs[(b >> 1) * CH + (b & 1) * 32 + lane], xs, sums, b, lane);
            }
            __syncthreads();
        }
        int t = gw;
        if constexpr (SH_Q8) {
            for (; t < FFS; t += W) {
                g = L.gate_sh + (size_t)t * ROW_GU_Q8;
                u = L.up_sh + (size_t)t * ROW_GU_Q8;
                if (!have) ld68(g, lane, cv);
                st68(stg4, lane, cv);
                __syncwarp();
                ld68(g + 1088, lane, cv);
                const unsigned short * sp = (const unsigned short *)stg + lane * 17;
                float gg = dot_q8_1blk(sp, xs + (lane >> 1) * CH + (lane & 1) * 32);
                __syncwarp();
                st68(stg4, lane, cv);
                __syncwarp();
                ld68(u, lane, cv);
                gg += dot_q8_1blk(sp, xs + ((lane + 32) >> 1) * CH + (lane & 1) * 32);
                gg = wsum(gg);
                __syncwarp();
                st68(stg4, lane, cv);
                __syncwarp();
                ld68(u + 1088, lane, cv);
                float uu = dot_q8_1blk(sp, xs + (lane >> 1) * CH + (lane & 1) * 32);
                __syncwarp();
                st68(stg4, lane, cv);
                __syncwarp();
                const int tn = t + W;
                have = tn < FFS;
                if (have) ld68(L.gate_sh + (size_t)tn * ROW_GU_Q8, lane, cv);
                uu += dot_q8_1blk(sp, xs + ((lane + 32) >> 1) * CH + (lane & 1) * 32);
                uu = wsum(uu);
                if (lane == 0) s->h_sh[t] = silu(gg) * uu;
                __syncwarp();
            }
            have = false;
        }
        const float * xc = xs + lane * CH; const float2 sx = sums[lane];
        for (; t < NTB; t += W) {
            if (!have) { rowB(L, sel, t, g, u); ld72(g, lane, cv); }
            st72(stg4, lane, cv);
            __syncwarp();
            ld72(u, lane, cv);
            const float gg = wsum(dot2c<L3, false, Q8>(lds9(stg + lane * 9), xc, sx));
            __syncwarp();
            st72(stg4, lane, cv);
            __syncwarp();
            const int tn = t + W; have = tn < NTB;
            if (have) { rowB(L, sel, tn, g, u); ld72(g, lane, cv); }
            const float uu = wsum(dot2c<L3, false, Q8>(lds9(stg + lane * 9), xc, sx));
            if constexpr (Q8) {
                if (lane == 0) { const float act = ggml_cuda_op_silu_single(gg) * uu; if (t < FFS) s->h_sh[t] = act; else s->h_exp[t - FFS] = act; }
            } else {
                if (lane == 0) { if (t < FFS) s->h_sh[t] = silu(gg) * uu; else s->h_exp[t - FFS] = silu(gg) * uu; }
            }
            __syncwarp();
        }
    }
    // C: down. First chunk of each warp's first row and the shexp gate logit are issued before barrier 2 (as DOWNH=2).
    int r = warp * gridDim.x + blockIdx.x;   // warp-major rows: the partial last wave is spread over every block
    uint4 cv[3];
    if (r < H) ldD_v3<SH_Q8>(L, sel, r, 0, lane, cv);
    float gl = 0.f;
    {
        float gp[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) gp[q] = __ldcg(&s->gpart[q]);
#pragma unroll
        for (int q = 0; q < NQ; ++q) gl += gp[q];
    }
    grid_barrier(s);
    {
        constexpr int NX = (TOPK * FF + FFS) / NT3, NXE = TOPK * FF / NT3;
        float hv[NX];
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int i = threadIdx.x + NT3 * j;
            hv[j] = j < NXE ? __ldcg(&s->h_exp[i]) : __ldcg(&s->h_sh[i - TOPK * FF]);
        }
        // thread (warp, lane) slot j holds element 512j + 32warp + lane = 32-element group 16j + warp
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            if constexpr (Q8) {
                stage_q8_block(hv[j], xs, sums, NW3 * j + warp, lane);
            } else {
                const int i = threadIdx.x + NT3 * j;
                xs[(i >> 6) * CH + (i & 63)] = hv[j];
                const float sm = wsum(hv[j]);
                if (lane == 0) ((float *)sums)[NW3 * j + warp] = sm;
            }
        }
        __syncthreads();
    }
    const float gs = 1.f / (1.f + expf(-gl));
    const float w0 = selw[lane >> 3], w1 = selw[(lane >> 3) + 4];
    for (; r < H; r += W) {
        st72(stg4, lane, cv);
        __syncwarp();
        ldD(L, sel, r, 1, lane, cv);
        const float dA = dot2c<L3, true, Q8>(lds9(stg + lane * 9), xs + lane * CH, sums[lane]);
        __syncwarp();
        st72(stg4, lane, cv);
        __syncwarp();
        ldD_v3<SH_Q8>(L, sel, r, 2, lane, cv);
        const float dB = dot2c<L3, true, Q8>(lds9(stg + lane * 9), xs + (lane + 32) * CH, sums[lane + 32]);
        __syncwarp();
        if constexpr (SH_Q8) {
            stg4[lane] = cv[0];
            if (lane < 2) stg4[lane + 32] = cv[1];
        } else {
            if (lane < 18) stg4[lane] = cv[0];
        }
        __syncwarp();
        if (r + W < H) ldD_v3<SH_Q8>(L, sel, r + W, 0, lane, cv);
        float acc = __fmaf_rn(w0, dA, __fmul_rn(w1, dB));
        if constexpr (SH_Q8) {
            if (lane < 8) {
                const unsigned short * sp = (const unsigned short *)stg + lane * 34;
                const float * xsh = xs + (lane + 64) * CH;
                float sh = 0.f;
#pragma unroll 1
                for (int b = 0; b < 2; ++b) sh += dot_q8_1blk(sp + b * 17, xsh + b * 32);
                acc = __fmaf_rn(gs, sh, acc);
            }
        } else {
            if (lane < 8) acc = __fmaf_rn(gs, dot2c<L3, true, Q8>(lds9(stg + lane * 9), xs + (lane + 64) * CH, sums[lane + 64]), acc);
        }
        acc = wsum(acc);
        if (lane == 0) P.out[r] = HC ? acc : P.h[r] + acc;
        __syncwarp();
    }
}
// HC != 0: Qwen4 HC window (no norm, no residual, expert weight scale in P.eps), HC = 2 with Q8_1 activations;
// per row the same arithmetic as moe_v3<true, false, HC>. HC = 0 is the R3 kernel unchanged.
template <int HC = 0>
__global__ void __launch_bounds__(NT3, 2) moe_q2_cohorts(Params P, bool capture_ids) {
    constexpr bool Q8 = HC == 2;
    const int physical=blockIdx.y*gridDim.x+blockIdx.x;
    const int row=physical%2, local_block=physical/2;
    P.h+=row*H; P.out+=row*H; P.s+=row;
    extern __shared__ float smem[];
    __shared__ int sel[TOPK];
    __shared__ float selw[TOPK];
    __shared__ float red[NW];
    float * xs = smem;
    float2 * sums = (float2 *)(smem + (TOPK * FF + FFS) / 64 * CH);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned * stg = (unsigned *)(smem + SMEM_FLOATS) + warp * STW3;
    uint4 * stg4 = (uint4 *)stg;
    const int gw = local_block * NW3 + warp, W = gridDim.x * NW3;
    Scratch * s = P.s;
    const Layer & L = P.L;

    // A: rmsnorm + router logits / shexp-gate quarter-row partials (per task identical to moe_v2)
    {
        float4 cw[4];
        int t = gw;
        if (t < NTA) ldA(L, t, lane, cw);
        if constexpr (HC != 0) { load_hc<NT3, !Q8>(xs, sums, P.h); }
        else                   { load_norm3(xs, sums, P.h, P.norm, red, P.eps); }
        for (; t < NTA; t += W) {
            const int row = t >> 2, q = t & 3;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = q * (QK / 4) + lane + 32 * i;
                const float4 xv = *(const float4 *)(xs + ((4 * e) >> 6) * CH + ((4 * e) & 63));
                a = fmaf(cw[i].x, xv.x, a); a = fmaf(cw[i].y, xv.y, a); a = fmaf(cw[i].z, xv.z, a); a = fmaf(cw[i].w, xv.w, a);
            }
            a = wsum(a);
            if (lane == 0) { if (row < NE) s->lpart[q][row] = a; else s->gpart[q] = a; }
            if (t + W < NTA) ldA(L, t + W, lane, cw);
        }
    }
    grid_barrier(s);
    // B: route; gate row chunk, then up row chunk, per row
    {
        uint4 cv[3];
        bool have = false;
        const uint8_t * g, * u;
        if (gw < FFS) { rowB(L, sel, gw, g, u); ld72(g, lane, cv); have = true; }
        if (warp == 0) {
            route(s, lane, sel, selw);
            if constexpr (HC != 0) { if (lane < TOPK) selw[lane] *= P.eps; }
        }
        __syncthreads();
        if (capture_ids && local_block==0 && threadIdx.x<TOPK) s->logits[threadIdx.x]=float(sel[threadIdx.x]);
        if constexpr (Q8) {
            for (int b = warp; b < H / 32; b += NW3) {
                stage_q8_block(xs[(b >> 1) * CH + (b & 1) * 32 + lane], xs, sums, b, lane);
            }
            __syncthreads();
        }
        const float * xc = xs + lane * CH; const float2 sx = sums[lane];
        for (int t = gw; t < NTB; t += W) {
            if (!have) { rowB(L, sel, t, g, u); ld72(g, lane, cv); }
            st72(stg4, lane, cv);
            __syncwarp();
            ld72(u, lane, cv);
            const float gg = wsum(dot2c<true, false, Q8>(lds9(stg + lane * 9), xc, sx));
            __syncwarp();
            st72(stg4, lane, cv);
            __syncwarp();
            const int tn = t + W; have = tn < NTB;
            if (have) { rowB(L, sel, tn, g, u); ld72(g, lane, cv); }
            const float uu = wsum(dot2c<true, false, Q8>(lds9(stg + lane * 9), xc, sx));
            if constexpr (Q8) {
                if (lane == 0) { const float act = ggml_cuda_op_silu_single(gg) * uu; if (t < FFS) s->h_sh[t] = act; else s->h_exp[t - FFS] = act; }
            } else {
                if (lane == 0) { if (t < FFS) s->h_sh[t] = silu(gg) * uu; else s->h_exp[t - FFS] = silu(gg) * uu; }
            }
            __syncwarp();
        }
    }
    // C: down. First chunk of each warp's first row and the shexp gate logit are issued before barrier 2 (as DOWNH=2).
    int r = warp * gridDim.x + local_block;   // warp-major rows: the partial last wave is spread over every block
    uint4 cv[3];
    if (r < H) ldD(L, sel, r, 0, lane, cv);
    float gl = 0.f;
    {
        float gp[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) gp[q] = __ldcg(&s->gpart[q]);
#pragma unroll
        for (int q = 0; q < NQ; ++q) gl += gp[q];
    }
    grid_barrier(s);
    {
        constexpr int NX = (TOPK * FF + FFS) / NT3, NXE = TOPK * FF / NT3;
        float hv[NX];
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int i = threadIdx.x + NT3 * j;
            hv[j] = j < NXE ? __ldcg(&s->h_exp[i]) : __ldcg(&s->h_sh[i - TOPK * FF]);
        }
        // thread (warp, lane) slot j holds element 512j + 32warp + lane = 32-element group 16j + warp
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            if constexpr (Q8) {
                stage_q8_block(hv[j], xs, sums, NW3 * j + warp, lane);
            } else {
                const int i = threadIdx.x + NT3 * j;
                xs[(i >> 6) * CH + (i & 63)] = hv[j];
                const float sm = wsum(hv[j]);
                if (lane == 0) ((float *)sums)[NW3 * j + warp] = sm;
            }
        }
        __syncthreads();
    }
    const float gs = 1.f / (1.f + expf(-gl));
    const float w0 = selw[lane >> 3], w1 = selw[(lane >> 3) + 4];
    for (; r < H; r += W) {
        st72(stg4, lane, cv);
        __syncwarp();
        ldD(L, sel, r, 1, lane, cv);
        const float dA = dot2c<true, true, Q8>(lds9(stg + lane * 9), xs + lane * CH, sums[lane]);
        __syncwarp();
        st72(stg4, lane, cv);
        __syncwarp();
        ldD(L, sel, r, 2, lane, cv);
        const float dB = dot2c<true, true, Q8>(lds9(stg + lane * 9), xs + (lane + 32) * CH, sums[lane + 32]);
        __syncwarp();
        if (lane < 18) stg4[lane] = cv[0];
        __syncwarp();
        if (r + W < H) ldD(L, sel, r + W, 0, lane, cv);
        float acc = __fmaf_rn(w0, dA, __fmul_rn(w1, dB));
        if (lane < 8) acc = __fmaf_rn(gs, dot2c<true, true, Q8>(lds9(stg + lane * 9), xs + (lane + 64) * CH, sums[lane + 64]), acc);
        acc = wsum(acc);
        if constexpr (HC != 0) { if (lane == 0) P.out[r] = acc; }
        else                   { if (lane == 0) P.out[r] = P.h[r] + acc; }
        __syncwarp();
    }
}
// A warp owns four adjacent output rows. Each group of eight lanes
// consumes the original eight 64-input units for its row and expert.
__device__ __forceinline__ void ld_down4(const Layer & L, const int * sel, int r, int k, int lane, uint4 * cv) {
    const uint8_t * p = k == TOPK ? L.down_sh : L.down_exps + size_t(sel[k]) * H * ROW_D;
    ld72(p + size_t(r) * ROW_D, lane, cv);
}
// HC != 0: Qwen4 HC window (no norm, no residual, expert weight scale in P.eps), HC = 2 with Q8_1 activations;
// per row the same arithmetic as moe_v3<true, false, HC>. HC = 0 is the R3 kernel unchanged.
template <int HC = 0>
__global__ void __launch_bounds__(NT3, 2) moe_q2_down4(Params P, bool capture_ids) {
    constexpr bool Q8 = HC == 2;
    const int physical=blockIdx.y*gridDim.x+blockIdx.x;
    const int row=physical%2, local_block=physical/2;
    P.h+=row*H; P.out+=row*H; P.s+=row;
    extern __shared__ float smem[];
    __shared__ int sel[TOPK];
    __shared__ float selw[TOPK];
    __shared__ float red[NW];
    float * xs = smem;
    float2 * sums = (float2 *)(smem + (TOPK * FF + FFS) / 64 * CH);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    unsigned * stg = (unsigned *)(smem + SMEM_FLOATS) + warp * STW3;
    uint4 * stg4 = (uint4 *)stg;
    const int gw = local_block * NW3 + warp, W = gridDim.x * NW3;
    Scratch * s = P.s;
    const Layer & L = P.L;

    // A: rmsnorm + router logits / shexp-gate quarter-row partials (per task identical to moe_v2)
    {
        float4 cw[4];
        int t = gw;
        if (t < NTA) ldA(L, t, lane, cw);
        if constexpr (HC != 0) { load_hc<NT3, !Q8>(xs, sums, P.h); }
        else                   { load_norm3(xs, sums, P.h, P.norm, red, P.eps); }
        for (; t < NTA; t += W) {
            const int row = t >> 2, q = t & 3;
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int e = q * (QK / 4) + lane + 32 * i;
                const float4 xv = *(const float4 *)(xs + ((4 * e) >> 6) * CH + ((4 * e) & 63));
                a = fmaf(cw[i].x, xv.x, a); a = fmaf(cw[i].y, xv.y, a); a = fmaf(cw[i].z, xv.z, a); a = fmaf(cw[i].w, xv.w, a);
            }
            a = wsum(a);
            if (lane == 0) { if (row < NE) s->lpart[q][row] = a; else s->gpart[q] = a; }
            if (t + W < NTA) ldA(L, t + W, lane, cw);
        }
    }
    grid_barrier(s);
    // B: route; gate row chunk, then up row chunk, per row
    {
        uint4 cv[3];
        bool have = false;
        const uint8_t * g, * u;
        if (gw < FFS) { rowB(L, sel, gw, g, u); ld72(g, lane, cv); have = true; }
        if (warp == 0) {
            route(s, lane, sel, selw);
            if constexpr (HC != 0) { if (lane < TOPK) selw[lane] *= P.eps; }
        }
        __syncthreads();
        if (capture_ids && local_block==0 && threadIdx.x<TOPK) s->logits[threadIdx.x]=float(sel[threadIdx.x]);
        if constexpr (Q8) {
            for (int b = warp; b < H / 32; b += NW3) {
                stage_q8_block(xs[(b >> 1) * CH + (b & 1) * 32 + lane], xs, sums, b, lane);
            }
            __syncthreads();
        }
        const float * xc = xs + lane * CH; const float2 sx = sums[lane];
        for (int t = gw; t < NTB; t += W) {
            if (!have) { rowB(L, sel, t, g, u); ld72(g, lane, cv); }
            st72(stg4, lane, cv);
            __syncwarp();
            ld72(u, lane, cv);
            const float gg = wsum(dot2c<true, false, Q8>(lds9(stg + lane * 9), xc, sx));
            __syncwarp();
            st72(stg4, lane, cv);
            __syncwarp();
            const int tn = t + W; have = tn < NTB;
            if (have) { rowB(L, sel, tn, g, u); ld72(g, lane, cv); }
            const float uu = wsum(dot2c<true, false, Q8>(lds9(stg + lane * 9), xc, sx));
            if constexpr (Q8) {
                if (lane == 0) { const float act = ggml_cuda_op_silu_single(gg) * uu; if (t < FFS) s->h_sh[t] = act; else s->h_exp[t - FFS] = act; }
            } else {
                if (lane == 0) { if (t < FFS) s->h_sh[t] = silu(gg) * uu; else s->h_exp[t - FFS] = silu(gg) * uu; }
            }
            __syncwarp();
        }
    }
    // C: down. First chunk of each warp's first row and the shexp gate logit are issued before barrier 2 (as DOWNH=2).
    int r = 4 * (warp * gridDim.x + local_block);   // warp-major rows: the partial last wave is spread over every block
    uint4 cv[3];
    if (r < H) ld_down4(L, sel, r, 0, lane, cv);
    float gl = 0.f;
    {
        float gp[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) gp[q] = __ldcg(&s->gpart[q]);
#pragma unroll
        for (int q = 0; q < NQ; ++q) gl += gp[q];
    }
    grid_barrier(s);
    {
        constexpr int NX = (TOPK * FF + FFS) / NT3, NXE = TOPK * FF / NT3;
        float hv[NX];
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int i = threadIdx.x + NT3 * j;
            hv[j] = j < NXE ? __ldcg(&s->h_exp[i]) : __ldcg(&s->h_sh[i - TOPK * FF]);
        }
        // thread (warp, lane) slot j holds element 512j + 32warp + lane = 32-element group 16j + warp
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            if constexpr (Q8) {
                stage_q8_block(hv[j], xs, sums, NW3 * j + warp, lane);
            } else {
                const int i = threadIdx.x + NT3 * j;
                xs[(i >> 6) * CH + (i & 63)] = hv[j];
                const float sm = wsum(hv[j]);
                if (lane == 0) ((float *)sums)[NW3 * j + warp] = sm;
            }
        }
        __syncthreads();
    }
    const float gs = 1.f / (1.f + expf(-gl));
    const int group = lane & 7;
    // r and H are multiples of four, so all four rows are always valid.
    for (; r < H; r += 4 * W) {
        float even = 0.f, odd = 0.f;
#pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            st72(stg4, lane, cv);
            __syncwarp();
            ld_down4(L, sel, r, k + 4, lane, cv);
            const int ua = k * 8 + group;
            const float dA = dot2c<true, true, Q8>(lds9(stg + lane * 9), xs + ua * CH, sums[ua]);
            __syncwarp();
            st72(stg4, lane, cv);
            __syncwarp();
            if (k == 0) {
                ld_down4(L, sel, r, TOPK, lane, cv);
            } else if (k < 3) {
                ld_down4(L, sel, r, k + 1, lane, cv);
            } else if (r + 4 * W < H) {
                ld_down4(L, sel, r + 4 * W, 0, lane, cv);
            }
            const int ub = ua + 32;
            const float dB = dot2c<true, true, Q8>(lds9(stg + lane * 9), xs + ub * CH, sums[ub]);
            float value = __fmaf_rn(selw[k], dA, __fmul_rn(selw[k + 4], dB));
            __syncwarp();
            if (k == 0) {
                st72(stg4, lane, cv);
                __syncwarp();
                ld_down4(L, sel, r, 1, lane, cv);
                const int us = group + 64;
                const float shared = dot2c<true, true, Q8>(lds9(stg + lane * 9), xs + us * CH, sums[us]);
                even = __fmaf_rn(gs, shared, value);
                __syncwarp();
            } else if (k == 1) {
                odd = value;
            } else if (k == 2) {
                even = __fadd_rn(even, value);
            } else {
                odd = __fadd_rn(odd, value);
            }
        }
        // Lane zero of the old 32-way butterfly first combined virtual lanes
        // (0,16) and (8,24), then those two sums. Finish inside each row's octet.
        float acc = __fadd_rn(even, odd);
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, 8);
        if constexpr (HC != 0) { if (group == 0) P.out[r + (lane >> 3)] = acc; }
        else                   { if (group == 0) P.out[r + (lane >> 3)] = P.h[r + (lane >> 3)] + acc; }
    }
}
// MOE_Q4_R4 shared memory (floats). Phases A/B: H activations + group sums of all R rows, then NWB gate/up staging slots.
// Phase C: double-buffered down slices (512 activations + 16 group sums per row) and down chunks of up to QN_NAX warps.
constexpr int QN_NAX = 11;   // down-group warps per block: grid >= 47 blocks
template <int R> struct Qn {
    static constexpr int XS  = 32 * CH;
    static constexpr int SL  = 8 * CH + 16;
    static constexpr int NWB = R == 4 ? 10 : NW3;   // R = 4: only 10 warps fit a gate/up staging slot
    static constexpr int B   = R * (XS + 64) + NWB * STW3;
    static constexpr int C   = 2 * R * SL + 2 * QN_NAX * STW3;
    static constexpr int SMEM = B > C ? B : C;
};
// Union of the R top-8 sets in lane order (row j slot k = lane 8j + k): uexp[u], uslot[u][j] = slot of u in row j or -1,
// uidx[j][k] = union index of row j slot k. One warp.
template <int R>
__device__ __forceinline__ void qn_union(int lane, int (*sel)[TOPK], int * uexp, signed char (*uslot)[R],
                                         signed char (*uidx)[TOPK], int * nu) {
    const bool valid = lane < R * TOPK;
    const int e = valid ? sel[lane >> 3][lane & 7] : -1;
    int first = lane;
    for (int i = 0; i < R * TOPK; ++i) {
        const int ei = __shfl_sync(0xffffffffu, e, i);
        if (ei == e && i < first) { first = i; }
    }
    const unsigned lead = __ballot_sync(0xffffffffu, valid && first == lane);
    const int ux = __popc(lead & ((1u << first) - 1u));
    if (valid) {
#pragma unroll
        for (int j = 0; j < R; ++j) { uslot[lane][j] = -1; }
    }
    __syncwarp();
    if (valid) {
        if (first == lane) { uexp[ux] = e; }
        uslot[ux][lane >> 3] = (signed char) (lane & 7);
        uidx[lane >> 3][lane & 7] = (signed char) ux;
    }
    if (lane == 0) { *nu = __popc(lead); }
}
// MOE_Q4_R4: R = 3 or 4 rows of the Qwen4 HC window (MTP verify) in one persistent launch. Every expert of the union of
// the R top-8 sets is read once: its gate/up rows are dotted with each row that selected it, its down rows with
// per-expert activation slices staged block-wide. Per row the arithmetic of moe_v3<true, false, HC> (down sum as
// moe_q2_down4): the two dots of a slot pair are combined when the second one is known, the shared expert comes last.
template <int HC, int R>
__global__ void __launch_bounds__(NT3, 2) moe_qn(Params P) {
    static_assert(HC == 1 || HC == 2, "Qwen4 HC window only");
    static_assert(R == 3 || R == 4, "3 or 4 rows");
    constexpr bool Q8 = HC == 2;
    using C = Qn<R>;
    extern __shared__ float smem[];
    __shared__ int sel[R][TOPK];
    __shared__ float selw[R][TOPK];
    __shared__ int uexp[R * TOPK];
    __shared__ signed char uslot[R * TOPK][R];
    __shared__ signed char uidx[R][TOPK];
    __shared__ int nu;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = gridDim.x, gw = blockIdx.x * NW3 + warp, W = G * NW3;
    Scratch * s = P.s;   // row j uses s[j], the grid barrier s[0]
    const Layer & L = P.L;
    float * xs = smem;                              // row j: xs + j * XS
    float2 * sums = (float2 *)(smem + R * C::XS);   // row j: sums + j * 32

    // A: router logits / shexp-gate quarter-row partials, each weight row once for all R rows
    {
        float4 cw[4];
        int t = gw;
        if (t < NTA) ldA(L, t, lane, cw);
#pragma unroll
        for (int j = 0; j < R; ++j) { load_hc<NT3, !Q8>(xs + j * C::XS, sums + j * 32, P.h + j * H); }
        for (; t < NTA; t += W) {
            const int row = t >> 2, q = t & 3;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const float * x = xs + j * C::XS;
                float a = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = q * (QK / 4) + lane + 32 * i;
                    const float4 xv = *(const float4 *)(x + ((4 * e) >> 6) * CH + ((4 * e) & 63));
                    a = fmaf(cw[i].x, xv.x, a); a = fmaf(cw[i].y, xv.y, a); a = fmaf(cw[i].z, xv.z, a); a = fmaf(cw[i].w, xv.w, a);
                }
                a = wsum(a);
                if (lane == 0) { if (row < NE) s[j].lpart[q][row] = a; else s[j].gpart[q] = a; }
            }
            if (t + W < NTA) ldA(L, t + W, lane, cw);
        }
    }
    grid_barrier(s);
    // B: route each row, build the union; shared rows then union expert rows, gate chunk then up chunk per row
    {
        const int gb = blockIdx.x * C::NWB + warp, WB = G * C::NWB;
        unsigned * stg = (unsigned *)(smem + R * (C::XS + 64)) + warp * STW3;   // warp < NWB only
        uint4 * stg4 = (uint4 *)stg;
        uint4 cv[3];
        bool have = false;
        const uint8_t * g = nullptr, * u = nullptr;
        if (warp < C::NWB && gb < FFS) { rowB(L, uexp, gb, g, u); ld72(g, lane, cv); have = true; }
        if (warp < R) {
            route(s + warp, lane, sel[warp], selw[warp]);
            if (lane < TOPK) { selw[warp][lane] *= P.eps; }
        }
        __syncthreads();
        if (warp == 0) { qn_union<R>(lane, sel, uexp, uslot, uidx, &nu); }
        if constexpr (Q8) {
#pragma unroll
            for (int j = 0; j < R; ++j) {
                float * x = xs + j * C::XS;
                for (int b = warp; b < H / 32; b += NW3) {
                    stage_q8_block(x[(b >> 1) * CH + (b & 1) * 32 + lane], x, sums + j * 32, b, lane);
                }
            }
        }
        __syncthreads();
        const int NTU = FFS + nu * FF;
        if (warp < C::NWB) {
            for (int t = gb; t < NTU; t += WB) {
                const int ue = t < FFS ? -1 : (t - FFS) / FF, f = t < FFS ? t : (t - FFS) % FF;
                if (!have) { rowB(L, uexp, t, g, u); ld72(g, lane, cv); }
                st72(stg4, lane, cv);
                __syncwarp();
                ld72(u, lane, cv);
                float gg[R];
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    gg[j] = 0.f;
                    if (ue < 0 || uslot[ue][j] >= 0) {
                        gg[j] = wsum(dot2c<true, false, Q8>(lds9(stg + lane * 9), xs + j * C::XS + lane * CH, sums[j * 32 + lane]));
                    }
                }
                __syncwarp();
                st72(stg4, lane, cv);
                __syncwarp();
                const int tn = t + WB; have = tn < NTU;
                if (have) { rowB(L, uexp, tn, g, u); ld72(g, lane, cv); }
#pragma unroll
                for (int j = 0; j < R; ++j) {
                    const int k = ue < 0 ? TOPK : uslot[ue][j];
                    if (k < 0) { continue; }
                    const float uu = wsum(dot2c<true, false, Q8>(lds9(stg + lane * 9), xs + j * C::XS + lane * CH, sums[j * 32 + lane]));
                    if (lane == 0) {
                        float * dst = k == TOPK ? s[j].h_sh + f : s[j].h_exp + k * FF + f;
                        if constexpr (Q8) { *dst = ggml_cuda_op_silu_single(gg[j]) * uu; }
                        else              { *dst = silu(gg[j]) * uu; }
                    }
                }
                __syncwarp();
            }
        }
    }
    // C: down. Warps below NA (<= QN_NAX, host check) own one group of four output rows each and read only shared memory.
    // Warps NA.. stage the next step: the four down rows of the next union expert (last: the shared expert) for every
    // group and the activation slices of the rows that use it. One bar.sync per step in every role (warp-uniform).
    const int NA = (H / 4 + G - 1) / G, NL = NW3 - NA;
    const int grp = warp * G + blockIdx.x;
    grid_barrier(s);
    const int U = nu;
    float * stc = smem + 2 * R * C::SL;   // chunk staging [2][QN_NAX][STW3]
    if (warp >= NA) {
        // step st (st == U: shared expert) into buffer st & 1: the down chunks are loaded first and stored last, the
        // slices go in passes of four 32-element groups in between. Chunk uint4 i of this lane: q = (l + i * NL) * 32 + lane
        // = uint4 q % 72 of group warp q / 72. q is rebuilt from an opaque copy each time: hoisted per-i indices spill.
        constexpr int CJ = (QN_NAX * 72 + 5 * 32 - 1) / (5 * 32);   // uint4 per lane with >= 5 loader warps
        const int l = warp - NA;
        auto chunk_q = [&]() { int q; asm volatile("mov.b32 %0, %1;" : "=r"(q) : "r"(l * 32 + lane)); return q; };
        auto produce = [&](int st) {
            const int buf = st & 1;
            const uint8_t * base = st < U ? L.down_exps + (size_t) uexp[st] * H * ROW_D : L.down_sh;
            uint4 * stb = (uint4 *) stc + buf * QN_NAX * 72;
            uint4 cq[CJ];
            {
                const int q0 = chunk_q();
#pragma unroll
                for (int i = 0; i < CJ; ++i) {
                    const int q = q0 + i * NL * 32, a = q / 72, g = a * G + blockIdx.x;
                    if (a < NA && g < H / 4) { cq[i] = __ldg((const uint4 *)(base + (size_t) (4 * g) * ROW_D) + (q - a * 72)); }
                }
            }
            int j0 = l;   // l < NL < R * 16: at least one pass
            do {
                float v[4];
                unsigned put = 0;
#pragma unroll
                for (int b = 0; b < 4; ++b) {   // all lanes load: rows that skip the expert read h_sh
                    const int job = j0 + b * NL, row = min(job >> 4, R - 1);
                    const int k = job >= R * 16 || st == U ? TOPK : uslot[st][row];
                    v[b] = __ldcg((k < 0 || k == TOPK ? s[row].h_sh : s[row].h_exp + k * FF) + (job & 15) * 32 + lane);
                    put |= (unsigned) (job < R * 16 && k >= 0) << b;
                }
                // same layout, group sums and Q8_1 rounding as the moe_v3 down activations
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int job = j0 + b * NL, row = job >> 4, w = job & 15;
                    if (!((put >> b) & 1)) { continue; }
                    float * x = smem + (buf * R + row) * C::SL;
                    if constexpr (Q8) {
                        stage_q8_block(v[b], x, (float2 *)(x + 8 * CH), w, lane);
                    } else {
                        x[(w >> 1) * CH + (w & 1) * 32 + lane] = v[b];
                        const float sm = wsum(v[b]);
                        if (lane == 0) { x[8 * CH + w] = sm; }
                    }
                }
                j0 += 4 * NL;
            } while (j0 < R * 16);
            {
                const int q0 = chunk_q();
#pragma unroll
                for (int i = 0; i < CJ; ++i) {
                    const int q = q0 + i * NL * 32, a = q / 72, g = a * G + blockIdx.x;
                    if (a < NA && g < H / 4) { stb[q] = cq[i]; }
                }
            }
        };
        produce(0);
        __syncthreads();
        for (int it = 0; it < U; ++it) {
            produce(it + 1);
            __syncthreads();
        }
        return;
    }
    __syncthreads();
    if (grp >= H / 4) {
        for (int it = 0; it < U; ++it) { __syncthreads(); }
        return;
    }
    const int r = 4 * grp, group = lane & 7;
    float pr[R][4];
#pragma unroll
    for (int j = 0; j < R; ++j) {
#pragma unroll
        for (int p = 0; p < 4; ++p) { pr[j][p] = 0.f; }
    }
    for (int it = 0; it < U; ++it) {
        const unsigned * stg = (const unsigned *)(stc + ((it & 1) * QN_NAX + warp) * STW3);
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int k = uslot[it][j];
            if (k < 0) { continue; }
            const float * x = smem + ((it & 1) * R + j) * C::SL;
            const float d = dot2c<true, true, Q8>(lds9(stg + lane * 9), x + group * CH, ((const float2 *)(x + 8 * CH))[group]);
            const bool done = uidx[j][k ^ 4] < it;   // the other slot of the pair came first
            const float wl = selw[j][k & 3], wh = selw[j][(k & 3) + 4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                if ((k & 3) != p) { continue; }
                if (k < 4) { pr[j][p] = done ? __fmaf_rn(wl, d, pr[j][p]) : d; }
                else       { pr[j][p] = done ? __fmaf_rn(wl, pr[j][p], __fmul_rn(wh, d)) : __fmul_rn(wh, d); }
            }
        }
        __syncthreads();
    }
    // shared expert, then the moe_q2_down4 sum: (gs * sh + v0) + v2, v1 + v3, octet butterfly
    const unsigned * stg = (const unsigned *)(stc + ((U & 1) * QN_NAX + warp) * STW3);
#pragma unroll
    for (int j = 0; j < R; ++j) {
        const float * x = smem + ((U & 1) * R + j) * C::SL;
        const float sh = dot2c<true, true, Q8>(lds9(stg + lane * 9), x + group * CH, ((const float2 *)(x + 8 * CH))[group]);
        float gl = 0.f;
        {
            float gp[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) gp[q] = __ldcg(&s[j].gpart[q]);
#pragma unroll
            for (int q = 0; q < NQ; ++q) gl += gp[q];
        }
        const float gs = 1.f / (1.f + expf(-gl));
        const float even = __fadd_rn(__fmaf_rn(gs, sh, pr[j][0]), pr[j][2]);
        float acc = __fadd_rn(even, __fadd_rn(pr[j][1], pr[j][3]));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, 8);
        if (group == 0) P.out[j * H + r + (lane >> 3)] = acc;
    }
}
__global__ void moe_v3_cmp(const float * a, const float * b, unsigned * res) {
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const unsigned x = __float_as_uint(a[i]), y = __float_as_uint(b[i]);
        if (x != y) { atomicAdd(&res[0], 1u); atomicMax(&res[1], __float_as_uint(fabsf(a[i] - b[i]))); }
    }
}

struct DevState {
    Scratch * scratch = nullptr;
    Scratch * scratch2 = nullptr;   // D1: persistent 2-row Scratch for moe_q2_down4 / moe_q2_cohorts
    Scratch * scratch_qn = nullptr; // MOE_Q4_R4: persistent 4-row Scratch for moe_qn
    int grid = 0;
    int grid_dx = 0;   // co-resident grid of moe_v2<0, 3> (GGML_CUDA_MOE_DOWNX; >= that of <0, 1> / <0, 2>)
    int grid_dh[2] = { 0, 0 };
    int grid_tb = 0;   // MOE2: co-resident grid of moe_v2<0, 61> (GGML_CUDA_MOE_TAILBAL=1 with LOP3)
    int grid_v3 = 0;   // WP4: co-resident grid of moe_v3 (512-thread blocks)
    int grid_v3_sh_q8 = 0;
    int grid_v3_hc = 0;            // Q4-C5: grid of moe_v3<true, false, 1> (HC window, FP32 activations)
    int grid_v3_q8 = 0;            // Q4-C5: grid of moe_v3<true, false, 2> (HC window, Q8_1 activations)
    float * v3_ref = nullptr;      // GGML_CUDA_MOE_V3_CHECK: reference output (2 rows)
    unsigned * v3_res = nullptr;   // [mismatch count, max |diff| bits]
    int grid_l3 = 0;   // MOE1: co-resident grid of moe_v2<0, 1|4|8|16> (GGML_CUDA_MOE_LOP3=1 with DOWNH=2)   // C07: co-resident grids of moe_v2<0, 1|4> and moe_v2<0, 1|4|8> (GGML_CUDA_MOE_DOWNH=1|2)
};
static DevState g_dev[GGML_CUDA_MAX_DEVICES];
static std::mutex g_mtx;

static bool env_flag(const char * name) {
    const char * e = getenv(name);
    return e != nullptr && atoi(e) != 0;
}

static bool moe_v3_enabled() {
    static const bool on = env_flag("GGML_CUDA_MOE_V3") && !env_flag("GGML_CUDA_OCCAMY_3L");
    return on;
}

static bool moe_hc_q8_enabled() {
    static const bool on = env_flag("GGML_CUDA_OCCAMY_MOE_HC_Q8");
    return on;
}

static bool moe_q4_r4_enabled() {
    static const bool on = env_flag("GGML_CUDA_OCCAMY_MOE_Q4_R4");
    return on;
}

static bool g_debug = env_flag("GGML_CUDA_OCCAMY_DEBUG");

static std::atomic<unsigned long long> q2_calls{0}, q2_rows[2]{}, q2_skips{0};
static thread_local int observed_ids[2*TOPK];
static std::atomic<unsigned long long> down4_calls{0};
extern "C" __attribute__((visibility("default"))) unsigned long long ggml_cuda_occamy_q2_down4_count();
extern "C" unsigned long long ggml_cuda_occamy_q2_down4_count() {return down4_calls.load(std::memory_order_relaxed);}
static std::atomic<unsigned long long> d1_persist_scratch2_calls{0};
static std::atomic<unsigned long long> d2_moe_sh_q8_calls{0};
struct R3EngagedMoeAtExit {
    ~R3EngagedMoeAtExit() {
        const unsigned long long d1 = d1_persist_scratch2_calls.load(std::memory_order_relaxed);
        const unsigned long long d2 = d2_moe_sh_q8_calls.load(std::memory_order_relaxed);
        if (d1 > 0 || d2 > 0) {
            fprintf(stderr, "r3_engaged_moe: persist_scratch2=%llu moe_sh_q8=%llu\n", d1, d2);
        }
    }
};
static R3EngagedMoeAtExit g_r3_moe_atexit;
static bool admit_down4(int d) {
    if (!env_flag("GGML_CUDA_OCCAMY_MOE_Q2_DOWN4")) return false;
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool ready[GGML_CUDA_MAX_DEVICES]{};
    std::call_once(once[d],[d]{
        ggml_cuda_set_device(d);
        int sm=0, per=0; cudaFuncAttributes attr{};
        CUDA_CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,d));
        CUDA_CHECK(cudaFuncGetAttributes(&attr,moe_q2_down4<0>));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,moe_q2_down4<0>,NT3,SMEM3_FLOATS*sizeof(float)));
        const int x=ggml_cuda_occamy_get_profile(d).q2_cohort_x;   // grid dim3(x,2): all 2x blocks co-resident
        ready[d]=per>=2 && sm*per>=2*x && attr.numRegs<=64 && attr.localSizeBytes==0;
        fprintf(stderr,"Q2_DOWN4 residency device=%d sm=%d active=%d regs=%d static=%zu dynamic=%zu local=%zu ready=%d\n",
            d,sm,per,attr.numRegs,attr.sharedSizeBytes,SMEM3_FLOATS*sizeof(float),attr.localSizeBytes,int(ready[d]));
    });
    return ready[d];
}
static bool admit_q2(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m) {
    if (!env_flag("GGML_CUDA_OCCAMY_MOE_Q2_COHORTS") || ctx.curr_stream_no!=0 ||
            !ctx.stream_context().concurrent_events.empty() ||
            !ggml_cuda_occamy_allows(ctx.device, GGML_CUDA_OCCAMY_F_Q2_COHORT, "GGML_CUDA_OCCAMY_MOE_Q2_COHORTS") ||
            !ggml_cuda_occamy_n2split() || !m.h || !m.out) return false;
    const ggml_tensor * tensors[]={m.h,m.out};
    for(const ggml_tensor * t : tensors) {
        if(t->type!=GGML_TYPE_F32 || t->ne[0]!=H || t->ne[1]!=2 || t->ne[2]!=1 || t->ne[3]!=1 ||
           t->nb[1]!=H*sizeof(float) || !ggml_is_contiguous(t) || !t->data) return false;
    }
    const uintptr_t h=(uintptr_t)m.h->data, out=(uintptr_t)m.out->data;
    const uintptr_t delta=h>=out ? h-out : out-h;
    if(delta && delta<2*H*sizeof(float)) return false;
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool ready[GGML_CUDA_MAX_DEVICES]{};
    const int d=ctx.device;
    std::call_once(once[d],[d]{
        ggml_cuda_set_device(d);
        int sm=0, per=0;
        cudaFuncAttributes attr{};
        CUDA_CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,d));
        CUDA_CHECK(cudaFuncGetAttributes(&attr,moe_q2_cohorts<0>));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,moe_q2_cohorts<0>,NT3,SMEM3_FLOATS*sizeof(float)));
        const int x=ggml_cuda_occamy_get_profile(d).q2_cohort_x;   // grid dim3(x,2): all 2x blocks co-resident
        ready[d]=per>=2 && sm*per>=2*x && attr.numRegs<=64 && attr.localSizeBytes==0;
        fprintf(stderr,"Q2_COHORT residency device=%d sm=%d active=%d regs=%d static=%zu dynamic=%zu local=%zu ready=%d\n",
            d,sm,per,attr.numRegs,attr.sharedSizeBytes,SMEM3_FLOATS*sizeof(float),attr.localSizeBytes,int(ready[d]));
    });
    return ready[d];
}
// MOE_Q4: two-row HC kernel for device d, chosen once: 2 = moe_q2_down4<HC> (with GGML_CUDA_OCCAMY_MOE_Q2_DOWN4),
// 1 = moe_q2_cohorts<HC>, 0 = none co-resident (then one moe_v3 launch per row). Same admission rule as R3.
template <typename K>
static bool q2_resident(int d, K kernel, const char * label) {
    ggml_cuda_set_device(d);
    int sm=0, per=0; cudaFuncAttributes attr{};
    CUDA_CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,d));
    CUDA_CHECK(cudaFuncGetAttributes(&attr,kernel));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,kernel,NT3,SMEM3_FLOATS*sizeof(float)));
    const int x=ggml_cuda_occamy_get_profile(d).q2_cohort_x;
    const bool ready=per>=2 && sm*per>=2*x && attr.numRegs<=64 && attr.localSizeBytes==0;
    fprintf(stderr,"%s residency device=%d sm=%d active=%d regs=%d static=%zu dynamic=%zu local=%zu ready=%d\n",
        label,d,sm,per,attr.numRegs,attr.sharedSizeBytes,SMEM3_FLOATS*sizeof(float),attr.localSizeBytes,int(ready));
    return ready;
}
template <int HC>
static int q2_hc_kernel(int d) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static int pick[GGML_CUDA_MAX_DEVICES]{};
    std::call_once(once[d],[d]{
        if (env_flag("GGML_CUDA_OCCAMY_MOE_Q2_DOWN4") &&
                q2_resident(d, moe_q2_down4<HC>, HC == 2 ? "Q2_DOWN4_HC_Q8" : "Q2_DOWN4_HC")) { pick[d] = 2; }
        else if (q2_resident(d, moe_q2_cohorts<HC>, HC == 2 ? "Q2_COHORT_HC_Q8" : "Q2_COHORT_HC")) { pick[d] = 1; }
    });
    return pick[d];
}
// MOE_Q4_R4: moe_qn<HC, R> on a grid of 2 * q2x blocks, all co-resident, at most QN_NAX down-group warps per block.
// The scratch is persistent; its barrier words return to zero after every launch.
static int qn_grid(int d) { return 2 * ggml_cuda_occamy_get_profile(d).q2_cohort_x; }
template <int HC, int R>
static bool qn_resident(int d) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool ready[GGML_CUDA_MAX_DEVICES]{};
    std::call_once(once[d],[d]{
        ggml_cuda_set_device(d);
        int sm=0, per=0; cudaFuncAttributes attr{};
        const size_t smem = Qn<R>::SMEM * sizeof(float);
        CUDA_CHECK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,d));
        CUDA_CHECK(cudaFuncGetAttributes(&attr,moe_qn<HC, R>));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,moe_qn<HC, R>,NT3,smem));
        const int g = qn_grid(d);
        ready[d]=per>=2 && sm*per>=g && (H/4+g-1)/g<=QN_NAX && attr.numRegs<=64 && attr.localSizeBytes==0;
        fprintf(stderr,"Q4_R%d%s residency device=%d sm=%d active=%d grid=%d regs=%d static=%zu dynamic=%zu local=%zu ready=%d\n",
            R,HC == 2 ? "_Q8" : "",d,sm,per,g,attr.numRegs,attr.sharedSizeBytes,smem,attr.localSizeBytes,int(ready[d]));
    });
    return ready[d];
}
static DevState & dev_state(int device);
// one launch for all nt (3 or 4) rows: stream 0 without forks, [H, nt] contiguous rows. h may alias out: moe_qn reads
// h only before its first grid barrier and writes out only after the second.
static bool admit_qn(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m) {
    if (!moe_q4_r4_enabled() || !m.q4 || (m.nt != 3 && m.nt != 4) || ctx.curr_stream_no != 0 ||
            !ctx.stream_context().concurrent_events.empty() || !m.h || !m.out) { return false; }
    for (const ggml_tensor * t : { m.h, (const ggml_tensor *) m.out }) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != H || t->ne[1] != m.nt || t->ne[2] != 1 || t->ne[3] != 1 ||
                t->nb[1] != H * sizeof(float) || !ggml_is_contiguous(t) || !t->data) { return false; }
    }
    const int d = ctx.device;
    if (dev_state(d).scratch_qn == nullptr) { return false; }
    if (moe_hc_q8_enabled()) { return m.nt == 3 ? qn_resident<2, 3>(d) : qn_resident<2, 4>(d); }
    return m.nt == 3 ? qn_resident<1, 3>(d) : qn_resident<1, 4>(d);
}
// MOE_Q4 counters (host launches; with CUDA graphs only the captures count)
static std::atomic<unsigned long long> q4_win[4]{}, q4_down4{0}, q4_cohorts{0}, q4_v3_rows{0}, q4_qn[2]{};
struct Q4EngagedMoeAtExit {
    ~Q4EngagedMoeAtExit() {
        const unsigned long long w1 = q4_win[0].load(), w2 = q4_win[1].load();
        if (w1 > 0 || w2 > 0) {
            fprintf(stderr, "q4_engaged_moe: nt1=%llu nt2=%llu q2_down4=%llu q2_cohorts=%llu v3_rows=%llu\n",
                    w1, w2, q4_down4.load(), q4_cohorts.load(), q4_v3_rows.load());
        }
        const unsigned long long w3 = q4_win[2].load(), w4 = q4_win[3].load();
        if (w3 > 0 || w4 > 0) {
            fprintf(stderr, "q4_engaged_moe_r4: nt3=%llu nt4=%llu qn3=%llu qn4=%llu v3_rows=%llu\n",
                    w3, w4, q4_qn[0].load(), q4_qn[1].load(), q4_v3_rows.load());
        }
    }
};
static Q4EngagedMoeAtExit g_q4_moe_atexit;
static void reject(const char * why) {
    if (!g_debug) { return; }
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lk(g_mtx);
    if (seen.insert(why).second) {
        fprintf(stderr, "occamy-fused: window rejected: %s\n", why);
    }
}
// the window is a MoE block but cannot be fused: also logged once per device without GGML_CUDA_OCCAMY_DEBUG
static void reject_dev(int device, const char * why) {
    reject(why);
    if (!g_debug) { ggml_cuda_occamy_log_reject("occamy-fused", device, why); }
}

static DevState & dev_state(int device) {
    DevState & d = g_dev[device];
    if (d.scratch == nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaMalloc((void **)&d.scratch, sizeof(Scratch)));
        CUDA_CHECK(cudaMemset(d.scratch, 0, sizeof(Scratch)));
        if (env_flag("GGML_CUDA_OCCAMY_PERSIST_SCRATCH2")) {
            CUDA_CHECK(cudaMalloc((void **)&d.scratch2, 2 * sizeof(Scratch)));
            CUDA_CHECK(cudaMemset(d.scratch2, 0, 2 * sizeof(Scratch)));
        }
        if (moe_q4_r4_enabled()) {
            CUDA_CHECK(cudaMalloc((void **)&d.scratch_qn, 4 * sizeof(Scratch)));
            CUDA_CHECK(cudaMemset(d.scratch_qn, 0, 4 * sizeof(Scratch)));
        }
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_v2<0>, NT, SMEM2_FLOATS * sizeof(float)));
        const int nsm = ggml_cuda_info().devices[device].nsm;
        d.grid = std::max(1, per_sm) * nsm;   // all blocks co-resident -> grid barrier is safe
        if (g_debug) {
            fprintf(stderr, "occamy-fused: device %d: %d SMs x %d blocks/SM -> grid %d, smem %zu B\n",
                    device, nsm, per_sm, d.grid, SMEM2_FLOATS * sizeof(float));
        }
        if (per_sm < 1) {
            d.grid = -1;
        }
        int per_sm_dx = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_dx, moe_v2<0, 3>, NT, SMEM2_FLOATS * sizeof(float)));
        d.grid_dx = per_sm_dx < 1 ? -1 : per_sm_dx * nsm;
        if (g_debug) {
            fprintf(stderr, "occamy-fused: device %d: DOWNX variant %d blocks/SM -> grid %d\n", device, per_sm_dx, d.grid_dx);
        }
        int per_sm_dh[2] = { 0, 0 };
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_dh[0], moe_v2<0, 5>,  NT, SMEM2_FLOATS * sizeof(float)));
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_dh[1], moe_v2<0, 13>, NT, SMEM2_FLOATS * sizeof(float)));
        int per_sm_l3 = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_l3, moe_v2<0, 29>, NT, SMEM2_FLOATS * sizeof(float)));
        d.grid_l3 = per_sm_l3 < 1 ? -1 : per_sm_l3 * nsm;
        int per_sm_tb = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_tb, moe_v2<0, 61>, NT, SMEM2_FLOATS * sizeof(float)));
        d.grid_tb = per_sm_tb < 1 ? -1 : per_sm_tb * nsm;
        if (d.grid_tb > 0) {   // tail rows per block must fit 3 staged rows + dots (72 * 3 <= NT)
            const int Wt = d.grid_tb * NW, T = H - (H / Wt) * Wt;
            if ((T + d.grid_tb - 1) / d.grid_tb > 3) { d.grid_tb = -1; }
        }
        if (g_debug) { fprintf(stderr, "occamy-fused: device %d: TAILBAL variant %d blocks/SM -> grid %d\n", device, per_sm_tb, d.grid_tb); }
        int per_sm_v3 = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_v3, moe_v3<true>, NT3, SMEM3_FLOATS * sizeof(float)));
        d.grid_v3 = per_sm_v3 < 1 ? -1 : per_sm_v3 * nsm;
        int per_sm_v3_q8 = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_v3_q8, moe_v3<true, true>, NT3, SMEM3_FLOATS * sizeof(float)));
        d.grid_v3_sh_q8 = per_sm_v3_q8 < 1 ? -1 : per_sm_v3_q8 * nsm;
        if ((ggml_cuda_occamy_moe_hc_enabled() && moe_v3_enabled()) || ggml_cuda_occamy_moe_q4_enabled()) {   // Q4-C5 / MOE_Q4: HC instantiations get their own co-resident grids
            int per_sm_hc = 0, per_sm_hc_q8 = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_hc, moe_v3<true, false, 1>, NT3, SMEM3_FLOATS * sizeof(float)));
            d.grid_v3_hc = per_sm_hc * nsm;
            if (moe_hc_q8_enabled()) {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm_hc_q8, moe_v3<true, false, 2>, NT3, SMEM3_FLOATS * sizeof(float)));
                d.grid_v3_q8 = per_sm_hc_q8 * nsm;
            }
            if (g_debug) { fprintf(stderr, "occamy-fused: device %d: MOE_V3 HC variants %d / Q8 %d blocks/SM\n", device, per_sm_hc, per_sm_hc_q8); }
        }
        if (g_debug) { fprintf(stderr, "occamy-fused: device %d: MOE_V3 variant %d blocks/SM (sh_q8 %d) x %d thr -> grid %d, smem %zu B\n", device, per_sm_v3, per_sm_v3_q8, NT3, d.grid_v3, SMEM3_FLOATS * sizeof(float)); }
        for (int k = 0; k < 2; ++k) {
            d.grid_dh[k] = per_sm_dh[k] < 1 ? -1 : per_sm_dh[k] * nsm;
            if (g_debug) {
                fprintf(stderr, "occamy-fused: device %d: DOWNH=%d variant %d blocks/SM -> grid %d\n", device, k + 1, per_sm_dh[k], d.grid_dh[k]);
            }
        }
        // GDN3 card A (measurement only): GGML_CUDA_OCCAMY_MOE_GRID=N caps every moe_v2 grid at N (fewer co-resident blocks stay safe)
        if (const char * e = getenv("GGML_CUDA_OCCAMY_MOE_GRID")) {
            const int cap = atoi(e);
            if (cap > 0) {
                if (d.grid > cap) d.grid = cap;
                if (d.grid_dx > cap) d.grid_dx = cap;
                for (int k = 0; k < 2; ++k) if (d.grid_dh[k] > cap) d.grid_dh[k] = cap;
                if (d.grid_v3 > cap) d.grid_v3 = cap;
                if (d.grid_v3_sh_q8 > cap) d.grid_v3_sh_q8 = cap;
                if (d.grid_v3_hc > cap) d.grid_v3_hc = cap;
                if (d.grid_v3_q8 > cap) d.grid_v3_q8 = cap;
                fprintf(stderr, "occamy-fused: grid cap %d -> grid %d dx %d dh %d/%d\n", cap, d.grid, d.grid_dx, d.grid_dh[0], d.grid_dh[1]);
            }
        }
    }
    return d;
}

} // namespace occamy

using namespace occamy;

extern "C" __attribute__((visibility("default"))) unsigned long long ggml_cuda_occamy_q2_counter(unsigned which);
extern "C" unsigned long long ggml_cuda_occamy_q2_counter(unsigned which) {
    return which<2 ? occamy::q2_rows[which].load(std::memory_order_relaxed) :
           which==2 ? occamy::q2_calls.load(std::memory_order_relaxed) : occamy::q2_skips.load(std::memory_order_relaxed);
}
extern "C" __attribute__((visibility("default"))) void ggml_cuda_occamy_q2_router(int * out);
extern "C" void ggml_cuda_occamy_q2_router(int * out) { std::copy_n(occamy::observed_ids,2*occamy::TOPK,out); }
bool ggml_cuda_occamy_enabled() {
    static const bool on = env_flag("GGML_CUDA_OCCAMY_FUSED");
    return on;
}

bool ggml_cuda_occamy_moe_hc_enabled() {
    static const bool on = env_flag("GGML_CUDA_OCCAMY_MOE_HC");
    return on;
}

bool ggml_cuda_occamy_moe_q4_enabled() {
    static const bool on = env_flag("GGML_CUDA_OCCAMY_MOE_Q4");
    return on;
}

int ggml_cuda_occamy_check_budget() {
    static int left = getenv("GGML_CUDA_OCCAMY_CHECK") ? atoi(getenv("GGML_CUDA_OCCAMY_CHECK")) : 0;
    if (left > 0) { return left--; }
    return 0;
}

static bool is_q4_mat(const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
    return t && t->op == GGML_OP_NONE && t->type == GGML_TYPE_Q4_0 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 &&
           t->ne[3] == 1 && ggml_is_contiguous(t) && ((uintptr_t)t->data & 15) == 0;
}
static bool is_q8_mat(const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne2) {
    return t && t->op == GGML_OP_NONE && t->type == GGML_TYPE_Q8_0 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2 &&
           t->ne[3] == 1 && ggml_is_contiguous(t) && ((uintptr_t)t->data & 15) == 0;
}
static bool allow_sh_q8() {
    static const bool on = env_flag("GGML_CUDA_OCCAMY_MOE_SH_Q8") && env_flag("GGML_CUDA_MOE_V3") && !env_flag("GGML_CUDA_OCCAMY_3L");
    return on;
}
// Track T 13 Oct 2026: build_moe_ffn feeds mul_mat_id with ggml_reshape_3d(xn, H, 1, n_tokens), so src[1] is a
// RESHAPE node aliasing xn, never xn itself; the matcher rejected every window as "unexpected mul_mat_id".
static const ggml_tensor * strip_views(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->src[0] && t->view_offs == 0 &&
           ggml_nelements(t) == ggml_nelements(t->src[0])) { t = t->src[0]; }
    return t;
}
static bool is_f32_mat(const ggml_tensor * t, int64_t ne0, int64_t ne1) {
    return t && t->op == GGML_OP_NONE && t->type == GGML_TYPE_F32 && t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == 1 &&
           t->ne[3] == 1 && ggml_is_contiguous(t) && ((uintptr_t)t->data & 15) == 0;
}

// Routed sum of build_moe_ffn: 8 views of MUL(down, weights) added in order, weights = DIV(GET_ROWS(softmax, ARGSORT), CLAMP(SUM_ROWS)).
// nt = tokens (views are [H, nt] with the expert-matrix row stride); q4 also admits SCALE(weights) (expert_weights_scale).
static bool hc_routed_sum(const ggml_tensor * sum, const ggml_tensor * down, const ggml_tensor * softmax, int64_t nt, bool q4,
                          float * wscale, int * n_scale) {
    const ggml_tensor * views[TOPK];
    for (int e = TOPK - 1; e > 0; --e) {
        if (!sum || sum->op != GGML_OP_ADD) { return false; }
        views[e] = sum->src[1];
        sum = sum->src[0];
    }
    views[0] = sum;
    const ggml_tensor * weighted = sum ? sum->src[0] : nullptr;
    if (!weighted || weighted->op != GGML_OP_MUL || weighted->src[0] != down ||
            !ggml_are_same_shape(weighted, down) || !ggml_is_contiguous(weighted)) { return false; }
    for (int e = 0; e < TOPK; ++e) {
        const ggml_tensor * v = views[e];
        if (!v || v->op != GGML_OP_VIEW || v->src[0] != weighted || v->view_src != weighted ||
                v->type != GGML_TYPE_F32 || v->ne[0] != H || ggml_nrows(v) != nt || v->ne[1] != nt ||
                v->nb[0] != sizeof(float) || (nt > 1 && v->nb[1] != weighted->nb[2]) ||
                v->view_offs != (size_t) e * weighted->nb[1]) { return false; }
    }

    const ggml_tensor * ids = down->src[2];
    const ggml_tensor * sort = ids->src[0];
    if (ids->op != GGML_OP_VIEW || ids->view_src != sort || ids->view_offs != 0 || ids->nb[0] != sizeof(int32_t) ||
            !sort || sort->op != GGML_OP_ARGSORT || sort->src[0] != softmax ||
            ggml_get_op_params_i32(sort, 0) != GGML_SORT_ORDER_DESC) { return false; }
    const ggml_tensor * div = strip_views(weighted->src[1]);
    *wscale = 1.f;
    *n_scale = 0;
    if (q4 && div && div->op == GGML_OP_SCALE) {
        if (ggml_get_op_params_f32(div, 1) != 0.f) { return false; }
        *wscale = ggml_get_op_params_f32(div, 0);
        *n_scale = 1;
        div = strip_views(div->src[0]);
    }
    if (!div || div->op != GGML_OP_DIV || div->ne[0] != TOPK || ggml_nrows(div) != nt) { return false; }
    const ggml_tensor * gather = strip_views(div->src[0]);
    const ggml_tensor * clamp = div->src[1];
    if (!gather || gather->op != GGML_OP_GET_ROWS || gather->src[1] != ids || strip_views(gather->src[0]) != softmax ||
            !clamp || clamp->op != GGML_OP_CLAMP || ggml_get_op_params_f32(clamp, 0) != 6.103515625e-5f ||
            ggml_get_op_params_f32(clamp, 1) != INFINITY) { return false; }
    const ggml_tensor * weight_sum = clamp->src[0];
    return weight_sum && weight_sum->op == GGML_OP_SUM_ROWS && weight_sum->src[0] == div->src[0];
}

bool ggml_cuda_occamy_moe_match_window(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, ggml_cuda_occamy_moe_match & m) {
    const ggml_tensor * first = cgraph->nodes[i];
    const bool hc = first->op == GGML_OP_MUL_MAT && (ggml_cuda_occamy_moe_hc_enabled() || ggml_cuda_occamy_moe_q4_enabled()) &&
                    first->src[1] && first->src[1]->op == GGML_OP_DSV4_HC_PRE && is_f32_mat(first->src[0], H, NE);
    // MOE_Q4: the HC window for 1 token and the 2-token MTP verify (3 and 4 tokens with MOE_Q4_R4), ending at the
    // ffn_out ADD (not at the HC_POST input)
    const bool q4 = hc && ggml_cuda_occamy_moe_q4_enabled();
    if (!hc && first->op != GGML_OP_RMS_NORM) { return false; }
    static const char * hc_router = getenv("GGML_CUDA_OCCAMY_MOE_HC_ONLY_ROUTER");
    if (hc && hc_router && strcmp(first->name, hc_router) != 0) { return false; }
    const ggml_tensor * h = first->src[hc ? 1 : 0];
    const int64_t nt = ggml_nrows(h);
    if (h->type != GGML_TYPE_F32 || h->ne[0] != H || !(nt == 1 || (!hc && nt == 2 && ggml_cuda_occamy_n2split()) || (q4 && nt == 2) ||
            (q4 && (nt == 3 || nt == 4) && moe_q4_r4_enabled())) || !ggml_is_contiguous(h)) { return false; }
    if (q4 ? !ggml_cuda_occamy_allows(ctx.device, GGML_CUDA_OCCAMY_F_MOE_Q4, "GGML_CUDA_OCCAMY_MOE_Q4")
           : !ggml_cuda_occamy_allows(ctx.device, GGML_CUDA_OCCAMY_F_MOE, hc ? "GGML_CUDA_OCCAMY_MOE_HC" : "GGML_CUDA_OCCAMY_FUSED")) { return false; }

    int end = -1;
    const int lim = std::min(cgraph->n_nodes, i + 128);
    if (q4) {   // ffn_out = ADD(routed sum, MUL(shared down, SIGMOID(shared gate)))
        for (int j = i + 1; j < lim; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            const ggml_tensor * g = t->op == GGML_OP_ADD ? t->src[1] : nullptr;
            if (g && g->op == GGML_OP_MUL && g->src[1] && g->src[1]->op == GGML_OP_UNARY &&
                    ggml_get_unary_op(g->src[1]) == GGML_UNARY_OP_SIGMOID) { end = j; break; }
        }
    } else if (hc) {
        for (int j = i + 1; j < lim; ++j) {
            const ggml_tensor * post = cgraph->nodes[j];
            if (post->op != GGML_OP_DSV4_HC_POST) { continue; }
            for (int k = i + 1; k < j; ++k) {
                if (cgraph->nodes[k] == post->src[0] && cgraph->nodes[k]->op == GGML_OP_ADD &&
                        ggml_node_get_use_count(cgraph, k) == 1) { end = k; break; }
            }
            break;
        }
    } else {
        for (int j = i + 1; j < lim; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_ADD && (t->src[0] == h || t->src[1] == h)) { end = j; break; }
        }
    }
    if (end < 0) { reject(q4 ? "no ffn_out ADD of a gated shared expert within 128 nodes" : hc ? "no HC_POST consuming a final ADD" : "no residual ADD within 128 nodes"); return false; }
    const int n = end - i + 1;
    if (n < 20) { reject("window too short"); return false; }

    // sorted window members for membership tests
    const ggml_tensor * win[128];
    for (int j = 0; j < n; ++j) { win[j] = cgraph->nodes[i + j]; }
    std::sort(win, win + n);
    auto in_win = [&](const ggml_tensor * t) { return std::binary_search(win, win + n, t); };

    int c_mm = 0, c_mmid = 0, c_glu = 0, c_sm = 0, c_sort = 0, c_un = 0, c_div = 0, c_sum = 0, c_gr = 0, c_norm = 0, c_scale = 0;
    const ggml_tensor * xn = hc ? h : nullptr;
    const ggml_tensor * router = nullptr, * shgate = nullptr, * sh_gate_mm = nullptr, * sh_up_mm = nullptr, * sh_down = nullptr;
    const ggml_tensor * glu_r = nullptr, * glu_s = nullptr, * down_id = nullptr;
    const ggml_tensor * softmax = nullptr, * sigmoid = nullptr;
    const char * input_why = nullptr;   // input problem: reported only if the window is a MoE block

    for (int j = 0; j < n; ++j) {
        const ggml_tensor * t = cgraph->nodes[i + j];
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) { reject("window node flagged as output"); return false; }
        if (t->ne[2] != 1 && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE) {
            // mul_mat_id outputs are [n, 8, nt]; any other token dim fails here
            if (t->ne[2] != nt || t->ne[3] != 1) { reject("n_tokens != 1"); return false; }
        }
        switch (t->op) {
            case GGML_OP_RMS_NORM: c_norm++; break;
            case GGML_OP_MUL_MAT:  c_mm++;   break;
            case GGML_OP_MUL_MAT_ID: c_mmid++; break;
            case GGML_OP_GLU:      c_glu++;  break;
            case GGML_OP_SOFT_MAX: c_sm++;   break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K:    c_sort++; break;
            case GGML_OP_UNARY:    c_un++;   break;
            case GGML_OP_DIV:      c_div++;  break;
            case GGML_OP_SUM_ROWS: c_sum++;  break;
            case GGML_OP_GET_ROWS: c_gr++;   break;
            case GGML_OP_SCALE:    if (!q4) { reject(ggml_op_name(t->op)); return false; } c_scale++; break;
            case GGML_OP_ADD: case GGML_OP_MUL: case GGML_OP_CLAMP:
            case GGML_OP_VIEW: case GGML_OP_RESHAPE: case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: case GGML_OP_CONT:
                break;
            default: reject(ggml_op_name(t->op)); return false;
        }
        // inputs: window members, h, or leaf tensors (weights)
        int inner_uses_dummy = 0; (void)inner_uses_dummy;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * s = t->src[k];
            if (s == nullptr) { continue; }
            if (s == h || in_win(s)) { continue; }
            if (s->op == GGML_OP_NONE) {
                if (s->buffer == nullptr || s->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
                    input_why = input_why ? input_why : "leaf input not in this device's plain CUDA buffer";
                }
                continue;
            }
            input_why = input_why ? input_why : "external computed input inside window";
        }
    }
    if (c_norm != (hc ? 0 : 1) || c_mm != 5 || c_mmid != 3 || c_glu != 2 || c_sm != 1 || c_sort != 1 || c_un != 1 || c_div != 1 || c_sum != 1 || c_gr != 1 || c_scale > 1) {
        reject("op counts differ from the qwen35moe MoE block"); return false;
    }
    if (input_why) { reject_dev(ctx.device, input_why); return false; }
    // every node except the last is consumed only inside the window
    for (int j = 0; j < n - 1; ++j) {
        const ggml_tensor * t = cgraph->nodes[i + j];
        int uses = 0;
        for (int q = 0; q < n; ++q) {
            const ggml_tensor * u = cgraph->nodes[i + q];
            for (int k = 0; k < GGML_MAX_SRC; ++k) { if (u->src[k] == t) { uses++; } }
        }
        if (uses != ggml_node_get_use_count(cgraph, i + j)) { reject_dev(ctx.device, "intermediate used outside the window"); return false; }
    }

    // structure
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * t = cgraph->nodes[i + j];
        if (t->op == GGML_OP_MUL && !hc && t->src[0] == first && is_f32_mat(t->src[1], H, 1)) { xn = t; m.norm_w = t->src[1]; }
    }
    if (!xn) { reject_dev(ctx.device, "no rms_norm*w"); return false; }
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * t = cgraph->nodes[i + j];
        if (t->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * w = t->src[0];
            if (t->src[1] == xn && is_f32_mat(w, H, NE)) { router = t; }
            else if (t->src[1] == xn && is_f32_mat(w, H, 1)) { shgate = t; }
            else if (t->src[1] == xn && (is_q4_mat(w, H, FFS, 1) || (allow_sh_q8() && nt == 1 && is_q8_mat(w, H, FFS, 1)))) { /* shexp gate or up, resolved via GLU */ }
            else if (is_q4_mat(w, FFS, H, 1) || (allow_sh_q8() && nt == 1 && is_q8_mat(w, FFS, H, 1))) { sh_down = t; }
            else { reject_dev(ctx.device, q4 && w->type != GGML_TYPE_Q4_0 ? "Qwen4 window: shared expert not Q4_0" : "unexpected mul_mat"); return false; }
        } else if (t->op == GGML_OP_GLU) {
            if (ggml_get_glu_op(t) != GGML_GLU_OP_SWIGLU || t->src[1] == nullptr || ggml_get_op_params_i32(t, 1) != 0) {
                reject_dev(ctx.device, "glu not a split, unswapped swiglu"); return false;
            }
            if (t->src[0]->op == GGML_OP_MUL_MAT_ID) { glu_r = t; } else if (t->src[0]->op == GGML_OP_MUL_MAT) { glu_s = t; }
        } else if (t->op == GGML_OP_MUL_MAT_ID) {
            if (t->src[2] == nullptr || t->src[2]->type != GGML_TYPE_I32 || t->src[2]->ne[0] != TOPK || t->src[2]->ne[1] != nt) {
                reject_dev(ctx.device, "mul_mat_id ids not [8,nt]"); return false;
            }
            if (is_q4_mat(t->src[0], FF, H, NE)) { down_id = t; }
            else if (!(is_q4_mat(t->src[0], H, FF, NE) && strip_views(t->src[1]) == xn)) {
                // Qwen4: the MTP block (K-quant experts) is a real MoE window that these Q4_0 kernels cannot run
                reject_dev(ctx.device, q4 && t->src[0]->type != GGML_TYPE_Q4_0 ? "Qwen4 window: experts not Q4_0 (K-quant MTP block)" : "unexpected mul_mat_id");
                return false;
            }
        } else if (t->op == GGML_OP_SOFT_MAX) {
            float scale = 1.f, max_bias = 0.f;
            memcpy(&scale, (const float *)t->op_params + 0, sizeof(float));
            memcpy(&max_bias, (const float *)t->op_params + 1, sizeof(float));
            if (t->src[1] != nullptr || scale != 1.f || max_bias != 0.f || t->src[0] != router) {
                reject_dev(ctx.device, "soft_max not plain softmax over router logits"); return false;
            }
            softmax = t;
        } else if (t->op == GGML_OP_UNARY) {
            if (ggml_get_unary_op(t) != GGML_UNARY_OP_SIGMOID || t->src[0] != shgate) { reject_dev(ctx.device, "unary not sigmoid(shexp gate)"); return false; }
            sigmoid = t;
        }
    }
    if (!router || !shgate || !sh_down || !glu_r || !glu_s || !down_id) { reject_dev(ctx.device, "missing block component"); return false; }
    const ggml_tensor * g_r = glu_r->src[0], * u_r = glu_r->src[1];
    const ggml_tensor * g_s = glu_s->src[0], * u_s = glu_s->src[1];
    const bool sh_q4 = is_q4_mat(g_s->src[0], H, FFS, 1) && is_q4_mat(u_s->src[0], H, FFS, 1) && is_q4_mat(sh_down->src[0], FFS, H, 1);
    const bool sh_q8 = allow_sh_q8() && nt == 1 &&
            is_q8_mat(g_s->src[0], H, FFS, 1) && is_q8_mat(u_s->src[0], H, FFS, 1) && is_q8_mat(sh_down->src[0], FFS, H, 1);
    if (u_r->op != GGML_OP_MUL_MAT_ID || u_s->op != GGML_OP_MUL_MAT || g_s->src[1] != xn || u_s->src[1] != xn ||
        !(sh_q4 || sh_q8) ||
        !is_q4_mat(g_r->src[0], H, FF, NE) || !is_q4_mat(u_r->src[0], H, FF, NE) ||
        down_id->src[1] != glu_r || sh_down->src[1] != glu_s || g_r->src[2] != u_r->src[2] || down_id->src[2] != g_r->src[2]) {
        reject_dev(ctx.device, "gate/up/down wiring differs"); return false;
    }
    float eps = 0.f;
    if (!hc) { memcpy(&eps, first->op_params, sizeof(float)); }
    ggml_tensor * out = cgraph->nodes[end];
    if (out->type != GGML_TYPE_F32 || out->ne[0] != H || ggml_nrows(out) != nt || !ggml_is_contiguous(out)) { reject_dev(ctx.device, "output shape"); return false; }

    float wscale = 1.f;
    int n_scale = 0;
    if (hc) {
        const ggml_tensor * shared = out->src[1];
        if (router != first || !shared || shared->op != GGML_OP_MUL || shared->src[0] != sh_down ||
                shared->src[1] != sigmoid || !hc_routed_sum(out->src[0], down_id, softmax, nt, q4, &wscale, &n_scale)) {
            reject_dev(ctx.device, q4 ? "Qwen4 window: ffn_out is not the routed sum plus gated shared expert"
                                      : "HC_POST input is not the routed sum plus gated shared expert");
            return false;
        }
    }
    if (c_scale != n_scale) { reject_dev(ctx.device, "Qwen4 window: SCALE outside the expert weights"); return false; }

    m.n_nodes = n; m.h = h; m.eps = eps; m.out = out; m.nt = (int) nt; m.hc = hc; m.q4 = q4; m.wscale = wscale;
    m.gate_inp = router->src[0]; m.gate_inp_sh = shgate->src[0];
    m.gate_exps = g_r->src[0]; m.up_exps = u_r->src[0]; m.down_exps = down_id->src[0];
    m.gate_sh = g_s->src[0]; m.up_sh = u_s->src[0]; m.down_sh = sh_down->src[0];
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    for (const ggml_tensor * w : { m.gate_inp, m.gate_inp_sh, m.gate_exps, m.up_exps, m.down_exps, m.gate_sh, m.up_sh, m.down_sh }) {
        if (w->buffer == nullptr || w->buffer->buft != buft) { reject_dev(ctx.device, "weight not in plain CUDA buffer"); return false; }
    }
    if (!hc && (m.norm_w->buffer == nullptr || m.norm_w->buffer->buft != buft)) { reject_dev(ctx.device, "norm not in plain CUDA buffer"); return false; }
    DevState & d = dev_state(ctx.device);
    if (d.grid <= 0) { reject_dev(ctx.device, "occupancy 0"); return false; }
    if (hc && sh_q8) { reject_dev(ctx.device, "HC window with a Q8_0 shared expert"); return false; }
    if (hc && moe_hc_q8_enabled() && d.grid_v3_q8 <= 0) { reject_dev(ctx.device, "HC Q8_1 needs a co-resident MoE v3 grid"); return false; }
    if (hc && !q4 && (!moe_v3_enabled() || d.grid_v3_hc <= 0)) { reject_dev(ctx.device, "HC window needs GGML_CUDA_MOE_V3=1 and a co-resident grid"); return false; }
    if (q4 && d.grid_v3_hc <= 0) { reject_dev(ctx.device, "Qwen4 window: no co-resident moe_v3 HC grid"); return false; }
    if (sh_q8 && d.grid_v3_sh_q8 <= 0) { reject_dev(ctx.device, "sh_q8 occupancy 0"); return false; }
    if (g_debug) {
        static bool once = false;
        if (!once) { once = true; fprintf(stderr, "occamy-fused: fused MoE window %d..%d (%d nodes) %s -> %s\n", i, end, n, first->name, out->name); }
    }
    static const char * const q4_what[4] = { "fused Qwen4 MoE window (1 token)", "fused Qwen4 MoE window (2-token verify)",
                                             "fused Qwen4 MoE window (3-token verify)", "fused Qwen4 MoE window (4-token verify)" };
    ggml_cuda_occamy_log_engaged(q4 ? q4_what[nt - 1] : hc ? "fused HC MoE window" : "fused MoE window", ctx.device);
    return true;
}

bool ggml_cuda_occamy_n2split() { static const bool on = env_flag("GGML_CUDA_OCCAMY_N2SPLIT"); return on; }

static void moe_launch_v2(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m, float * out_override, int row);

// HC windows (Qwen4 hyper-connection mix: no norm, no residual). One row: moe_v3<true, false, HC>. MOE_Q4 two-row window
// (MTP verify), all_rows and row 0: moe_q2_down4/cohorts<HC> for both rows when admitted as in R3 (MOE_Q2_COHORTS, N2SPLIT,
// Q2_DOWN4); 3 or 4 rows: moe_qn<HC, nt> when admitted (MOE_Q4_R4); else one moe_v3 launch per row, ordered so that no
// output row overwrites the input row of a later launch.
// All of them compute a row with the same arithmetic. HC = 2 (GGML_CUDA_OCCAMY_MOE_HC_Q8) rounds the activations like Q8_1.
// Returns true if this call launched both rows.
static bool moe_launch_hc(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m, float * out_override, int row, bool all_rows) {
    DevState & d = dev_state(ctx.device);
    const bool q8 = moe_hc_q8_enabled();
    const int grid = q8 ? d.grid_v3_q8 : d.grid_v3_hc;
    GGML_ASSERT(m.hc && grid > 0);   // the matcher admits an HC window only with its moe_v3 grid
    cudaStream_t st = ctx.stream();
    const size_t smem = SMEM3_FLOATS * sizeof(float);
    Params P{};
    P.L = { (const float *) m.gate_inp->data, (const float *) m.gate_inp_sh->data,
            (const uint8_t *) m.gate_exps->data, (const uint8_t *) m.up_exps->data, (const uint8_t *) m.down_exps->data,
            (const uint8_t *) m.gate_sh->data, (const uint8_t *) m.up_sh->data, (const uint8_t *) m.down_sh->data };
    P.h   = (const float *) m.h->data;
    P.out = out_override ? out_override : (float *) m.out->data;
    P.eps = m.wscale;   // HC kernels: expert weight scale
    const bool both = all_rows && m.q4 && m.nt == 2 && row == 0;
    if (both && admit_q2(ctx, m)) {
        const int k = q8 ? q2_hc_kernel<2>(ctx.device) : q2_hc_kernel<1>(ctx.device);
        if (k > 0) {
            static const bool persist_scratch2 = env_flag("GGML_CUDA_OCCAMY_PERSIST_SCRATCH2");
            ggml_cuda_pool_alloc<Scratch> work(ctx.pool());
            if (persist_scratch2 && d.scratch2 != nullptr) {
                P.s = d.scratch2;
            } else {
                work.alloc(2);
                P.s = work.get();
                CUDA_CHECK(cudaMemset2DAsync((char*)P.s+offsetof(Scratch,bar_count),sizeof(Scratch),0,2*sizeof(unsigned),2,st));
            }
            const dim3 q2_grid(ggml_cuda_occamy_get_profile(ctx.device).q2_cohort_x, 2);
            if (k == 2) {
                if (q8) { moe_q2_down4<2><<<q2_grid, NT3, smem, st>>>(P, false); }
                else    { moe_q2_down4<1><<<q2_grid, NT3, smem, st>>>(P, false); }
                ggml_cuda_occamy_log_engaged("Qwen4 MoE 2-row verify (moe_q2_down4 HC)", ctx.device);
            } else {
                if (q8) { moe_q2_cohorts<2><<<q2_grid, NT3, smem, st>>>(P, false); }
                else    { moe_q2_cohorts<1><<<q2_grid, NT3, smem, st>>>(P, false); }
                ggml_cuda_occamy_log_engaged("Qwen4 MoE 2-row verify (moe_q2_cohorts HC)", ctx.device);
            }
            CUDA_CHECK(cudaGetLastError());
            if (!out_override) {
                q4_win[1].fetch_add(1, std::memory_order_relaxed);
                (k == 2 ? q4_down4 : q4_cohorts).fetch_add(1, std::memory_order_relaxed);
            }
            return true;
        }
    }
    const bool multi = all_rows && m.q4 && m.nt >= 3 && row == 0;
    if (multi && admit_qn(ctx, m)) {
        P.s = d.scratch_qn;
        const int g = qn_grid(ctx.device);
        if (m.nt == 3) {
            const size_t sm = Qn<3>::SMEM * sizeof(float);
            if (q8) { moe_qn<2, 3><<<g, NT3, sm, st>>>(P); }
            else    { moe_qn<1, 3><<<g, NT3, sm, st>>>(P); }
            ggml_cuda_occamy_log_engaged("Qwen4 MoE 3-row verify (moe_qn HC)", ctx.device);
        } else {
            const size_t sm = Qn<4>::SMEM * sizeof(float);
            if (q8) { moe_qn<2, 4><<<g, NT3, sm, st>>>(P); }
            else    { moe_qn<1, 4><<<g, NT3, sm, st>>>(P); }
            ggml_cuda_occamy_log_engaged("Qwen4 MoE 4-row verify (moe_qn HC)", ctx.device);
        }
        CUDA_CHECK(cudaGetLastError());
        if (!out_override) {
            q4_win[m.nt - 1].fetch_add(1, std::memory_order_relaxed);
            q4_qn[m.nt - 3].fetch_add(1, std::memory_order_relaxed);
        }
        return true;
    }
    P.s = d.scratch;
    // a launch reads its input row before it writes; with out above h a row's output could hit a later h row, so the
    // rows then go from the last to the first
    const int nrow = both || multi ? m.nt : 1;
    const bool down = (both || multi) && (uintptr_t) P.out > (uintptr_t) P.h;
    for (int k = 0; k < nrow; ++k) {
        const int rr = both || multi ? (down ? nrow - 1 - k : k) : row;
        Params R = P;
        R.h   += (size_t) rr * H;
        R.out += (size_t) rr * H;
        if (q8) { moe_v3<true, false, 2><<<grid, NT3, smem, st>>>(R); }
        else    { moe_v3<true, false, 1><<<grid, NT3, smem, st>>>(R); }
        CUDA_CHECK(cudaGetLastError());
    }
    if (m.q4 && !out_override) {
        q4_v3_rows.fetch_add(nrow, std::memory_order_relaxed);
        if (row == 0) { q4_win[m.nt - 1].fetch_add(1, std::memory_order_relaxed); }
    }
    if (g_debug) {
        static unsigned long long n_hc = 0;
        ++n_hc;
        if ((n_hc & (n_hc - 1)) == 0) { fprintf(stderr, "occamy-fused: MOE_V3 %s launches %llu\n", q8 ? "HC_Q8" : "HC", n_hc); }
    }
    return both || multi;
}

// WP4: GGML_CUDA_MOE_V3=1 (default off) runs moe_v3 instead of the moe_v2 dispatch below (not with GGML_CUDA_OCCAMY_3L).
// GGML_CUDA_MOE_V3_CHECK=N: on the first N launches also run the moe_v2 dispatch (same env) into a scratch row first,
// then moe_v3 into the real output, and print the count of bitwise-different floats (expected 0) and max |diff|.
void ggml_cuda_occamy_moe_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m, float * out_override, int row) {
    static const bool v3 = env_flag("GGML_CUDA_MOE_V3") && !env_flag("GGML_CUDA_OCCAMY_3L");
    static int v3_check = getenv("GGML_CUDA_MOE_V3_CHECK") ? atoi(getenv("GGML_CUDA_MOE_V3_CHECK")) : 0;
    DevState & d = dev_state(ctx.device);
    // The native N2SPLIT caller makes adjacent row=0 and row=1 calls with the same match.
    // Suppress only its second callback after the first callback really launched both rows.
    struct Pending { const void * ctx=nullptr; const void * match=nullptr; const void * h=nullptr; const void * out=nullptr; };
    static thread_local Pending pending;
    if (row==1 && !out_override && m.nt==2 && pending.ctx==&ctx && pending.match==&m && pending.h==m.h && pending.out==m.out) {
        pending={}; q2_skips.fetch_add(1,std::memory_order_relaxed); return;
    }
    pending={};
    if (m.hc) {   // Qwen4 HC window: own dispatch, may launch both rows (second call suppressed as for R3)
        if (moe_launch_hc(ctx, m, out_override, row, true) && row == 0 && !out_override) { pending={&ctx,&m,m.h,m.out}; }
        return;
    }
    if (v3 && d.grid_v3>0 && row==0 && !out_override && m.nt==2 && !m.hc && admit_q2(ctx,m)) {
        static const bool persist_scratch2 = env_flag("GGML_CUDA_OCCAMY_PERSIST_SCRATCH2");
        ggml_cuda_pool_alloc<Scratch> work(ctx.pool());
        Scratch * work_ptr = nullptr;
        if (persist_scratch2 && d.scratch2 != nullptr) {
            work_ptr = d.scratch2;
            d1_persist_scratch2_calls.fetch_add(1, std::memory_order_relaxed);
        } else {
            work.alloc(2);
            work_ptr = work.get();
            static_assert(offsetof(Scratch,bar_gen)==offsetof(Scratch,bar_count)+sizeof(unsigned),"adjacent barrier words");
            CUDA_CHECK(cudaMemset2DAsync((char*)work_ptr+offsetof(Scratch,bar_count),sizeof(Scratch),0,2*sizeof(unsigned),2,ctx.stream()));
        }
        Params p{};
        p.L={(const float*)m.gate_inp->data,(const float*)m.gate_inp_sh->data,
             (const uint8_t*)m.gate_exps->data,(const uint8_t*)m.up_exps->data,(const uint8_t*)m.down_exps->data,
             (const uint8_t*)m.gate_sh->data,(const uint8_t*)m.up_sh->data,(const uint8_t*)m.down_sh->data};
        p.h=(const float*)m.h->data;p.norm=(const float*)m.norm_w->data;p.out=(float*)m.out->data;p.s=work_ptr;p.eps=m.eps;
        const bool diag=env_flag("GGML_CUDA_OCCAMY_MOE_Q2_READ_IDS");
        const dim3 q2_grid(ggml_cuda_occamy_get_profile(ctx.device).q2_cohort_x,2);   // M40: dim3(24,2)
        if (admit_down4(ctx.device)) {
            moe_q2_down4<0><<<q2_grid,NT3,SMEM3_FLOATS*sizeof(float),ctx.stream()>>>(p,diag);
            down4_calls.fetch_add(1,std::memory_order_relaxed);
            ggml_cuda_occamy_log_engaged("MoE 2-row verify window (moe_q2_down4)", ctx.device);
        } else {
            moe_q2_cohorts<0><<<q2_grid,NT3,SMEM3_FLOATS*sizeof(float),ctx.stream()>>>(p,diag);
            ggml_cuda_occamy_log_engaged("MoE 2-row verify window (moe_q2_cohorts)", ctx.device);
        }
        CUDA_CHECK(cudaGetLastError());
        if (diag) {
            float values[2*TOPK];
            CUDA_CHECK(cudaMemcpy2DAsync(values,TOPK*sizeof(float),work_ptr,sizeof(Scratch),
                TOPK*sizeof(float),2,cudaMemcpyDeviceToHost,ctx.stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            for(int i=0;i<2*TOPK;++i) observed_ids[i]=int(values[i]);
        }
        q2_calls.fetch_add(1,std::memory_order_relaxed);
        pending={&ctx,&m,m.h,m.out};
        return;
    }
    if (!v3 || d.grid_v3 <= 0) { moe_launch_v2(ctx, m, out_override, row); return; }
    cudaStream_t st = ctx.stream();
    const bool sh_q8 = m.gate_sh->type == GGML_TYPE_Q8_0;
    const bool chk = !sh_q8 && v3_check > 0;
    if (chk) {
        --v3_check;
        if (d.v3_ref == nullptr) {
            CUDA_CHECK(cudaMalloc((void **)&d.v3_ref, 2 * H * sizeof(float)));
            CUDA_CHECK(cudaMalloc((void **)&d.v3_res, 2 * sizeof(unsigned)));
        }
        moe_launch_v2(ctx, m, d.v3_ref, row);   // reference first: the real output may alias h
        CUDA_CHECK(cudaMemsetAsync(d.v3_res, 0, 2 * sizeof(unsigned), st));
    }
    Params P;
    P.L.gate_inp    = (const float *) m.gate_inp->data;
    P.L.gate_inp_sh = (const float *) m.gate_inp_sh->data;
    P.L.gate_exps   = (const uint8_t *) m.gate_exps->data;
    P.L.up_exps     = (const uint8_t *) m.up_exps->data;
    P.L.down_exps   = (const uint8_t *) m.down_exps->data;
    P.L.gate_sh     = (const uint8_t *) m.gate_sh->data;
    P.L.up_sh       = (const uint8_t *) m.up_sh->data;
    P.L.down_sh     = (const uint8_t *) m.down_sh->data;
    P.h    = (const float *) m.h->data + (size_t) row * H;
    P.norm = m.norm_w ? (const float *) m.norm_w->data : nullptr;
    P.out  = (out_override ? out_override : (float *) m.out->data) + (size_t) row * H;
    P.s    = d.scratch;
    P.eps  = m.eps;
    if (sh_q8) {
        moe_v3<true, true><<<d.grid_v3_sh_q8, NT3, SMEM3_FLOATS * sizeof(float), st>>>(P);
        d2_moe_sh_q8_calls.fetch_add(1, std::memory_order_relaxed);
    } else {
        moe_v3<true><<<d.grid_v3, NT3, SMEM3_FLOATS * sizeof(float), st>>>(P);
    }
    CUDA_CHECK(cudaGetLastError());
    if (m.nt==2 && (row==0 || row==1) && env_flag("GGML_CUDA_OCCAMY_MOE_Q2_COUNT")) q2_rows[row].fetch_add(1,std::memory_order_relaxed);
    if (g_debug) {
        static unsigned long long n_v3 = 0;
        ++n_v3;
        if ((n_v3 & (n_v3 - 1)) == 0) { fprintf(stderr, "occamy-fused: MOE_V3 launches %llu\n", n_v3); }
    }
    if (chk) {
        unsigned res[2];
        moe_v3_cmp<<<1, 256, 0, st>>>(d.v3_ref + (size_t) row * H, P.out, d.v3_res);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(res, d.v3_res, sizeof(res), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        float mx; memcpy(&mx, &res[1], sizeof(mx));
        fprintf(stderr, "occamy-fused MOE_V3 CHECK %s row %d: bitwise-diff %u / %d, max_abs %.3e\n", m.out->name, row, res[0], H, (double) mx);
    }
}

static void moe_launch_v2(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m, float * out_override, int row) {
    static const bool three = env_flag("GGML_CUDA_OCCAMY_3L");
    DevState & d = dev_state(ctx.device);
    Params P;
    P.L.gate_inp    = (const float *) m.gate_inp->data;
    P.L.gate_inp_sh = (const float *) m.gate_inp_sh->data;
    P.L.gate_exps   = (const uint8_t *) m.gate_exps->data;
    P.L.up_exps     = (const uint8_t *) m.up_exps->data;
    P.L.down_exps   = (const uint8_t *) m.down_exps->data;
    P.L.gate_sh     = (const uint8_t *) m.gate_sh->data;
    P.L.up_sh       = (const uint8_t *) m.up_sh->data;
    P.L.down_sh     = (const uint8_t *) m.down_sh->data;
    GGML_ASSERT(!m.hc);
    P.h    = (const float *) m.h->data + (size_t) row * H;
    P.norm = (const float *) m.norm_w->data;
    P.out  = (out_override ? out_override : (float *) m.out->data) + (size_t) row * H;
    P.s    = d.scratch;
    P.eps  = m.eps;
    cudaStream_t st = ctx.stream();
    const size_t smem = SMEM2_FLOATS * sizeof(float);
    // GGML_CUDA_MOE_DOWNX=1|2|3: bit 1 reordered down prologue, bit 2 warp-major down rows (see DX above); falls back if its occupancy is 0
    static const int dx = getenv("GGML_CUDA_MOE_DOWNX") ? atoi(getenv("GGML_CUDA_MOE_DOWNX")) & 3 : 0;
    // C07 GGML_CUDA_MOE_DOWNH=1|2 (default 0 = off): only with DOWNX=1, fused single launch; else ignored
    static const int dh = getenv("GGML_CUDA_MOE_DOWNH") ? atoi(getenv("GGML_CUDA_MOE_DOWNH")) : 0;
    if (!three && dx == 1 && (dh == 1 || dh == 2) && d.grid_dh[dh - 1] > 0) {
        static const bool l3 = env_flag("GGML_CUDA_MOE_LOP3");
        static const bool tb = env_flag("GGML_CUDA_MOE_TAILBAL");   // MOE2, needs LOP3
        if (dh == 1) { moe_v2<0, 5><<<d.grid_dh[0], NT, smem, st>>>(P); }
        else if (l3 && tb && d.grid_tb > 0) {
            moe_v2<0, 61><<<d.grid_tb, NT, smem, st>>>(P);
            if (g_debug) {
                static unsigned long long n_tb = 0;
                ++n_tb;
                if ((n_tb & (n_tb - 1)) == 0) { fprintf(stderr, "occamy-fused: MOE_TAILBAL launches %llu\n", n_tb); }
            }
        }
        else if (l3 && d.grid_l3 > 0) {
            moe_v2<0, 29><<<d.grid_l3, NT, smem, st>>>(P);
            if (g_debug) {
                static unsigned long long n_l3 = 0;
                ++n_l3;
                if ((n_l3 & (n_l3 - 1)) == 0) { fprintf(stderr, "occamy-fused: MOE_LOP3 launches %llu\n", n_l3); }
            }
        }
        else { moe_v2<0, 13><<<d.grid_dh[1], NT, smem, st>>>(P); }
        if (g_debug) {   // C07 G3 dispatch counter (host side, debug only)
            static unsigned long long n_dh = 0;
            ++n_dh;
            if ((n_dh & (n_dh - 1)) == 0) { fprintf(stderr, "occamy-fused: DOWNH=%d launches %llu\n", dh, n_dh); }
        }
    } else if (three) {
        moe_v2<1><<<d.grid, NT, smem, st>>>(P);
        moe_v2<2><<<d.grid, NT, smem, st>>>(P);
        switch (dx) { case 1: moe_v2<3, 1><<<d.grid, NT, smem, st>>>(P); break; case 2: moe_v2<3, 2><<<d.grid, NT, smem, st>>>(P); break;
                      case 3: moe_v2<3, 3><<<d.grid, NT, smem, st>>>(P); break; default: moe_v2<3><<<d.grid, NT, smem, st>>>(P); }
    } else if (dx && d.grid_dx > 0) {
        switch (dx) { case 1: moe_v2<0, 1><<<d.grid_dx, NT, smem, st>>>(P); break; case 2: moe_v2<0, 2><<<d.grid_dx, NT, smem, st>>>(P); break;
                      default: moe_v2<0, 3><<<d.grid_dx, NT, smem, st>>>(P); }
    } else {
        moe_v2<0><<<d.grid, NT, smem, st>>>(P);
    }
    CUDA_CHECK(cudaGetLastError());
}

// GGML_CUDA_OCCAMY_MOE_Q4_CHECK=N: the first N HC windows outside CUDA graph capture run the fused path into a scratch
// copy (and, if a two-, three- or four-row kernel ran, every row again through moe_v3 for a bitwise comparison), then the stock nodes
// write the real output, then an FP64 host reference of the block (unquantized activations, FP64 top-8 and sums)
// judges both. The model continues on the stock values.
namespace occamy {
static double q4_0_dot_f64(const uint8_t * row, const double * x, int n) {
    double acc = 0.0;
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t * blk = row + b * QB;
        __half_raw hr;
        memcpy(&hr.x, blk, sizeof(hr.x));
        const uint8_t * qs = blk + 2;
        double s = 0.0;
        for (int j = 0; j < 16; ++j) {
            s += (double) ((int) (qs[j] & 0xF) - 8) * x[b * 32 + j] + (double) ((int) (qs[j] >> 4) - 8) * x[b * 32 + j + 16];
        }
        acc += (double) __half2float(__half(hr)) * s;
    }
    return acc;
}
static void d2h(std::vector<uint8_t> & v, const void * p, size_t n, cudaStream_t st) {
    v.resize(n);
    CUDA_CHECK(cudaMemcpyAsync(v.data(), p, n, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
}
// silu * up for FF rows of a gate/up pair
static void q4_glu_f64(const uint8_t * g, const uint8_t * u, size_t nb1, const double * x, double * act) {
    for (int f = 0; f < FF; ++f) {
        const double gg = q4_0_dot_f64(g + f * nb1, x, H), uu = q4_0_dot_f64(u + f * nb1, x, H);
        act[f] = gg / (1.0 + exp(-gg)) * uu;
    }
}
struct Q4CheckSummary {
    unsigned long long windows = 0, rows = 0, fused_closer = 0, ties = 0, two_row_rows = 0, two_row_bits = 0;
    unsigned long long qn_rows = 0, qn_bits = 0;   // MOE_Q4_R4 (3 or 4 rows)
    double rms_fused = 0.0, rms_stock = 0.0, rms_fs = 0.0;
    ~Q4CheckSummary() {
        if (rows == 0) { return; }
        fprintf(stderr, "occamy-fused Q4 CHECK summary: windows %llu rows %llu | rms rel vs FP64: fused %.3e stock %.3e (mean) | "
                "fused-stock rms rel %.3e | fused closer to FP64 in %llu/%llu rows | top8 near ties %llu | two-row vs v3 bitwise-diff %llu in %llu rows\n",
                windows, rows, rms_fused / rows, rms_stock / rows, rms_fs / rows, fused_closer, rows, ties, two_row_bits, two_row_rows);
        if (qn_rows > 0) {
            fprintf(stderr, "occamy-fused Q4 CHECK summary: 3/4-row vs v3 bitwise-diff %llu in %llu rows\n", qn_bits, qn_rows);
        }
    }
};
static Q4CheckSummary g_q4_check_summary;
} // namespace occamy

bool ggml_cuda_occamy_moe_q4_check_wanted(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m) {
    static int left = getenv("GGML_CUDA_OCCAMY_MOE_Q4_CHECK") ? atoi(getenv("GGML_CUDA_OCCAMY_MOE_Q4_CHECK")) : 0;
    if (!m.hc || left <= 0) { return false; }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cs));
    if (cs != cudaStreamCaptureStatusNone) {
        static bool noted = false;
        if (!noted) { noted = true; fprintf(stderr, "occamy-fused: MOE_Q4_CHECK skips windows under CUDA graph capture (GGML_CUDA_DISABLE_GRAPHS=1)\n"); }
        return false;
    }
    --left;
    return true;
}

void ggml_cuda_occamy_moe_q4_check_begin(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m, ggml_cuda_occamy_moe_q4_check & c) {
    cudaStream_t st = ctx.stream();
    const int64_t n = (int64_t) m.nt * H;
    c.h.resize(n);
    c.fused.resize(n);
    c.v3.clear();
    CUDA_CHECK(cudaMemcpyAsync(c.h.data(), m.h->data, n * sizeof(float), cudaMemcpyDeviceToHost, st));   // before stock: out may alias h
    ggml_cuda_pool_alloc<float> tmp(ctx.pool(), 2 * n);
    moe_launch_hc(ctx, m, tmp.get(), 0, true);   // the production dispatch, all rows
    c.two_row = (m.nt == 2 && admit_q2(ctx, m) && (moe_hc_q8_enabled() ? q2_hc_kernel<2>(ctx.device) : q2_hc_kernel<1>(ctx.device)) > 0) ||
                (m.nt >= 3 && admit_qn(ctx, m));
    if (c.two_row) {
        c.v3.resize(n);
        for (int rr = 0; rr < m.nt; ++rr) { moe_launch_hc(ctx, m, tmp.get() + n, rr, false); }
        CUDA_CHECK(cudaMemcpyAsync(c.v3.data(), tmp.get() + n, n * sizeof(float), cudaMemcpyDeviceToHost, st));
    }
    CUDA_CHECK(cudaMemcpyAsync(c.fused.data(), tmp.get(), n * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
}

void ggml_cuda_occamy_moe_q4_check_end(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_moe_match & m, ggml_cuda_occamy_moe_q4_check & c) {
    cudaStream_t st = ctx.stream();
    const int nt = m.nt;
    std::vector<float> stock((size_t) nt * H);
    CUDA_CHECK(cudaMemcpyAsync(stock.data(), m.out->data, stock.size() * sizeof(float), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<uint8_t> router, shg, gsh, ush, dsh, ge, ue, de;
    d2h(router, m.gate_inp->data, (size_t) NE * H * sizeof(float), st);
    d2h(shg, m.gate_inp_sh->data, H * sizeof(float), st);
    d2h(gsh, m.gate_sh->data, (size_t) FFS * m.gate_sh->nb[1], st);
    d2h(ush, m.up_sh->data, (size_t) FFS * m.up_sh->nb[1], st);
    d2h(dsh, m.down_sh->data, (size_t) H * m.down_sh->nb[1], st);
    const float * wr = (const float *) router.data(), * ws = (const float *) shg.data();
    std::vector<double> x(H), act(FF), ref(H), lg(NE);
    g_q4_check_summary.windows++;
    for (int r = 0; r < nt; ++r) {
        for (int k = 0; k < H; ++k) { x[k] = c.h[(size_t) r * H + k]; }
        double mx = -INFINITY;
        for (int e = 0; e < NE; ++e) {
            double a = 0.0;
            for (int k = 0; k < H; ++k) { a += (double) wr[(size_t) e * H + k] * x[k]; }
            lg[e] = a; mx = std::max(mx, a);
        }
        double se = 0.0;
        for (int e = 0; e < NE; ++e) { lg[e] = exp(lg[e] - mx); se += lg[e]; }
        for (int e = 0; e < NE; ++e) { lg[e] /= se; }
        int idx[NE];
        for (int e = 0; e < NE; ++e) { idx[e] = e; }
        std::partial_sort(idx, idx + TOPK + 1, idx + NE, [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        const double margin = lg[idx[TOPK - 1]] - lg[idx[TOPK]];
        double wsum = 0.0;
        for (int k = 0; k < TOPK; ++k) { wsum += lg[idx[k]]; }
        wsum = std::max(wsum, 6.103515625e-5);
        std::fill(ref.begin(), ref.end(), 0.0);
        for (int k = 0; k < TOPK; ++k) {
            const int e = idx[k];
            const double w = lg[e] / wsum * (double) m.wscale;
            d2h(ge, (const uint8_t *) m.gate_exps->data + (size_t) e * m.gate_exps->nb[2], (size_t) FF * m.gate_exps->nb[1], st);
            d2h(ue, (const uint8_t *) m.up_exps->data   + (size_t) e * m.up_exps->nb[2],   (size_t) FF * m.up_exps->nb[1],   st);
            d2h(de, (const uint8_t *) m.down_exps->data + (size_t) e * m.down_exps->nb[2], (size_t) H * m.down_exps->nb[1], st);
            q4_glu_f64(ge.data(), ue.data(), m.gate_exps->nb[1], x.data(), act.data());
            for (int o = 0; o < H; ++o) { ref[o] += w * q4_0_dot_f64(de.data() + (size_t) o * m.down_exps->nb[1], act.data(), FF); }
        }
        double gl = 0.0;
        for (int k = 0; k < H; ++k) { gl += (double) ws[k] * x[k]; }
        const double gs = 1.0 / (1.0 + exp(-gl));
        q4_glu_f64(gsh.data(), ush.data(), m.gate_sh->nb[1], x.data(), act.data());
        for (int o = 0; o < H; ++o) { ref[o] += gs * q4_0_dot_f64(dsh.data() + (size_t) o * m.down_sh->nb[1], act.data(), FFS); }

        double rmax = 0.0, rss = 0.0, fmax = 0.0, fss = 0.0, smax = 0.0, sss = 0.0, dmax = 0.0, dss = 0.0;
        int bits = 0;
        for (int o = 0; o < H; ++o) {
            const size_t q = (size_t) r * H + o;
            const double f = c.fused[q], s = stock[q], rf = ref[o];
            rmax = std::max(rmax, fabs(rf)); rss += rf * rf;
            fmax = std::max(fmax, fabs(f - rf)); fss += (f - rf) * (f - rf);
            smax = std::max(smax, fabs(s - rf)); sss += (s - rf) * (s - rf);
            dmax = std::max(dmax, fabs(f - s));  dss += (f - s) * (f - s);
            if (c.two_row) { uint32_t a, b; memcpy(&a, &c.fused[q], 4); memcpy(&b, &c.v3[q], 4); bits += a != b; }
        }
        const double rn = rss > 0.0 ? sqrt(rss) : 1.0;
        const double frel = sqrt(fss) / rn, srel = sqrt(sss) / rn, drel = sqrt(dss) / rn;
        const bool tie = margin < 1e-5;
        g_q4_check_summary.rows++;
        g_q4_check_summary.rms_fused += frel; g_q4_check_summary.rms_stock += srel; g_q4_check_summary.rms_fs += drel;
        g_q4_check_summary.fused_closer += frel < srel;
        g_q4_check_summary.ties += tie;
        if (c.two_row && nt == 2) { g_q4_check_summary.two_row_rows++; g_q4_check_summary.two_row_bits += bits; }
        if (c.two_row && nt >= 3) { g_q4_check_summary.qn_rows++; g_q4_check_summary.qn_bits += bits; }
        static const char * const kname[5] = { "moe_v3", "moe_v3", "two-row", "3-row", "4-row" };
        char tail[64] = "";
        if (c.two_row) { snprintf(tail, sizeof(tail), " | %s vs v3 bitwise-diff %d/%d", kname[nt], bits, H); }
        char kern[32] = "moe_v3";
        if (c.two_row) { snprintf(kern, sizeof(kern), "%s kernel", kname[nt]); }
        fprintf(stderr, "occamy-fused Q4 CHECK %s row %d/%d (%s): max|ref64| %.3e | fused-stock max %.3e rms rel %.3e | "
                "vs FP64: fused max %.3e rms rel %.3e, stock max %.3e rms rel %.3e | top8 margin %.2e%s%s\n",
                m.out->name, r, nt, kern, rmax, dmax, drel, fmax, frel, smax, srel, margin,
                tie ? " (near tie)" : "", tail);
    }
}
