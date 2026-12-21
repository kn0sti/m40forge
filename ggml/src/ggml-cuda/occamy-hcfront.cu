#include "occamy-hcfront.cuh"
#include "occamy-profile.cuh"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int ggml_cuda_occamy_hcfront_mode() {
    static const int v = [] { const char * e = getenv("GGML_CUDA_OCCAMY_HC_FRONT"); return e ? atoi(e) : 0; }();
    return v;
}
bool ggml_cuda_occamy_hcfront_enabled() { return ggml_cuda_occamy_hcfront_mode() != 0; }

static constexpr int HCF_NT_MAX = 4;      // decode and MTP verify up to 3 drafts (nt > 2 only via the split-K kernel)
static constexpr int HCF_K_MAX  = 8192;   // hc * n_embd
static constexpr int HCF3_SL = 128, HCF3_NB = 8192 / HCF3_SL, HCF3_RMAX = 512;   // split-K kernel (v3)

static bool hcf_is_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
}
static const ggml_tensor * hcf_root(const ggml_tensor * t) { return t && t->view_src ? t->view_src : t; }
static bool hcf_computed(const ggml_tensor * t) { return (t->flags & GGML_TENSOR_FLAG_COMPUTE) != 0; }
// opt-in counters (GGML_CUDA_OCCAMY_HC_FRONT_STATS=1): front / bridge windows taken, bridges refused for buffer overlap
static long g_hcf_front = 0, g_hcf_bridge = 0, g_hcf_bridge_overlap = 0, g_hcf_calls = 0;
static void hcf_stats() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_OCCAMY_HC_FRONT_STATS"); return e && atoi(e) != 0; }();
    if (on && ++g_hcf_calls % 2048 == 0) {
        fprintf(stderr, "occamy-hcfront: windows %ld front-only %ld bridge %ld bridge-refused-overlap %ld\n",
                g_hcf_calls, g_hcf_front, g_hcf_bridge, g_hcf_bridge_overlap);
    }
}
// the kernel reads its inputs in every block while block 0 / single warps write the outputs: no buffer may be shared
static bool hcf_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data, * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_occamy_hcfront_match_window(const ggml_cgraph * cgraph, int i, ggml_cuda_occamy_hcfront_match & m) {
    ggml_tensor * norm = cgraph->nodes[i];
    if (norm->op != GGML_OP_RMS_NORM || (norm->flags & GGML_TENSOR_FLAG_OUTPUT) || !hcf_computed(norm)) { return false; }
    const ggml_tensor * x = norm->src[0];
    if (x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[3] != 1) { return false; }
    const int64_t n_embd = x->ne[0], hc = x->ne[1], nt = x->ne[2];
    if (hc < 2 || hc > 8 || nt < 1 || nt > HCF_NT_MAX || n_embd % 256 != 0 || hc * n_embd > HCF_K_MAX) { return false; }
    if (nt > 2 && (n_embd != 2048 || hc != 4 || ((uintptr_t) x->data & 15) != 0)) { return false; }   // 3-4 tokens: split-K kernel only
    if (ggml_node_get_use_count(cgraph, i) != 1) { return false; }

    // walk forward: MUL, MUL_MAT, SCALE, SILU in this order; only view-type nodes in between
    ggml_tensor * mul = nullptr, * mm = nullptr, * sc = nullptr, * silu = nullptr;
    int last = -1;
    const int lim = std::min(cgraph->n_nodes, i + 16);
    for (int j = i + 1; j < lim; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (hcf_is_view_op(t)) { continue; }
        if (!hcf_computed(t)) { return false; }
        if (!mul) {
            if (t->op != GGML_OP_MUL || t->src[0] != norm) { return false; }
            const ggml_tensor * w = t->src[1];
            if (w->type != GGML_TYPE_F32 || w->op != GGML_OP_NONE || w->ne[0] != n_embd || w->ne[1] != hc || w->ne[2] != 1 || w->ne[3] != 1 ||
                !ggml_is_contiguous(w) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, norm)) { return false; }
            mul = t;
        } else if (!mm) {
            if (t->op != GGML_OP_MUL_MAT || hcf_root(t->src[1]) != mul || ggml_node_get_use_count(cgraph, j) != 1 ||
                (t->flags & GGML_TENSOR_FLAG_OUTPUT)) { return false; }
            const ggml_tensor * w = t->src[0], * a = t->src[1];
            if (w->type != GGML_TYPE_Q8_0 || w->ne[0] != hc * n_embd || w->ne[2] != 1 || w->ne[3] != 1 || w->nb[0] != sizeof(block_q8_0) ||
                a->ne[0] != hc * n_embd || a->ne[1] != nt || a->ne[2] != 1 || !ggml_is_contiguous(a) || a->data != mul->data ||
                t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[1] != nt) { return false; }
            mm = t;
        } else if (!sc) {
            float b = 0.0f;
            if (t->op != GGML_OP_SCALE || t->src[0] != mm) { return false; }
            memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
            if (b != 0.0f || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ggml_are_same_shape(t, mm)) { return false; }
            sc = t;
        } else {
            if (t->op != GGML_OP_UNARY || ggml_get_unary_op(t) != GGML_UNARY_OP_SILU) { return false; }
            const ggml_tensor * lo = t->src[0];
            if (hcf_root(lo) != sc || lo->view_offs != 0 || lo->ne[0] >= sc->ne[0] || lo->ne[1] != nt || lo->nb[0] != sizeof(float) ||
                lo->nb[1] != sc->nb[1] || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[0] != lo->ne[0]) { return false; }
            silu = t; last = j;
            break;
        }
    }
    if (!silu) { return false; }
    if (nt > 2 && mm->src[0]->ne[1] > HCF3_RMAX) { return false; }
    for (const ggml_tensor * o : { (const ggml_tensor *) mul, (const ggml_tensor *) sc, (const ggml_tensor *) silu }) {
        if (hcf_overlap(o, x)) { return false; }
    }
    if (hcf_overlap(silu, sc)) { return false; }
    m.norm = norm; m.mul = mul; m.mm = mm; m.scale = sc; m.silu = silu; m.last = last;
    return true;
}

// SIGMOID(inject) -> SCALE -> DSV4_HC_POST(block_out, residual, w) followed by the next mixer's RMS_NORM on the HC_POST output
bool ggml_cuda_occamy_hcfront_match_bridge(const ggml_cgraph * cgraph, int i, ggml_cuda_occamy_hcfront_match & m) {
    if (i + 3 >= cgraph->n_nodes) { return false; }
    ggml_tensor * sig = cgraph->nodes[i], * sc = cgraph->nodes[i + 1], * post = cgraph->nodes[i + 2];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sc->op != GGML_OP_SCALE ||
        post->op != GGML_OP_DSV4_HC_POST || sc->src[0] != sig || post->src[2] != sc || post->src[3] != nullptr) { return false; }
    float s = 1.0f, b = 0.0f;
    memcpy(&s, (const float *) sc->op_params + 0, sizeof(float));
    memcpy(&b, (const float *) sc->op_params + 1, sizeof(float));
    if (!hcf_computed(sig) || !hcf_computed(sc) || !hcf_computed(post)) { return false; }
    if (b != 0.0f || ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1 ||
        (sig->flags & GGML_TENSOR_FLAG_OUTPUT) || (sc->flags & GGML_TENSOR_FLAG_OUTPUT)) { return false; }
    const ggml_tensor * bo = post->src[0], * res = post->src[1], * inj = sig->src[0];
    if (bo->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || inj->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 ||
        bo->nb[0] != sizeof(float) || bo->ne[2] != 1 || bo->ne[3] != 1 || !ggml_is_contiguous(res) || !ggml_is_contiguous(post) ||
        !ggml_are_same_shape(res, post) || bo->ne[0] != post->ne[0] || bo->ne[1] != post->ne[2] || inj->ne[0] != post->ne[1] ||
        inj->ne[1] != post->ne[2] || !ggml_are_same_shape(sig, inj)) { return false; }
    // the next RMS_NORM must read the HC_POST output; only view-type nodes in between
    int k = i + 3;
    while (k < cgraph->n_nodes && hcf_is_view_op(cgraph->nodes[k])) { ++k; }
    if (k >= cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_RMS_NORM || cgraph->nodes[k]->src[0] != post) { return false; }
    if (!ggml_cuda_occamy_hcfront_match_window(cgraph, k, m)) { return false; }
    if (post->ne[2] > 2 && ((((uintptr_t) bo->data) & 15) != 0 || (bo->nb[1] % 16) != 0)) { return false; }
    for (const ggml_tensor * o : { (const ggml_tensor *) post, (const ggml_tensor *) m.mul, (const ggml_tensor *) m.scale, (const ggml_tensor *) m.silu }) {
        if (hcf_overlap(o, res) || hcf_overlap(o, bo) || hcf_overlap(o, inj)) { g_hcf_bridge_overlap++; return false; }
    }
    if (hcf_overlap(post, m.mul) || hcf_overlap(post, m.scale) || hcf_overlap(post, m.silu)) { g_hcf_bridge_overlap++; return false; }
    m.post = post; m.sig = sig; m.post_scale = s;
    return true;
}

// one warp per output row; each block first normalizes all hc streams of all nt tokens into F16 shared memory
// POST: the input streams are first built as block_out * gate_scale*sigmoid(inject) + residual (DSV4_HC_POST)
struct hcf_post_args {
    const float * bo; const float * inj; float * out_res;
    int64_t sbo1, sinj0, sinj1;
    float gate_scale;
};
template <int nt, bool POST>
static __global__ void occamy_hcfront_kernel(
        const float * __restrict__ x, const float * __restrict__ w_norm, const char * __restrict__ w,
        float * __restrict__ out_xn, float * __restrict__ out_sc, float * __restrict__ out_silu,
        const int n_embd, const int hc, const int R, const int n_lo, const size_t w_nb1,
        const float eps, const float scale, const hcf_post_args pa) {
    extern __shared__ __align__(16) char hcf_smem[];
    half  * s_xn  = (half *) hcf_smem;                                    // [nt][hc*n_embd]
    float * s_red = (float *) (hcf_smem + (size_t) nt * hc * n_embd * sizeof(half));   // [32]
    const int K = hc * n_embd;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int nwarps = blockDim.x / WARP_SIZE;

    for (int t = 0; t < nt; ++t) {
        for (int c = 0; c < hc; ++c) {
            const float * xc = x + ((size_t) t * hc + c) * n_embd;
            const float * bt = POST ? pa.bo + t * pa.sbo1 : nullptr;
            float pv = 0.0f;
            if constexpr (POST) { pv = pa.gate_scale / (1.0f + expf(-pa.inj[c * pa.sinj0 + t * pa.sinj1])); }
            auto val = [&](int k) -> float {
                if constexpr (POST) { float v = bt[k] * pv; v += xc[k]; return v; } else { return xc[k]; }
            };
            float s = 0.0f;
            for (int k = tid; k < n_embd; k += blockDim.x) { const float v = val(k); s += v * v; }
            s = warp_reduce_sum(s);
            if (lane == 0) { s_red[warp] = s; }
            __syncthreads();
            s = lane < nwarps ? s_red[lane] : 0.0f;
            s = warp_reduce_sum(s);
            __syncthreads();
            const float r = rsqrtf(s / n_embd + eps);
            for (int k = tid; k < n_embd; k += blockDim.x) {
                const float xv = val(k);
                const float v = r * xv * w_norm[c * n_embd + k];
                s_xn[t * K + c * n_embd + k] = __float2half(v);
                if (blockIdx.x == 0) {
                    out_xn[(size_t) t * K + c * n_embd + k] = v;
                    if constexpr (POST) { pa.out_res[(size_t) t * K + c * n_embd + k] = xv; }
                }
            }
        }
    }
    __syncthreads();

    for (int j = blockIdx.x * nwarps + warp; j < R; j += gridDim.x * nwarps) {
        const block_q8_0 * row = (const block_q8_0 *) (w + (size_t) j * w_nb1);
        float acc[nt];
#pragma unroll
        for (int t = 0; t < nt; ++t) { acc[t] = 0.0f; }
        for (int k0 = lane * 8; k0 < K; k0 += WARP_SIZE * 8) {
            const block_q8_0 * b = row + k0 / QK8_0;
            const float d = __half2float(b->d);
            const int   o = k0 % QK8_0;
            int8_t q[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) { q[e] = b->qs[o + e]; }
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const uint4 hv = *(const uint4 *) (s_xn + t * K + k0);
                const half2 * h2 = (const half2 *) &hv;
                float part = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(h2[e]);
                    part = fmaf((float) q[2*e + 0], f.x, part);
                    part = fmaf((float) q[2*e + 1], f.y, part);
                }
                acc[t] = fmaf(d, part, acc[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float a = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const float v = scale * a;
                out_sc[(size_t) t * R + j] = v;
                if (j < n_lo) { out_silu[(size_t) t * n_lo + j] = v / (1.0f + expf(-v)); }
            }
        }
    }
}

// v2 for n_embd = NE, hc = HC (Qwen4: 2048 x 4), 256 threads: one register pass for all RMS sums (float4 loads, one
// block reduction), then each warp streams its Q8_0 row with U chunks of loads in flight before the FMAs.
template <int nt, int HC, int NE, bool POST>
static __global__ void __launch_bounds__(256) occamy_hcfront_kernel2(
        const float * __restrict__ x, const float * __restrict__ w_norm, const char * __restrict__ w,
        float * __restrict__ out_xn, float * __restrict__ out_sc, float * __restrict__ out_silu,
        const int R, const int n_lo, const size_t w_nb1, const float eps, const float scale, const hcf_post_args pa) {
    constexpr int NTH = 256, NW = NTH / WARP_SIZE, K = HC * NE, PER = NE / 4 / NTH, NS = nt * HC;
    static_assert(NE % (4 * NTH) == 0 && NS <= 8, "shape");
    extern __shared__ __align__(16) char hcf_smem[];
    half  * s_xn  = (half *) hcf_smem;                               // [nt][K]
    float * s_red = (float *) (hcf_smem + (size_t) nt * K * sizeof(half));   // [NW][8]
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;

    float pv[NS];
    if constexpr (POST) {
#pragma unroll
        for (int t = 0; t < nt; ++t) {
#pragma unroll
            for (int c = 0; c < HC; ++c) { pv[t*HC + c] = pa.gate_scale / (1.0f + expf(-pa.inj[c * pa.sinj0 + t * pa.sinj1])); }
        }
    }
    float4 v[NS * PER];
    float part[NS];
#pragma unroll
    for (int sc_i = 0; sc_i < NS; ++sc_i) {
        const int t = sc_i / HC;
        const float4 * xs = (const float4 *) (x + (size_t) sc_i * NE);
        part[sc_i] = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            float4 a = xs[tid + NTH * p];
            if constexpr (POST) {
                const float4 b = ((const float4 *) (pa.bo + t * pa.sbo1))[tid + NTH * p];
                const float g = pv[sc_i];
                float4 y; y.x = b.x * g; y.y = b.y * g; y.z = b.z * g; y.w = b.w * g;
                y.x += a.x; y.y += a.y; y.z += a.z; y.w += a.w;
                a = y;
            }
            v[sc_i * PER + p] = a;
            part[sc_i] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
    }
#pragma unroll
    for (int sc_i = 0; sc_i < NS; ++sc_i) {
        const float s = warp_reduce_sum(part[sc_i]);
        if (lane == 0) { s_red[warp * 8 + sc_i] = s; }
    }
    __syncthreads();
#pragma unroll
    for (int sc_i = 0; sc_i < NS; ++sc_i) {
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < NW; ++q) { s += s_red[q * 8 + sc_i]; }
        const float r = rsqrtf(s / NE + eps);
        const int t = sc_i / HC, c = sc_i % HC;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i4 = tid + NTH * p;
            const float4 a = v[sc_i * PER + p];
            const float4 g = ((const float4 *) (w_norm + c * NE))[i4];
            float4 o; o.x = r * a.x * g.x; o.y = r * a.y * g.y; o.z = r * a.z * g.z; o.w = r * a.w * g.w;
            const half2 h0 = __floats2half2_rn(o.x, o.y), h1 = __floats2half2_rn(o.z, o.w);
            uint2 hv; hv.x = *(const uint32_t *) &h0; hv.y = *(const uint32_t *) &h1;
            ((uint2 *) (s_xn + (size_t) t * K + c * NE))[i4] = hv;
            if (blockIdx.x == 0) {
                ((float4 *) (out_xn + (size_t) t * K + c * NE))[i4] = o;
                if constexpr (POST) { ((float4 *) (pa.out_res + (size_t) t * K + c * NE))[i4] = a; }
            }
        }
    }
    __syncthreads();

    constexpr int NIT = K / (WARP_SIZE * 8), U = 8;
    static_assert(NIT % U == 0, "unroll");
    for (int j = blockIdx.x * NW + warp; j < R; j += gridDim.x * NW) {
        const char * row = w + (size_t) j * w_nb1;
        float acc[nt];
#pragma unroll
        for (int t = 0; t < nt; ++t) { acc[t] = 0.0f; }
        for (int it0 = 0; it0 < NIT; it0 += U) {
            uint16_t qq[U][4]; float dd[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int k0 = (lane + WARP_SIZE * (it0 + u)) * 8;
                const char * bp = row + (size_t) (k0 / QK8_0) * sizeof(block_q8_0);
                dd[u] = __half2float(__ushort_as_half(__ldg((const unsigned short *) bp)));
                const uint16_t * qp = (const uint16_t *) (bp + sizeof(half) + k0 % QK8_0);
#pragma unroll
                for (int e = 0; e < 4; ++e) { qq[u][e] = __ldg(qp + e); }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int k0 = (lane + WARP_SIZE * (it0 + u)) * 8;
#pragma unroll
                for (int t = 0; t < nt; ++t) {
                    const uint4 hv = *(const uint4 *) (s_xn + (size_t) t * K + k0);
                    const half2 * h2 = (const half2 *) &hv;
                    float part2 = 0.0f;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = __half22float2(h2[e]);
                        part2 = fmaf((float) (int8_t) (qq[u][e] & 0xff), f.x, part2);
                        part2 = fmaf((float) (int8_t) (qq[u][e] >> 8),   f.y, part2);
                    }
                    acc[t] = fmaf(dd[u], part2, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < nt; ++t) {
            const float a = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                const float vv = scale * a;
                out_sc[(size_t) t * R + j] = vv;
                if (j < n_lo) { out_silu[(size_t) t * n_lo + j] = vv / (1.0f + expf(-vv)); }
            }
        }
    }
}

// v4 for 2048 x 4 streams (GGML_CUDA_OCCAMY_HC_FRONT_KERNEL=4): 4 warps per block (65 blocks for R = 260), one row
// per warp; RMS in a first pass (sums only), normalized F16 streams in a second pass; weights read as aligned 32-bit
// words (three per lane and chunk, joined with funnel shifts) through the read-only cache, 8 chunks in flight.
template <int nt, bool POST>
static __global__ void __launch_bounds__(128) occamy_hcfront_kernel4(
        const float * __restrict__ x, const float * __restrict__ w_norm, const char * __restrict__ w,
        float * __restrict__ out_xn, float * __restrict__ out_sc, float * __restrict__ out_silu,
        const int R, const int n_lo, const size_t w_nb1, const float eps, const float scale, const hcf_post_args pa) {
    constexpr int NE = 2048, HC = 4, K = HC * NE, NTH = 128, NW = NTH / WARP_SIZE, PER = NE / 4 / NTH, NS = nt * HC;
    extern __shared__ __align__(16) char hcf_smem[];
    half  * s_xn  = (half *) hcf_smem;                                       // [nt][K]
    float * s_red = (float *) (hcf_smem + (size_t) nt * K * sizeof(half));   // [NW][8]
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    float pv[NS];
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        pv[i] = POST ? pa.gate_scale / (1.0f + expf(-pa.inj[(i % HC) * pa.sinj0 + (i / HC) * pa.sinj1])) : 0.0f;
    }
    auto ld = [&](int i, int p) -> float4 {   // stream i = t*HC + c, float4 index tid + NTH*p
        float4 a = ((const float4 *) (x + (size_t) i * NE))[tid + NTH * p];
        if constexpr (POST) {
            const float4 b = ((const float4 *) (pa.bo + (i / HC) * pa.sbo1))[tid + NTH * p];
            float4 y; y.x = b.x * pv[i]; y.y = b.y * pv[i]; y.z = b.z * pv[i]; y.w = b.w * pv[i];
            y.x += a.x; y.y += a.y; y.z += a.z; y.w += a.w; a = y;
        }
        return a;
    };
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        float part = 0.0f;
#pragma unroll
        for (int p = 0; p < PER; ++p) { const float4 a = ld(i, p); part += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }
        part = warp_reduce_sum(part);
        if (lane == 0) { s_red[warp * 8 + i] = part; }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        float ssum = 0.0f;
#pragma unroll
        for (int q = 0; q < NW; ++q) { ssum += s_red[q * 8 + i]; }
        const float r = rsqrtf(ssum / NE + eps);
        const int t = i / HC, c = i % HC;
#pragma unroll
        for (int p = 0; p < PER; ++p) {
            const int i4 = tid + NTH * p;
            const float4 a = ld(i, p);
            const float4 g = ((const float4 *) (w_norm + c * NE))[i4];
            float4 o; o.x = r * a.x * g.x; o.y = r * a.y * g.y; o.z = r * a.z * g.z; o.w = r * a.w * g.w;
            const half2 h0 = __floats2half2_rn(o.x, o.y), h1 = __floats2half2_rn(o.z, o.w);
            uint2 hv; hv.x = *(const uint32_t *) &h0; hv.y = *(const uint32_t *) &h1;
            ((uint2 *) (s_xn + (size_t) t * K + c * NE))[i4] = hv;
            if (blockIdx.x == 0) {
                ((float4 *) (out_xn + (size_t) t * K + c * NE))[i4] = o;
                if constexpr (POST) { ((float4 *) (pa.out_res + (size_t) t * K + c * NE))[i4] = a; }
            }
        }
    }
    __syncthreads();

    constexpr int NIT = K / (WARP_SIZE * 8), U = 8;
    const int j = blockIdx.x * NW + warp;
    if (j >= R) { return; }
    const char * row = w + (size_t) j * w_nb1;
    float acc[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) { acc[t] = 0.0f; }
    for (int it0 = 0; it0 < NIT; it0 += U) {
        uint32_t qa[U], qb[U]; float dd[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k0 = (lane + WARP_SIZE * (it0 + u)) * 8;
            const char * bp = row + (size_t) (k0 / QK8_0) * sizeof(block_q8_0);
            dd[u] = __half2float(__ushort_as_half(__ldg((const unsigned short *) bp)));
            const uintptr_t a = (uintptr_t) (bp + sizeof(half) + k0 % QK8_0);
            const uint32_t * p4 = (const uint32_t *) (a & ~(uintptr_t) 3);
            const uint32_t w0 = __ldg(p4), w1 = __ldg(p4 + 1), w2 = __ldg(p4 + 2);
            const uint32_t sh = (uint32_t) (a & 3) * 8;
            qa[u] = sh ? __funnelshift_r(w0, w1, sh) : w0;
            qb[u] = sh ? __funnelshift_r(w1, w2, sh) : w1;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int k0 = (lane + WARP_SIZE * (it0 + u)) * 8;
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                const uint4 hv = *(const uint4 *) (s_xn + (size_t) t * K + k0);
                const half2 * h2 = (const half2 *) &hv;
                float part2 = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t word = e < 2 ? qa[u] : qb[u];
                    const int sh2 = (e % 2) * 16;
                    const float2 f = __half22float2(h2[e]);
                    part2 = fmaf((float) (int8_t) ((word >> sh2) & 0xff), f.x, part2);
                    part2 = fmaf((float) (int8_t) ((word >> (sh2 + 8)) & 0xff), f.y, part2);
                }
                acc[t] = fmaf(dd[u], part2, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const float a = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            const float vv = scale * a;
            out_sc[(size_t) t * R + j] = vv;
            if (j < n_lo) { out_silu[(size_t) t * n_lo + j] = vv / (1.0f + expf(-vv)); }
        }
    }
}

// v3 for 2048 x 4 streams (GGML_CUDA_OCCAMY_HC_FRONT_KERNEL=3): split-K. Block b owns the 128 inputs [128 b, 128 b + 128)
// of every row: it computes the RMS scale of its stream, normalizes and writes its slice of the streams, and adds its
// slice into partials[b][t][row] for all R rows (half a warp per row). The last block to finish sums the partials in
// a fixed order, applies scale and SILU and writes the outputs.
__device__ unsigned int g_hcf3_done = 0;
template <int nt, bool POST>
static __global__ void __launch_bounds__(256) occamy_hcfront_kernel3(
        const float * __restrict__ x, const float * __restrict__ w_norm, const char * __restrict__ w,
        float * __restrict__ out_xn, float * __restrict__ out_sc, float * __restrict__ out_silu, float * __restrict__ partials,
        const int R, const int n_lo, const size_t w_nb1, const float eps, const float scale, const hcf_post_args pa) {
    constexpr int NE = 2048, HC = 4, K = NE * HC, NTH = 256, NW = NTH / WARP_SIZE;
    __shared__ float s_red[NW][nt];
    __shared__ float s_xn[nt][HCF3_SL];
    __shared__ bool  s_last;
    const int tid = threadIdx.x, lane = tid % WARP_SIZE, warp = tid / WARP_SIZE;
    const int k_beg = blockIdx.x * HCF3_SL, c = k_beg / NE, kc = k_beg % NE;   // stream c, offset inside the stream

    // 1) RMS of stream c for every token (whole stream, float4)
    float pv[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) { pv[t] = POST ? pa.gate_scale / (1.0f + expf(-pa.inj[c * pa.sinj0 + t * pa.sinj1])) : 0.0f; }
    float part[nt];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
        const float4 * xs = (const float4 *) (x + ((size_t) t * HC + c) * NE);
        const float4 * bs = POST ? (const float4 *) (pa.bo + t * pa.sbo1) : nullptr;
        part[t] = 0.0f;
#pragma unroll
        for (int p = 0; p < NE / 4 / NTH; ++p) {
            float4 a = xs[tid + NTH * p];
            if constexpr (POST) {
                const float4 b = bs[tid + NTH * p];
                float4 y; y.x = b.x * pv[t]; y.y = b.y * pv[t]; y.z = b.z * pv[t]; y.w = b.w * pv[t];
                y.x += a.x; y.y += a.y; y.z += a.z; y.w += a.w; a = y;
            }
            part[t] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
        const float sw = warp_reduce_sum(part[t]);
        if (lane == 0) { s_red[warp][t] = sw; }
    }
    __syncthreads();
    // 2) this block's slice: normalized values into shared memory and to out_xn (and the HC_POST output)
    for (int o2 = tid; o2 < nt * HCF3_SL; o2 += NTH) {
        const int t = o2 / HCF3_SL, i = o2 % HCF3_SL;
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < NW; ++q) { ss += s_red[q][t]; }
        const float r = rsqrtf(ss / NE + eps);
        float xv = x[((size_t) t * HC + c) * NE + kc + i];
        if constexpr (POST) { float y = pa.bo[t * pa.sbo1 + kc + i] * pv[t]; y += xv; xv = y; }
        const float v = r * xv * w_norm[k_beg + i];
        s_xn[t][i] = v;
        out_xn[(size_t) t * K + k_beg + i] = v;
        if constexpr (POST) { pa.out_res[(size_t) t * K + k_beg + i] = xv; }
    }
    __syncthreads();
    // 3) partial dot products: half a warp per row, 8 inputs per lane (one quarter of a Q8_0 block)
    const int hl = lane % 16, half_id = lane / 16;
    const int kq = hl * 8;                                  // offset inside the slice
    float xr[nt][8];
#pragma unroll
    for (int t = 0; t < nt; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { xr[t][e] = s_xn[t][kq + e]; }
    }
    const size_t boff = (size_t) ((k_beg + kq) / QK8_0) * sizeof(block_q8_0);
    const int qoff = (int) sizeof(half) + (k_beg + kq) % QK8_0;
    constexpr int RU = 4;   // row pairs in flight per warp
    for (int j0 = warp * 2 * RU; j0 < R; j0 += NW * 2 * RU) {
        uint16_t qq[RU][4]; float dd[RU];
#pragma unroll
        for (int u = 0; u < RU; ++u) {
            const int j = min(j0 + 2 * u + half_id, R - 1);
            const char * bp = w + (size_t) j * w_nb1 + boff;
            dd[u] = __half2float(__ushort_as_half(__ldg((const unsigned short *) bp)));
            const uint16_t * qp = (const uint16_t *) (bp + qoff);
#pragma unroll
            for (int e = 0; e < 4; ++e) { qq[u][e] = __ldg(qp + e); }
        }
#pragma unroll
        for (int u = 0; u < RU; ++u) {
            const int j = j0 + 2 * u + half_id;
#pragma unroll
            for (int t = 0; t < nt; ++t) {
                float d0 = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    d0 = fmaf((float) (int8_t) (qq[u][e] & 0xff), xr[t][2*e + 0], d0);
                    d0 = fmaf((float) (int8_t) (qq[u][e] >> 8),   xr[t][2*e + 1], d0);
                }
                d0 *= dd[u];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) { d0 += __shfl_xor_sync(0xffffffff, d0, o, 16); }
                if (hl == 0 && j < R) { partials[((size_t) blockIdx.x * nt + t) * R + j] = d0; }
            }
        }
    }
    // 4) the last block reduces the partials in a fixed order
    __threadfence();
    __syncthreads();
    if (tid == 0) { s_last = atomicAdd(&g_hcf3_done, 1u) == gridDim.x - 1; }
    __syncthreads();
    if (!s_last) { return; }
    __threadfence();
    for (int o = tid; o < nt * R; o += NTH) {
        const int t = o / R, j = o % R;
        float pv16[16];
        float sum = 0.0f;
#pragma unroll
        for (int b0 = 0; b0 < HCF3_NB; b0 += 16) {   // 16 independent loads in flight, then a fixed-order sum
#pragma unroll
            for (int b = 0; b < 16; ++b) { pv16[b] = __ldcg(partials + ((size_t) (b0 + b) * nt + t) * R + j); }
#pragma unroll
            for (int b = 0; b < 16; ++b) { sum += pv16[b]; }
        }
        const float vv = scale * sum;
        out_sc[(size_t) t * R + j] = vv;
        if (j < n_lo) { out_silu[(size_t) t * n_lo + j] = vv / (1.0f + expf(-vv)); }
    }
    if (tid == 0) { g_hcf3_done = 0; }
}

void ggml_cuda_occamy_hcfront(ggml_backend_cuda_context & ctx, const ggml_cuda_occamy_hcfront_match & m) {
    const ggml_tensor * x = m.norm->src[0];
    const ggml_tensor * w = m.mm->src[0];
    const int n_embd = (int) x->ne[0], hc = (int) x->ne[1], nt = (int) x->ne[2];
    const int R = (int) w->ne[1], n_lo = (int) m.silu->ne[0];
    float eps = 0.0f, scale = 1.0f;
    memcpy(&eps,   m.norm->op_params,  sizeof(float));
    memcpy(&scale, m.scale->op_params, sizeof(float));

    static const int warps = [] { const char * e = getenv("GGML_CUDA_OCCAMY_HC_FRONT_WARPS"); const int v = e ? atoi(e) : 8; return v >= 2 && v <= 16 ? v : 8; }();
    static const int rpw   = [] { const char * e = getenv("GGML_CUDA_OCCAMY_HC_FRONT_RPW");   const int v = e ? atoi(e) : 1; return v >= 1 && v <= 8 ? v : 1; }();
    const int rows_per_block = warps * rpw;
    const dim3 block(warps * WARP_SIZE, 1, 1);
    const dim3 grid((R + rows_per_block - 1) / rows_per_block, 1, 1);
    const size_t smem = (size_t) nt * hc * n_embd * sizeof(half) + 32 * sizeof(float);

    if (m.post) { g_hcf_bridge++; } else { g_hcf_front++; }
    hcf_stats();
    hcf_post_args pa = {};
    const float * xin = (const float *) x->data;
    if (m.post) {
        const ggml_tensor * bo = m.post->src[0], * res = m.post->src[1], * inj = m.sig->src[0];
        pa.bo = (const float *) bo->data; pa.inj = (const float *) inj->data; pa.out_res = (float *) m.post->data;
        pa.sbo1 = bo->nb[1] / sizeof(float); pa.sinj0 = inj->nb[0] / sizeof(float); pa.sinj1 = inj->nb[1] / sizeof(float);
        pa.gate_scale = m.post_scale;
        xin = (const float *) res->data;   // the residual streams; the HC_POST output is built on the fly
    }
    auto launch = [&](auto fn) {
        fn<<<grid, block, smem, ctx.stream()>>>(
            xin, (const float *) m.mul->src[1]->data, (const char *) w->data,
            (float *) m.mul->data, (float *) m.scale->data, (float *) m.silu->data,
            n_embd, hc, R, n_lo, w->nb[1], eps, scale, pa);
    };
    static const bool v1 = [] { const char * e = getenv("GGML_CUDA_OCCAMY_HC_FRONT_V1"); return e && atoi(e) != 0; }();
    static const int kver = [] { const char * e = getenv("GGML_CUDA_OCCAMY_HC_FRONT_KERNEL"); return e ? atoi(e) : 2; }();
    static float * partials_dev[GGML_CUDA_MAX_DEVICES] = {};
    if (!v1 && kver == 4 && n_embd == 2048 && hc == 4 && nt <= 2 && ((uintptr_t) xin & 15) == 0 &&
        ((uintptr_t) m.mul->src[1]->data & 15) == 0 && ((uintptr_t) m.mul->data & 15) == 0 && (w->nb[1] % 4) == 0 &&
        ((uintptr_t) w->data & 3) == 0 && (!m.post || (((uintptr_t) pa.bo & 15) == 0 && (pa.sbo1 % 4) == 0 && ((uintptr_t) pa.out_res & 15) == 0))) {
        const size_t smem4 = (size_t) nt * hc * n_embd * sizeof(half) + 4 * 8 * sizeof(float);
        auto launch4 = [&](auto fn) {
            fn<<<(R + 3) / 4, 128, smem4, ctx.stream()>>>(
                xin, (const float *) m.mul->src[1]->data, (const char *) w->data,
                (float *) m.mul->data, (float *) m.scale->data, (float *) m.silu->data,
                R, n_lo, w->nb[1], eps, scale, pa);
        };
        if (m.post) {
            if (nt == 1) { launch4(occamy_hcfront_kernel4<1, true>); } else { launch4(occamy_hcfront_kernel4<2, true>); }
        } else {
            if (nt == 1) { launch4(occamy_hcfront_kernel4<1, false>); } else { launch4(occamy_hcfront_kernel4<2, false>); }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if ((nt > 2 || (!v1 && kver == 3)) && n_embd == 2048 && hc == 4 && R <= HCF3_RMAX && nt <= 4 && ((uintptr_t) xin & 15) == 0 &&
        (!m.post || (((uintptr_t) m.post->src[0]->data & 15) == 0 && (m.post->src[0]->nb[1] % 16) == 0))) {
        float *& pd = partials_dev[ctx.device];
        if (pd == nullptr) { CUDA_CHECK(cudaMalloc((void **) &pd, (size_t) HCF3_NB * 4 * HCF3_RMAX * sizeof(float))); }
        auto launch3 = [&](auto fn) {
            fn<<<HCF3_NB, 256, 0, ctx.stream()>>>(
                xin, (const float *) m.mul->src[1]->data, (const char *) w->data,
                (float *) m.mul->data, (float *) m.scale->data, (float *) m.silu->data, pd,
                R, n_lo, w->nb[1], eps, scale, pa);
        };
        if (m.post) {
            switch (nt) { case 1: launch3(occamy_hcfront_kernel3<1, true>); break; case 2: launch3(occamy_hcfront_kernel3<2, true>); break;
                          case 3: launch3(occamy_hcfront_kernel3<3, true>); break; default: launch3(occamy_hcfront_kernel3<4, true>); break; }
        } else {
            switch (nt) { case 1: launch3(occamy_hcfront_kernel3<1, false>); break; case 2: launch3(occamy_hcfront_kernel3<2, false>); break;
                          case 3: launch3(occamy_hcfront_kernel3<3, false>); break; default: launch3(occamy_hcfront_kernel3<4, false>); break; }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto a16 = [](const void * ptr) { return ((uintptr_t) ptr & 15) == 0; };
    bool al = a16(xin) && a16(m.mul->src[1]->data) && a16(m.mul->data);
    if (m.post) { al = al && a16(pa.bo) && (pa.sbo1 % 4) == 0 && a16(pa.out_res); }
    if (!v1 && al && n_embd == 2048 && hc == 4) {
        const dim3 block2(256, 1, 1);
        const dim3 grid2((R + 8 * rpw - 1) / (8 * rpw), 1, 1);
        const size_t smem2 = (size_t) nt * hc * n_embd * sizeof(half) + 8 * 8 * sizeof(float);
        auto launch2 = [&](auto fn) {
            fn<<<grid2, block2, smem2, ctx.stream()>>>(
                xin, (const float *) m.mul->src[1]->data, (const char *) w->data,
                (float *) m.mul->data, (float *) m.scale->data, (float *) m.silu->data,
                R, n_lo, w->nb[1], eps, scale, pa);
        };
        if (m.post) {
            if (nt == 1) { launch2(occamy_hcfront_kernel2<1, 4, 2048, true>); } else { launch2(occamy_hcfront_kernel2<2, 4, 2048, true>); }
        } else {
            if (nt == 1) { launch2(occamy_hcfront_kernel2<1, 4, 2048, false>); } else { launch2(occamy_hcfront_kernel2<2, 4, 2048, false>); }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (m.post) {
        if (nt == 1) { launch(occamy_hcfront_kernel<1, true>); } else { launch(occamy_hcfront_kernel<2, true>); }
    } else {
        if (nt == 1) { launch(occamy_hcfront_kernel<1, false>); } else { launch(occamy_hcfront_kernel<2, false>); }
    }
    CUDA_CHECK(cudaGetLastError());
}
