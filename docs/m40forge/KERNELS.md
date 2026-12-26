# Kernels and switches

Who wrote what. **Upstream** = average-user-887/llamaxwell-35 (branches `main` at `14040bb`, which is R3 v5 plus 12
later commits, and `qwen4-perf-rc-20261211`), on top of ggml-org/llama.cpp. **m40forge** = this fork. Every m40forge
kernel is opt-in through a switch; with the switches off the code paths are the upstream ones. The model profiles
(`forge/models/*.env`) list the switches each model runs with.

## Upstream kernels (llamaxwell-35)

| File | Kernels / paths | Main switches |
|---|---|---|
| `occamy-fused.cu/.cuh` | fused Qwen3.5/3.6 MoE decode window: `moe_v2`, `moe_v3<L3, SH_Q8, HC>` (1 row), `moe_q2_cohorts`, `moe_q2_down4` (2-row MTP verify, token cohorts), CHECK modes | `GGML_CUDA_OCCAMY_FUSED`, `GGML_CUDA_MOE_V3`, `..._MOE_Q2_COHORTS`, `..._MOE_Q2_DOWN4`, `..._PERSIST_SCRATCH2`, `..._MOE_SH_Q8`, `..._N2SPLIT`, `GGML_CUDA_MOE_DOWNX/DOWNH/LOP3/TAILBAL`; Qwen4 HC window `..._MOE_HC` |
| `occamy-gdn.cu/.cuh` | fused Gated DeltaNet layer: `gdn_fused<...>` (norm, qkv GEMV, conv, delta rule, gate, out), `gdn_fused2<T2, G>` (2-row verify; Q8A/Q8C INT8 variants; N2GDN two sequences), REPACK layout, state direct, QK reuse, phase-C share; Qwen4 `GDN_Q4` window (`G = 1`) | `GGML_CUDA_OCCAMY_GDN`, `..._GDN_REPACK/QKREUSE/PCSHARE/PREF/STATE_DIRECT`, `..._GDN_T2`, `..._GDN_T2_Q8A/Q8C`, `..._N2GDN`, `GGML_CUDA_GDN_COLS`, `..._GDN_Q4` |
| `fattn-occamy.cu/.cuh`, `fattn-occamy-sparse.cuh`, `fattn-occamy-kvq8.cuh` | Maxwell decode FlashAttention: split-K with head-split pipe, MROW / FA2 / 2CALL multi-row verify, sparse decode from 8192 keys (an **approximation**: the last ~4096 keys plus 16 blocks of 256; Q2/R2 stride, top-16 selector), q8_0-K variant | `GGML_CUDA_OCCAMY_FA`, `..._FA_PIPE`, `..._FA_ADDR`, `..._FA_MROW`, `..._FA2_NU`, `..._FA_SPARSE(_R2)`, `..._FA_Q2_R2_*`, `..._KVQ8` |
| `fattn-maxwell-gemm.cuh` | GEMM-based prefill attention (cuBLAS SGEMM), fused variant, Qwen4 `n_kv_max` sparse hint | `GGML_CUDA_FA_MAXWELL_GEMM(_FUSED)`, `..._GEMM_SPARSE` |
| `mmvq.cu`, `sm52-xmad.cuh` | XMAD emulation of int8 dot products for Q4_0 matvec; row-packed vocabulary head (248,320 x 2048) | `GGML_CUDA_MMVQ_SM52`, `GGML_CUDA_HEAD_ROWPACK_SM52`, `..._HEAD_ROWPACK_N1_XMAD_SM52` |
| `mmq.cu/.cuh`, `mmid.cu` | XMAD MMQ tiles, compact expert tiles and tails for prefill, top-8 routing helper | `GGML_CUDA_MMQ_XMAD_SM52`, `..._MMQ_COMPACT_SM52`, `..._MMQ_TAIL_SM52`, `..._MMQ_TAIL_J48_SM52`, `..._MMQ_ROUTE8_SM52`, `GGML_CUDA_MOE_KQ_BLAS_SM52` |
| `compact-cuda.cu` | 16-byte argmax readback for greedy MTP | `LLAMA_OCCAMY_COMPACT_READBACK`, `LLAMA_OCCAMY_COMPACT_DRAFT` |
| `occamy-hcup.cu/.cuh` | Qwen4: `hc_*_up` Q8_0 matvec folded into the gated `DSV4_HC_PRE` | `GGML_CUDA_OCCAMY_HC_UP_FUSE` |
| `ggml-cuda.cu`, `cpy.cu`, `norm.cu`, others | CUDA graphs on Maxwell, gate copy and Q8X2, Q8 reuse, norm-to-Q8, small-op fusion, host-gap trimming, GET_ROWS small rows | `GGML_CUDA_MAXWELL_GRAPHS`, `GGML_CUDA_GATE_COPY`, `GGML_CUDA_GATE_Q8X2`, `GGML_CUDA_Q8_REUSE`, `GGML_CUDA_NORM_Q8`, `GGML_CUDA_CONCAT_T`, `..._SMALLFUSE`, `..._HOSTGAP`, `GGML_CUDA_GETROWS_SMALL` |
| `common/speculative.cpp`, `tools/server`, `src/` | MTP1 runtime (merge re-eval, cache-only and last-query draft graphs, sub-batching), Qwen4 model port (`qwen4exp`, from upstream llama.cpp PR 33626), dense KQ mask, KV tail trim, QSA top-k mask, engram host gather | `LLAMA_MTP_*`, `LLAMA_SPEC_RS_SAMPLER_SNAPSHOT_ELIDE`, `LLAMA_DENSE_KQ_MASK`, `LLAMA_KV_TAIL_TRIM`, `LLAMA_QSA_TOP_K_MASK`, `LLAMA_ENGRAM_HOST_GATHER` |

Upstream documentation of these switches: [docs/DEPLOY.md](../DEPLOY.md) (R3 v5), [docs/qwen4/README.md](../qwen4/README.md),
[docs/qwen4/KERNEL-FIT.md](../qwen4/KERNEL-FIT.md), and the comments in the kernel files.

## m40forge additions

| File | Addition | Switch |
|---|---|---|
| `occamy-profile.cu/.cuh` (new) | GpuProfile: per-device hardware facts and 20 feature bits; replaces every `cc == 520` / `sm == 24` / fixed-grid gate; logs blocked requests, rejected windows and engaged paths once per device | `GGML_CUDA_OCCAMY_PASCAL`, `GGML_CUDA_OCCAMY_DEV<n>_FEATURES`, `GGML_CUDA_OCCAMY_DEV<n>_Q2X`, `GGML_CUDA_OCCAMY_LOG_REJECT` |
| `fattn-occamy.cu`, `fattn-occamy-sparse.cuh` | FA launch state (occupancy, split count, PIPE/ADDR admission) per device instead of per process | - |
| `mmvq.cu`, `mmq.cuh`, `fattn*.cu` | Maxwell-only knobs only on cc 5.x; upstream MMVQ warp table for Pascal; `dp4a` paths on sm_61 | - |
| `occamy-fused.cu` | Qwen4 MoE window (router `MUL_MAT` on `DSV4_HC_PRE` to the `ffn_out` `ADD`): 1 token `moe_v3<.., HC>`, 2 tokens `moe_q2_down4/cohorts<HC>` | `GGML_CUDA_OCCAMY_MOE_Q4`, check `..._MOE_Q4_CHECK=N` |
| `occamy-fused.cu` | `moe_qn<HC, R>`: 3-4 verify rows in one persistent launch, union of the top-8 sets read once | `GGML_CUDA_OCCAMY_MOE_Q4_R4` |
| `occamy-gdn.cu` | GDN T2 for Qwen4: `gdn_fused2<1, 1>` (MTP verify, one sequence, 2 tokens) | `GGML_CUDA_OCCAMY_GDN_T2` + `GDN_Q4`; `GGML_CUDA_OCCAMY_GDN_Q4_T2=0` opts out |
| `occamy-gdn.cu` | GDN T4: `gdn_fusedT<3|4>` (3-4 verify tokens) | `GGML_CUDA_OCCAMY_GDN_T4`, check `..._GDN_T4_CHECK=N` |
| `occamy-hcfront.cu/.cuh` (new) | HC mixer front `RMS_NORM -> MUL -> MUL_MAT(Q8_0) -> SCALE -> SILU` as one kernel; v2 (float4, 8 chunks in flight), v3 (split-K, deterministic, 1-4 tokens), v4 (65 blocks x 4 warps, aligned 32-bit loads); bridge mode folds the previous `SIGMOID -> SCALE -> DSV4_HC_POST` | `GGML_CUDA_OCCAMY_HC_FRONT=1|2`, `..._HC_FRONT_KERNEL=2|3|4`, `..._HC_FRONT_V1`, `..._HC_FRONT_STATS`, `..._HC_FRONT_WARPS`, `..._HC_FRONT_RPW` |
| `occamy-hcup.cu` | HC_UP v2 (K 256, 4 streams, up to 2 tokens) and v3 (hc 4, all row chunks in flight, up to 4 tokens); `__ldg` weight loads | `GGML_CUDA_OCCAMY_HC_UP_V2`, `GGML_CUDA_OCCAMY_HC_UP_V3` |
| `compact-cuda.cu`, `src/llama-model.cpp`, `src/llama-context.cpp`, `src/llama-graph.cpp`, `src/models/qwen4exp.cpp` | reduced MTP draft head: rows of a token list copied into `output_dv`, draft graph uses it, picks mapped back to ids (`ggml_backend_cuda_occamy_compact_map_v1`, backend top-k, CPU sampler) | `LLAMA_MTP_DRAFT_VOCAB=<file>`, `LLAMA_MTP_DRAFT_VOCAB_MODE=shadow` |
| `src/llama-context.cpp` | compact argmax readback admitted for `qwen4exp` (was `qwen35moe` only) | `LLAMA_OCCAMY_COMPACT_READBACK/DRAFT` |
| `fattn-occamy-sparse.cuh` | the approximate sparse FA stays off nodes that carry an `n_kv_max` hint (Qwen4 QSA) | - |
| `common/sampling.cpp`, `src/llama-sampler.cpp` | exact top-k candidate path and O(P) penalties | on by default; `LLAMA_COMPACT_PENALTIES=0` restores the old code |
| `tests/test-sampling-candidates.cpp` | bitwise test of the candidate path against the full path | - |
| `tests/test-backend-ops.cpp` | the test cases of both upstream branches merged | - |
| `scripts/m40/` | fat build, SASS diff, greedy/log-prob comparison, shortened test model | - |
| `scripts/qwen4/draft_vocab.py` | token list for the reduced draft head from the GGUF tokenizer | - |
| `forge/` | profiles, serve/build/quantize/check scripts, benchmark client, Ollama wrapper | - |

## Debug and check switches

| Switch | Effect |
|---|---|
| `GGML_CUDA_OCCAMY_DEBUG` | upstream: every window decision, fire counts; slows decode. Any value enables it (even `0`): unset it. `serve.sh` unsets it unless `FORGE_KEEP_DEBUG=1`. |
| `GGML_CUDA_OCCAMY_LOG_REJECT=0` | m40forge: silences the once-per-device rejection and engagement lines |
| `GGML_CUDA_OCCAMY_CHECK=N`, `..._GDN_CHECK=N`, `GGML_CUDA_MOE_V3_CHECK=N`, `..._FA=2`, `..._FA_MROW=2`, `..._FA_SPARSE=2`, `GGML_CUDA_GATE_COPY_CHECK=N`, `GGML_CUDA_FA_GEMM_CHECK=N` | upstream check modes, see [VALIDATION.md](VALIDATION.md) |
| `GGML_CUDA_OCCAMY_MOE_Q4_CHECK=N`, `GGML_CUDA_OCCAMY_GDN_T4_CHECK=N` | m40forge check modes (need `GGML_CUDA_DISABLE_GRAPHS=1`) |
| `GGML_CUDA_OP_PROF` | upstream per-op profiler |

## Feature bits (GpuProfile)

| Bit | Name | Gates | M40 | GTX 1080 Ti + `PASCAL=1` |
|---|---|---|---|---|
| 0 | `moe` | fused MoE windows | on | on |
| 1 | `gdn` | fused GDN windows | on | on |
| 2 | `fa` | occamy decode FA | on | on |
| 3 | `q2_cohort` | two-row MoE cohorts | on | on |
| 4 | `gdn_q8` | INT8 GDN verify (XMAD) | on | off |
| 5 | `state_direct` | two-sequence GDN state | on | off |
| 6 | `fa_sparse` | sparse decode FA | on | on |
| 7 | `fa_gemm` | GEMM prefill FA | on | on |
| 8 | `compact` | compact argmax readback | on | on |
| 9 | `head_rowpack` | row-packed head | on | on |
| 10 | `xmad_mmvq` | XMAD matvec | on | never |
| 11 | `xmad_mmq` | XMAD MMQ | on | never |
| 12 | `mmq_compact` | compact prefill tiles | on | off |
| 13 | `maxwell_fusion` | MMVQ fusion | on | off |
| 14 | `gate_copy` | gate copy | on | on |
| 15 | `gate_q8x2` | gate + Q8 for 2 rows | on | on |
| 16 | `route8` | top-8 routing (prefill) | on | off |
| 17 | `gdn_smem_prefill` | GDN prefill tiles | on | off |
| 18 | `hc_up` | Qwen4 HC_UP and HC_FRONT | on | on |
| 19 | `moe_q4` | Qwen4 MoE window (1-4 rows) | on | on |

Mask: M40 `0xfffff`, GTX 1080 Ti with `GGML_CUDA_OCCAMY_PASCAL=1` `0xcc3cf`, without it `0x00000`.
