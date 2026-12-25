# Adding a model

How to bring another model to m40forge, from "does it run at all" to "every window fused and measured". The same steps
took Qwen4-35B-A3B from 42 to 57 tok/s on one M40. Do them in order; each step has a check before the next.

## 0. Is it a candidate?

The kernels pay off for **MoE models with few active parameters** that fit 24 GB (or 24 + 11 GB) in Q4_0: decode is
bandwidth-bound, and the fused windows remove the launch overhead between the many small operations. Dense models get
little from them.

The fused kernels have their shapes as `constexpr`:

| File | Constants |
|---|---|
| `ggml/src/ggml-cuda/occamy-fused.cu` | `H = 2048, NE = 256, TOPK = 8, FF = 512, FFS = 512`, Q4_0 experts and shared expert, F32 router |
| `ggml/src/ggml-cuda/occamy-gdn.cu` | `H = 2048, NQKV = 8192, DI = 4096, NVH = 32, NKH = 16, SD = 128`, conv kernel 4, Q4_0 weights |
| `ggml/src/ggml-cuda/fattn-occamy*.cu*` | head dim 256, GQA 8 (16 Q heads / 2 KV heads), F16 KV |
| `ggml/src/ggml-cuda/mmvq.cu` (head rowpack) | `2048 x 248320`, Q4_0 |
| `ggml/src/ggml-cuda/occamy-hcfront.cu` | `n_embd 2048`, 4 hyper-connection streams |

A model with exactly these shapes (another `qwen35moe` checkpoint, a different quantization source) needs
only a profile or nothing at all: run `forge/scripts/check-model.py qwen35moe your.gguf`. A model with other shapes
needs the kernels to take the shapes as template parameters first (see [ROADMAP.md](ROADMAP.md)); the steps below still
apply.

## 1. Run it stock and read the graph

```bash
forge/scripts/build.sh
build-fat/bin/llama-server -m model.gguf -ngl 999 -fa on -c 8192 -lv 4        # stock: no GGML_CUDA_OCCAMY_* set
```

- Get a coherent answer and a baseline: `python3 -I forge/bench/bench.py --url http://127.0.0.1:8080`.
- Read the model's graph builder `src/models/<arch>.cpp`: which ops form one MoE block, one recurrent/attention layer,
  what sits between them (norms, residual adds, gates, mixers).
- Profile where the time goes: `GGML_CUDA_OP_PROF=1` (eager graphs only, so `GGML_CUDA_DISABLE_GRAPHS=1`) with
  `--spec-type none` prints the time per op. The biggest unfused block is the first target (for Qwen4 that was the MoE, about 8 ms per token).

## 2. Try the existing windows

Start with a profile copied from the closest model (`cp forge/models/qwen35moe.env forge/models/<arch>.env`, set
`FORGE_ARCH`) and run through `serve.sh`. Then look at the log:

- `occamy-profile: device N: <path> engaged`: that window fused at least once on that card.
- `<tag>: window rejected: <why> (device N)`: a real MoE/GDN block that did not fuse, with the reason
  (`unexpected mul_mat`, `experts not Q4_0`, `n_rs != n_seqs ...`, `leaf input not in this device's plain CUDA buffer`).
- `GGML_CUDA_OCCAMY_DEBUG=1` (slow) prints every decision, also for windows that are not MoE/GDN blocks.

Many rejections are weight types: requantize so the fused paths get Q4_0 where they need it and keep the rest
(`FORGE_QUANT_*` in the profile, `forge/scripts/quantize.sh`). Some are graph differences: a mixer instead of a residual
add, a sigmoid instead of SiLU gate, merged projections. Those need a matcher change.

## 3. Write or extend a matcher

The matchers are plain host code that walks `cgraph->nodes` from a start node:

- `ggml_cuda_occamy_moe_match_window()` in `occamy-fused.cu`
- `ggml_cuda_occamy_gdn_match_window()` in `occamy-gdn.cu`
- `ggml_cuda_occamy_hcfront_match_window()` / `_match_bridge()` in `occamy-hcfront.cu` (a small one to read first)

A matcher must check, and reject if any fails: the exact op sequence and counts within a bounded window; shapes and
types of every weight; that inputs are contiguous and live in this device's plain CUDA buffer (with two cards a window
must not span devices); that no node outside the window reads an intermediate the kernel will not write; that output
buffers do not overlap inputs other blocks still read. On rejection call `ggml_cuda_occamy_log_reject(tag, device, why)`
so it shows once per device; on success `ggml_cuda_occamy_log_engaged("...", device)`.

How Qwen4 did it: the MoE window starts at the router `MUL_MAT` (its input is the hyper-connection output, not a norm)
and ends at the `ADD` of routed sum and shared expert (no residual). The existing `moe_v3` kernel got a template
parameter `HC` for that boundary instead of a copy of the kernel, so `HC = 0` still compiles to the upstream SASS.

## 4. Kernel and gate

- Prefer a template parameter on an existing kernel over a new kernel. Keep the per-row arithmetic identical to a
  reference you can compare bitwise (the single-row kernel, a chain of single-token launches).
- Every new path gets an opt-in switch (`GGML_CUDA_OCCAMY_<NAME>=1`) and, if it needs hardware properties (grid
  barriers need co-residency, XMAD needs sm_52 SASS), a feature bit in `occamy-profile.cuh` with a default per device
  class. Derive grids from the profile (`nsm`, blocks/SM from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`), never
  from constants.
- Check registers and spills for both archs in `build-fat/m40-check/occamy-kernels.txt` after the build.

## 5. A check mode

Add `GGML_CUDA_OCCAMY_<NAME>_CHECK=N` like `MOE_Q4_CHECK` or `GDN_T4_CHECK`: for the first N windows run the fused kernel
into a scratch buffer, the reference kernel if there is one (bitwise comparison), then let the stock nodes write the real
output (the model continues on stock values, so a broken kernel cannot derail the run) and, where cheap, an FP64 host
reference. Print one line per row and a summary at exit. Check modes synchronize, so they need
`GGML_CUDA_DISABLE_GRAPHS=1`.

## 6. Profile

`forge/models/<arch>.env`, plain `KEY=VALUE`:

| Key | Content |
|---|---|
| `FORGE_ARCH`, `FORGE_TITLE` | `general.architecture` of the GGUF, a display name |
| `FORGE_QUANT_TYPE`, `FORGE_QUANT_FLAGS`, `FORGE_QUANT_TENSOR_TYPES` | llama-quantize type, flags and `pattern=type` rules |
| `FORGE_CHECK_KV`, `FORGE_CHECK_VOCAB`, `FORGE_CHECK_TYPES` | what `check-model.py` verifies: `<arch>.<key>=<value>`, vocab size, `tensor-regex=TYPE` |
| `FORGE_CTX`, `FORGE_SLOTS`, `FORGE_MTP`, `FORGE_ARGS`, `FORGE_MTP_ARGS` | launch defaults |
| `FORGE_SPLIT`, `FORGE_MIN_FREE_MIB_GTX1080TI` | two-card layer shares, free-memory threshold for `--gpus auto` |
| `FORGE_DRAFT_VOCAB_NAME`, `FORGE_MODEL_PATH_ALIAS` | optional, see the existing profiles |
| `GGML_*`, `LLAMA_*` | the switches, exported to llama-server unless set by the caller |

A new card type is a `forge/gpus/<card>.env` with `FORGE_GPU_MATCH` (regex on the `nvidia-smi` name) and any switch it
needs; `serve.sh` currently knows the roles "M40" and "GTX 1080 Ti", so a third card type also needs a few lines there.

`python3 forge/tests/test_forge.py` loads every profile without a GPU. With `FORGE_TEST_BIN=build-fat/bin` it also checks
that llama-server accepts the launch flags.

## 7. Validate

Follow [VALIDATION.md](VALIDATION.md): the SASS of existing kernels unchanged (`scripts/m40/sass-diff.py` with a filter),
the check modes clean, greedy tokens against stock with `scripts/m40/greedy-compare.py` (divergence only late, from
rounding), KLD against the stock path with `llama-perplexity --kl-divergence-base/--kl-divergence`, `test-backend-ops`
for the ops involved, and the two-card log lines for both devices.

## 8. Measure and document

`forge/bench/bench.py` with `--runs 3` on one card and two cards, with and without MTP, greedy and chat sampling, plus
the acceptance rate. Put the numbers into [RESULTS.md](RESULTS.md) with the method, and what the model cannot do into
[LIMITS.md](LIMITS.md).
