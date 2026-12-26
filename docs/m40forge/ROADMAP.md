# Roadmap

Open work, roughly in order of value per effort. Nothing here is promised; estimates are marked as such.

## Measurements that are missing

- The tagged release build, a public GGUF, and a stock llama.cpp run with the same Q4_0 file.
- Decode speed at 8k, 16k and 32k context, with and without the approximate attention
  ([LIMITS.md](LIMITS.md#other-limits)), and its effect on answers.
- Perplexity or KLD of the Q4_0 recipe and of the kernels ([VALIDATION.md](VALIDATION.md)).
- Qwen4 with an external MTP draft model.

## Correctness and tooling

- **Fused-MoE case in `test-backend-ops`** (1 and 2 rows, shared expert Q4_0 and Q8_0, HC and non-HC), so the MoE
  kernels are covered by the op tests and not only by the in-model check modes.
- **Drop the model path guard of `LLAMA_MTP_LAST_QUERY`** (`common/speculative.cpp` compares the model path with one
  hard-coded string). Replace it with a capability check or an explicit opt-in, then remove `FORGE_MODEL_PATH_ALIAS`.
- **Release builds**: a container build (CUDA 12.x, `52-real;61-real`) with SASS checksums, release archives per model
  family, `forge/scripts/build.sh` inside CI for both archs.
- **A third card role in `serve.sh`**: today it knows "M40" and "GTX 1080 Ti"; generalise to an ordered list of GPU
  profiles (for example two M40s, or M40 + P40).

## Speed

- **GDN T4 reads its weights once per window** instead of once per token pair: estimated 2.7x -> about 1.4x for a
  4-token verify, worth a few tok/s on Qwen4 code with 2-3 drafts.
- **Sampling on the GPU**: penalties, top-k and the candidate collection on the device, read back only the candidates.
  Would close most of the gap between chat sampling and greedy (97 vs. 103 on the M40).
- **Split by measured time per layer**, not by memory share; let `serve.sh` pick the split from a short calibration
  run.
- **Prefill on sm_61**: compact expert tiles and routing helpers (`mmq_compact`, `route8`) for `dp4a`; `dp4a` variants
  of the INT8 GDN verify (`gdn_q8`, today Maxwell-only).
- **Hyper-connection weights in Q4_0** (Qwen4), behind a KLD gate: saves about 180 MB per token of reads (estimate).
- **Better MTP acceptance**: a retrained draft head, a draft vocabulary that covers German and other languages better.

## Models and cards

- **Shapes as template parameters** (`ModelProfile`): hidden size, expert count, top-k, expert FF, GDN dimensions, head
  dimension and vocab as compile-time parameters instead of literals in `occamy-fused.cu`, `occamy-gdn.cu`,
  `fattn-occamy*.cu`, `mmvq.cu`. Then other MoE models with GDN or plain attention can reuse the kernels with a profile.
- **More cards**: Quadro M6000 (same paths as the M40, profile only), Tesla P40 and TITAN X/Xp (sm_61, like the 1080 Ti),
  two M40s.
- **Rebase onto a current llama.cpp**: the fork sits on llama.cpp b11552 plus upstream backports; moving the kernels
  to a current base would make new model architectures available.

## Hardware notes (outside the code)

- The GTX 1080 Ti on a PCIe 2.0 x1 slot instead of the 1.0 riser would halve the prefill transfer time of Qwen4
  (64 MB per 2048-token ubatch).
