# How it works

m40forge = llama.cpp + the llamaxwell-35 Maxwell kernels (upstream, unchanged on the M40) + four things this fork adds:
a per-device GPU profile that lets the kernels run on Pascal, a two-card layer split over a slow link, exact sampling,
and the kernels Qwen4-35B-A3B needed. This page explains each piece. Which code is whose: [KERNELS.md](KERNELS.md).

- [The starting point: fused windows on Maxwell](#the-starting-point-fused-windows-on-maxwell)
- [GpuProfile: from "cc == 520" to feature bits](#gpuprofile-from-cc--520-to-feature-bits)
- [Two cards over a PCIe x1 riser](#two-cards-over-a-pcie-x1-riser)
- [Exact sampling](#exact-sampling)
- [MTP and the reduced draft vocabulary](#mtp-and-the-reduced-draft-vocabulary)
- [Qwen4: what was missing and what was added](#qwen4-what-was-missing-and-what-was-added)
- [Profiles and scripts](#profiles-and-scripts)

## The starting point: fused windows on Maxwell

A 35B-A3B MoE model reads about 2 GB of weights per generated token. On a Tesla M40 (288 GB/s nominal) that would allow
more than 100 tok/s in theory, but unmodified llama.cpp gets 62 with a Q4_0 file: a token runs through
hundreds of small kernels, each paying a launch cost and leaving the memory bus idle in between, and Maxwell has no
`dp4a` for the int8 dot products that the quantized kernels are built on.

The upstream llamaxwell-35 kernels, written by average-user-887 for the Quadro M6000 (the same GM200 chip as the M40),
solve that for `qwen35moe` with **fused windows**:

- A matcher walks the ggml compute graph and looks for a known sequence of nodes, for example a whole MoE block
  (`RMS_NORM`, router `MUL_MAT`, `SOFT_MAX`, `TOP_K`, gate/up/down `MUL_MAT_ID`, the sigmoid-gated shared expert, the
  residual `ADD`), with exactly the expected shapes and weight types.
- If it matches, one persistent kernel (`moe_v3`, `gdn_fused`, ...) computes the whole window: activations stay in FP32
  registers and shared memory, blocks synchronize with a grid barrier, weights stream through once.
- If anything differs, the window is rejected and the stock nodes run: for these MoE and GDN windows, a model that does not
  fit gets slower, not wrong. (One upstream kernel is different: an approximate
  decode attention for `qwen35moe` above 8k context. The profile keeps it off, see [LIMITS.md](LIMITS.md#other-limits).)
- Around that: int8 dot products emulated with 16-bit `XMAD` instructions (`sm52-xmad.cuh`), a Maxwell decode
  FlashAttention and a GEMM prefill attention, a row-packed vocabulary head, MTP (one draft token per step) with fused
  2-row verify kernels, a 16-byte argmax readback instead of copying 248,320 logits, and CUDA graphs.

On the M40 that reaches about 105 tok/s greedy for a Q4_0 Qwen3.6-35B-A3B-class model. All of this is upstream work;
m40forge keeps it bit for bit on the M40.

## GpuProfile: from "cc == 520" to feature bits

The upstream kernels were written for one card, and the code said so: `cc == 520`, `sm == 24`, grids of
`dim3(24, 2)` or 72 blocks, occupancy computed once for the first device. On a GTX 1080 Ti (28 SMs, sm_61) those
paths were either off or wrong.

m40forge replaces every such gate with a question to a per-device profile (`ggml/src/ggml-cuda/occamy-profile.cu`):

- **Facts per device**: compute capability, the SASS that actually runs, SMs, registers and shared memory per SM, L2,
  `dp4a`. Grids are derived from them (`q2_cohort_x = SMs`, `grid = blocks/SM x SMs`).
- **A feature mask per device**, 20 bits (`moe`, `gdn`, `fa`, `q2_cohort`, `xmad_mmvq`, ..., `hc_up`, `moe_q4`).
  The M40/M6000 (cc 520) gets all of them, so grids, kernels and admission results there are exactly the upstream ones.
  Non-Maxwell devices get none by default; `GGML_CUDA_OCCAMY_PASCAL=1` releases the arch-neutral ones. Paths that only
  make sense on Maxwell stay off on Pascal (`xmad_mmvq`: the 1080 Ti uses its native `dp4a` instead of the XMAD
  emulation; `xmad_mmq`: those tiles only exist in sm_52 SASS).
- **Per-device state** where upstream had process-wide statics (the FA split count and occupancy were computed for the
  first card and then used on the second).
- **Visibility**: a window that is a real MoE/GDN block but cannot be fused is logged once per device with the reason,
  and every fused path logs `occamy-profile: device N: <path> engaged` once. On two cards that is the only cheap way to
  see that both cards run the fast paths.

The build (`scripts/m40/build-fat.sh`) compiles `52-real;61-real`: each card gets its own SASS, no PTX JIT, and the
sm_52 SASS of the upstream kernels is unchanged (checked with `scripts/m40/sass-diff.py`). It also sets
`GGML_SCHED_MAX_COPIES=1`, because pipeline-parallel input copies change the graph inputs every step and keep CUDA graphs
from replaying on the second card.

## Two cards over a PCIe x1 riser

llama.cpp's layer split (`-sm layer -ts A,B`) puts whole layers on each card, so every fused window stays on one
device, which is what the matchers require. The question is what crosses the link per token: only the hidden state
between the last layer of card 0 and the first layer of card 1.

| Model | Crosses per token | At ~250 MB/s (PCIe 1.0 x1) |
|---|---|---|
| qwen35moe | 2048 x FP32 = 8 KB | ~0.03 ms |
| qwen4exp | 4 streams x 2048 x FP32 = 32 KB | ~0.13 ms |

That is why a GTX 1080 Ti on a mining-style x1 riser is enough for decode. Prefill is different: a 2048-token ubatch
sends 16 MB (qwen35moe) or 64 MB (qwen4exp, about 0.26 s) across, which is one reason Qwen4 prefill gains less from the
second card (353 -> up to 390 tok/s).

Order and shares:

- **GTX 1080 Ti first (CUDA0), M40 last (CUDA1).** The last device gets the MTP layer, the output head and the logits.
  The row-packed head kernel and the compact readback are fastest on the M40 path; the reverse order was measured
  slower (Qwen4 code: 58 instead of 73 tok/s).
- **Shares 35/65 (qwen35moe) and 40/60 (qwen4exp)**, chosen by measurement and by what fits in 11 GB next to the
  compute buffers. `serve.sh --gpus auto` falls back to the M40 alone if the 1080 Ti has too little free memory.
- **What it buys**: time per token is roughly the sum over cards of (bytes on that card / bandwidth of that card) plus
  fixed costs. Moving 35-40 % of the bytes to a card with about 1.5x the bandwidth saves 10-20 % of the bandwidth time;
  the fixed costs (kernel launches, the MTP draft step, the head) stay. Measured: +6 % greedy for qwen35moe, +11 %
  (German prose) to +14 % (code) for Qwen4. Prefill gains more for qwen35moe (+21 %): the 1080 Ti does int8 matrix products
  natively with `dp4a`.

## Exact sampling

Upstream's compact readback returns 16 bytes (the argmax) instead of the full logits, but only for greedy decoding
without penalties. Chat front ends send temperature, top_k, top_p and a presence penalty, and then each verify step
copied the full logits back and ran llama.cpp's CPU sampler over all 248,320 entries: one hash lookup per token in the
penalties sampler (about 3 ms per row), then a partial sort for top-k. With two rows per MTP step that added several
milliseconds to every step: 106 tok/s greedy became 73 with chat sampling.

m40forge (`common/sampling.cpp`, `src/llama-sampler.cpp`):

1. If every sampler in front of the first top-k only **lowers** logits (repetition penalty >= 1, frequency/presence
   penalty >= 0, logit bias <= 0) or does nothing, the final top-k set must come from the top_k + P largest raw logits,
   where P is the number of tokens the penalties or biases can touch (penalty window + bias entries). Collect those
   candidates in one pass and run the sampler chain on them.
2. Check every row: the k kept logits must be strictly ordered and above every dropped logit, else run the full path.
   The array after top-k is then bit-identical to the full path, so top-p, min-p, temperature and the random draw see
   the same input and pick the same token.
3. The penalties sampler touches only the penalized tokens when the candidate array still maps index to token id.

CPU cost per row (248,320 vocab, top_k 20, presence 1, window 64): 3.10 ms before, 0.17 ms with the candidate path.
`tests/test-sampling-candidates.cpp` runs random logits, ties, penalty histories, biases and sampler orders through
MTP-like verify rounds and requires bitwise equal tokens and candidate arrays; end to end, a fixed seed gives identical
text. `LLAMA_COMPACT_PENALTIES=0` restores the old code. Result: 73 -> 97 tok/s with chat sampling on the M40.

Two things to know. The gain is about the penalty: without one, upstream already reaches 95-98 (m40forge 99-101). And most
of the speed is also there without new code: `--samplers` with top_k before the penalties brings upstream to about 95. But
then the penalties can no longer push a token out of the top k and let another one in, so the result differs. m40forge keeps
llama.cpp's default order and gets the same tokens as the full path. With a grammar (JSON schema, tool calls) or a reasoning
budget the full path runs.

## MTP and the reduced draft vocabulary

Both models carry one multi-token-prediction layer (`blk.40`). Each step it drafts one token; the target model then
verifies two tokens in one pass and keeps the draft if it agrees. A step costs more than a plain decode step, so MTP
pays only when the acceptance is high: for Qwen4 about 90 % on code and JSON, 59 % on German prose.

The draft head multiplies with the full 248,320 x 2048 output matrix on every draft (about 1.3 ms on the M40).
`LLAMA_MTP_DRAFT_VOCAB=<file>` (idea from Scream-P100, see NOTICE) copies the rows of a token list into a smaller head at
load time and lets the draft step use it. The target model still decides every token with the full head; the short
list only affects the draft hit rate, when the right token is not on it. In our runs 0 of 5,743 drafts fell off the list. The pick maps back to real token
ids on every path (compact readback, backend top-k, CPU sampler). `scripts/qwen4/draft_vocab.py` builds the list from
the model's own tokenizer: Latin-script tokens (with accents, umlauts, sharp s), digits, ASCII and code punctuation,
typographic punctuation, white space, all control and byte tokens. `LLAMA_MTP_DRAFT_VOCAB_MODE=shadow` keeps the full
head and counts how many drafts would have fallen off the list.

## Qwen4: what was missing and what was added

Qwen4-35B-A3B has the same MoE and Gated DeltaNet shapes as Qwen3.6, plus a 4-stream hyper-connection residual
(small mixer modules before and after every block, 81 in total) and a per-layer engram table (11.5 GB, kept in host
memory). The upstream author ported it on the `qwen4-perf-rc-20261211` branch: graph support, a fused GDN window for
Qwen4 (`GDN_Q4`), an `hc_*_up` fusion, the quantization recipe. That branch was cut before the R3 release, and with MTP
the decode step barely used the fused kernels: every verify step has two tokens, and the Qwen4 matchers only took one.
Upstream: 42 tok/s on one M40.

m40forge added, all opt-in through switches (set in `forge/models/qwen4exp.env`):

| Piece | What it does |
|---|---|
| R3 merge | the R3 kernels (2-row verify paths, compact readback, FA2/MROW) and the Pascal port merged into the Qwen4 tree; the R3 kernels compile to the same SASS as before |
| GDN T2 for Qwen4 (`gdn_fused2<1,1>`) | the MTP verify (one sequence, two tokens) of every GDN layer as one launch |
| GDN T4 (`gdn_fusedT<3|4>`) | the same for 3 and 4 tokens; per token the arithmetic of the single-token kernel, run as a chain, so bitwise equal to it |
| Qwen4 MoE window (`GGML_CUDA_OCCAMY_MOE_Q4`) | router `MUL_MAT` on the hyper-connection output through the routed sum and the sigmoid-gated shared expert to the `ffn_out` `ADD`; 1 token via `moe_v3<HC>`, 2 tokens via the R3 two-row kernels with an HC template parameter |
| `moe_qn<HC, R>` | 3-4 verify rows in one persistent launch; every expert of the union of the R top-8 sets is read once |
| HC_FRONT (`occamy-hcfront.cu`) | `RMS_NORM -> MUL -> MUL_MAT(Q8_0 hc_*_down) -> SCALE -> SILU` of a mixer as one kernel; v3 is a split-K kernel with a fixed-order final reduction (deterministic), used for 3-4 tokens |
| HC_UP v2/v3 | the `hc_*_up` fusion with all row chunks in flight, up to 4 tokens |
| Read-only cache loads | the HC kernels load Q8_0 weights with `__ldg`: Maxwell does not cache plain global loads in L1 |

Result on the same M40: 57.3 tok/s German prose (+36 %), 66 code; with the GTX 1080 Ti 63.5 / 75.4. Why it stops
there: [LIMITS.md](LIMITS.md).

## Profiles and scripts

Everything model- or card-specific lives in plain `KEY=VALUE` files, so the scripts are the same for every model:

- `forge/models/<arch>.env`: quantization recipe, the shapes and tensor types the kernels expect, launch flags, MTP,
  two-card split, the kernel switches.
- `forge/gpus/<card>.env`: how to find the card, its role, its feature mask, the switches it needs.
- `forge/scripts/serve.sh MODEL --model PATH [--gpus auto|m40|m40+1080ti]` loads one model profile and the GPU
  profiles, finds the cards with `nvidia-smi`, orders them, and starts llama-server. A switch already set in the
  environment wins over the profile, which makes A/B runs one variable away. `--dry-run` shows what it would do.
- `forge/scripts/check-model.py` reads a GGUF header and reports what does not match the profile;
  `forge/scripts/quantize.sh` applies the recipe; `forge/bench/bench.py` measures; `forge/integration/ollama/` puts it
  behind Ollama.
