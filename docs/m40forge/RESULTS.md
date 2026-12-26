# Results

All numbers in tokens per second, single request, measured in December 2026 on one machine. Where a row is not
m40forge, the table says what it is. Nothing here was measured on other hardware.

## Test machine

| Part | Detail |
|---|---|
| GPU 0 | NVIDIA GeForce GTX 1080 Ti 11 GB (Pascal, sm_61), on a **PCIe 1.0 x1 riser** |
| GPU 1 | NVIDIA Tesla M40 24 GB (Maxwell, sm_52), PCIe x16 slot |
| CPU / RAM | Intel Core i5-4590, 16 GB DDR3 |
| Software | NVIDIA driver 580, CUDA 12.4, gcc 13, Linux |
| Build | `forge/scripts/build.sh` (`52-real;61-real`, `GGML_SCHED_MAX_COPIES=1`). One build serves both models; which `qwen35moe` rows are older: note (2) |

## Method

- **Decode ("writing")**: the server's own `predicted_per_second` (llama-server) or `eval_count / eval_duration`
  (Ollama), up to 400 new tokens, thinking off. The prompts are one-liners (`forge/bench/bench.py`): `prose_de` asks for
  about 250 words of German prose, `code` for a Python function with docstring and error handling, `json` for a list of 8
  objects. So these are speeds at an **almost empty context. Decode at long context (8k, 16k, 32k) was not measured.**
- **Greedy**: temperature 0. **Chat sampling**: temperature 0.6, top_k 20, top_p 0.95, min_p 0, presence_penalty 1.0.
- **Prefill ("reading")**: the GPL-3 license text plus one question (about 7.66k tokens), sent once to a server that has
  not seen it. `bench.py` shuffles the words for every run, so that it can repeat the test without hitting the prompt cache.
- **MTP**: one draft token per step unless a row says otherwise. Acceptance comes from the server's `draft_n` and
  `draft_n_accepted`.
- **Which run**: the runs behind the tables are listed under [Runs behind the tables](#runs-behind-the-tables). Qwen3.6 figures are the typical value of three runs.
  Qwen4 figures are the last run of a prompt: the first one reads new rows of the engram table from the SSD and is 5-12 %
  slower. Qwen4 prefill also depends on what is in the page cache, hence "up to".
- Launch flags and kernel switches are those of `forge/models/<arch>.env`. Two cards: GTX 1080 Ti first (front layers),
  M40 last (back layers, MTP layer, head); split 35/65 for qwen35moe, 40/60 for qwen4exp.
- `python3 -I forge/bench/bench.py --url ...` runs the decode and prefill tests on your machine.
- The figures come from the development builds of 2026-12-20 and 21. The tagged v0.1.0 build has not been measured again.

## Qwen3.6-35B-A3B class (`qwen35moe`)

Measured with a private fine-tune of a community model based on Qwen3.6-35B-A3B (same architecture and tensor shapes), quantized with the m40forge
recipe: everything Q4_0 including shared expert and head (`forge/scripts/quantize.sh qwen35moe`, requantized from Q6_K).
We have not measured a public GGUF yet. MTP 1. Decode figures use the `prose_de` prompt, sent through Ollama's API.

| Setup | Weights | Greedy | Chat sampling | Prefill 7.6k |
|---|---|---:|---:|---:|
| Ollama 0.40.22, stock runner, both cards | IQ4_XS | 46 (1) | | 305 |
| llamaxwell-35 (upstream R3 kernels), M40 | Q4_0 | 106 | 73 | 540 (2) |
| **m40forge, M40** | Q4_0 | 103 | **97** | 540 |
| **m40forge, GTX 1080 Ti + M40** | Q4_0 | **110** | **106** | **655** (3) |

(1) Temperature 0, but with the presence penalty of 1.0 from the model's settings, and one draft token
(`--spec-draft-n-max 1`; Ollama's own default is 4). The same request gave 107-108 with m40forge on both cards and 98.6 on
the M40. IQ4_XS is another quantization, so this row compares setups, not only kernels. With more layers on the 1080 Ti than
Ollama chooses, the stock runner of Ollama 0.34.4 reached 48.9 decode and 382 prefill. A stock llama.cpp run with the same
Q4_0 file is missing.

(2) With m40forge's batch sizes (`-b 4096 -ub 2048`); 497 with the upstream launcher's flags.

(3) From a build that also carries the Qwen4 code, like this repository (greedy there: 110.7). The other m40forge figures in
this table are from before that merge, when prefill was 668.

What the rows show:

- **Greedy decode on the M40 alone (103-106 tok/s, run-to-run noise) is the upstream kernels' result.** m40forge runs the
  identical sm_52 code on the M40 (see [VALIDATION.md](VALIDATION.md)) and adds nothing to it.
- **Chat sampling 73 -> 97 on the same card (+33 %)** is the gain with a presence penalty, which sends all 248,320 logits
  per row through upstream's CPU sampler. Without the penalty upstream already reaches 95-98, m40forge 99-101. Putting
  top_k before the penalties (`--samplers`) also brings upstream to about 95, but then other tokens can survive; m40forge
  keeps the default order and the exact result ([HOW-IT-WORKS.md](HOW-IT-WORKS.md#exact-sampling)).
- **Second card: 103 -> 110 greedy (about +6 %, medians 103.4 and 109.9), 97 -> 106 with sampling (+9 %), 540 -> 655 prefill (+21 %)**: the GTX 1080 Ti
  takes the front 35 % of the layers with its own sm_61 build of the fused kernels.
- Against the stock Ollama row, same request: 2.3x decode and 2.1x prefill with both cards. Part of that is the
  quantization, see (1).

## Qwen4-35B-A3B (`qwen4exp`)

Q4_0 head-q40, made with the upstream author's recipe from the Q8_0 GGUF (`forge/scripts/quantize.sh qwen4exp`): Q4_0
body, engram table IQ4_NL (11.5 GB, read from an SSD on demand, `-ot per_layer_token_embd=CPU`), `hc_*` Q8_0, MTP layer
Q5_K. **All figures greedy**, MTP 1 with the reduced draft vocabulary unless noted, llama-server directly, context 32768,
F16 KV cache.

| Setup | German prose | Code | JSON | Prefill 7.6k |
|---|---:|---:|---:|---:|
| Ollama 0.40.22, stock runner, both cards, IQ4_XS, 1 draft | 39-43 | | | 208 |
| Ollama 0.40.22, stock runner, both cards, our Q4_0 files, Ollama's default options (1) | 31-33 | | | |
| llamaxwell-35 Qwen4 branch (upstream, `qwen4-perf-rc-20261211`), M40 (2) | 42 | | | 345 |
| **m40forge, M40** | **57.3** | **66.0** | **66.7** | 353 |
| **m40forge, GTX 1080 Ti + M40** | **63.5** | **75.4** | **76.4** | up to **390** (3) |
| m40forge, GTX 1080 Ti + M40, MTP layer requantized to Q4_0 | | 77 | 77 | |

(1) Ollama's default is 4 draft tokens per step, which is slower than 1 here.

(2) Built-in MTP layer, one draft, our Q4_0 files. 42.0 and 345 were measured with the upstream kernels in our first merged
build; the unmodified upstream branch gave 42.4 (weights requantized from IQ4_XS, q8_0 K cache). This is not the best the
upstream author reports: on a Quadro M6000 with an external MTP draft model they get about 50 tok/s on average and up to 72
on Python code ([docs/qwen4/README.md](../qwen4/README.md), R11). We have not tried that setup.

(3) 285-390 in the runs with MTP on. With MTP off (`--mtp 0`) prefill reached 488.

- Upstream Qwen4 branch -> m40forge on the same M40: **+36 %** (German prose). Both cards: **+51 %** over the upstream
  branch on the M40, about **1.5x** stock Ollama with one draft token (last runs, 42.9 -> 63.5; other quantization).
- With chat sampling and both cards: 55-62 on short German answers (54.9, 62.4, 56.9, 62.2), measured through Ollama at 64k
  context with a 34/66 split.
- What makes the difference: the upstream Qwen4 branch was cut before the R3 release, so with MTP every 2-token verify
  step ran on stock kernels. m40forge merged R3 into it and added a fused Qwen4 MoE window (1-4 rows), the GDN verify
  windows for 2/3/4 tokens, fused hyper-connection kernels (HC_FRONT, HC_UP v3) and the reduced MTP draft head.
- The MTP layer in Q4_0 (`quantize.sh qwen4exp ... --set 'blk\.40\.=q4_0'`) lets the fused MoE kernel run in the draft
  step too: about +2 % on code and JSON. Not the default because it changes the draft head's weights.

MTP details (two cards, greedy, last run; the row without MTP is from a slightly older build):

| Drafts per step | German | Code | JSON | Acceptance (German / code / JSON) |
|---|---:|---:|---:|---|
| 0 (no MTP) | 58.8 | 55.3 | 56.5 | - |
| 1 (default) | 63.5 | 75.4 | 76.4 | 59 % / 89 % / 91 % |
| 2 | 49.2 | 71.1 | 72.2 | 41 % / 83 % / 88 % |
| 3 | 42.3 | 68.6 | 70.1 | 32 % / 72 % / 73 % |

With this draft layer more drafts do not help: a verify step with 3-4 tokens costs 1.8-2.1x a single step here (see
[LIMITS.md](LIMITS.md)). German prose gains least because the draft head guesses it worse.

## Quality

Small tests of our own, no public benchmark. **There is no perplexity or KLD result yet.**

| Model | Test | Result |
|---|---|---|
| Qwen3.6 class | 54 tasks (tool calls, questions back, honesty, coding); the Q4_0 setups ran the set twice | IQ4_XS on stock kernels 51/54, Q4_0 on the M40 100/108, Q4_0 on two cards 99/108 |
| Qwen4 | 6 everyday tasks | 5 or 6 of 6, depending on the build |

- We read this as "no measurable loss" for Qwen3.6. For Qwen4 it is only a smoke test.
- All these prompts are short, far below 8,192 tokens. They do not cover the approximate attention that the `qwen35moe`
  profile uses above that ([LIMITS.md](LIMITS.md#other-limits)).
- The weights were converted from Q6_K (Qwen3.6 class) and Q8_0 (Qwen4), without an importance matrix.

## Runs behind the tables

tok/s, in the order measured, 2026-12-20 to 22. Empty: not measured. Runs of builds in between are left out (Qwen4 43 to 62 on
the way to 63.5). An older note of 679 prefill for the Qwen3.6 class was a shorter text of about 6.6k tokens.

Qwen3.6 class, `prose_de`. "T0 + penalty" is temperature 0 with presence_penalty 1, "no penalty" is chat sampling with
presence_penalty 0:

| Setup | Greedy | T0 + penalty | Chat sampling | No penalty | Prefill |
|---|---|---|---|---|---|
| Ollama stock runner, both cards, IQ4_XS, 1 draft | | 45.7 46.4 46.5 | | | 305 |
| llamaxwell-35, M40, upstream flags | 106.1 106.3 106.3 | | 74.5 72.8 73.2 | 98.3 95.0 94.9 | 497 |
| same, top_k before penalties | 106.1 106.1 106.1 | | 93.7 97.8 93.4 | 96.0 96.5 95.7 | 496 |
| same, and `-b 4096 -ub 2048` | 105.7 105.7 105.8 | | 95.0 93.5 95.5 | 95.4 97.1 97.0 | 539 |
| same, second time | 105.2 105.3 105.2 | | 93.1 92.7 95.9 | 95.2 91.6 97.2 | 537 |
| m40forge, M40 | 103.3 103.9 103.4 | 97.4 98.7 98.6 97.2 98.6 98.6 | 97.4 96.4 97.0 | 100.8 99.7 99.3 | 540 |
| m40forge, both cards | 109.4 110.0 109.9 | 105.4 108.2 107.1 105.4 108.4 108.4 | 106.7 105.9 106.0 | 108.0 109.8 107.2 | 667 668 |
| same, during a power measurement | | 108.2 107.2 | 109.2 100.9 107.9 | | 670 (10.1k tokens) |
| m40forge with the Qwen4 code, both cards, llama-server | 98.6 109.7 110.7 | | | | 655 |

Qwen4, greedy:

| Setup | German prose | Code | JSON | Prefill |
|---|---|---|---|---|
| Ollama stock runner, both cards, IQ4_XS, 1 draft | 39.1 42.9 | | | 208 |
| same, 4 drafts | 25.7 28.6 | | | 208 |
| same, no MTP | 28.9 22.0 | | | 220 |
| Ollama stock runner, both cards, our Q4_0, default options (prompt for 150 words) | 31.1 33.3, chat sampling 30.9 | | | |
| upstream branch unmodified, M40, weights from IQ4_XS, engram table on a hard disk | 4.0 17.1 42.4 | | | 17 |
| upstream kernels in our first merged build, M40 | 26.6 41.9 42.0 | | | 345 |
| m40forge, M40 | 51.6 57.3 | 61.6 66.0 | 63.4 66.7 | 353 |
| m40forge, both cards | 55.7 63.5 | 69.9 75.4 | 71.7 76.4 | 285 383 389 390 (4) |
| same, MTP layer in Q4_0, file on a hard disk | 5.3 52.6 | 7.8 77.1 | 11.9 77.2 | |

(4) Four runs of the builds just before, without the reduced draft vocabulary. With MTP off: 449 468 487 488.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/prefill-dark.png">
  <img alt="Prefill speed in tokens per second for a 7.6k-token prompt" src="img/prefill-light.png">
</picture>

## Numerics

| Check | Result |
|---|---|
| Qwen4 MoE window, 1-2 rows, `GGML_CUDA_OCCAMY_MOE_Q4_CHECK` | fused closer to an FP64 reference than the stock path in 479/479 rows; two-row kernel bitwise equal to the single-row kernel |
| Qwen4 MoE window, 3-4 rows (`moe_qn`) | fused closer to FP64 in 721/721 rows, fused rms rel. error 7e-6 vs. stock 2.8e-2; bitwise equal to the single-row kernel in all 644 rows compared |
| Qwen4 GDN verify, 3-4 tokens, `GGML_CUDA_OCCAMY_GDN_T4_CHECK` | bitwise equal to the chain of single-token launches in 540 windows |
| Exact sampling, `test-sampling-candidates` | 300 configurations (ties, penalty histories, biases, sampler orders, MTP-like verify rounds) bitwise equal to the full path; end-to-end text identical with a fixed seed |
| M40 in the fat build | greedy output bit-identical to the upstream sm_52 build |

The stock path is further from FP64 because it rounds activations to Q8_1 before the matrix products; the fused kernels
keep them in FP32.

## Memory

M40 alone: Qwen4 at 32k context used 22,082 MiB, the Qwen3.6 class at 64k context 22,258 MiB. The 12 GB M40 is too small
for both. Two cards, Qwen3.6 class at 64k: 15,304 MiB on the M40 and about 8,600 MiB on the GTX 1080 Ti.

Qwen4's engram table (11.5 GB) is not in VRAM: it stays on disk and is read on demand, about 16 rows per token. The first
requests after a start read it from there; keep it on an SSD.
