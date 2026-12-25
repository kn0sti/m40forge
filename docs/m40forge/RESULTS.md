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
  (Ollama), 400 new tokens, thinking off. Prompts are in `forge/bench/bench.py`: `prose_de` (German prose, about 250
  words), `code` (a Python function with docstring and error handling), `json` (a list of 8 objects).
- **Greedy**: temperature 0. **Chat sampling**: temperature 0.6, top_k 20, top_p 0.95, min_p 0, presence_penalty 1.0,
  the settings a chat front end such as Ollama sends for these models.
- **Prefill ("reading")**: a fresh prompt of about 7.6k tokens (the words of a license text in a new random order, so
  no prompt cache helps), the server's `prompt_per_second` or `prompt_eval_count / prompt_eval_duration`.
- **MTP**: one draft token per step unless a row says otherwise. Acceptance comes from the server's `draft_n` and
  `draft_n_accepted`.
- Each figure is the typical value of 2-3 runs. Qwen4 prefill varies with whether the engram table is already in the
  page cache, hence "up to".
- Launch flags and kernel switches are those of `forge/models/<arch>.env`. Two cards: GTX 1080 Ti first (front layers),
  M40 last (back layers, MTP layer, head); split 35/65 for qwen35moe, 40/60 for qwen4exp.
- `python3 -I forge/bench/bench.py --url ...` reproduces the decode and prefill tests.

## Qwen3.6-35B-A3B class (`qwen35moe`)

Measured with a `qwen35moe` 35B-A3B checkpoint (same architecture and tensor shapes as Qwen3.6-35B-A3B), quantized
with the m40forge recipe: everything Q4_0 including shared expert and head (`forge/scripts/quantize.sh qwen35moe`,
requantized from Q6_K). MTP 1. Decode figures use the `prose_de` prompt.

| Setup | Weights | Greedy | Chat sampling | Prefill 7.6k |
|---|---|---:|---:|---:|
| Ollama 0.40.22, stock runner, both cards | IQ4_XS | 46 (1) | | 305 |
| llamaxwell-35 (upstream R3 kernels), M40 | Q4_0 | 106 | 73 | 540 |
| **m40forge, M40** | Q4_0 | 104 | **97** | 540 |
| **m40forge, GTX 1080 Ti + M40** | Q4_0 | **110** | **106** | **655** (2) |

(1) Ollama's own decode figure with its default settings for the model; IQ4_XS is the quantization the model was
served with there.

(2) The other m40forge figures in this table were measured before the Qwen4 code was merged in; prefill was 679 tok/s then.
A build that also carries the Qwen4 code, like this repository, gave 110.7 greedy and 655 prefill.

What the rows show:

- **Greedy decode on the M40 alone (104-106 tok/s, run-to-run noise) is the upstream kernels' result.** m40forge runs the identical sm_52
  code on the M40 (verified bit for bit, see [VALIDATION.md](VALIDATION.md)) and adds nothing to it.
- **Chat sampling 73 -> 97 on the same card (+33 %)**: upstream's compact argmax readback only applies to greedy
  decoding without penalties; with penalties every row of 248,320 logits went through the CPU sampler. m40forge's exact
  candidate path (see [HOW-IT-WORKS.md](HOW-IT-WORKS.md#exact-sampling)) gives the same tokens for a fixed seed.
- **Second card: 104 -> 110 greedy (+6 %), 97 -> 106 with sampling (+9 %), 540 -> 655 prefill (+21 %; 679, +26 %, before
  the Qwen4 merge)**: the GTX 1080 Ti takes the front 35 % of the layers with its own sm_61 build of the fused kernels.
- Against stock Ollama on both cards: 2.4x decode and 2.1x prefill with both cards (2.3x and 1.8x with m40forge on the
  M40 alone).

Quality: no measurable quality loss on our test sets, neither from Q4_0 vs. IQ4_XS nor from two cards vs. one (the
M40 path is bit-identical anyway).

## Qwen4-35B-A3B (`qwen4exp`)

Q4_0 head-q40, made with the upstream author's recipe from the Q8_0 GGUF (`forge/scripts/quantize.sh qwen4exp`): Q4_0
body, engram table IQ4_NL (11.5 GB, memory-mapped from an SSD, `-ot per_layer_token_embd=CPU`), `hc_*` Q8_0, MTP layer
Q5_K. MTP 1 with the reduced draft vocabulary unless noted. llama-server directly, context 32768, F16 KV cache.

| Setup | German prose | Code | JSON | Prefill 7.6k |
|---|---:|---:|---:|---:|
| Ollama 0.40.22, stock runner (Ollama's own Qwen4 import), both cards | 31 | | | |
| llamaxwell-35 Qwen4 branch (upstream, `qwen4-perf-rc-20261211`), M40, MTP 1 | 42 | | | 345 |
| **m40forge, M40** | **57.3** | **66.0** | **66.7** | 353 |
| **m40forge, GTX 1080 Ti + M40** | **63.5** | **75.4** | **76.4** | up to **488** |
| m40forge, GTX 1080 Ti + M40, MTP layer requantized to Q4_0 | | 77 | 77 | |

- Upstream Qwen4 branch -> m40forge on the same M40: **+36 %** (German prose). Both cards: **+51 %** over the upstream
  branch, **2.0x** over stock Ollama.
- What makes the difference: the upstream Qwen4 branch was cut before the R3 release, so with MTP every 2-token verify
  step ran on stock kernels. m40forge merged R3 into it and added a fused Qwen4 MoE window (1-4 rows), the GDN verify
  windows for 2/3/4 tokens, fused hyper-connection kernels (HC_FRONT, HC_UP v3) and the reduced MTP draft head.
- The MTP layer in Q4_0 (`quantize.sh qwen4exp ... --set 'blk\.40\.=q4_0'`) lets the fused MoE kernel run in the draft
  step too: about +2 % on code and JSON. Not the default because it changes the draft head's weights.

MTP details (two cards, greedy):

| Drafts per step | German | Code | JSON | Acceptance |
|---|---:|---:|---:|---|
| 0 (no MTP) | 57-58 (all prompts) | | | - |
| 1 (default) | 63.5 | 75.4 | 76.4 | code/JSON 80-91 %, German about 60 % |
| 2-3 | below 1 draft | 69-72 | below 1 draft | |

More drafts do not help: a verify step with 3-4 tokens costs 1.8-2.1x a single step on this hardware, because the
tokens pick different experts (see [LIMITS.md](LIMITS.md)). German prose gains least because the draft head guesses it
worse.

Quality: no measurable quality loss on our test sets. The new kernels were checked against references (next section).

## Numerics

| Check | Result |
|---|---|
| Qwen4 MoE window, 1-2 rows, `GGML_CUDA_OCCAMY_MOE_Q4_CHECK` | fused closer to an FP64 reference than the stock path in 479/479 rows; two-row kernel bitwise equal to the single-row kernel |
| Qwen4 MoE window, 3-4 rows (`moe_qn`) | fused closer to FP64 in 721/721 rows, fused rms rel. error 7e-6 vs. stock 2.8e-2; every row bitwise equal to the single-row kernel |
| Qwen4 GDN verify, 3-4 tokens, `GGML_CUDA_OCCAMY_GDN_T4_CHECK` | bitwise equal to the chain of single-token launches in 540 windows |
| Exact sampling, `test-sampling-candidates` | 300 configurations (ties, penalty histories, biases, sampler orders, MTP-like verify rounds) bitwise equal to the full path; end-to-end text identical with a fixed seed |
| M40 in the fat build | greedy output bit-identical to the upstream sm_52 build |

The stock path is further from FP64 because it rounds activations to Q8_1 before the matrix products; the fused kernels
keep them in FP32.

## Memory

Qwen4 fits the M40 alone at 32k context (about 21.6 GB in our measurement). The engram table (11.5 GB) is not in VRAM: it stays memory-mapped in host memory and is read on demand, about 16 rows
per token. With 16 GB of RAM the first requests after a start read it from disk; keep it on an SSD.
