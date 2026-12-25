# Limits

What m40forge cannot do on this hardware, measured rather than guessed. Short version: Qwen3.6-35B-A3B-class models
pass 100 tok/s on a Tesla M40 + GTX 1080 Ti; Qwen4-35B-A3B does not, and more kernel work would not change that by much.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/qwen4-limits-dark.png">
  <img alt="Qwen4-35B-A3B on the Tesla M40: kernel time per layer of a 4-token verify step against a single-token step, for the MoE, GDN and HC front kernels" src="img/qwen4-limits-light.png">
</picture>

## The hardware floor

Micro-benchmarks (a streaming read kernel with 16-byte loads, cold cache):

| Card | 2.26 MB buffer | Large buffer | Nominal |
|---|---|---|---|
| Tesla M40 | 11.7 us = 194 GB/s | 260 GB/s | 288 GB/s |
| GTX 1080 Ti | 8.0 us = 282 GB/s | 387 GB/s | 484 GB/s |

Two consequences:

- **Every kernel launch costs about 3 us on the M40 before it moves a byte.** A 2.26 MB matrix (the size of one
  hyper-connection module in Qwen4) cannot run in less than about 12 us, however good the kernel.
- **Small kernels do not reach the bandwidth.** Qwen4 decodes with about 900 kernel launches per token; at 3-4 us of
  fixed cost each, that is several milliseconds per token before any weight is read.

## Qwen4-35B-A3B: why not 100 tok/s

Serial decode (no MTP) moves about 2.29 GB per token, 60 % of it on the M40 and 40 % on the GTX 1080 Ti. With the
large-buffer bandwidths above, reading alone takes 1.37 GB / 260 GB/s + 0.92 GB / 387 GB/s = 7.7 ms, and ~900 launches at
about 3 us add 2.7 ms: a floor of about 10.4 ms per token, or 96 tok/s. (The 2.26 MB column already contains the launch
cost and leads to the same floor, 10.3 ms.) Real kernels also compute and wait for each other, so our estimate for a
realistic serial ceiling is around 75 tok/s; m40forge reaches 57-58. Beyond that only speculative decoding helps, and that
is where the model itself sets the limit.

Kernel time of a 4-token verify step (3 MTP drafts) against a single-token step, measured on the M40 with every fused
kernel on:

| Kernel | 1 token | 4 tokens | Factor |
|---|---:|---:|---:|
| MoE (`moe_v3` / `moe_qn<1,4>`) | 112 us | 401 us | 3.6x |
| GDN (`gdn_fused` / `gdn_fusedT<4>`) | 128 us | 351 us | 2.7x |
| HC_FRONT v3 | 27 us | 50 us | 1.9x |
| HC_UP v3 | 17 us | 37 us | 2.2x |

**The MoE factor is a property of the model, not of the kernel.** Four tokens each choose 8 of 256 experts, and they
rarely choose the same ones: a 4-token step reads about 30 different experts (about 53 MB per layer instead of 14 MB).
On a bandwidth-bound card that makes the step almost linear in the number of tokens. `moe_qn` already reads every
expert only once per step; there is nothing left to share.

The GDN factor could improve: `gdn_fusedT` reads the weights once per token pair, so 4 tokens read them twice; reading
them once would bring the factor to about 1.4x (estimate). Even then:

- A 4-token step costs about 1.8-2.1x a single step today (1.75x with the GDN improvement, estimate).
- MTP acceptance is 80-91 % on code and JSON, about 60 % on German prose.
- Measured: 2 or 3 drafts give 69-72 tok/s on code, less than 1 draft (75.4). With the GDN improvement an estimate
  for code is 85-90 tok/s.

**Conclusion: over 100 tok/s on average is not reachable for Qwen4-35B-A3B on a Tesla M40 + GTX 1080 Ti.** Realistic:
German prose about 63, code and JSON about 77 (both measured), code 85-90 with further work. The Qwen3.6-35B-A3B
class reaches 110 on the same cards because it moves fewer bytes per token and has no hyper-connection modules.

## Other limits

| Limit | Detail |
|---|---|
| Model shapes | The fused kernels are written for hidden size 2048, 256 experts / top-8, expert FF 512, GDN 4096 / 32 / 16 / 128, vocab 248,320 (`constexpr` in the kernel files). Other shapes fall back to stock kernels. See [ADDING-A-MODEL.md](ADDING-A-MODEL.md). |
| Weight types | Experts, shared expert and head must be Q4_0 for the fused paths; `hc_*` matrices Q8_0 for the HC kernels. A Q8_0 shared expert disables the fused 2-token verify. `forge/scripts/check-model.py` shows mismatches. |
| KV cache | F16 for the R3 verify kernels (FA MROW/FA2). |
| One slot | CUDA graphs and the compact readback need `-np 1`; the profiles use one slot (`serve.sh --slots N` turns the graphs off). |
| Sampling vs. greedy | With chat sampling the full logits still come back to the host every step (about 2 MB); greedy keeps a 16-byte readback. This is part of the remaining gap between 97 and 104 (M40) or 106 and 110 (two cards). |
| Second card on x1 | Fine for decode (8-32 KB per token). Qwen4 prefill sends 64 MB per 2048-token ubatch over the riser (about 0.26 s at PCIe 1.0 x1). |
| Draft graph path guard | The slim MTP draft graph of the upstream code (`LLAMA_MTP_LAST_QUERY`) only engages when the model is passed under one hard-coded path. `serve.sh` uses that path if you create it as a symlink to your GGUF, see the [Quickstart](../../README.md#quickstart) and the qwen35moe profile. |
| Host memory | Qwen4's engram table (11.5 GB) is memory-mapped; with 16 GB RAM it is read from disk on demand. Keep it on an SSD. |
| Long Qwen4 prompts | Upstream known issue: prompts longer than two ubatches can give different greedy output per request (MoE fusion group + graph reordering); see [docs/qwen4/README.md](../qwen4/README.md). |
| Toolchain | CUDA 12.x only: CUDA 13 dropped sm_52 and sm_61. With CUDA 12.4, gcc <= 13. |
| Profilers | nvprof metrics fail with driver 580 on these cards and Nsight Compute does not support Maxwell or Pascal: only timing measurements are possible. |
| Ollama | The wrapper was tested with Ollama 0.40.22. Later Ollama versions have a reported crash on Maxwell/Pascal cards, independent of m40forge; we have not tested them ourselves. |
| Validation scope | Tested on one Tesla M40 and one GTX 1080 Ti. A Quadro M6000 takes the same paths as the M40; other sm_61 cards (TITAN X/Xp, P40) should behave like the 1080 Ti but are untested. |

## Related work

[Scream-P100](https://github.com/Megla123/Scream-P100) (MIT, by Megla123) runs Qwen4-35B-A3B with its own engine,
q4e, written from scratch: tensor parallel, every card holds half of every layer, and the cards exchange partial sums
twice per layer directly over PCIe peer-to-peer. It reports about 90 tok/s on two Tesla M40 and far more on two P100.
That design needs two equal cards with P2P access; a Tesla M40 and a GTX 1080 Ti on an x1 riser have no P2P path
between them, and the 1080 Ti's 11 GB would not hold half of every layer. m40forge's layer split is the design that
fits unequal cards on a slow link. If you have two equal cards with P2P, look at Scream-P100.
