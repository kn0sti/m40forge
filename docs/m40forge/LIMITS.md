# Limits

What m40forge cannot do on this hardware. Measured values and our estimates are marked as such. Short version:
Qwen3.6-35B-A3B-class models pass 100 tok/s on a Tesla M40 + GTX 1080 Ti; Qwen4-35B-A3B does not, and we do not expect it
to get there on these two cards with a layer split and its built-in MTP layer.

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

**Without MTP (estimate).** Serial decode moves about 2.29 GB per token, 60 % of it on the M40 and 40 % on the GTX 1080 Ti.
With the large-buffer bandwidths above, reading alone takes 1.37 GB / 260 GB/s + 0.92 GB / 387 GB/s = 7.7 ms, and ~900
launches at about 3 us add 2.7 ms: about 10.4 ms per token, or 96 tok/s, if nothing else cost time. Real kernels also compute
and wait for each other; our guess for a realistic serial ceiling is around 75 tok/s. m40forge measures 55-59. This floor says
nothing about speculative decoding, which gets several tokens out of one step.

**With MTP (measured).** Kernel time of a 4-token verify step (3 drafts) against a single-token step, on the M40 with every
fused kernel on:

| Kernel | 1 token | 4 tokens | Factor |
|---|---:|---:|---:|
| MoE (`moe_v3` / `moe_qn<1,4>`) | 112 us | 401 us | 3.6x |
| GDN (`gdn_fused` / `gdn_fusedT<4>`) | 128 us | 351 us | 2.7x |
| HC_FRONT v3 | 27 us | 50 us | 1.9x |
| HC_UP v3 | 17 us | 37 us | 2.2x |

**The MoE factor comes mostly from the model.** Each token chooses 8 of 256 experts. If four tokens choose independently,
they need about 30 different experts (256 x (1 - (31/32)^4) = 30.5), so about 53 MB per layer instead of 14 MB. That fits the
measured 3.6x, but we did not count the experts. `moe_qn` already reads every expert only once per step.

**The kernels are not at the bandwidth limit.** 53 MB in 401 us is about 132 GB/s, and the single-token kernel runs at about
the same rate, while a pure read of 18-72 MB reaches 251-260 GB/s on this card. So there is room in theory; we have not
found a way to use it.

The GDN factor could improve: `gdn_fusedT` reads the weights once per token pair, so 4 tokens read them twice; reading them
once would bring the factor to about 1.4x (estimate).

What this means with the built-in MTP layer:

- A 4-token step costs about 1.8-2.1x a single step today (1.75x with the GDN improvement, estimate).
- With one draft, 89-91 % of the drafts are accepted on code and JSON, 59 % on German prose. With three drafts it is 72-73 % and
  32 %.
- Measured on code: 71 tok/s with 2 drafts, 69 with 3, 75.4 with 1. With the GDN improvement our estimate is 85-90.

A better draft model changes this. The upstream author reports 96.5 % acceptance and 72 tok/s with 3 drafts on Python code,
with an external MTP model on one Quadro M6000 ([docs/qwen4/README.md](../qwen4/README.md), R11). We have not tried it.

The Qwen3.6-35B-A3B class reaches 110 on the same cards because it moves fewer bytes per token and has no hyper-connection
modules.

## Other limits

| Limit | Detail |
|---|---|
| Model shapes | The fused kernels are written for hidden size 2048, 256 experts / top-8, expert FF 512, GDN 4096 / 32 / 16 / 128, vocab 248,320 (`constexpr` in the kernel files). Other shapes fall back to stock kernels. See [ADDING-A-MODEL.md](ADDING-A-MODEL.md). |
| Weight types | Experts, shared expert and head must be Q4_0 for the fused paths; `hc_*` matrices Q8_0 for the HC kernels. A Q8_0 shared expert disables the fused 2-token verify. `forge/scripts/check-model.py` shows mismatches. |
| Approximate attention above 8k context (`qwen35moe` only) | **Off since 27 December 2026, on in v0.1.0.** Taken over from llamaxwell-35: from 8,192 tokens of context on, each new token attends to the last ~4,096 tokens plus 16 selected blocks of 256 older ones; the rest is skipped. It applies to writing, in the attention layers (every fourth layer); the GDN layers and prompt reading are not affected. In our test it lost facts and wording from the older context (23 of 30 facts at 16k, 11 of 30 at 32k, against 30 of 30 with full attention) and gained about 6 % speed at 32k and nothing at 16k ([RESULTS.md](RESULTS.md#long-context)). `GGML_CUDA_OCCAMY_FA_SPARSE=1` turns it back on. |
| Long context | Qwen3.6 class, both cards, greedy: 109 tok/s at the start, 95 at 16k, 84 at 32k on German prose. Qwen4 class: 56, 50 and 42 ([RESULTS.md](RESULTS.md#long-context)). Not measured: more than 32k, and long context with chat sampling. For orientation, the upstream author reports for llamaxwell-35 on a Quadro M6000 120 tok/s at 2k and 105 at 80k context (Qwen3.6 class, with the approximate attention), and 26-29 after a 31.5k prompt with Qwen4. |
| MTP layer | The profiles start with MTP on. A GGUF without the MTP layer stops the server at start (`failed to create MTP context`); `--mtp 0` runs it without, which is slower. |
| KV cache | F16 for the R3 verify kernels (FA MROW/FA2). |
| One slot | CUDA graphs and the compact readback need `-np 1`; the profiles use one slot (`serve.sh --slots N` turns the graphs off). |
| Sampling vs. greedy | With chat sampling the full logits still come back to the host every step (about 2 MB); greedy keeps a 16-byte readback. This is part of the remaining gap between 97 and 103 (M40) or 106 and 110 (two cards). |
| Exact sampling path | Off while a grammar is active (JSON schema, tool calls) or a reasoning budget is set: then the full sampler runs over all 248,320 logits. That speed was not measured. All our speed tests ran without thinking and without tools. |
| Second card on x1 | Fine for decode (8-32 KB per token). Qwen4 prefill sends 64 MB per 2048-token ubatch over the riser (about 0.26 s at PCIe 1.0 x1). |
| Draft graph path guard | The slim MTP draft graph of the upstream code (`LLAMA_MTP_LAST_QUERY`) only engages when the model is passed under one hard-coded path. It is small: 86 -> 87 tok/s greedy on the M40 in an early build, and our `qwen35moe` figures include it. Without it `serve.sh` prints `slim MTP draft graph off`. To switch it on: `sudo mkdir -p /models && sudo ln -s /path/to/your-Q4_0.gguf /models/occamy-1.0-Q4_0-headq40b-mtp.gguf`. |
| Loading Qwen4 | The engram table (11.5 GB) is read from disk on demand in every load mode. Keep it on an SSD. The profile's `--load-mode mmap` took 287 s to load cold from our SATA SSD, `-- --load-mode none --lazy-mode on` about 150 s at the same speed (one comparison, an earlier build). Through the Ollama wrapper the profile wins: change `--load-mode` in `FORGE_ARGS` of `forge/models/qwen4exp.env` there. |
| Long Qwen4 prompts | Upstream known issue: prompts longer than two ubatches can give different greedy output per request (MoE fusion group + graph reordering); see [docs/qwen4/README.md](../qwen4/README.md). |
| Toolchain | CUDA 12.x only: CUDA 13 dropped sm_52 and sm_61. Newest gcc per version: 12 for CUDA 12.0-12.3, 13 for 12.4-12.6, 14 from 12.8. We tested 12.4 with gcc 13. |
| Profilers | nvprof metrics fail with driver 580 on these cards and Nsight Compute does not support Maxwell or Pascal: only timing measurements are possible. |
| Ollama | The wrapper was tested with Ollama 0.40.22 only. Ollama 0.40.23 to 0.40.25 are reported to crash on Pascal cards with some dense models ([ollama #20619](https://github.com/ollama/ollama/issues/20619), fixed in llama.cpp by [#34667](https://github.com/ggml-org/llama.cpp/pull/34667)); the same report lists two MoE models that work. This concerns Ollama's own runner, not m40forge. |
| Validation scope | Tested on one Tesla M40 and one GTX 1080 Ti. A Quadro M6000 takes the same paths as the M40; other sm_61 cards (TITAN X/Xp, P40) should behave like the 1080 Ti but are untested. |

## Related work

[Scream-P100](https://github.com/Megla123/Scream-P100) (MIT, by Megla123) runs Qwen4-35B-A3B with its own engine,
q4e, written from scratch: tensor parallel, every card holds half of every layer, and the cards exchange partial sums
twice per layer directly over PCIe peer-to-peer. It reports about 90 tok/s on two Tesla M40, 118 on two P40 and
far more on two P100. That design needs two equal cards with P2P access; a Tesla M40 and a GTX 1080 Ti on an x1 riser have no P2P path
between them, and the 1080 Ti's 11 GB would not hold half of every layer. m40forge's layer split is the design that
fits unequal cards on a slow link. If you have two equal cards with P2P, look at Scream-P100.
