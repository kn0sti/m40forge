# FAQ

Short answers. Numbers are tokens per second from [RESULTS.md](RESULTS.md); what does not work is in [LIMITS.md](LIMITS.md).

**What is yours and what is llamaxwell-35?**
The fused Maxwell kernels, and with them about 105 tok/s greedy on the M40, are the work of average-user-887. m40forge adds
the exact sampling path, the Pascal port with the two-card split, the Qwen4 kernels, and the profiles and scripts.
[KERNELS.md](KERNELS.md) lists it file by file.

**Is there a stock llama.cpp baseline with the same Q4_0 file?**
Yes, since 27 December 2026: 65 greedy and 53 with chat sampling on both cards for the Qwen3.6 class, against 111 and 107 with
m40forge in the same session ([RESULTS.md](RESULTS.md#against-unmodified-llamacpp-with-the-same-files)). Earlier versions of these pages compared with
Ollama and IQ4_XS files (46), which made the gap look larger. The gain over upstream, same file, same M40, is 73 -> 97 with chat sampling.

**Can't I just put top_k before the penalties?**
You can: that gave about 95 on the unmodified upstream build. But then other tokens can survive. m40forge keeps the default
order, gives the same tokens as the full sampler for a fixed seed, and reaches 97. Without a presence penalty the difference
is small anyway: 95-98 upstream, 99-101 here.

**Does it lose quality?**
The sampling path is exact, and on the M40 the upstream kernels are unchanged. The weights are Q4_0. Above 8k context the
Qwen3.6 profile uses upstream's approximate attention; `GGML_CUDA_OCCAMY_FA_SPARSE=0` turns it off. Our own 54-task set gave
51/54 with IQ4_XS and 100/108 (two passes) with Q4_0, with short prompts only. There is no KLD or perplexity run yet.

**How fast is it at 16k or 32k context?**
Not measured. Our decode numbers are at an almost empty context. For Qwen3.6 the upstream author reports 120 tok/s at 2k and
105 at 80k on a Quadro M6000.

**Which cards work?**
Tested: one Tesla M40 24 GB and one GTX 1080 Ti. The 12 GB M40 is too small. A Quadro M6000 24 GB should behave like the M40.
Tesla P40 and TITAN X/Xp (Pascal) have the same architecture as the 1080 Ti but are untested, and so are two M40s. `serve.sh`
finds only the tested cards by name; `FORGE_GPU_GTX1080TI=<index>` puts another card in the place of the 1080 Ti. Results are
very welcome ([CONTRIBUTING.md](../../CONTRIBUTING.md)).

**I have two equal cards. Is this the right project?**
Look at [Scream-P100](https://github.com/Megla123/Scream-P100) first. It reports about 90 tok/s for Qwen4-35B-A3B on two M40s,
because both cards work on every layer. That needs direct access between the cards (PCIe P2P), which an M40 plus a 1080 Ti on
an x1 riser does not have.

**Which model file do I need?**
A GGUF of Qwen3.6-35B-A3B or Qwen4-35B-A3B that contains the MTP layer, best as Q8_0 or BF16. The
[Quickstart](../../README.md#quickstart) links two. Our Qwen3.6 numbers come from a private fine-tune with the same shapes.

**Is there a web page, a Docker image, a binary?**
No. It is an OpenAI-compatible server that you build from source. Use any chat program that takes such a URL, or put it
behind Ollama with the wrapper.

**Did an AI write this?**
Most of the new code, yes, with an AI coding agent (see the commit trailers). The numbers were measured on real hardware. The
new MoE and GDN kernels for Qwen4 have check modes that compare them with a reference; the hyper-connection kernels have
none and were only compared in A/B runs: [VALIDATION.md](VALIDATION.md).
