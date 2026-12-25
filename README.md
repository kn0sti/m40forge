<p align="center">
  <img src="docs/m40forge/img/hero.jpg" alt="m40forge: fast local MoE LLMs on a 2015 Tesla M40. Qwen3.6-35B-A3B class, chat 73 to 106 tok/s, Qwen4-35B-A3B 42 to 63.5 tok/s: llamaxwell-35 on the M40 against m40forge on the M40 plus a GTX 1080 Ti. On the M40 alone: +33 % and +36 %" width="100%">
</p>

# m40forge

**Fast local MoE LLMs on cards from 2015 and 2017.** m40forge runs Qwen3.6-35B-A3B-class models at **110 tok/s** and
Qwen4-35B-A3B at **63-76 tok/s** on a Tesla M40 24 GB plus a GTX 1080 Ti 11 GB (or, somewhat slower, on the M40 alone),
from one llama.cpp build, with model and GPU profiles, a benchmark client and an Ollama hook.

It is a fork of [**llamaxwell-35**](https://github.com/average-user-887/llamaxwell-35) by average-user-887, whose
hand-written Maxwell kernels are the reason a Tesla M40 can do this at all. m40forge keeps those kernels unchanged on the
M40 and builds on them.

## What m40forge adds on top of llamaxwell-35

Same machine, same Q4_0 weights, tokens per second, single request:

| | llamaxwell-35 (upstream) | m40forge | What m40forge changed |
|---|---:|---:|---|
| **Qwen3.6-35B-A3B class, chat sampling**, M40 | 73 | **97** (+33 %) | exact candidate sampling: upstream's fast readback only works for greedy decoding without penalties; with temperature, top_k, top_p and a presence penalty every row of 248k logits went through the CPU sampler. m40forge samples from the top_k + penalty-window candidates, which is exact because penalties only lower logits. Same tokens for a fixed seed. |
| same, **+ GTX 1080 Ti** | (M40 only) | **106** (+45 %) | the upstream kernels run only on Maxwell (hard-wired to 24 SMs and XMAD). A per-device GPU profile and an sm_61 build let the 1080 Ti run the same fused kernels, with a layer split over a PCIe 1.0 x1 riser. |
| Qwen3.6-35B-A3B class, prefill 7.6k tokens | 540 | **655** (+21 %); 679 (+26 %) in an earlier build without the Qwen4 code | second card: the 1080 Ti does int8 matrix products with native `dp4a` |
| Qwen3.6-35B-A3B class, greedy | 106 | **110** (+4 %) | second card |
| **Qwen4-35B-A3B**, M40 | 42 | **57.3** (+36 %) | R3 merged into the Qwen4 branch, fused Qwen4 MoE (1-4 rows), GDN verify for 2/3/4 tokens, fused hyper-connection kernels (HC_FRONT, HC_UP v3), reduced MTP draft vocabulary |
| Qwen4-35B-A3B, + GTX 1080 Ti | (M40 only) | **63.5** German / **75.4** code / **76.4** JSON | all of the above on both cards |
| Packaging | one launcher per model branch, one card | one build for both models, model and GPU profiles, `check-model`, quantize recipes, benchmark client, Ollama wrapper (split GGUFs recognised by inode, mmap forced), check modes, limits analysis | |

> **Credit where it is due: greedy decoding on the M40 alone, about 105 tok/s, is the performance of the upstream kernels.**
> m40forge runs the identical sm_52 code on the M40 (verified bit for bit) and adds nothing to that number. Everything
> m40forge gains comes from sampling, from the second card and from the Qwen4 kernels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/m40forge/img/speed-dark.png">
  <img alt="Decode speed in tokens per second: Qwen3.6-35B-A3B class with chat sampling and greedy, Qwen4-35B-A3B German prose; stock Ollama, llamaxwell-35 and m40forge on one and two cards" src="docs/m40forge/img/speed-light.png">
</picture>

## Results

Tesla M40 24 GB + GTX 1080 Ti 11 GB (on a PCIe 1.0 x1 riser), i5-4590, 16 GB RAM, driver 580, CUDA 12.4. Single
request, MTP with one draft token. Method, more rows and the numerics checks: [docs/m40forge/RESULTS.md](docs/m40forge/RESULTS.md).

**Qwen3.6-35B-A3B class** (`qwen35moe`), Q4_0:

| Setup | Greedy | Chat sampling | Prefill 7.6k |
|---|---:|---:|---:|
| stock Ollama 0.40.22, both cards, IQ4_XS | 46 (Ollama's defaults) | | 305 |
| llamaxwell-35, M40 | 106 | 73 | 540 |
| m40forge, M40 | 104 | 97 | 540 |
| **m40forge, GTX 1080 Ti + M40** | **110** | **106** | **655** (1) |

(1) Measured with a build that carries the Qwen4 code, like this repository. The two-card build before that merge read
679 tok/s.

**Qwen4-35B-A3B** (`qwen4exp`), Q4_0 head-q40 from Q8_0, engram table memory-mapped from SSD:

| Setup | German prose | Code | JSON | Prefill 7.6k |
|---|---:|---:|---:|---:|
| stock Ollama 0.40.22, both cards | 31 | | | |
| llamaxwell-35 Qwen4 branch, M40 | 42 | | | 345 |
| m40forge, M40 | 57.3 | 66.0 | 66.7 | 353 |
| **m40forge, GTX 1080 Ti + M40** | **63.5** | **75.4** | **76.4** | **up to 488** |

No measurable quality loss on our test sets. The new kernels were checked against references: the fused Qwen4 MoE is
closer to an FP64 reference than the stock path in 479/479 and 721/721 rows, the 3/4-token GDN verify is bitwise equal to
the single-token chain in 540 windows.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/m40forge/img/prefill-dark.png">
  <img alt="Prefill speed in tokens per second for a 7.6k-token prompt" src="docs/m40forge/img/prefill-light.png">
</picture>

## Quickstart

Linux x86_64, NVIDIA driver 580 (the last branch with Maxwell and Pascal support), CUDA 12.x (CUDA 13 dropped sm_52 and
sm_61), gcc <= 13 for CUDA 12.4, cmake, Python 3.

**1. Build** (one binary with sm_52 and sm_61 code, about twice as long as a single-arch build):

```bash
git clone https://github.com/kn0sti/m40forge && cd m40forge
forge/scripts/build.sh                 # -> build-fat/bin/llama-server; --m40-only for an sm_52-only build
```

**2. Prepare a model.** Weights are not included. Quantize with the profile's recipe and check the result:

```bash
# Qwen3.6-35B-A3B class: everything Q4_0 (shared expert and head too); best from BF16 or Q8_0
forge/scripts/quantize.sh qwen35moe /path/to/model-BF16.gguf /path/to/model-Q4_0.gguf

# Qwen4-35B-A3B: the upstream head-q40 recipe from the Q8_0 GGUF (two shards; keep them together)
forge/scripts/quantize.sh qwen4exp /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf /path/to/qwen4/Qwen4-35B-A3B-Q4_0.gguf
python3 -I scripts/qwen4/draft_vocab.py /path/to/qwen4/Qwen4-35B-A3B-Q4_0-00001-of-00002.gguf -o /path/to/qwen4/draft_vocab_latin.txt

python3 -I forge/scripts/check-model.py auto /path/to/model-Q4_0.gguf   # shapes and tensor types the kernels expect
```

**3. Serve** (OpenAI-compatible API on 127.0.0.1:8080):

```bash
forge/scripts/serve.sh qwen35moe --model /path/to/model-Q4_0.gguf                  # --gpus auto: both cards if the 1080 Ti has room
forge/scripts/serve.sh qwen4exp  --model /path/to/qwen4/Qwen4-35B-A3B-Q4_0-00001-of-00002.gguf --gpus m40
forge/scripts/serve.sh qwen35moe --model /path/to/model-Q4_0.gguf --dry-run        # show environment and command
```

`serve.sh` may print `slim MTP draft graph off`. That is one upstream optimisation for `qwen35moe` that checks for a fixed
model path. It is optional and small, about 1 % in our runs (86 -> 87 tok/s greedy on the M40, early build), and our
`qwen35moe` figures include it. To switch it on, link your model to that path once:

```bash
sudo mkdir -p /models && sudo ln -s /path/to/model-Q4_0.gguf /models/occamy-1.0-Q4_0-headq40b-mtp.gguf
```

Cards are found by name (`nvidia-smi`); set `FORGE_GPU_M40` / `FORGE_GPU_GTX1080TI` to an index or UUID to choose. Any
`GGML_*` / `LLAMA_*` switch in your environment overrides the profile, e.g. `GGML_CUDA_OCCAMY_MOE_Q4=0` for an A/B run.

**4. Measure:**

```bash
python3 -I forge/bench/bench.py --url http://127.0.0.1:8080          # greedy, chat sampling, prefill; 3 runs each
```

**5. Use it from Ollama** (optional): `forge/integration/ollama/llama-server.wrapper` takes the place of Ollama's
`llama-server` binary and starts registered models through `serve.sh`; every other model runs on Ollama's own binary.
Install steps are in the file header, the config example is `forge/integration/ollama/m40forge-ollama.conf.example`.
Tested with Ollama 0.40.22.

## Supported models and cards

| Model profile | Architecture | Weights | MTP | Two-card split | Status |
|---|---|---|---|---|---|
| `qwen35moe` | Qwen3.6-35B-A3B class (`qwen35moe`): hidden 2048, 256 experts / top-8, 30 GDN + 10 attention layers | Q4_0 everywhere | 1 draft | 35 / 65 | measured |
| `qwen4exp` | Qwen4-35B-A3B (`qwen4exp`): same MoE/GDN shapes + 4-stream hyper-connections + engram table | Q4_0 head-q40 (`hc_*` Q8_0, MTP layer Q5_K) | 1 draft, reduced draft vocabulary | 40 / 60 | measured |

| GPU profile | Card | Arch | Role | Status |
|---|---|---|---|---|
| `m40` | Tesla M40 24 GB (also Quadro M6000 24 GB) | sm_52, Maxwell | alone, or last card (back layers, MTP layer, head) | measured; the M6000 is the upstream reference card |
| `gtx1080ti` | GeForce GTX 1080 Ti 11 GB | sm_61, Pascal | first card (front layers) | measured |
| - | TITAN X/Xp (Pascal), Tesla P40 | sm_61 | should work like the 1080 Ti | untested |

The Tesla M40 is a passively cooled datacenter card and needs forced airflow.

## How it works

1. **Fused windows (upstream).** A matcher recognises a whole MoE block or Gated DeltaNet layer in the ggml graph and
   replaces dozens of nodes with one persistent kernel; anything unexpected falls back to the stock kernels.
2. **GpuProfile.** Every hard-wired `cc == 520` / 24-SM gate became a per-device feature bit, so the same kernels run
   on Pascal with their own grids, `dp4a` instead of the XMAD emulation, and per-device state.
3. **Layer split over a slow link.** The 1080 Ti takes the front layers, the M40 the rest plus MTP layer and head. Per
   token only the hidden state crosses the riser: 8 KB (32 KB for Qwen4).
4. **Exact sampling.** Chat sampling picks from the top_k + penalty-window candidates instead of the full vocabulary;
   provably the same result, checked bitwise.
5. **Qwen4 kernels.** The verify step of speculative decoding (2-4 tokens) fused for MoE and GDN, the hyper-connection
   mixers fused, a smaller draft head.

Details: [HOW-IT-WORKS.md](docs/m40forge/HOW-IT-WORKS.md). Every kernel and switch, and who wrote it:
[KERNELS.md](docs/m40forge/KERNELS.md).

## Limits

- **Qwen4-35B-A3B will not reach 100 tok/s on these two cards.** A 4-token verify step reads about 30 different experts
  instead of 8 (the tokens rarely pick the same ones), so its MoE part costs 3.6x that of a single step on a
  bandwidth-bound card, and 2-3 drafts end up slower than one. Measured analysis: [LIMITS.md](docs/m40forge/LIMITS.md).
- The fused kernels are written for the shapes above; other models fall back to stock kernels until the shapes become
  template parameters ([ROADMAP.md](docs/m40forge/ROADMAP.md), [ADDING-A-MODEL.md](docs/m40forge/ADDING-A-MODEL.md)).
- One slot (CUDA graphs), F16 KV cache, Q4_0 weights for the fused paths, CUDA 12.x only.

## Repository layout

```
forge/models/          model profiles: recipe, expected shapes, launch flags, split, kernel switches
forge/gpus/            GPU profiles: Tesla M40, GTX 1080 Ti
forge/scripts/         build.sh, serve.sh, quantize.sh, check-model.py
forge/bench/           bench.py
forge/integration/     Ollama wrapper template
forge/tests/           tests of the scripts, no GPU needed
scripts/m40/           fat build, SASS diff, greedy/log-prob compare, shortened test model
scripts/qwen4/         upstream Qwen4 scripts, draft_vocab.py
docs/m40forge/         RESULTS, HOW-IT-WORKS, KERNELS, LIMITS, VALIDATION, ADDING-A-MODEL, ROADMAP
docs/upstream/         the llamaxwell-35 README at the fork point
ggml/src/ggml-cuda/    the kernels (occamy-*.cu, fattn-occamy*.cu, ...)
```

## Contributing

Results from other cards are especially welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Changes per version are in
[CHANGELOG.md](CHANGELOG.md), security notes in [SECURITY.md](SECURITY.md).

## Credits

- **[llamaxwell-35](https://github.com/average-user-887/llamaxwell-35) by average-user-887**: the Maxwell kernels
  (fused MoE, fused Gated DeltaNet, decode and prefill attention, XMAD matrix code, compact readback), the MTP runtime,
  the R3 release and the Qwen4 port with its quantization recipe. m40forge would not exist without it. Upstream README:
  [docs/upstream/README-llamaxwell.md](docs/upstream/README-llamaxwell.md).
- **[llama.cpp](https://github.com/ggml-org/llama.cpp) / ggml** by the ggml authors: everything underneath.
- **[Scream-P100](https://github.com/Megla123/Scream-P100)** by Megla123: the idea of a reduced draft vocabulary for
  the MTP head (it traces back to Strata and sFNX, see NOTICE). No code or data copied.

Full attribution: [NOTICE.md](NOTICE.md).

## License

MIT, like llama.cpp and llamaxwell-35: [LICENSE](LICENSE). Model weights are not part of this repository and come with
their own licenses.
