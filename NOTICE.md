# Notice

m40forge is a fork. This file says what comes from where. All of it is under the MIT license ([LICENSE](LICENSE)).

| Part | Origin | License |
|---|---|---|
| llama.cpp and ggml (everything not listed below) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), base tag b11552, by the ggml authors | MIT |
| Maxwell kernels and runtime: `ggml/src/ggml-cuda/occamy-fused.*`, `occamy-gdn.*`, `fattn-occamy*`, `fattn-maxwell-gemm.cuh`, `sm52-xmad.cuh`, `compact-cuda.cu`, `occamy-hcup.*`, the Maxwell paths in `mmvq.cu`, `mmq.*`, `mmid.cu`, `cpy.cu`, `norm.cu`, `ggml-cuda.cu`; the MTP runtime in `common/speculative.cpp` and `tools/server`; `packaging/`, `scripts/qwen4/` (except `draft_vocab.py`), `scripts/build-r3-sm52.sh`, `benches/`, `docs/DEPLOY.md`, `docs/qwen4/` | [average-user-887/llamaxwell-35](https://github.com/average-user-887/llamaxwell-35), branches `main` (at `14040bb`: R3 v5 plus 12 later commits) and `qwen4-perf-rc-20261211` | MIT |
| Qwen4 model support (`qwen4exp`) | backport of upstream llama.cpp PR 33626, done in llamaxwell-35 | MIT |
| GpuProfile (`occamy-profile.*`), Pascal port, two-card split, exact sampling (`common/sampling.*`, `src/llama-sampler.*`, `tests/test-sampling-candidates.cpp`), Qwen4 MoE window and `moe_qn`, GDN T2/T4 for Qwen4, HC_FRONT (`occamy-hcfront.*`), HC_UP v2/v3, reduced MTP draft head, `scripts/m40/`, `scripts/qwen4/draft_vocab.py`, `forge/`, `docs/m40forge/` | the m40forge contributors | MIT |

The m40forge changes start with one merge commit (`1ceef21`) on top of the two upstream branches (`main` at `14040bb` and
`qwen4-perf-rc-20261211` at `d71e2ce`). `git show 1ceef21` separates them: lines marked `++` are in neither upstream
branch. A plain `git diff` against one of the two also contains the work of the other. Later changes:
`git log 1ceef21..`. [docs/m40forge/KERNELS.md](docs/m40forge/KERNELS.md) lists kernels and switches by author.

## Ideas taken from others

- **Reduced draft vocabulary for the MTP head**: the idea comes from [Scream-P100](https://github.com/Megla123/Scream-P100)
  by Megla123 (MIT), which uses the draft vocabulary of [Strata](https://github.com/Niko1221/Strata) (Niko1221 and
  contributors) and [sFNX](https://github.com/johnfink8/sfnx) (johnfink8). m40forge copies no code or data from them: its
  token list is generated from the model's own tokenizer by `scripts/qwen4/draft_vocab.py`.

## Not included

Model weights, quantized or not, are not part of this repository. Their licenses are those of their publishers.

## Artwork

The header and social-preview pictures were generated with an image model and lettered by hand; the charts are drawn
directly from the measurements in [docs/m40forge/RESULTS.md](docs/m40forge/RESULTS.md).
