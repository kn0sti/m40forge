# Instructions for coding agents

m40forge is a fork of [llamaxwell-35](https://github.com/average-user-887/llamaxwell-35), which is a fork of
[llama.cpp](https://github.com/ggml-org/llama.cpp) (base tag b11552). It runs two MoE models fast on a Tesla M40 (sm_52)
and a GTX 1080 Ti (sm_61). Read [README.md](README.md) first, then the page for your task.

| Task | Read | Code |
|---|---|---|
| Scripts, profiles, Ollama wrapper | the comments in the profile files | `forge/` |
| Kernels, switches, who wrote what | [KERNELS.md](docs/m40forge/KERNELS.md), [HOW-IT-WORKS.md](docs/m40forge/HOW-IT-WORKS.md) | `ggml/src/ggml-cuda/` |
| Exact sampling | [HOW-IT-WORKS.md](docs/m40forge/HOW-IT-WORKS.md#exact-sampling) | `common/sampling.*`, `src/llama-sampler.*` |
| New model or card | [ADDING-A-MODEL.md](docs/m40forge/ADDING-A-MODEL.md) | `forge/models/`, `forge/gpus/` |
| Checking a build | [VALIDATION.md](docs/m40forge/VALIDATION.md) | `scripts/m40/` |

## Rules

- The rules in [CONTRIBUTING.md](CONTRIBUTING.md) apply: M40 path bit-identical, new kernels opt-in, no number without its
  method, credit sources in [NOTICE.md](NOTICE.md).
- **Never change a measured value** in README, RESULTS or LIMITS unless you have the new measurement. Do not round,
  extrapolate or fill gaps. If two values disagree, report it.
- Keep `LICENSE`, `NOTICE.md`, `AUTHORS`, `licenses/`, `docs/upstream/` and the copyright notices in files as they are,
  except to add to them.
- Most of the tree is unmodified llama.cpp. Keep changes there small: every changed line makes the next update harder.
- Set `GGML_CUDA_OCCAMY_DEBUG` only for debugging: any value turns it on, even `0`, and it slows decoding.
- Do not push, open pull requests, comment or publish releases unless the user asks for exactly that.
- Text and comments: ASCII, short, plain English.

## Checks

```bash
python3 forge/tests/test_forge.py        # scripts and profiles, no GPU needed
forge/scripts/serve.sh MODEL --model FILE.gguf --dry-run        # shows environment and command (needs the cards or FORGE_GPU_M40=0)
forge/scripts/build.sh                   # needs CUDA 12.x; without it use the CPU build from .github/workflows/ci.yml
```

Without the cards you can check scripts, sampling and the CPU build, not the kernels. Say so instead of assuming they work.

`skills/` comes from llama.cpp and describes the rules of that project.
