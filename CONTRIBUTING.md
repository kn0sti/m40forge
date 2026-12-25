# Contributing

m40forge is a small fork with a narrow goal: MoE models fast on old NVIDIA cards, with numbers that can be checked. Bug
reports, measurements from other cards and pull requests are welcome.

## Where a change belongs

| Change | Place |
|---|---|
| Profiles, scripts, benchmark client, Ollama wrapper, docs, the kernels m40forge added ([KERNELS.md](docs/m40forge/KERNELS.md)) | here |
| General llama.cpp features and bugs, other backends | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| The original Maxwell kernels, without m40forge parts | [average-user-887/llamaxwell-35](https://github.com/average-user-887/llamaxwell-35) |

Most useful right now:

- **Results from other cards.** Everything was measured on one Tesla M40 and one GTX 1080 Ti. A Tesla P40, a TITAN X/Xp or
  a Quadro M6000 would answer open questions. Use the issue form "Results on your card".
- **Open points in the [roadmap](docs/m40forge/ROADMAP.md).** For anything bigger than a fix, please open an issue first.
- **Another model**: [ADDING-A-MODEL.md](docs/m40forge/ADDING-A-MODEL.md) goes through the steps.

## Rules

1. **The Tesla M40 path stays bit-identical.** Upstream kernels compile to the same sm_52 code as before
   (`scripts/m40/sass-diff.py`), unless the change is meant to alter them and says so.
2. **New kernels are opt-in**: a switch that is off by default, a feature bit if the kernel needs certain hardware, and a
   check mode or test that compares it with a reference. The profiles turn it on.
3. **No number without its method**: card, driver, CUDA version, model and quantization, command, number of runs. If
   something was estimated or not tested, write that down.
4. **Credit the source.** Code or ideas from elsewhere go into [NOTICE.md](NOTICE.md); existing notices stay.
5. **No model weights, keys or personal paths** in the repository.

## Before a pull request

```bash
python3 forge/tests/test_forge.py                     # forge scripts, needs no GPU
shellcheck -x -P SCRIPTDIR -S warning forge/scripts/*.sh forge/integration/ollama/llama-server.wrapper
forge/scripts/build.sh                                # both archs; also runs test-sampling-candidates
```

CI runs the script checks and a CPU build with the sampling, batch and state tests. It has no GPU, so kernel changes need a
run on a real card: the check modes and `test-backend-ops` from [VALIDATION.md](docs/m40forge/VALIDATION.md), and
`forge/bench/bench.py` before and after.

Code style is that of llama.cpp: 4 spaces, brackets on the same line, `void * ptr`, `snake_case`, ASCII only, short
comments, no new dependencies. Details:
[llama.cpp coding guidelines](https://github.com/ggml-org/llama.cpp/blob/b11552/CONTRIBUTING.md#coding-guidelines).

## AI-assisted code

Is fine; m40forge itself was written with AI help (see the commit trailers). Say in the pull request what it was used
for, read and test what you submit, and be ready to explain it.

## License

Contributions are under the [MIT license](LICENSE), like the rest of the repository.
