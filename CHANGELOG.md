# Changelog

Versions of m40forge. Speeds are in tokens per second on one Tesla M40 24 GB and one GTX 1080 Ti 11 GB; method and test
machine are in [docs/m40forge/RESULTS.md](docs/m40forge/RESULTS.md).

## v0.1.0 (December 2026)

First version. Based on llama.cpp b11552 and llamaxwell-35 (`main` at `14040bb`, which is R3 v5 plus 12 later commits, and
`qwen4-perf-rc-20261211`). Source only: no binaries, no model weights.

### Added on top of llamaxwell-35

- **Exact candidate sampling.** Sampling with temperature, top_k, top_p and penalties works on the top_k + penalty-window
  candidates instead of all 248,320 logits, with the same tokens for a fixed seed. Qwen3.6-35B-A3B class on the M40:
  73 -> 97. `LLAMA_COMPACT_PENALTIES=0` restores the old path.
- **GPU profiles and Pascal support.** The fused kernels also run on a GTX 1080 Ti (sm_61, `GGML_CUDA_OCCAMY_PASCAL=1`),
  and a layer split uses both cards over a PCIe x1 riser: 110 greedy and 106 with chat sampling for the Qwen3.6 class.
- **Qwen4-35B-A3B.** The R3 kernels merged into the Qwen4 branch, a fused MoE window for 1-4 rows, GDN verify kernels for
  2, 3 and 4 tokens, fused hyper-connection kernels (HC_FRONT, HC_UP v2/v3) and a reduced vocabulary for the MTP draft head
  (`LLAMA_MTP_DRAFT_VOCAB`). German prose on the M40: 42 -> 57.3. Both cards: 63.5 German, 75.4 code, 76.4 JSON.
- **Check modes** for the new kernels (`GGML_CUDA_OCCAMY_MOE_Q4_CHECK`, `GGML_CUDA_OCCAMY_GDN_T4_CHECK`) and
  `test-sampling-candidates`.
- **`forge/`**: model and GPU profiles, `build.sh`, `quantize.sh`, `check-model.py`, `serve.sh`, `bench.py`, an Ollama
  wrapper (tested with Ollama 0.40.22) and tests of these scripts.
- **`scripts/m40/`**: fat build (`52-real;61-real`), SASS comparison, greedy comparison, shortened test model.
- **`docs/m40forge/`**: results, how it works, kernels, limits, validation, adding a model, roadmap.

### Changed after the first commit

- Docs: the stock Ollama figures (46 decode, 305 prefill) were measured on both cards, not on the M40 alone.
- `check-model.py` no longer reports a mismatch for Qwen4 files made with the m40forge recipe: the hyper-connection
  matrices of the MTP layer are Q5_K there on purpose. It now also checks the merged `hc_*_down_inject` matrices.
- `serve.sh`: a command hidden in one value of a profile (`FORGE_MIN_FREE_MIB_GTX1080TI`) was executed, even with
  `--dry-run`. Profile values are never run as code now, and a test checks every key.
- The Ollama wrapper no longer ignores a config with CRLF line endings or without a newline at its end.
- Docs: two-card prefill for the Qwen3.6 class is 655, the figure of a build with the Qwen4 code, like this repository. The
  679 given before came from a build without it. The header picture now says which cards it compares, and
  [LIMITS.md](docs/m40forge/LIMITS.md) shows the arithmetic behind the floor for Qwen4.
- The workflows inherited from llama.cpp are gone. One small CI checks the scripts and a CPU build; it has no GPU.

### Known limits

- Greedy decoding on the M40 alone (104-106) is the speed of the upstream kernels; m40forge adds nothing there.
- Qwen4-35B-A3B does not reach 100 on these cards ([LIMITS.md](docs/m40forge/LIMITS.md)).
- The fused kernels fit two model shapes, Q4_0 weights, an F16 KV cache and one slot. Everything else runs on the stock
  llama.cpp kernels.
- CUDA 12.x only. Tested on one M40 and one GTX 1080 Ti; other cards are untested.
