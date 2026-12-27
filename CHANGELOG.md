# Changelog

Versions of m40forge. Speeds are in tokens per second on one Tesla M40 24 GB and one GTX 1080 Ti 11 GB; method and test
machine are in [docs/m40forge/RESULTS.md](docs/m40forge/RESULTS.md).

## v0.1.1 (27 December 2026)

One changed setting in the Qwen3.6 profile, documentation and scripts; no kernel or runtime code changed.

### Changed

- **The `qwen35moe` profile now uses full attention** (`GGML_CUDA_OCCAMY_FA_SPARSE=0`). v0.1.0 took over an approximate attention
  from upstream that starts at 8,192 tokens of context. In our new test it found 23 of 30 facts in a 16k text and 11 of 30 at
  32k; full attention finds all 30, at the same speed at 16k and about 6 % less at 32k. **On v0.1.0, set the variable
  yourself.** Behind Ollama: change it in `forge/models/qwen35moe.env` and reload the model.

### Added

- `forge/bench/longctx.py` measures decode speed and recall at 4k to 32k context; results in
  [RESULTS.md](docs/m40forge/RESULTS.md#long-context).

### Corrected statements

- **Qwen4 prefill on two cards is up to 390**, not up to 488: the 488 was measured with MTP off.
- **The comparison with stock software now uses the same Q4_0 files.** Unmodified llama.cpp reaches 65 greedy and 53 with chat
  sampling for the Qwen3.6 class on both cards, and 47 for Qwen4. So m40forge is 1.7x, 2.0x and 1.4x as fast, not 2.3x and 1.5x:
  the rest of the older gap came from another quantization, Ollama's own split and the settings of the request
  ([RESULTS.md](docs/m40forge/RESULTS.md#against-unmodified-llamacpp-with-the-same-files)).
- **Stock Ollama on Qwen4**: 39-43 with one MTP draft. The 31 given before was Ollama's default of 4 drafts. m40forge is
  about 1.5x as fast, not 2.0x.
- **Stock Ollama on the Qwen3.6 class** (46) did not run with Ollama's defaults, but at temperature 0 with one draft and the
  model's presence penalty. The same request gives 107-108 here (2.3x), with another quantization.
- Greedy on the M40 alone is 103 (median of three runs), not 104.
- "Qwen4 will not reach 100" is our expectation, not a proof; [LIMITS.md](docs/m40forge/LIMITS.md) separates measured values from
  estimates.
- RESULTS lists the single runs behind its tables, the size of the quality tests, and what was not measured.

### Setup

- README: what you need before you start, model files that contain the MTP layer, a first request, common messages. New
  [FAQ](docs/m40forge/FAQ.md).
- `check-model.py`: a missing MTP layer is reported as what it is (the server will not start); new `--source` check before
  quantizing, which `quantize.sh` also runs; no more advice to requantize when that does not help.
- `build.sh`: picks a gcc that fits the CUDA version, checks cmake and g++ first.
- `serve.sh`: warns if the weights do not fit on the M40. The Ollama wrapper says so when it falls back to Ollama's binary.
- `bench.py`: clear messages for a missing server or prefill text; finds the license text on Arch Linux.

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
