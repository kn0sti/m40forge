# Validation guide

How to check that an m40forge build does what it claims: the Tesla M40 computes exactly what the upstream
llamaxwell-35 kernels computed, the GTX 1080 Ti runs the same fused paths correctly, the two-card split engages every
window on both cards, and the new Qwen4 kernels match their references. Every check here uses tools in this repository;
none needs a profiler (nvprof metrics do not work with driver 580 on these cards, and Nsight Compute does not support
Maxwell or Pascal).

Tools:

| Tool | What it does |
|---|---|
| `scripts/m40/build-fat.sh` (via `forge/scripts/build.sh`) | builds `52-real;61-real` and writes `<build>/m40-check/`: ELF list, resource usage, per-arch SASS, registers of the persistent kernels |
| `scripts/m40/sass-diff.py OLD.txt NEW.txt [--filter RE]` | per-kernel SASS comparison of two builds (exit 0 = identical) |
| `scripts/m40/greedy-compare.py run / compare` | greedy tokens and top-k log-probs from a running llama-server, then a bitwise comparison of two runs |
| `scripts/m40/shorten-model.py IN OUT --layers 8` | a shortened GGUF (first k layers + MTP block + head) that fits a GTX 1080 Ti alone |
| `GGML_CUDA_*_CHECK=N` switches | built-in check modes: the fused kernel runs next to the stock nodes (and, where it exists, next to a reference kernel or an FP64 host reference) |
| `test-backend-ops`, `test-sampling-candidates` | op-level tests (`test-sampling-candidates` runs on the CPU during the build) |

## Observed on our cards (December 2026)

Tesla M40 24 GB + GTX 1080 Ti 11 GB, driver 580, CUDA 12.4, gcc 13.

| Check | Result |
|---|---|
| M40 output of the fat build vs. the upstream sm_52 build (greedy, Qwen3.6 class) | bit-identical |
| SASS of the R3 kernels after merging R3 into the Qwen4 tree | identical to the R3 build (sm_52 and sm_61) |
| Qwen4 MoE window, 1-2 rows (`GGML_CUDA_OCCAMY_MOE_Q4_CHECK`) | fused closer to the FP64 reference than the stock path in 479/479 rows; two-row kernel bitwise equal to per-row `moe_v3` |
| Qwen4 MoE window, 3-4 rows (`moe_qn`, same check) | fused closer to FP64 in 721/721 rows (fused rms rel 7e-6 vs. stock 2.8e-2); bitwise equal to per-row `moe_v3` in all 644 rows compared |
| Qwen4 GDN verify window, 3-4 tokens (`GGML_CUDA_OCCAMY_GDN_T4_CHECK`) | bitwise equal to the chain of single-token launches in 540 windows |
| Exact sampling (`test-sampling-candidates`, 300 configurations) | candidate path bitwise equal to the full path; end-to-end text identical with a fixed seed |
| Two cards vs. M40 alone, own 54-task set, run twice | 99/108 vs. 100/108 ([RESULTS.md](RESULTS.md#quality)) |
| Perplexity and KLD (2.3, 3.2, 4.3) | procedure only, no result published yet |

---

## 0. What the Pascal port changes

| Area | Change | M40 (cc 520) | GTX 1080 Ti (cc 610) |
|---|---|---|---|
| Build | `52-real;61-real`, `GGML_SCHED_MAX_COPIES=1` | same sm_52 SASS | its own sm_61 SASS, no JIT |
| GpuProfile (`occamy-profile.cu/.cuh`) | every `cc == 520`, `sm == 24`, `grid == 72`, `dim3(24,2)` gate becomes a feature bit per device | all features on, `q2x = 24` | without a switch: no occamy kernel |
| `GGML_CUDA_OCCAMY_PASCAL=1` | releases the arch-neutral paths on non-Maxwell devices | - | fused MoE/GDN/FA, Q2 cohorts `dim3(28,2)`, sparse FA, GEMM FA, compact readback, head rowpack, gate copy, gate Q8x2, HC_UP, Qwen4 MoE |
| Maxwell knobs | `GGML_CUDA_MMVQ_SM52`, `HEAD_ROWPACK_N1_XMAD_SM52`, `MMQ_XMAD_SM52`, `FA_MAXWELL_TUNE`, MMVQ warp table only on cc 5.x | unchanged | dp4a / upstream paths, upstream warp table (4 warps) |
| FA launch state (`fattn-occamy.cu`, `-sparse.cuh`) | split count, occupancy, PIPE/ADDR per device instead of once for the first card | same values | its own values (28 SMs) |
| Rejections | real MoE/GDN blocks that cannot be fused are logged once per device, also without DEBUG | new log lines possible (2.4) | same |
| Engaged paths | `occamy-profile: device N: <path> engaged` once per path and device | | |

### Feature bits

| Name | Path | Switch | M40 | 1080 Ti + `PASCAL=1` |
|---|---|---|---|---|
| `moe` | fused MoE window (`moe_v2/v3`, also the Qwen4 HC window) | `GGML_CUDA_OCCAMY_FUSED` | on | on |
| `gdn` | fused GDN window (`gdn_fused*`, `gdn_fused2`, `gdn_fusedT`) | `GGML_CUDA_OCCAMY_GDN` | on | on |
| `fa` | occamy decode FA (split-K, MROW, FA2, 2CALL, KVQ8) | `GGML_CUDA_OCCAMY_FA`, `..._FA_MROW` | on | on |
| `q2_cohort` | `moe_q2_cohorts/down4`, grid `dim3(q2x,2)` | `..._MOE_Q2_COHORTS`, `..._Q2_DOWN4` | on | on |
| `gdn_q8` | Q8A/Q8C (`gdn_fused2<2/3>`, XMAD dot) | `..._GDN_T2_Q8A/Q8C` | on | off |
| `state_direct` | two-sequence direct GDN state | `..._GDN_STATE_DIRECT` | on | off |
| `fa_sparse` | sparse decode FA from 8192 keys | `..._FA_SPARSE` | on | on |
| `fa_gemm` | GEMM prefill FA (cuBLAS), also the Qwen4 `n_kv_max` sparse hint | `GGML_CUDA_FA_MAXWELL_GEMM` | on | on |
| `compact` | 16-byte argmax readback | `LLAMA_OCCAMY_COMPACT_*` | on | on |
| `head_rowpack` | row-packed vocab head, stock Q4_0 dot (dp4a on 610) | `GGML_CUDA_HEAD_ROWPACK_SM52` | on | on |
| `xmad_mmvq` | XMAD MMVQ + XMAD head | `GGML_CUDA_MMVQ_SM52`, `..._N1_XMAD_SM52` | on | never (cc 5.x only) |
| `xmad_mmq` | XMAD MMQ + token-Q8 MMQ | `GGML_CUDA_MMQ_XMAD_SM52` | on | never (sm_52 SASS only) |
| `mmq_compact` | compact expert tiles / tails (prefill) | `GGML_CUDA_MMQ_COMPACT_SM52` | on | off |
| `maxwell_fusion` | MMVQ fusion on cc <= Pascal | `GGML_CUDA_MAXWELL_FUSION` | on | off |
| `gate_copy` | packed gate extraction (plain copy) | `GGML_CUDA_GATE_COPY` | on | on |
| `gate_q8x2` | gate + q8_1 for 2 rows | `GGML_CUDA_GATE_Q8X2` | on | on |
| `route8` | top-8 routing (prefill) | `GGML_CUDA_MMQ_ROUTE8_SM52` | on | off |
| `gdn_smem_prefill` | GDN prefill tiles | `GGML_CUDA_GDN_SMEM_PREFILL_TILE8` | on | off |
| `hc_up` (18) | Qwen4 hyper-connection kernels: `hc_*_up` folded into `DSV4_HC_PRE`, HC mixer front | `GGML_CUDA_OCCAMY_HC_UP_FUSE`, `GGML_CUDA_OCCAMY_HC_FRONT` | on | on |
| `moe_q4` (19) | Qwen4 MoE window (1-4 rows) | `GGML_CUDA_OCCAMY_MOE_Q4` | on | on |

Masks: M40 `features 0xfffff`; GTX 1080 Ti with `PASCAL=1` `0xcc3cf`, without it `0x00000 [none]`.

Overrides (testing only):

- `GGML_CUDA_OCCAMY_DEV<n>_FEATURES=+gdn_q8,-fa_sparse` edits, `=moe,gdn` or `=0x3` replaces, `all`, `none`.
  `<n>` is the ggml device number (`CUDA<n>`, after `CUDA_VISIBLE_DEVICES`). Features the build cannot run on that
  device (`xmad_*` on 610) are dropped and logged.
- `GGML_CUDA_OCCAMY_DEV<n>_Q2X=N`: blocks per token cohort of the Q2 kernels (default: SM count). Admission checks
  `2*N <= SMs x blocks/SM`, else `ready=0`.
- `GGML_CUDA_OCCAMY_LOG_REJECT=0`: silences the rejection and engagement lines.

Generic and ungated (they act on both cards): `Q8_REUSE`, `NORM_Q8`, `CONCAT_T`, `SMALLFUSE`, `HOSTGAP`, `GDN_COLS`,
`MAXWELL_GRAPHS` (all cc < 700), the MTP and server switches.

---

## 1. Build

```bash
export CC=gcc-13 CXX=g++-13 NVCC=/usr/local/cuda/bin/nvcc

# A: reference = upstream, sm_52 only, same flags (script from this tree, --src points at the upstream checkout)
#    Qwen3.6 class: upstream main at the fork point (14040bb); Qwen4: upstream qwen4-perf-rc-20261211 (d71e2ce)
git worktree add ../ref 14040bb
scripts/m40/build-fat.sh --src ../ref --build ../ref/build-52 --arch 52-real --copies 4

# B: this tree, sm_52 only (for the SASS comparison with A)
scripts/m40/build-fat.sh --build build-52 --arch 52-real --copies 4

# C: this tree, fat binary (what you run)
forge/scripts/build.sh            # = build-fat.sh --build build-fat --arch "52-real;61-real" --copies 1
```

Default targets: `llama-server llama-quantize llama-perplexity test-backend-ops test-sampling-candidates
llama-gguf-split` (`--targets` changes them; a test the checkout does not have is skipped with `note:`). A tree that
contains `qwen4exp` is built without SLIM (`slim=OFF` in the first line): Qwen4 needs the q8_0 FA and non-Q4_0 MMQ
instances. Expected for C: `ELF images per arch` lists `sm_52` and `sm_61`, `test-sampling-candidates: OK (configs
300, ... all identical)`, no `FAIL`. `grep GGML_SCHED_MAX_COPIES build-fat/CMakeCache.txt` must show `1`.

Registers decide whether the fast paths are admitted on sm_61:

```bash
grep -E 'moe_q2|moe_v3|moe_qn|gdn_fused|occamy_hcup|ofa_decode' build-fat/m40-check/occamy-kernels.txt
```

- `moe_q2_cohorts`, `moe_q2_down4`, `moe_qn`: `REG <= 64` and `LOCAL 0`, else `Q2_COHORT ... ready=0`.
- `gdn_fused<...,1>` (REPACK), `gdn_fused2`, `gdn_fusedT`: `REG <= 80` (3 blocks/SM). `LOCAL > 0` means spills
  (correct, slower). With 2 blocks/SM the T2 grid on 28 SMs is too small and T2 turns itself off
  (`t2 variant 2 blocks/SM -> grid 0`).

Observed with nvcc 12.4: the HC MoE variants use 62-64 registers on both archs without spills (2 blocks/SM),
`gdn_fusedT<3>` 79 and `gdn_fusedT<4>` 72 registers (3 blocks/SM), `moe_qn` 61 (HC = 1) / 63 (HC = 2).

---

## 2. The M40 stays bit-identical

### 2.1 SASS

```bash
python3 -I scripts/m40/sass-diff.py ../ref/build-52/m40-check/sass-sm_52.txt build-52/m40-check/sass-sm_52.txt
```

A vs. B for the Pascal port alone: `different 0 only-old 0 only-new 0` (it changes no sm_52 device code). For the full
tree, which adds kernels, restrict the comparison to the upstream kernels:

```bash
python3 -I scripts/m40/sass-diff.py ../ref/build-52/m40-check/sass-sm_52.txt build-fat/m40-check/sass-sm_52.txt \
    --filter 'occamy|moe_|gdn_|ofa_|head_|mul_mat_vec_q|gate_copy|scan_tiles|finish_rows'
```

Without a filter, kernels with `NO_DEVICE_CODE` text can differ (`mul_mat_q...`, `flash_attn_tile...`): the text holds
the architecture list (`520` vs. `520,610`), a string in a dead branch.

### 2.2 Greedy tokens and log-probs (server, M40 alone)

Same model, same prompt (about 2,000 tokens of text; for Qwen4 below 2,048 tokens, since longer prefills are not
deterministic upstream), first build A, then build C, only the M40 visible:

```bash
FORGE_GPU_M40=<M40 index or UUID> forge/scripts/serve.sh qwen35moe --model $M --gpus m40 --port 8099 --bin ../ref/build-52/bin
python3 -I scripts/m40/greedy-compare.py run --url http://127.0.0.1:8099 --prompt-file prompt.txt --n 2000 --n-probs 5 --out a.json
# stop the server, start it again with --bin build-fat/bin, then:
python3 -I scripts/m40/greedy-compare.py run --url http://127.0.0.1:8099 --prompt-file prompt.txt --n 2000 --n-probs 5 --out c.json
python3 -I scripts/m40/greedy-compare.py compare a.json c.json
```

Expected: `identical prefix 2000/2000`, `log-probs ... 2000/2000 positions bit-identical, max |diff| 0.000e+00`.
`--n-probs` turns the compact readback off (full logits), the kernels are the same. Then the same run without
`--n-probs` (compact readback on): identical tokens, speed within +-0.5 % over 3 runs. For a switch the reference build
does not know, set it to 0 for both runs (`GGML_CUDA_OCCAMY_MOE_Q4=0 ...`).

### 2.3 More M40 checks

- Perplexity through the decode kernels (one token per ubatch -> MoE/GDN/FA with nt = 1; `-ub 2` -> Q2 cohorts, FA2),
  with the profile environment (`forge/scripts/serve.sh ... --dry-run` prints it):
  ```bash
  CUDA_VISIBLE_DEVICES=<M40> build-fat/bin/llama-perplexity -m $M -f text.txt -c 512 --chunks 4 -b 512 -ub 1 -ngl 999 -fa on
  ```
  Builds A and C: every `[i]` value and the final value must agree in all digits; the same with `-ub 2`. With `-ub 2`,
  `occamy-gdn: window rejected: n_rs != n_seqs or noncontiguous ids (device 0)` is expected: two tokens of one sequence
  without MTP snapshots are no T2 window, that GDN layer runs on the stock kernels.
- `test-backend-ops`, builds A and C, same pass/fail list:
  ```bash
  CUDA_VISIBLE_DEVICES=<M40> build-fat/bin/test-backend-ops test -b CUDA0 -o OCCAMY_GDN_T2,FLASH_ATTN_EXT,GATED_DELTA_NET,MUL_MAT,MUL_MAT_ID --output csv > m40-c.csv
  ```

### 2.4 M40 log lines (build C)

```
occamy-profile: device 0 "Tesla M40 24GB" cc 520 sass 520 nsm 24 ... class maxwell-cert pascal 0 q2x 24 features 0xfffff [moe,gdn,...,moe_q4]
ggml_cuda: occamy FA pipe mode 3 (blocks/SM .., flag-off ..) device=0
```

Unchanged against build A: `Q2_COHORT residency device=0 sm=24 ... ready=1`, `Q2_DOWN4 residency ... ready=1`,
`N82_ADMISSION ... grid=72 admitted=1`, `occamy-gdn: t2 variant 3 blocks/SM -> grid 72`, `r3_engaged_*`,
`r3_cuda_graphs`, `mv1_host`. Must not appear on the M40: `occamy-profile: device 0 cc 520: ... blocked`.

May appear (old behaviour, now visible): `occamy-fused: window rejected: unexpected mul_mat (device 0)`. That is a
Q8_0 shared expert in the 2-token verify; with a Q4_0 shared expert (the m40forge recipe) the line goes away. Any other
new `window rejected` line: check build A with `GGML_CUDA_OCCAMY_DEBUG=1`; if the same reason shows there, it is old
behaviour.

---

## 3. GTX 1080 Ti alone

### 3.1 Shortened model (fits 11 GB)

```bash
python3 -I scripts/m40/shorten-model.py $M short8.gguf --layers 8   # blk.0-7 (6 GDN + 2 attention) + MTP (blk.40 -> blk.8) + head, ~5 GB
```

Same kernels and shapes, fewer layers. With 8 instead of 40 layers `LLAMA_MTP_LAST_QUERY` and the compact readback do
not engage (they check `n_layer == 40` or the model type), everything else does. Split GGUFs (the Qwen4 requant) must
be merged first: `build-fat/bin/llama-gguf-split --merge FIRST-SHARD.gguf full.gguf`. For `qwen4exp` the engram table
(`per_layer_token_embd`, about 10.7 GiB) stays in the file and in host memory via `-ot per_layer_token_embd=CPU`; keep
`--layers` above the PLE layer index.

### 3.2 Procedure

Only the 1080 Ti visible, profile environment, `--ctx 8192`:

1. **Without `GGML_CUDA_OCCAMY_PASCAL`** (stock on the 1080 Ti): log line
   `occamy-profile: device 0 "NVIDIA GeForce GTX 1080 Ti" cc 610 sass 610 nsm 28 ... class other pascal 0 ... features 0x00000 [none]`
   and once per requested path `... blocked (feature ... off; GGML_CUDA_OCCAMY_PASCAL=1 releases the arch-neutral paths)`.
   Greedy run -> `stock610.json` (reference on the same card).
2. **`GGML_CUDA_OCCAMY_PASCAL=1`**: profile `features 0xcc3cf [moe,gdn,fa,q2_cohort,fa_sparse,fa_gemm,compact,head_rowpack,gate_copy,gate_q8x2,hc_up,moe_q4]`.
   Expected: `Q2_COHORT residency device=0 sm=28 active=2 ... ready=1`, `occamy-gdn: repack variant 3 blocks/SM -> grid 84`,
   `t2 variant 3 blocks/SM -> grid 84`, `... GGML_CUDA_OCCAMY_GDN_T2_Q8A blocked (feature gdn_q8 off ...)` with
   `N82_ADMISSION ... admitted=0` (intended), `GGML_CUDA_MMVQ_SM52 blocked (... not runnable ...)` (intended: dp4a
   instead of XMAD), FA lines with `device=0`. No `window rejected` line. Greedy run -> `fused610.json`;
   `compare stock610.json fused610.json` shows where fused and stock diverge (rounding; an early divergence, under
   50 tokens, would be suspicious).
3. **Check modes** (fused against stock on the same device). They synchronize internally, so CUDA graphs off
   (`GGML_CUDA_MAXWELL_GRAPHS=0` or `GGML_CUDA_DISABLE_GRAPHS=1`) and `--mtp 0`, so that every MoE/GDN window has 1 token:
   - `GGML_CUDA_OCCAMY_CHECK=64` -> `occamy-fused CHECK <tensor>: max_abs ... max|ref| ... rel ...` (MoE, nt = 1)
   - `GGML_CUDA_OCCAMY_GDN_CHECK=64` -> `occamy-gdn CHECK ...: out ... rel ... | state ... | conv ...` and `occamy-gdn QKVREF ...`
   - `GGML_CUDA_MOE_V3_CHECK=64` -> `occamy-fused MOE_V3 CHECK ... bitwise-diff 0 / 2048` (v2 vs. v3, expected 0)
   - `GGML_CUDA_OCCAMY_FA=2` -> `occamy_fa_cmp ... max_rel ...` (1-row FA, the stock output stays)
   - `GGML_CUDA_OCCAMY_FA_MROW=2` (with MTP) -> `occamy_fa_mrow_cmp ... max_rel ...` (2-4 rows)
   - `GGML_CUDA_OCCAMY_FA_SPARSE=2` (context >= 8192) -> `occamy_sparse_approx_error ...` (approximation, not exact)
   - `GGML_CUDA_GATE_COPY_CHECK=16` -> `gate-copy CHECK ...: bits=0`
   Run the same on the M40 with the same shortened model; the relative errors must have the same order of magnitude.
4. **`test-backend-ops`** on the 1080 Ti with `GGML_CUDA_OCCAMY_PASCAL=1`:
   ```bash
   CUDA_VISIBLE_DEVICES=<1080Ti> GGML_CUDA_OCCAMY_PASCAL=1 build-fat/bin/test-backend-ops test -b CUDA0 \
       -o OCCAMY_GDN_T2,FLASH_ATTN_EXT,GATED_DELTA_NET,MUL_MAT,MUL_MAT_ID
   ```
   `OCCAMY_GDN_T2` needs `GGML_CUDA_OCCAMY_GDN{,_QKREUSE,_PCSHARE,_REPACK,_T2}=1`, the MROW FA cases
   `GGML_CUDA_OCCAMY_FA=1 GGML_CUDA_OCCAMY_FA_MROW=1`, the GEMM FA cases `GGML_CUDA_FA_MAXWELL_GEMM=1`. There is no
   fused-MoE test case yet (see ROADMAP); use the check modes above.
5. **M40 vs. 1080 Ti** on the shortened model: `compare m40.json fused610.json` and `llama-perplexity
   --kl-divergence-base` (M40) / `--kl-divergence` (1080 Ti); target: mean KLD < 1e-4, top-1 > 99.5 %. Bit identity is
   not expected (the FA split count depends on the SM count, MMVQ/MMQ use dp4a on 610).

---

## 4. Two cards: GTX 1080 Ti in front, M40 behind

### 4.1 Start

```bash
forge/scripts/serve.sh qwen35moe --model $M --gpus m40+1080ti --port 8099     # add --dry-run to see what it sets
```

It sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<1080 Ti>,<M40>` (CUDA0 = 1080 Ti, CUDA1 = M40),
`GGML_CUDA_OCCAMY_PASCAL=1` and `-sm layer -ts 35,65` (qwen35moe) or `-ts 40,60` (qwen4exp). The last card gets the
MTP layer and the head, so the M40. If something else uses memory on the 1080 Ti, start lower (`--split 30,70`) and
watch `nvidia-smi`.

Check in the log: `Device 0: NVIDIA GeForce GTX 1080 Ti, compute capability 6.1`, `Device 1: Tesla M40 24GB, compute
capability 5.2`, a smaller `CUDA0 model buffer size` and the `CUDA1 model buffer size`; with `-lv 4`,
`load_tensors: layer N assigned to device CUDA0/CUDA1`. The line `pipeline parallelism enabled` can appear; with
`GGML_SCHED_MAX_COPIES=1` there is still only one input copy.

### 4.2 Log lines that show every window engaged

```
occamy-profile: device 0 "NVIDIA GeForce GTX 1080 Ti" cc 610 sass 610 nsm 28 ... class other pascal 1 q2x 28 features 0xcc3cf [...]
occamy-profile: device 1 "Tesla M40 24GB" cc 520 sass 520 nsm 24 ... class maxwell-cert pascal 1 q2x 24 features 0xfffff [...]
Q2_COHORT residency device=0 sm=28 ... ready=1      Q2_COHORT residency device=1 sm=24 ... ready=1
Q2_DOWN4 residency device=0 sm=28 ... ready=1       Q2_DOWN4 residency device=1 sm=24 ... ready=1
occamy-gdn: t2 variant 3 blocks/SM -> grid 84       occamy-gdn: t2 variant 3 blocks/SM -> grid 72
N82_ADMISSION ... grid=84 admitted=0 (1080 Ti, intended)   N82_ADMISSION ... grid=72 admitted=1 (M40)
ggml_cuda: occamy FA2 (n_q=2) ... device=0         ggml_cuda: occamy FA2 (n_q=2) ... device=1
```

`blocked` lines only for device 0 and only for `gdn_q8`, `xmad_mmvq`, `xmad_mmq`, `mmq_compact`, `route8`,
`gdn_smem_prefill`, `state_direct` (with `-np 2`). **No** `window rejected ... (device N)` line; in particular
`leaf input not in this device's plain CUDA buffer` or `weight not in plain CUDA buffer` would mean a window spans the
card boundary or weights are not in the device buffer.

On a clean exit (SIGINT): `mv1_host: rounds=R ...`; `r3_engaged_moe: persist_scratch2=P ...` with P about 40*R;
`r3_engaged_gdn: q8c=0 q8a=A fp32=F` with A + F about 30*R and F/(A+F) about the share of GDN layers on the 1080 Ti;
`r3_cuda_graphs: ... replays` much larger than `captures` (graphs replay on both cards, `arch_off=0`). The counters
are per process, not per card.

### 4.3 Quality and speed

- Greedy against the M40 alone: `compare m40.json two.json` -> top-1 agreement over 2,000 tokens; KLD on 4-8K tokens
  of text < 1e-4.
- Speed: `python3 -I forge/bench/bench.py --url http://127.0.0.1:8099` (greedy, chat sampling, prefill of ~7.6K
  tokens, 3 runs each).
- A/B `GGML_CUDA_OCCAMY_HOSTGAP=0/1` (HOSTGAP was validated upstream for one card; the output must not change).
- Temperature and power of both cards (`nvidia-smi dmon`); link: `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv`.

---

## 5. Qwen4 (`qwen4exp`)

### 5.1 Paths and bits

| Path | Switch | Bit | M40 | 1080 Ti + `PASCAL=1` |
|---|---|---|---|---|
| GDN Q4 window (starts at the `attn_qkv_gate` matmul, 1-4 sequences) | `GGML_CUDA_OCCAMY_GDN=1`, `..._GDN_Q4` (default on) | `gdn` | on | on |
| GDN Q4 T2: the MTP1 verify (one sequence, 2 tokens, `gated_delta_net` K = 2) as one `gdn_fused2<1,1>` launch | `GGML_CUDA_OCCAMY_GDN_T2=1` (+ REPACK/QKREUSE/PCSHARE); `GGML_CUDA_OCCAMY_GDN_Q4_T2=0` opts out | `gdn` | on | on |
| GDN T4: 3/4-token verify as one `gdn_fusedT<3|4>` launch | `GGML_CUDA_OCCAMY_GDN_T4=1` | `gdn` | on | on |
| Qwen4 MoE window, 1-2 tokens (router `MUL_MAT` to the `ffn_out` `ADD`) | `GGML_CUDA_OCCAMY_FUSED=1` + `GGML_CUDA_OCCAMY_MOE_Q4=1` (+ Q2 switches for the two-row kernels) | `moe_q4` | on | on |
| Qwen4 MoE window, 3-4 tokens (`moe_qn<HC, R>`) | `GGML_CUDA_OCCAMY_MOE_Q4_R4=1` | `moe_q4` | on | on |
| Upstream HC MoE window (not recommended upstream, KLD 0.06) | `GGML_CUDA_OCCAMY_MOE_HC=1` | `moe` | on | on |
| `hc_*_up` Q8_0 folded into `DSV4_HC_PRE` | `GGML_CUDA_OCCAMY_HC_UP_FUSE=1` (`HC_UP_V3=1`: v3 kernel, up to 4 tokens) | `hc_up` | on | on |
| HC mixer front: `RMS_NORM -> MUL -> MUL_MAT(Q8_0 hc_*_down) -> SCALE -> SILU` | `GGML_CUDA_OCCAMY_HC_FRONT=1` (`=2` also folds the previous `SIGMOID -> SCALE -> DSV4_HC_POST`), `..._HC_FRONT_KERNEL=2/3/4` | `hc_up` | on | on |
| 2-row verify FA (MROW/FA2) on QSA nodes (dense with mask, exact) | `GGML_CUDA_OCCAMY_FA_MROW=3` (F16 KV only) | `fa` | on | on |
| Compact argmax readback (greedy, built-in MTP, one slot) | `LLAMA_OCCAMY_COMPACT_READBACK=1`, `LLAMA_OCCAMY_COMPACT_DRAFT=1` | `compact` | on | on |
| Reduced MTP draft head | `LLAMA_MTP_DRAFT_VOCAB=<list>` (`_MODE=shadow` counts drafts off the list) | - | - | - |
| Occamy decode FA / KVQ8 (q8_0 K) | `GGML_CUDA_OCCAMY_FA=1`, `GGML_CUDA_OCCAMY_KVQ8=1` | `fa` | on | on |
| GEMM prefill FA incl. the `n_kv_max` hint | `GGML_CUDA_FA_MAXWELL_GEMM=1`, `..._SPARSE=1` | `fa_gemm` | on | on |

Deliberately not used for Qwen4: one token with K = 2 (stock, as R3 does for Qwen3.6), Q8A/Q8C (`G = 0` only),
`LLAMA_MTP_CACHE_ONLY`/`LLAMA_MTP_LAST_QUERY` (graphs exist only in `qwen35moe`), sparse FA on nodes with `n_kv_max`
(blocked: the node is already reduced to its selected keys). The MTP block `blk.40` stays on stock kernels when its
experts are Q5_K (the recipe default): `occamy-fused: window rejected: Qwen4 window: experts not Q4_0 (K-quant MTP
block) (device N)` once per card is intended.

### 5.2 Log lines (two cards, first request)

```
occamy-profile: device 0 "NVIDIA GeForce GTX 1080 Ti" ... features 0xcc3cf [...,hc_up,moe_q4]
occamy-profile: device 1 "Tesla M40 24GB" ... features 0xfffff [...]
occamy-gdn: repack variant 3 blocks/SM -> grid 84 ...        occamy-gdn: repack variant 3 blocks/SM -> grid 72 ...
occamy-gdn: q4 t2 variant N blocks/SM -> grid G              (one per card)
occamy-profile: device 0: fused GDN_Q4 window engaged          occamy-profile: device 1: fused GDN_Q4 window engaged
occamy-profile: device N: fused GDN_Q4 T2 verify window (gdn_fused2<1,1>) engaged
occamy-profile: device N: fused Qwen4 MoE window (2-token verify) engaged
Q2_DOWN4_HC residency device=N ... ready=1
occamy-profile: device 0: HC_UP fusion engaged                 occamy-profile: device 1: HC_UP fusion engaged
occamy-profile: device N: occamy FA2 2-row verify FA engaged
```

The `repack variant` / `q4 variants` lines carry no device number: one per card, recognisable by the grid (x 28 or
x 24). At exit: `r3_engaged_gdn_q4: t2=...`, `q4_engaged_moe: nt1=... nt2=... q2_down4=... q2_cohorts=... v3_rows=...`
(host launches; with CUDA graphs only the captures). With MTP the line `occamy-gdn: window rejected: n_rs != n_seqs
...` must no longer appear (except for rare single-token steps). Must not appear: `leaf input not in this device's
plain CUDA buffer`, `weight not in plain CUDA buffer`, `external computed input inside window`, or `fused GDN_Q4 window
engaged` for one card only.

### 5.3 Qwen4 MoE check mode

`GGML_CUDA_OCCAMY_MOE_Q4_CHECK=N` (needs `GGML_CUDA_DISABLE_GRAPHS=1`): the first N windows run fused into a scratch
buffer; with two rows each row also runs through `moe_v3` (bitwise comparison, expected 0); with 3/4 rows every row is
compared bitwise with `moe_v3`. Then the stock nodes write the real output (the model continues on stock values) and the
host computes an FP64 reference of the block (unquantized activations, FP64 top-8). Per row: `occamy-fused Q4 CHECK
<tensor> row r/nt (...): ... fused-stock ... | vs FP64: fused ..., stock ... | top8 margin ...`; at exit
`occamy-fused Q4 CHECK summary: ... fused closer to FP64 in k/n rows ...` and `3/4-row vs v3 bitwise-diff 0 in n rows`.

All three MoE kernels compute a row with the same arithmetic (`moe_v3<true,false,HC>`; down sum in the
`moe_q2_down4` order). `moe_qn` reads every expert of the union of the R top-8 sets once (router and shared gate rows
once for all rows, gate/up rows dotted with every row that chose the expert, down rows staged by loader warps).
Admission (residency, stream != 0, grid >= 47 blocks) failing means one `moe_v3` launch per row. Resources: 2 blocks/SM;
at R = 4 only 10 of 16 warps get a buffer in the gate/up phase (shared memory limit).

### 5.4 GDN-T4 check mode

`GGML_CUDA_OCCAMY_GDN_T4_CHECK=N` (needs `GGML_CUDA_DISABLE_GRAPHS=1`): the first N windows run (1) fused into a buffer,
(2) as a chain of n = 1 launches, (3) through the stock nodes (the model continues on stock); all touched state rows are
restored in between. Per token: `occamy-gdn T4 CHECK <tensor> tok j/nt s_copy r: vs n=1 chain diff words out 0 state 0
conv 0 | vs stock out max_abs ... rel ... | state ... | conv ...`; at the end `occamy-gdn T4 CHECK total: ... words
differ from the n=1 chain`. Per token the arithmetic is the n = 1 kernel `gdn_fused<0,1,1,0,1,1>` run as a chain
(token k+1 starts from the state after token k). Phase A and the `ssm_out` GEMV run in token pairs, phase B reads each
state tile once and writes one plane per token. A partial draft (fewer tokens than K) stays on stock.

### 5.5 HC_UP and HC_FRONT

There is no built-in check mode for HC_UP: use a greedy A/B `GGML_CUDA_OCCAMY_HC_UP_FUSE=0/1` on the same card and the
KLD (`llama-perplexity --kl-divergence-base` / `--kl-divergence`). `GGML_CUDA_OCCAMY_HC_FRONT_STATS=1` prints how many
front and bridge windows ran and how many bridges were refused for buffer overlap. The HC_FRONT v3 kernel reduces its
split-K partials in a fixed order, so its result is deterministic.

---

## 6. Limits of these checks

- `GGML_CUDA_OCCAMY_GDN_T2_Q8A_EVENTS=1` aborts with two cards (a single-card measurement tool).
- `q2_r2_stride` of the sparse FA needs `nsplit == 12` (the M6000 table); on 28 SMs nsplit is 14, so that special
  path stays off on the 1080 Ti while the general sparse FA runs.
- Diagnostic counters (`r3_engaged_*`, `q2_*`, `q4_engaged_*`) and check budgets are per process, not per card.
- HC_UP has no check mode; its release on sm_61 rests on A/B runs, no KLD result is published.
- A fused-MoE case in `test-backend-ops` is still missing.
