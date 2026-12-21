#!/usr/bin/env bash
# Fat build for the two-card layer split: sm_52 SASS (Tesla M40) + sm_61 SASS (GTX 1080 Ti) in one libggml-cuda.
# Runs directly on the GPU host (no container). Same cmake flags as scripts/build-r3-sm52.sh / scripts/qwen4/build.sh, plus:
#   CMAKE_CUDA_ARCHITECTURES="52-real;61-real"  no PTX, no JIT: each card runs its own SASS
#   GGML_SCHED_MAX_COPIES=1                      no pipeline-parallel input copies (they change the graph inputs every
#                                                eval and keep CUDA graphs from replaying on the second card)
#   LLAMA_BUILD_UI=OFF, LLAMA_USE_PREBUILT_UI=OFF  no web UI build and no UI download
#   GGML_CUDA_OCCAMY_SLIM                        --slim auto (default): ON if the source tree has the option and no Qwen4
#                                                model (Q4_0-only MMQ, f16-f16 FA; the sm_61 card gets dp4a MMQ for prefill);
#                                                OFF for a tree with src/models/qwen4exp.cpp (Qwen4 needs the q8_0 FA and
#                                                non-Q4_0 MMQ instances: q8_0 K cache, Q8_0 hc_*, K-quant MTP block)
# --src builds another checkout with exactly the same flags (reference build of the old tree for the A/B checks).
# Targets that the checkout does not have (tests/test-*.cpp missing) are skipped with a note.
set -Eeuo pipefail
umask 022

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR=""
CUDA_ARCH="${LLAMAXWELL_CUDA_ARCH:-52-real;61-real}"
SLIM="${LLAMAXWELL_OCCAMY_SLIM:-auto}"
COPIES="${LLAMAXWELL_SCHED_MAX_COPIES:-1}"
JOBS="${LLAMAXWELL_JOBS:-$(nproc)}"
TARGETS="${LLAMAXWELL_TARGETS:-llama-server llama-quantize llama-perplexity test-backend-ops test-sampling-candidates llama-gguf-split}"
CHECK=1
EXTRA_CMAKE=()

export CC="${CC:-gcc-13}"
export CXX="${CXX:-g++-13}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-$CXX}"
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
CUOBJDUMP="${CUOBJDUMP:-$(dirname "$NVCC")/cuobjdump}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--src DIR] [--build DIR] [--arch "52-real;61-real"] [--slim auto|ON|OFF] [--copies N]
                        [--jobs N] [--targets "t1 t2"] [--no-check] [-- extra cmake args]
Defaults: --src = this checkout, --build = <src>/build-fat, CC=gcc-13, nvcc from PATH or /usr/local/cuda/bin.
After the build: <build>/m40-check/ holds cuobjdump --list-elf, resource usage and per-arch SASS (see docs/m40forge/VALIDATION.md).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --src) SRC_DIR="$(realpath -m "$2")"; shift 2 ;;
        --build) BUILD_DIR="$(realpath -m "$2")"; shift 2 ;;
        --arch) CUDA_ARCH="$2"; shift 2 ;;
        --slim) SLIM="$2"; shift 2 ;;
        --copies) COPIES="$2"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --targets) TARGETS="$2"; shift 2 ;;
        --no-check) CHECK=0; shift ;;
        --) shift; EXTRA_CMAKE+=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
    esac
done

BUILD_DIR="${BUILD_DIR:-$SRC_DIR/build-fat}"
[[ -f "$SRC_DIR/CMakeLists.txt" ]] || { echo "no CMakeLists.txt in $SRC_DIR" >&2; exit 1; }
[[ -x "$NVCC" ]] || { echo "nvcc not found ($NVCC), set NVCC=..." >&2; exit 1; }

HAS_SLIM=0
grep -q 'GGML_CUDA_OCCAMY_SLIM' "$SRC_DIR/ggml/CMakeLists.txt" 2>/dev/null && HAS_SLIM=1
if [[ "$SLIM" == "auto" ]]; then
    SLIM=$([[ "$HAS_SLIM" == 1 && ! -f "$SRC_DIR/src/models/qwen4exp.cpp" ]] && echo ON || echo OFF)
fi
SLIM_ARGS=()
if [[ "$SLIM" == "ON" ]]; then
    [[ "$HAS_SLIM" == 1 ]] || { echo "--slim ON: $SRC_DIR has no GGML_CUDA_OCCAMY_SLIM option" >&2; exit 1; }
    SLIM_ARGS=(-DGGML_CUDA_OCCAMY_SLIM=ON -DGGML_CUDA_FA_QUANTS="f16-f16")
elif [[ "$HAS_SLIM" == 1 ]]; then
    SLIM_ARGS=(-DGGML_CUDA_OCCAMY_SLIM=OFF)
fi

# test targets exist only where the checkout has the source (e.g. test-sampling-candidates is new in m40/kombi)
BUILD_TARGETS=()
for t in $TARGETS; do
    if [[ "$t" == test-* && ! -f "$SRC_DIR/tests/$t.cpp" ]]; then
        echo "note: target $t skipped, $SRC_DIR/tests/$t.cpp does not exist"
        continue
    fi
    BUILD_TARGETS+=("$t")
done

echo "src=$SRC_DIR build=$BUILD_DIR arch=$CUDA_ARCH slim=$SLIM copies=$COPIES CC=$CC nvcc=$NVCC"
echo "targets: ${BUILD_TARGETS[*]}"
echo "git: $(git -C "$SRC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?') $(git -C "$SRC_DIR" status --porcelain 2>/dev/null | wc -l) modified file(s)"

cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$NVCC" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DCMAKE_INSTALL_RPATH='$ORIGIN' \
    -DGGML_NATIVE=OFF \
    -DGGML_CUDA=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_CPU_ALL_VARIANTS=ON \
    -DGGML_CUDA_GRAPHS=ON \
    -DGGML_SCHED_MAX_COPIES="$COPIES" \
    -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    "${SLIM_ARGS[@]}" \
    "${EXTRA_CMAKE[@]}"

cmake --build "$BUILD_DIR" --config Release -j "$JOBS" --target "${BUILD_TARGETS[@]}" ggml-cuda

[[ "$CHECK" == 1 ]] || exit 0

# CPU-only check of the sampling candidate path (bitwise against the full path, needs only the vocab file)
SAMPLING_TEST="$BUILD_DIR/bin/test-sampling-candidates"
VOCAB="$SRC_DIR/models/ggml-vocab-qwen35.gguf"
if [[ -x "$SAMPLING_TEST" && -f "$VOCAB" ]]; then
    if "$SAMPLING_TEST" "$VOCAB" > "$BUILD_DIR/test-sampling-candidates.log" 2>&1; then
        echo "test-sampling-candidates: OK ($(grep -m1 'all identical' "$BUILD_DIR/test-sampling-candidates.log" || true))"
    else
        echo "FAIL: test-sampling-candidates, see $BUILD_DIR/test-sampling-candidates.log" >&2
        exit 1
    fi
fi

LIB="$(find "$BUILD_DIR/bin" -maxdepth 1 -name 'libggml-cuda.so' | head -n1)"
[[ -n "$LIB" ]] || LIB="$(find "$BUILD_DIR" -name 'libggml-cuda.so*' -type f | head -n1)"
[[ -n "$LIB" ]] || { echo "libggml-cuda.so not found below $BUILD_DIR" >&2; exit 1; }
[[ -x "$CUOBJDUMP" ]] || { echo "cuobjdump not found ($CUOBJDUMP), skipping the SASS checks" >&2; exit 0; }

OUT="$BUILD_DIR/m40-check"
mkdir -p "$OUT"
"$CUOBJDUMP" --list-elf "$LIB" > "$OUT/list-elf.txt"
"$CUOBJDUMP" --dump-resource-usage "$LIB" > "$OUT/resource-usage.txt" 2>&1 || true
echo "ELF images per arch:"
grep -oE 'sm_[0-9]+' "$OUT/list-elf.txt" | sort | uniq -c

IFS=';' read -r -a ARCH_LIST <<< "$CUDA_ARCH"
for a in "${ARCH_LIST[@]}"; do
    sm="sm_${a%%-*}"
    "$CUOBJDUMP" -sass -arch "$sm" "$LIB" > "$OUT/sass-$sm.txt" 2>/dev/null || true
    echo "$sm: $(grep -c 'Function :' "$OUT/sass-$sm.txt" || true) functions, sha256 $(sha256sum < "$OUT/sass-$sm.txt" | cut -c1-16)"
    if ! grep -q "$sm" "$OUT/list-elf.txt"; then
        echo "FAIL: no $sm image in $LIB" >&2
        exit 1
    fi
done

# registers / local memory of the persistent occamy kernels (admission needs <= 64 regs and LOCAL:0 for Q2,
# 3 blocks/SM for REPACK/gdn_fused2, Q4 variants included); see m40-check/resource-usage.txt for everything
python3 -I - "$OUT/resource-usage.txt" <<'PY' | tee "$OUT/occamy-kernels.txt"
import re, sys
pat = re.compile(r'(moe_v2|moe_v3|moe_q2_cohorts|moe_q2_down4|moe_qn|gdn_fused|ofa_decode|ofa_mrow|ofa_fa2|ofa_sparse|head_rowpack|head_n1|occamy_hcup)')
arch, name = '?', None
for line in open(sys.argv[1], errors='replace'):
    m = re.search(r'arch = (sm_[0-9]+)', line)
    if m:
        arch = m.group(1)
        continue
    s = line.strip()
    if s.startswith('Function '):
        name = s[len('Function '):].rstrip(':')
        continue
    if name and s.startswith('REG:'):
        if pat.search(name):
            f = dict(kv.split(':', 1) for kv in s.split() if ':' in kv)
            print(f"{arch} REG {f.get('REG','?'):>3} STACK {f.get('STACK','?'):>3} LOCAL {f.get('LOCAL','?'):>3} SHARED {f.get('SHARED','?'):>6} {name}")
        name = None
PY
echo "done: $OUT"
