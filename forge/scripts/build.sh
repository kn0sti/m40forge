#!/usr/bin/env bash
# Build m40forge: one llama-server for every model profile, with sm_52 (Tesla M40) and sm_61 (GTX 1080 Ti) SASS.
#
#   forge/scripts/build.sh [--m40-only] [build-fat.sh options] [-- extra cmake args]
#
# Requirements: Linux x86_64, CUDA 12.x (CUDA 13 dropped Maxwell and Pascal), a host compiler nvcc accepts (gcc <= 13
# for CUDA 12.4, the measured setup), cmake >= 3.18, python3 for the post-build checks.
# This is a thin wrapper around scripts/m40/build-fat.sh, which does the work and writes <build>/m40-check/ (ELF list,
# register use of the persistent kernels, per-arch SASS); see docs/m40forge/VALIDATION.md.
set -Eeuo pipefail
# shellcheck source=lib.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

ARCH="52-real;61-real"
PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --m40-only) ARCH="52-real"; shift ;;
        --arch) ARCH=$2; shift 2 ;;
        -h|--help)
            sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            echo; "$FORGE_ROOT/scripts/m40/build-fat.sh" --help
            exit 0 ;;
        *) PASS+=("$1"); shift ;;
    esac
done

# nvcc: CUDA 12.x only
NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}"
[[ -x "$NVCC" ]] || forge_die "nvcc not found; install CUDA 12.x or set NVCC=/path/to/nvcc"
cuda_ver=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1)
case "$cuda_ver" in
    12.*) ;;
    "") forge_die "cannot read the CUDA version from $NVCC --version" ;;
    *)  forge_die "CUDA $cuda_ver: m40forge needs CUDA 12.x (sm_52 and sm_61 are not supported by CUDA 13)" ;;
esac
export NVCC

# host compiler: prefer gcc-13, then gcc-12, then gcc; nvcc of CUDA 12.4 rejects gcc 14
if [[ -z "${CC:-}" ]]; then
    for c in gcc-13 gcc-12 gcc; do
        if command -v "$c" >/dev/null 2>&1; then CC=$c; break; fi
    done
    [[ -n "${CC:-}" ]] || forge_die "no gcc found"
fi
CXX=${CXX:-${CC/gcc/g++}}
export CC CXX
gcc_major=$("$CC" -dumpversion 2>/dev/null | cut -d. -f1)
if [[ "${gcc_major:-0}" -gt 13 && "${FORGE_ALLOW_NEWER_GCC:-0}" != 1 ]]; then
    forge_die "$CC is gcc $gcc_major; CUDA 12.4 needs gcc <= 13 (install gcc-13, or set FORGE_ALLOW_NEWER_GCC=1 with CUDA >= 12.8)"
fi

forge_note "CUDA $cuda_ver, $CC (gcc $gcc_major), arch $ARCH"
exec "$FORGE_ROOT/scripts/m40/build-fat.sh" --arch "$ARCH" "${PASS[@]}"
