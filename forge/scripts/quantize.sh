#!/usr/bin/env bash
# Quantize a GGUF with the recipe of a model profile (the weight layout the fused kernels expect).
#
#   forge/scripts/quantize.sh MODEL SRC.gguf DST.gguf [--set 'PATTERN=type']... [--threads N] [--bin DIR] [--dry-run]
#                             [-- extra llama-quantize args, e.g. --imatrix FILE]
#
# MODEL is a profile from forge/models. SRC is the first shard of a split source. --set replaces the type of a tensor
# pattern of the recipe (or adds one), e.g. --set 'blk\.40\.=q4_0' puts the qwen4exp MTP layer in Q4_0.
set -Eeuo pipefail
# shellcheck source=lib.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

usage() { sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
[[ $# -ge 1 ]] || { usage >&2; exit 2; }
case "$1" in -h|--help) usage; exit 0 ;; esac
[[ $# -ge 3 ]] || { usage >&2; exit 2; }
MODEL_PROFILE=$1 SRC=$2 DST=$3; shift 3

THREADS=$(nproc) BIN="${FORGE_BIN:-}" DRY=0
SETS=() EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --set) SETS+=("$2"); shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --) shift; EXTRA+=("$@"); break ;;
        *) forge_die "unknown option $1 (llama-quantize arguments go after --)" ;;
    esac
done

# shellcheck disable=SC2034 # filled by forge_load (lib.sh)
FORGE_LOADED_KEYS="" FORGE_KEPT_KEYS=""
forge_load "$(forge_profile_path models "$MODEL_PROFILE")"
[[ -n "${FORGE_QUANT_TYPE:-}" ]] || forge_die "profile $MODEL_PROFILE has no FORGE_QUANT_TYPE"
[[ -f "$SRC" || "$DRY" == 1 ]] || forge_die "source not found: $SRC"

# recipe: pattern=type list from the profile, --set entries replace the same pattern or are appended
read -r -a RULES <<< "${FORGE_QUANT_TENSOR_TYPES:-}"
for s in "${SETS[@]}"; do
    [[ "$s" == *=* ]] || forge_die "--set needs PATTERN=type, got $s"
    pat=${s%=*} found=0
    for i in "${!RULES[@]}"; do
        if [[ "${RULES[$i]%=*}" == "$pat" ]]; then RULES[$i]=$s; found=1; fi
    done
    [[ "$found" == 1 ]] || RULES+=("$s")
done

BIN=${BIN:-$FORGE_ROOT/build-fat/bin}
read -r -a FLAGS <<< "${FORGE_QUANT_FLAGS:-}"
CMD=("$BIN/llama-quantize" "${FLAGS[@]}")
for r in "${RULES[@]}"; do CMD+=(--tensor-type "$r"); done
CMD+=("${EXTRA[@]}" "$SRC" "$DST" "$FORGE_QUANT_TYPE" "$THREADS")

forge_note "$FORGE_TITLE: $FORGE_QUANT_TYPE with ${#RULES[@]} tensor rule(s)"
if [[ "$DRY" == 1 ]]; then
    printf '%q ' "${CMD[@]}"; echo
    exit 0
fi
[[ -x "$BIN/llama-quantize" ]] || forge_die "no llama-quantize in $BIN (build first or pass --bin)"
# shapes and MTP layer of the source: better to know before the long part
python3 -I "$FORGE_ROOT/forge/scripts/check-model.py" --source "$MODEL_PROFILE" "$SRC" >&2 ||
    forge_note "warning: the source does not match the profile (see above); quantizing anyway"
mkdir -p "$(dirname -- "$DST")"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"${CMD[@]}"

forge_note "done. Next: python3 -I forge/scripts/check-model.py $MODEL_PROFILE <first shard of $DST>"
if [[ " ${FLAGS[*]} " == *" --keep-split "* ]]; then
    forge_note "--keep-split: the output keeps the shard layout of the source (-0000k-of-0000N); keep all shards together"
fi
if [[ -n "${FORGE_DRAFT_VOCAB_NAME:-}" ]]; then
    forge_note "reduced MTP draft head: python3 -I scripts/qwen4/draft_vocab.py <first shard> -o <model dir>/$FORGE_DRAFT_VOCAB_NAME"
fi
