#!/usr/bin/env bash
# Start llama-server for one model profile on a Tesla M40, or on a GTX 1080 Ti + Tesla M40 layer split.
#
#   forge/scripts/serve.sh MODEL --model PATH.gguf [options] [-- extra llama-server args]
#   forge/scripts/serve.sh MODEL --model PATH.gguf --ollama -- <llama-server args from Ollama>
#
# MODEL is a profile name from forge/models (qwen35moe, qwen4exp) or a path to a profile file.
# The profile supplies the kernel switches (exported unless already set in the environment), the launch flags, the
# MTP settings and the two-card split; forge/gpus/*.env describe the cards. See --help.
set -Eeuo pipefail
# shellcheck source=lib.sh
source "$(dirname -- "${BASH_SOURCE[0]}")/lib.sh"

usage() {
    cat <<EOF
Usage: $(basename "$0") MODEL --model PATH [options] [-- extra llama-server args]

  MODEL                 model profile: $(cd "$FORGE_ROOT/forge/models" && ls -- *.env | sed 's/\.env$//' | tr '\n' ' ')
  -m, --model PATH      GGUF file (first shard of a split model)
  --gpus SET            auto (default) | m40 | m40+1080ti
                        auto: both cards if a GTX 1080 Ti is present and has enough free memory, else the M40 alone
  --bin DIR             directory with llama-server (default: \$FORGE_BIN or <repo>/build-fat/bin)
  --host ADDR           listen address (default 127.0.0.1)
  --port N              listen port (default 8080)
  --ctx N               context size (default from the profile)
  --slots N             parallel slots -np (default from the profile; CUDA graphs need 1)
  --mtp N               MTP drafts per step, 0 = off (default from the profile; needs a GGUF with the MTP layer)
  --split A,B           layer shares GTX 1080 Ti,M40 for two cards (default from the profile)
  --draft-vocab FILE    reduced MTP draft head token list (profiles with FORGE_DRAFT_VOCAB_NAME)
  --ollama              Ollama mode: the arguments after -- are Ollama's llama-server arguments (with the model
                        path already pointing at PATH); only the profile flags, split and MTP flags are appended
  --dry-run             print the environment and the command instead of starting (needs the model file; without the
                        cards set FORGE_GPU_M40=0)
  -h, --help            this text

GPU selection: CUDA devices are found by name with nvidia-smi. Set FORGE_GPU_M40 / FORGE_GPU_GTX1080TI to an index
or UUID to choose them yourself. Any GGML_* / LLAMA_* switch set in your environment overrides the profile.
EOF
}

[[ $# -ge 1 ]] || { usage >&2; exit 2; }
case "$1" in -h|--help) usage; exit 0 ;; esac
MODEL_PROFILE=$1; shift

MODEL_PATH="${FORGE_MODEL_PATH:-}"
GPUS=auto BIN="${FORGE_BIN:-}" HOST=127.0.0.1 PORT=8080
OPT_CTX="" OPT_SLOTS="" OPT_MTP="" OPT_SPLIT="" OPT_DV="" OLLAMA=0 DRY=0
EXTRA=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        -m|--model) MODEL_PATH=$2; shift 2 ;;
        --gpus) GPUS=$2; shift 2 ;;
        --bin) BIN=$2; shift 2 ;;
        --host) HOST=$2; shift 2 ;;
        --port) PORT=$2; shift 2 ;;
        --ctx) OPT_CTX=$2; shift 2 ;;
        --slots) OPT_SLOTS=$2; shift 2 ;;
        --mtp) OPT_MTP=$2; shift 2 ;;
        --split) OPT_SPLIT=$2; shift 2 ;;
        --draft-vocab) OPT_DV=$2; shift 2 ;;
        --ollama) OLLAMA=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA+=("$@"); break ;;
        *) forge_die "unknown option $1 (llama-server arguments go after --)" ;;
    esac
done

[[ -n "$MODEL_PATH" ]] || forge_die "--model PATH is required"
[[ -f "$MODEL_PATH" ]] || forge_die "model file not found: $MODEL_PATH"

FORGE_LOADED_KEYS="" FORGE_KEPT_KEYS=""
forge_load "$(forge_profile_path models "$MODEL_PROFILE")"

CTX=${OPT_CTX:-${FORGE_CTX:-32768}}
SLOTS=${OPT_SLOTS:-${FORGE_SLOTS:-1}}
MTP=${OPT_MTP:-${FORGE_MTP:-0}}
SPLIT=${OPT_SPLIT:-${FORGE_SPLIT:-35,65}}
[[ "$MTP" =~ ^[0-9]+$ ]] || forge_die "--mtp must be a number"
[[ "$SPLIT" =~ ^[0-9]+,[0-9]+$ ]] || forge_die "--split must look like 35,65"
# -ge evaluates its operands as arithmetic, and that runs a $(...) inside them: only digits may get there
MIN_FREE=${FORGE_MIN_FREE_MIB_GTX1080TI:-9000}
[[ "$MIN_FREE" =~ ^[0-9]+$ ]] || forge_die "FORGE_MIN_FREE_MIB_GTX1080TI must be a number (MiB)"

# ---------------------------------------------------------------- GPUs
pick_gpu() {   # pick_gpu PROFILE -> sets GPU_ID (index or UUID) or leaves it empty
    local prof=$1 var line
    var="FORGE_GPU_$(tr '[:lower:]' '[:upper:]' <<< "$prof")"
    GPU_ID="${!var:-}"
    [[ -n "$GPU_ID" ]] && return 0
    local match
    match=$(sed -n 's/^FORGE_GPU_MATCH=//p' "$(forge_profile_path gpus "$prof")" | tr -d '"')
    line=$(forge_gpu_find "$match" || true)
    GPU_ID=$(cut -d'|' -f2 <<< "$line")
}

pick_gpu m40;       M40_ID=$GPU_ID
pick_gpu gtx1080ti; GTX_ID=$GPU_ID
[[ -n "$M40_ID" ]] || forge_die "no Tesla M40 / Quadro M6000 found (nvidia-smi); set FORGE_GPU_M40=<index|UUID>"

case "$GPUS" in
    m40) TWO=0 ;;
    m40+1080ti|1080ti+m40)
        [[ -n "$GTX_ID" ]] || forge_die "no GTX 1080 Ti found; set FORGE_GPU_GTX1080TI=<index|UUID> or use --gpus m40"
        TWO=1 ;;
    auto)
        TWO=0
        if [[ -n "$GTX_ID" ]]; then
            free=$(forge_gpu_free "$GTX_ID" || true)
            if [[ -n "$free" && "$free" -ge "$MIN_FREE" ]]; then
                TWO=1
            else
                forge_note "GTX 1080 Ti has ${free:-unknown} MiB free (< $MIN_FREE): using the M40 alone"
            fi
        fi ;;
    *) forge_die "--gpus must be auto, m40 or m40+1080ti" ;;
esac

# weights on the M40 against its free memory: catches the 12 GB M40 and a card that is already in use. A warning only.
if [[ "$TWO" == 1 ]]; then share=$((10#${SPLIT#*,})) sum=$((10#${SPLIT%,*} + 10#${SPLIT#*,})); else share=1 sum=1; fi
m40_free=$(forge_gpu_free "$M40_ID" || true)
need=$(($(stat -L -c %s "$MODEL_PATH") / 1048576 * share / (sum > 0 ? sum : 1)))
if [[ -n "$m40_free" && "$m40_free" -lt "$need" ]]; then
    forge_note "warning: the M40 has $m40_free MiB free, its share of the model file is about $need MiB: it may not fit (12 GB M40? In a one-file Qwen4 GGUF, 11.5 GB of that stay on disk)"
fi

forge_load "$(forge_profile_path gpus m40)"
SPLIT_ARGS=()
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "$TWO" == 1 ]]; then
    forge_load "$(forge_profile_path gpus gtx1080ti)"
    # order matters: CUDA0 = GTX 1080 Ti (front layers), CUDA1 = M40 (back layers, MTP layer, head)
    export CUDA_VISIBLE_DEVICES="$GTX_ID,$M40_ID"
    SPLIT_ARGS=(-sm layer -ts "$SPLIT")
else
    export CUDA_VISIBLE_DEVICES="$M40_ID"
fi

# ---------------------------------------------------------------- binaries and runtime environment
BIN=${BIN:-$FORGE_ROOT/build-fat/bin}
[[ -x "$BIN/llama-server" || "$DRY" == 1 ]] || forge_die "no llama-server in $BIN (build with forge/scripts/build.sh or pass --bin)"
if [[ "$OLLAMA" == 1 ]]; then
    # Ollama's library path holds its own ggml and CUDA runtime libraries: use only ours
    export LD_LIBRARY_PATH="$BIN"
else
    export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset GGML_BACKEND_PATH
# getenv("GGML_CUDA_OCCAMY_DEBUG") != nullptr enables debug logging even for =0 and slows decode
[[ "${FORGE_KEEP_DEBUG:-0}" == 1 ]] || unset GGML_CUDA_OCCAMY_DEBUG

# model path alias for the upstream LLAMA_MTP_LAST_QUERY guard (see the qwen35moe profile)
RUN_PATH=$MODEL_PATH
if [[ -n "${FORGE_MODEL_PATH_ALIAS:-}" ]]; then
    if [[ -e "$FORGE_MODEL_PATH_ALIAS" && "$(readlink -f "$FORGE_MODEL_PATH_ALIAS")" == "$(readlink -f "$MODEL_PATH")" ]]; then
        RUN_PATH=$FORGE_MODEL_PATH_ALIAS
    elif [[ "$MTP" != 0 ]]; then
        forge_note "slim MTP draft graph off (optional, about 1 %; see docs/m40forge/LIMITS.md)"
    fi
fi

# reduced MTP draft vocabulary
if [[ -n "${FORGE_DRAFT_VOCAB_NAME:-}" && "$MTP" != 0 && -z "${LLAMA_MTP_DRAFT_VOCAB:-}" ]]; then
    dv=${OPT_DV:-$(dirname -- "$MODEL_PATH")/$FORGE_DRAFT_VOCAB_NAME}
    if [[ -f "$dv" ]]; then
        export LLAMA_MTP_DRAFT_VOCAB="$dv"
    elif [[ -n "$OPT_DV" ]]; then
        forge_die "draft vocabulary not found: $OPT_DV"
    else
        forge_note "no $FORGE_DRAFT_VOCAB_NAME next to the model: full MTP draft head (make one with scripts/qwen4/draft_vocab.py)"
    fi
fi

# ---------------------------------------------------------------- command line
read -r -a PROFILE_ARGS <<< "${FORGE_ARGS:-}"
MTP_ARGS=()
if [[ "$MTP" == 0 ]]; then
    MTP_ARGS=(--spec-type none)
else
    read -r -a MTP_ARGS <<< "${FORGE_MTP_ARGS:-}"
    MTP_ARGS+=(--spec-draft-n-max "$MTP")
fi
if [[ "$SLOTS" != 1 && "${GGML_CUDA_MAXWELL_GRAPHS:-0}" == 1 ]]; then
    forge_note "CUDA graphs are single-slot only: GGML_CUDA_MAXWELL_GRAPHS=0 for --slots $SLOTS"
    export GGML_CUDA_MAXWELL_GRAPHS=0
fi

if [[ "$OLLAMA" == 1 ]]; then
    # Ollama's own arguments first (model path, context, port, ...), the profile after them so its flags win
    ARGS=()
    for a in "${EXTRA[@]}"; do
        [[ "$a" == "$MODEL_PATH" ]] && a=$RUN_PATH
        ARGS+=("$a")
    done
    ARGS+=("${PROFILE_ARGS[@]}" "${SPLIT_ARGS[@]}" "${MTP_ARGS[@]}")
else
    ARGS=(-m "$RUN_PATH" -c "$CTX" -np "$SLOTS" --host "$HOST" --port "$PORT" --jinja --metrics
          "${PROFILE_ARGS[@]}" "${SPLIT_ARGS[@]}" "${MTP_ARGS[@]}" "${EXTRA[@]}")
fi

forge_note "$FORGE_TITLE on $([[ "$TWO" == 1 ]] && echo "GTX 1080 Ti + M40 (split $SPLIT)" || echo "M40 alone"), MTP drafts per step: $MTP"
if [[ "$DRY" == 1 ]]; then
    echo "# environment"
    for k in CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES LD_LIBRARY_PATH $FORGE_LOADED_KEYS $FORGE_KEPT_KEYS LLAMA_MTP_DRAFT_VOCAB; do
        case "$k" in FORGE_*) continue ;; esac
        if [[ -n "${!k+x}" ]]; then printf '%s=%s\n' "$k" "${!k}"; fi
    done | awk '!seen[$0]++'
    if [[ -n "$FORGE_KEPT_KEYS" ]]; then echo "# kept from the caller's environment:$FORGE_KEPT_KEYS"; fi
    echo "# command"
    printf '%q ' "$BIN/llama-server" "${ARGS[@]}"; echo
    exit 0
fi
exec "$BIN/llama-server" "${ARGS[@]}"
