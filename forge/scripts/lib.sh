# shellcheck shell=bash
# Shared helpers of the forge scripts (sourced by bash scripts, not executable on its own).

FORGE_ROOT="${FORGE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"

forge_die()  { echo "m40forge: error: $*" >&2; exit 1; }
forge_note() { echo "m40forge: $*" >&2; }

# forge_profile_path KIND NAME -> path of forge/KIND/NAME.env, or NAME itself if it is a readable file
forge_profile_path() {
    local kind=$1 name=$2
    if [[ -f "$name" ]]; then
        printf '%s\n' "$name"
    elif [[ -f "$FORGE_ROOT/forge/$kind/$name.env" ]]; then
        printf '%s\n' "$FORGE_ROOT/forge/$kind/$name.env"
    else
        local have
        have=$(cd "$FORGE_ROOT/forge/$kind" 2>/dev/null && ls -- *.env 2>/dev/null | sed 's/\.env$//' | tr '\n' ' ')
        forge_die "unknown $kind profile '$name' (available: ${have:-none})"
    fi
}

# forge_load FILE: read a profile. Plain KEY=VALUE lines, comments only on their own line, no shell evaluation; one
# level of surrounding quotes is removed. A key that is already set in the environment keeps its value (caller wins).
# GGML_*, LLAMA_* and CUDA_* keys are exported for llama-server; FORGE_* keys stay shell variables of the script.
# Every key the profile sets is appended to FORGE_LOADED_KEYS (for --dry-run).
forge_load() {
    local file=$1 line key val n=0
    [[ -r "$file" ]] || forge_die "cannot read profile $file"
    while IFS= read -r line || [[ -n "$line" ]]; do
        n=$((n + 1))
        line=${line%$'\r'}
        [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
        if [[ ! "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]]; then
            forge_die "$file:$n: not a KEY=VALUE line"
        fi
        key=${BASH_REMATCH[1]}
        val=${BASH_REMATCH[2]}
        if [[ ${#val} -ge 2 && ( ( "${val:0:1}" == '"' && "${val: -1}" == '"' ) || ( "${val:0:1}" == "'" && "${val: -1}" == "'" ) ) ]]; then
            val=${val:1:${#val}-2}
        fi
        if [[ -n "${!key+x}" ]]; then
            [[ "$key" == FORGE_* ]] || FORGE_KEPT_KEYS+=" $key"
            continue
        fi
        case "$key" in
            GGML_*|LLAMA_*|CUDA_*) export "$key=$val" ;;
            FORGE_*)               printf -v "$key" '%s' "$val" ;;
            *) forge_die "$file:$n: key $key: only FORGE_*, GGML_*, LLAMA_* and CUDA_* keys are allowed" ;;
        esac
        FORGE_LOADED_KEYS+=" $key"
    done < "$file"
}

# forge_gpu_list: "index|uuid|name|free MiB" per GPU (needs nvidia-smi)
forge_gpu_list() {
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    nvidia-smi --query-gpu=index,uuid,name,memory.free --format=csv,noheader,nounits 2>/dev/null |
        awk -F', *' 'NF >= 4 { printf "%s|%s|%s|%s\n", $1, $2, $3, $4 }'
}

# forge_gpu_find REGEX -> first "index|uuid|name|free" line whose name matches REGEX (extended regex)
forge_gpu_find() {
    forge_gpu_list | awk -F'|' -v re="$1" '$3 ~ re { print; exit }'
}

# forge_gpu_free ID -> free MiB of the GPU with index or UUID ID (empty if unknown)
forge_gpu_free() {
    forge_gpu_list | awk -F'|' -v id="$1" '$1 == id || $2 == id { if ($4 ~ /^[0-9]+$/) print $4; exit }'
}
