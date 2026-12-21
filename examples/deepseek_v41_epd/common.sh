#!/usr/bin/env bash
set -euo pipefail

EPD_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${EPD_CONFIG:-}" || -f "${EPD_SCRIPT_DIR}/.env" ]]; then
    EPD_CONFIG="${EPD_CONFIG:-${EPD_SCRIPT_DIR}/.env}"
    set -a
    source "$EPD_CONFIG"
    set +a
fi
source "${EPD_SCRIPT_DIR}/env.sh"

epd_options() {
    local role="$1" default_port="$2"
    shift 2
    EPD_DRY_RUN=0
    if [[ "${1:-}" == --dry-run ]]; then
        EPD_DRY_RUN=1
        shift
    fi
    EPD_PORT="$default_port"
    EPD_MODEL_PATH="${MODEL_PATH:-}"
    if [[ "$role" != router ]]; then
        if [[ $# -gt 0 && "$1" != --* ]]; then EPD_PORT="$1"; shift; fi
        if [[ $# -gt 0 && "$1" != --* ]]; then EPD_MODEL_PATH="$1"; shift; fi
        : "${EPD_MODEL_PATH:?set MODEL_PATH or pass the model directory; source env.sh and run epd_find_paths}"
    fi
    if [[ "${1:-}" == -- ]]; then shift; fi
    EPD_ARGS=("$@")
}

epd_run() {
    local role="$1" log_path="$2"
    shift 2
    if [[ "$role" != router ]]; then
        printf 'HCU_ADAPTER_HOST=%q SGLANG_PLUGINS=%q PYTHONPATH=%q\n' "$HCU_ADAPTER_HOST" "$SGLANG_PLUGINS" "$PYTHONPATH"
        printf 'CUDA_VISIBLE_DEVICES=%q HIP_VISIBLE_DEVICES=%q ROCR_VISIBLE_DEVICES=%q\n' "$CUDA_VISIBLE_DEVICES" "$HIP_VISIBLE_DEVICES" "$ROCR_VISIBLE_DEVICES"
        export MODEL_PATH
    fi
    printf '%q ' "$@"
    printf '\n'
    if (( EPD_DRY_RUN )); then return; fi
    if [[ "$role" == router ]]; then
        env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
            HCU_ADAPTER_HOST=none _HCU_ADAPTER_ACTIVE_HOST=none SGLANG_PLUGINS=__ifb_no_general_plugins__ \
            CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONPATH= \
            "${ROUTER_PYTHON:-python3}" "${EPD_SCRIPT_DIR}/preflight.py" router
        exec "$@"
    fi
    "${PYTHON:-python3}" "${EPD_SCRIPT_DIR}/preflight.py" "$role"
    "$@" 2>&1 | tee "$log_path"
}
