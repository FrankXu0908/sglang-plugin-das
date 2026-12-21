#!/usr/bin/env bash

export PLUGIN_ROOT="${PLUGIN_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
export ADAPTER_ROOT="${ADAPTER_ROOT:-${PLUGIN_ROOT}/../adapter-das}"
export PYTHON="${PYTHON:-python3}"
export ROUTER_PYTHON="${ROUTER_PYTHON:-$PYTHON}"
export PROVIDER_PYTHONPATH="${PROVIDER_PYTHONPATH:-}"
export MOONCAKE_ROOT="${MOONCAKE_ROOT:-}"
export BLAS_TUNING_ROOT="${BLAS_TUNING_ROOT:-}"
export PREFILL_EXPERT_LOCATION="${PREFILL_EXPERT_LOCATION:-}"
export DECODE_EXPERT_LOCATION="${DECODE_EXPERT_LOCATION:-}"
export MODEL_PATH="${MODEL_PATH:-}"

export ENCODER_HOST="${ENCODER_HOST:-}"
export PREFILL_HOST="${PREFILL_HOST:-}"
export DECODE_HOST="${DECODE_HOST:-}"
export ROUTER_BIND_HOST="${ROUTER_BIND_HOST:-$ENCODER_HOST}"
export ENCODER_PORT="${ENCODER_PORT:-30010}"
export PREFILL_PORT="${PREFILL_PORT:-30000}"
export DECODE_PORT="${DECODE_PORT:-30000}"
export ENCODER_BOOTSTRAP_PORT="${ENCODER_BOOTSTRAP_PORT:-8997}"
export BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
export ROUTER_PORT="${ROUTER_PORT:-30003}"
export ROUTER_METRICS_PORT="${ROUTER_METRICS_PORT:-29003}"
export ENCODER_DEVICES="${ENCODER_DEVICES:-0}"
export PREFILL_DEVICES="${PREFILL_DEVICES:-0,1,2,3,4,5,6,7}"
export DECODE_DEVICES="${DECODE_DEVICES:-0,1,2,3,4,5,6,7}"
export ENCODER_TRANSFER_BACKEND="${ENCODER_TRANSFER_BACKEND:-zmq_to_scheduler}"

epd_find_paths() {
    "$PYTHON" -S "$PLUGIN_ROOT/examples/deepseek_v41_epd/find_paths.py" "$@"
}

epd_check_path() {
    case "$1" in
        file) [[ -f "$2" ]] && return 0 ;;
        nonempty) [[ -f "$2" && -s "$2" ]] && return 0 ;;
        directory) [[ -d "$2" ]] && return 0 ;;
    esac
    printf 'EPD: missing or invalid %s: %s (check .env or run epd_find_paths)\n' "$1" "$2" >&2
    return 1
}

epd_runtime_env() {
    local role="${1:-}" name device expected=8
    local model="${EPD_MODEL_PATH:-${MODEL_PATH:-}}"
    local -a required=(ADAPTER_ROOT PLUGIN_ROOT PREFILL_HOST DECODE_HOST EPD_DEVICES)
    local -a devices
    local -A seen=()
    case "$role" in
        encoder) expected=1; required+=(ENCODER_HOST) ;;
        prefill) required+=(ENCODER_HOST BLAS_TUNING_ROOT PREFILL_EXPERT_LOCATION) ;;
        decode) required+=(BLAS_TUNING_ROOT DECODE_EXPERT_LOCATION) ;;
        *) printf 'Usage: epd_runtime_env encoder|prefill|decode\n' >&2; return 2 ;;
    esac
    for name in "${required[@]}"; do
        if [[ -z "${!name:-}" ]]; then
            printf 'EPD: set %s in .env (run epd_find_paths for paths)\n' "$name" >&2
            return 1
        fi
    done
    if [[ -z "$model" ]]; then
        printf 'EPD: set MODEL_PATH or pass the model directory (run epd_find_paths)\n' >&2
        return 1
    fi
    IFS=, read -r -a devices <<< "$EPD_DEVICES"
    if [[ ! "$EPD_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ || ${#devices[@]} -ne $expected ]]; then
        printf 'EPD: %s requires %d device IDs in EPD_DEVICES\n' "$role" "$expected" >&2
        return 1
    fi
    for device in "${devices[@]}"; do
        if [[ -n "${seen[$device]:-}" ]]; then
            printf 'EPD: duplicate device ID in EPD_DEVICES: %s\n' "$device" >&2
            return 1
        fi
        seen[$device]=1
    done
    case "${ENCODER_TRANSFER_BACKEND:-zmq_to_scheduler}" in
        zmq_to_scheduler|mooncake) ;;
        *) printf 'ENCODER_TRANSFER_BACKEND must be zmq_to_scheduler or mooncake\n' >&2; return 2 ;;
    esac
    if [[ "${EPD_DRY_RUN:-0}" != 1 ]]; then
        epd_check_path file "${ADAPTER_ROOT}/sitecustomize.py" || return 1
        epd_check_path file "${PLUGIN_ROOT}/hcu_sglang/__init__.py" || return 1
        epd_check_path nonempty "${model}/config.json" || return 1
        if [[ "$role" != encoder ]]; then
            epd_check_path directory "${BLAS_TUNING_ROOT}/rocblas/library" || return 1
            epd_check_path directory "${BLAS_TUNING_ROOT}/hipblaslt/library" || return 1
            epd_check_path nonempty "${BLAS_TUNING_ROOT}/hipblaslt/tuning.txt" || return 1
            epd_check_path nonempty "${BLAS_TUNING_ROOT}/wo_a_algo.json" || return 1
            name="${role^^}_EXPERT_LOCATION"
            epd_check_path nonempty "${!name}" || return 1
        fi
        if [[ -n "$MOONCAKE_ROOT" ]]; then
            epd_check_path nonempty "${MOONCAKE_ROOT}/sdk/lib/libibverbs.so.1" || return 1
            epd_check_path nonempty "${MOONCAKE_ROOT}/sdk/lib/libshca-rdmav34.so" || return 1
            epd_check_path directory "${MOONCAKE_ROOT}/sdk/include" || return 1
            epd_check_path directory "${MOONCAKE_ROOT}/site/mooncake" || return 1
        fi
    fi
    export HCU_ADAPTER_HOST=sglang
    unset _HCU_ADAPTER_ACTIVE_HOST
    export SGLANG_PLUGINS=hcu
    export HCU_DISABLE_OPS=aiter_ar
    export HCU_DEEPEP_BRIDGE=0
    export SGLANG_HACK_FLASHMLA_BACKEND="${SGLANG_HACK_FLASHMLA_BACKEND:-torch}"
    export SGLANG_ENABLE_NAN_LOGITS_CHECK=1
    export PYTHONPATH="${ADAPTER_ROOT}:${PLUGIN_ROOT}${MOONCAKE_ROOT:+:${MOONCAKE_ROOT}/site}${PROVIDER_PYTHONPATH:+:${PROVIDER_PYTHONPATH}}"
    export CUDA_VISIBLE_DEVICES="$EPD_DEVICES"
    export HIP_VISIBLE_DEVICES="$EPD_DEVICES"
    export ROCR_VISIBLE_DEVICES="$EPD_DEVICES"
    if [[ "$role" != encoder ]]; then
        export "${role^^}_TP_SIZE=${#devices[@]}"
    fi
    export PYTHONUNBUFFERED=1
    if [[ -n "$MOONCAKE_ROOT" ]]; then
        export LD_PRELOAD="${MOONCAKE_ROOT}/sdk/lib/libibverbs.so.1:${MOONCAKE_ROOT}/sdk/lib/libshca-rdmav34.so"
        export LD_LIBRARY_PATH="${MOONCAKE_ROOT}/sdk/lib:${MOONCAKE_ROOT}/site/mooncake${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        export CPATH="${MOONCAKE_ROOT}/sdk/include${CPATH:+:${CPATH}}"
    fi
}
