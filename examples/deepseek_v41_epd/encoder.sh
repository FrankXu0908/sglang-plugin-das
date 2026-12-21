#!/bin/bash

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
epd_options encoder "${ENCODER_PORT:-30010}" "$@"
EPD_DEVICES="${ENCODER_DEVICES:-0}"
epd_runtime_env encoder || exit $?
ulimit -c 0

export no_proxy="${no_proxy:-},localhost,127.0.0.1,${PREFILL_HOST},${DECODE_HOST},${ENCODER_HOST}"
export NO_PROXY="$no_proxy"

readonly PORT=$EPD_PORT
readonly MODEL_PATH=$EPD_MODEL_PATH
readonly DIST_TIMEOUT=${DIST_TIMEOUT:-1800}

export SGLANG_DSV41_VIT_FUSED_KERNELS="${SGLANG_DSV41_VIT_FUSED_KERNELS:-1}"
export SGLANG_VIT_ENABLE_CUDA_GRAPH="${SGLANG_VIT_ENABLE_CUDA_GRAPH:-1}"

the_host=${HOSTNAME:-node}

epd_run encoder "running_dpsk-v41_EPD_E_TP1_${the_host}.log" sglang serve \
    --model-path "$MODEL_PATH" \
    --host "$ENCODER_HOST" \
    --port "$PORT" \
    --tp-size 1 \
    --pp-size 1 \
    --trust-remote-code \
    --encoder-only \
    --encoder-transfer-backend "${ENCODER_TRANSFER_BACKEND:-zmq_to_scheduler}" \
    --disaggregation-ib-device shca_0,shca_1,shca_2,shca_3 \
    --cuda-graph-backend-prefill disabled \
    --cuda-graph-backend-decode disabled \
    --disable-custom-all-reduce \
    --mem-fraction-static "${ENCODER_MEM_FRACTION_STATIC:-0.80}" \
    --max-running-requests "${ENCODER_MAX_RUNNING_REQUESTS:-4}" \
    --dist-timeout "$DIST_TIMEOUT" \
    "${ENCODER_EXTRA_ARGS[@]}" "${EPD_ARGS[@]}"
