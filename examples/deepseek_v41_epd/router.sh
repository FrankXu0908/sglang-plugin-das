#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"
epd_options router "${ROUTER_PORT:-30003}" "$@"
: "${PREFILL_HOST:?set PREFILL_HOST}"
: "${DECODE_HOST:?set DECODE_HOST}"
epd_run router "" env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    HCU_ADAPTER_HOST=none _HCU_ADAPTER_ACTIVE_HOST=none SGLANG_PLUGINS=__ifb_no_general_plugins__ \
    CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= PYTHONPATH= \
    "${ROUTER_PYTHON:-python3}" -m sglang_router.launch_router \
    --host "${ROUTER_BIND_HOST:-${PREFILL_HOST}}" --port "${ROUTER_PORT:-30003}" --pd-disaggregation \
    --prefill "http://${PREFILL_HOST}:${PREFILL_PORT:-30000}" "${BOOTSTRAP_PORT:-8998}" --decode "http://${DECODE_HOST}:${DECODE_PORT:-30000}" \
    --policy round_robin --prometheus-port "${ROUTER_METRICS_PORT:-29003}" \
    --request-timeout-secs "${REQUEST_TIMEOUT_SECS:-120000}" --disable-retries \
    "${ROUTER_EXTRA_ARGS[@]}" "${EPD_ARGS[@]}"
