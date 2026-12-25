#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${ROCM_PATH:-/opt/dtk}/bin/aicc" -O3 -std=c++20 --offload-arch=gfx936 \
    -fPIC -shared -DHIP_ENABLE_WARP_SYNC_BUILTINS -ffp-contract=off \
    -x hip "$HERE/h3_bf16_ops.hip" -o "$HERE/../hcu_sglang/multimodal_gen/h3_bf16_ops.so"
