# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from contextvars import ContextVar

_LOADING = ContextVar("hyv4_loading_weights", default=False)
_SCALE_NAMES = (
    (".experts.gate_up_proj_scale", ".experts.w13_weight_scale"),
    (".experts.down_proj_scale", ".experts.w2_weight_scale"),
)


def load_weights(original, model, weights):
    token = _LOADING.set(True)
    try:
        return original(model, weights)
    finally:
        _LOADING.reset(token)


def around_fused_expert_tensor(original, name, loaded_weight, params_dict):
    if _LOADING.get() and loaded_weight.ndim == 3 and loaded_weight.shape[-1] == 1:
        for suffix, target in _SCALE_NAMES:
            if not name.endswith(suffix):
                continue
            key = name.removesuffix(suffix) + target
            alias = key + "_inv"
            if alias in params_dict or key not in params_dict:
                break
            param = params_dict[key]
            if loaded_weight.shape[1:] != param.shape[1:]:
                raise ValueError(
                    f"{key} channel scale shape mismatch: "
                    f"{loaded_weight.shape} vs {param.shape}"
                )
            return original(name, loaded_weight, {alias: param})
    return original(name, loaded_weight, params_dict)
