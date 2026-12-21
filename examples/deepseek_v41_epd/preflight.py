import importlib.util
import hashlib
import json
import os
from importlib.metadata import distribution
from pathlib import Path
import subprocess
import sys


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def mooncake_runtime():
    import mooncake.engine as engine

    require(hasattr(engine, "TransferEngine"), "Mooncake TransferEngine is unavailable")
    source = Path(engine.__file__).resolve()
    root = os.environ.get("MOONCAKE_ROOT")
    if root:
        require(source.parent == (Path(root) / "site/mooncake").resolve(),
                f"Mooncake resolved outside MOONCAKE_ROOT: {source}")
    return {"mode": "private" if root else "installed", "engine": str(source),
            "version": distribution("mooncake-transfer-engine").version}


def main():
    role = sys.argv[1]
    if role == "router":
        from sglang_router.router import Router

        require(Router is not None, "Install the matching compiled sglang-router wheel")
        print(json.dumps({"role": role, "python": sys.executable,
                          "router": importlib.util.find_spec("sglang_router").origin}))
        return

    roots = {name: Path(os.environ[name]).resolve() for name in (
        "ADAPTER_ROOT", "PLUGIN_ROOT", "MODEL_PATH"
    )}
    startup = sys.modules.get("sitecustomize")
    require(startup is not None, "adapter sitecustomize did not load at Python startup")
    require(Path(startup.__file__).resolve() == roots["ADAPTER_ROOT"] / "sitecustomize.py",
            "sitecustomize does not come from ADAPTER_ROOT")

    from hcu_sglang.compat.aiter import bootstrap_aiter_compat

    bootstrap_aiter_compat()
    import torch
    from hcu_adapter import bootstrap

    require(torch.version.hip and torch.cuda.is_available(), "HCU/DTK Torch or device access is unavailable")
    require(bootstrap._installed_pid == os.getpid()
            and os.environ.get("_HCU_ADAPTER_ACTIVE_HOST") == "sglang",
            "adapter did not select the sglang host at startup")
    sources = {}
    for package, expected in (
        ("sglang", None),
        ("hcu_sglang", roots["PLUGIN_ROOT"] / "hcu_sglang"),
        ("hcu_adapter", roots["ADAPTER_ROOT"] / "hcu_adapter"),
        ("sgl_kernel", roots["ADAPTER_ROOT"] / "sgl_kernel"),
    ):
        spec = importlib.util.find_spec(package)
        require(spec is not None and spec.origin is not None, f"Cannot locate {package}")
        source = Path(spec.origin).resolve()
        require(expected is None or source.parent == expected,
                f"{package} resolved to unexpected source: {source}")
        sources[package] = str(source)
    entries = [(ep.name, ep.value) for ep in distribution("hcu-sglang-plugin").entry_points
               if ep.group == "sglang.srt.plugins"]
    require(entries == [("hcu", "hcu_sglang:register")], "Install plugin entry-point metadata in this Python environment")
    sglang_version = distribution("sglang").version
    config_bytes = (roots["MODEL_PATH"] / "config.json").read_bytes()
    config = json.loads(config_bytes)
    require(config.get("model_type") == "deepseek_v41" and not config.get("language_model_only", False),
            "Use the multimodal deepseek_v41 checkpoint, not a language_model_only export")
    require(set(config.get("architectures", [])) & {"DeepseekV4ForCausalLM", "DeepseekV41ForCausalLM"},
            "Unsupported checkpoint architecture")
    quant = config.get("quantization_config") or {}
    w4a8 = quant.get("format") == "pack-quantized" and any(
        (group.get("weights") or {}).get("num_bits") == 4
        and (group.get("input_activations") or {}).get("num_bits") == 8
        for group in (quant.get("config_groups") or {}).values()
    )
    require(role == "encoder" or not w4a8 or all(
        (roots["PLUGIN_ROOT"] / relative).is_file()
        for relative in (
            "hcu_sglang/layers/quantization/compressed_w4a8.py",
            "hcu_sglang/layers/quantization/slimquant_w4a8_marlin.py",
        )
    ), "CT W4A8 routing or weight-method module is missing; restore it before W4A8 EPD serving")
    needed = 1 if role == "encoder" else int(os.environ[f"{role.upper()}_TP_SIZE"])
    require(needed > 0 and torch.cuda.device_count() == needed, f"Expose exactly {needed} GPU(s) for {role}")
    mooncake = mooncake_runtime()
    revisions = {}
    for name in ("ADAPTER_ROOT", "PLUGIN_ROOT"):
        revisions[name] = {
            "sha": subprocess.check_output(["git", "-C", str(roots[name]), "rev-parse", "HEAD"], text=True).strip(),
            "status": subprocess.check_output(["git", "-C", str(roots[name]), "status", "--porcelain"], text=True).splitlines(),
        }
    print(json.dumps({"role": role, "python": sys.executable, "sglang_version": sglang_version,
                      "sources": sources, "entries": entries, "hip": torch.version.hip,
                      "devices": torch.cuda.device_count(), "revisions": revisions,
                      "mooncake": mooncake,
                      "model_config_sha256": hashlib.sha256(config_bytes).hexdigest()}, indent=2))


if __name__ == "__main__":
    main()
