import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import site
import sys
import sysconfig
from urllib.parse import urlsplit
from urllib.request import url2pathname


def installed_paths():
    paths = [sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]
    paths.extend(site.getsitepackages())
    paths.append(site.getusersitepackages())
    executable_root = Path(sys.executable).absolute().parent.parent
    if (executable_root / "pyvenv.cfg").is_file():
        paths.extend(str(path) for path in (executable_root / "lib").glob("python*/site-packages"))
        paths.append(str(executable_root / "Lib/site-packages"))
    paths = list(dict.fromkeys(path for path in paths if path))
    found = {}
    for dist in importlib.metadata.distributions(path=paths):
        name = (dist.metadata.get("Name") or "").lower().replace("_", "-")
        if name not in {"sglang", "sgl-kernel", "hcu-sglang-plugin", "megamoe", "mega-moe",
                        "deepgemm", "deep-gemm", "mooncake-transfer-engine"}:
            continue
        raw = dist.read_text("direct_url.json")
        try:
            direct = json.loads(raw) if raw else {}
        except ValueError:
            continue
        url = urlsplit(direct.get("url", ""))
        root = Path(url2pathname(url.path)) if url.scheme == "file" else Path(dist.locate_file(""))
        found.setdefault(name, set()).add(str(root))
    return found


def scan(roots, max_depth):
    found = {key: set() for key in ("MOONCAKE_ROOT", "BLAS_TUNING_ROOT",
                                   "MODEL_PATH", "PREFILL_EXPERT_LOCATION", "DECODE_EXPERT_LOCATION",
                                   "PROVIDER_PYTHONPATH")}
    skipped = {".git", ".cache", "__pycache__", "node_modules", "artifacts", "traces"}
    for root in roots:
        if not root.is_dir():
            continue
        for directory, dirs, files in os.walk(root):
            path = Path(directory)
            depth = len(path.relative_to(root).parts)
            dirs[:] = [name for name in dirs if name not in skipped] if depth < max_depth else []
            if all((path / name).exists() for name in (
                    "sdk/lib/libibverbs.so.1", "sdk/lib/libshca-rdmav34.so",
                    "sdk/include", "site/mooncake")):
                found["MOONCAKE_ROOT"].add(str(path))
            if all((path / name).exists() for name in (
                    "rocblas/library", "hipblaslt/library", "hipblaslt/tuning.txt", "wo_a_algo.json")):
                found["BLAS_TUNING_ROOT"].add(str(path))
            if "config.json" in files:
                try:
                    config_file = path / "config.json"
                    config = json.loads(config_file.read_text()) if config_file.stat().st_size < 1048576 else {}
                    if config.get("model_type") == "deepseek_v41" and not config.get("language_model_only", False):
                        found["MODEL_PATH"].add(str(path))
                except (OSError, ValueError):
                    pass
            for name in files:
                if name.endswith(".pt") and "static" in name.lower():
                    for role in ("prefill", "decode"):
                        if role in name.lower() or (name == "static_load.pt" and role in str(path).lower()):
                            found[f"{role.upper()}_EXPERT_LOCATION"].add(str(path / name))
            if any((path / name / "__init__.py").is_file() for name in ("megamoe", "deep_gemm", "deepgemm")):
                found["PROVIDER_PYTHONPATH"].add(str(path))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="*")
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--installed-only", action="store_true")
    args = parser.parse_args()
    installed = installed_paths()
    print("Installed distributions (metadata only; inference packages are not imported):")
    for name, paths in sorted(installed.items()):
        for path in sorted(paths):
            print(f"  {name}: {path}")
    if args.installed_only:
        return
    plugin = Path(__file__).resolve().parents[2]
    roots = [Path(value) for value in args.roots] if args.roots else [
        plugin.parent, Path("/opt"), Path("/models"), Path("/model"), Path("/jsyadmin")]
    roots = list(dict.fromkeys(root.resolve() for root in roots if root.is_dir()))
    print(f"\nSearching to depth {args.max_depth}: " + ", ".join(map(str, roots)), flush=True)
    found = scan(roots, args.max_depth)
    for key, paths in found.items():
        print(f"\n{key}:")
        if not paths:
            print("  NOT FOUND")
        for path in sorted(paths):
            print(f"  export {key}={shlex.quote(path)}")
    print("\nCandidates only: confirm the installed SGLang version/source, checkpoint, provider ABI and role expert file before use.")
    print("Installed providers need no extra PROVIDER_PYTHONPATH; private provider sites must be configured explicitly.")
    print("MOONCAKE_ROOT may be empty when Mooncake and the matching RDMA libraries are installed system-wide.")
    print("For missing paths, rerun epd_find_paths with the mounted parent directories; increase --max-depth if needed.")


if __name__ == "__main__":
    main()
