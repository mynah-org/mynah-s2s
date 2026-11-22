#!/usr/bin/env python3
"""Is this environment the one the engine is validated with? Every pinned package of pyproject.toml (the runtime and
the extras asked for) installed at exactly its version, and every module the server loads importable.

    python scripts/check_env.py [--extras phonemes,african] [--no-imports] [--cuda]

Prints one line per problem and exits 1 when there is any; ENV_OK otherwise. Run by scripts/install.sh, by
`make smoke` and by CI after a clean install.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# what the server imports at start, per extra (a missing dependency of one of them breaks the server, not the setup)
IMPORTS = {
    "": ["torch", "triton", "safetensors", "tokenizers", "jinja2", "numpy", "scipy", "websockets", "soxr",
         "huggingface_hub", "hybrid.server.build", "hybrid.server.multi", "hybrid.runtime", "hybrid.llm.qwen",
         "hybrid.llm.qwen_own.engine", "hybrid.tts.pocket.lang_cache", "hybrid.tts.pocket.cross_step",
         "hybrid.text.normalize"],
    "phonemes": ["pocket_tts", "hybrid.tts.phonemes.batch", "hybrid.tts.phonemes.frontend"],
    "african": ["pocket_tts", "africa_tts", "africa_g2p", "librosa"],
}


def pins(extras) -> dict:
    """{package: version} from pyproject.toml's dependencies and the extras (pure but for the file)."""
    import tomllib
    p = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    specs = list(p["dependencies"]) + [x for e in extras for x in p["optional-dependencies"][e]]
    out = {}
    for s in specs:
        spec, _, marker = s.partition(";")
        if "sys_platform == 'linux'" in marker and not sys.platform.startswith("linux"):
            continue
        name, _, ver = spec.strip().partition("==")
        out[name.strip().lower().replace("_", "-")] = ver.strip()
    return out


def mismatches(want: dict, installed) -> list:
    """Problems between pinned and installed versions (pure): installed(name) -> version or None. A local build tag
    (2.13.0+cu130) matches its public version."""
    out = []
    for name, ver in sorted(want.items()):
        got = installed(name)
        if got is None:
            out.append(f"{name}: not installed (pinned {ver})")
        elif got.split("+")[0] != ver:
            out.append(f"{name}: {got} installed, {ver} pinned")
    return out


def installed_version(name):
    import importlib.metadata as m
    try:
        return m.version(name)
    except m.PackageNotFoundError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extras", default="", help="comma-separated pyproject extras to check too (phonemes, african)")
    ap.add_argument("--no-imports", action="store_true")
    ap.add_argument("--cuda", action="store_true", help="also require torch to see a GPU")
    a = ap.parse_args(argv)
    extras = [x for x in a.extras.split(",") if x]
    sys.path.insert(0, str(ROOT))
    problems = mismatches(pins(extras), installed_version)
    if not a.no_imports:
        for mod in dict.fromkeys(m for e in [""] + extras for m in IMPORTS.get(e, [])):
            try:
                importlib.import_module(mod)
            except Exception as e:  # noqa: BLE001 - report every broken import
                problems.append(f"import {mod}: {type(e).__name__}: {e}")
    if a.cuda:
        import torch
        if not torch.cuda.is_available():
            problems.append("torch does not see a GPU")
    for p in problems:
        print("ENV_PROBLEM", p)
    if not problems:
        print("ENV_OK", f"python {sys.version.split()[0]}", "extras", extras or "-")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
