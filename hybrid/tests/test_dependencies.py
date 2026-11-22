"""pyproject.toml (uv) and hybrid/requirements.txt (pip) declare the same engine runtime."""
import re
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")          # Python 3.11+ (the engine supports 3.10: skipped there)

ROOT = Path(__file__).resolve().parents[2]


def names(reqs):
    return {re.split(r"[\s<>=!~;\[(]", r.strip(), maxsplit=1)[0].lower().replace("_", "-") for r in reqs if r.strip()}


def test_pip_and_uv_list_the_same_runtime():
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    pip = [ln.split("#")[0] for ln in (ROOT / "hybrid" / "requirements.txt").read_text().splitlines()]
    assert names(proj["dependencies"]) == names(pip)


def test_talker_extras_cover_what_the_setup_installs():
    from hybrid.scripts.setup_african import ENGINE_AFRICA_NODEPS, ENGINE_PHONEME_NODEPS, ENGINE_PHONEME_PIP
    extra = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert names(ENGINE_PHONEME_NODEPS + ENGINE_PHONEME_PIP) - {"tokenizers", "safetensors", "scipy"} <= names(extra["phonemes"])
    assert names(ENGINE_AFRICA_NODEPS) <= names(extra["african"])
