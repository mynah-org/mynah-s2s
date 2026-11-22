"""Every direct dependency is pinned to an exact version, the same in pyproject.toml (uv), hybrid/requirements.txt
(pip) and the setup scripts that install the talkers."""
import re
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")          # Python 3.11+ (the GPU runtime needs 3.12)

ROOT = Path(__file__).resolve().parents[2]


def pins(reqs) -> dict:
    out = {}
    for r in reqs:
        r = r.split("#")[0].split(";")[0].strip()
        if r:
            name, _, ver = r.partition("==")
            out[name.strip().lower().replace("_", "-")] = ver.strip()
    return out


def project():
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def test_every_direct_dependency_is_exact():
    p = project()
    for spec in p["dependencies"] + [x for v in p["optional-dependencies"].values() for x in v]:
        assert "==" in spec and not re.search(r"[<>~!]", spec.split(";")[0]), spec


def test_pip_and_uv_pin_the_same_runtime():
    pip = [ln for ln in (ROOT / "hybrid" / "requirements.txt").read_text().splitlines() if not ln.startswith("#")]
    assert pins(project()["dependencies"]) == pins(pip)


def test_the_setup_installs_the_pinned_versions():
    from hybrid.scripts.setup_african import (ENGINE_AFRICA_NODEPS, ENGINE_AFRICA_PIP, ENGINE_PHONEME_NODEPS,
                                              ENGINE_PHONEME_PIP, TALKER_PIP)
    p = project()
    known = {**pins(p["dependencies"]), **pins(p["optional-dependencies"]["african"])}
    for name, ver in pins(ENGINE_PHONEME_NODEPS + ENGINE_PHONEME_PIP + ENGINE_AFRICA_NODEPS + ENGINE_AFRICA_PIP
                          + TALKER_PIP).items():
        assert known.get(name) == ver, (name, ver, known.get(name))
    # everything the african extra pins goes into the engine's own environment (one-process server)
    engine = pins(ENGINE_PHONEME_NODEPS + ENGINE_PHONEME_PIP + ENGINE_AFRICA_NODEPS + ENGINE_AFRICA_PIP)
    assert set(pins(p["optional-dependencies"]["african"])) <= set(engine) | set(pins(p["dependencies"]))
