"""scripts/install.sh's logic on real driver outputs and token files (no GPU: a fake nvidia-smi on PATH)."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "scripts" / "install_lib.sh"

HEADERS = {   # the second line of `nvidia-smi` on real drivers -> the CUDA version the installer must read
    "| NVIDIA-SMI 615.71.09              KMD Version: 615.71.09     CUDA UMD Version: 13.4     |": "134",
    "| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |": "130",
    "| NVIDIA-SMI 570.172.08             Driver Version: 570.172.08     CUDA Version: 12.8     |": "128",
    "| NVIDIA-SMI 535.230.02             Driver Version: 535.230.02     CUDA Version: 12.2     |": "122",
}


def run(script, path_dir=None, env=None, home=None):
    e = {"PATH": f"{path_dir}:/usr/bin:/bin" if path_dir else "/usr/bin:/bin", "HOME": str(home or "/nonexistent")}
    e.update(env or {})
    r = subprocess.run(["bash", "-c", f". '{LIB}'; {script}"], capture_output=True, text=True, env=e)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def fake_smi(tmp_path, header, q=""):
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    s = d / "nvidia-smi"
    s.write_text("#!/bin/bash\nif [ \"$1\" = -q ]; then cat <<'Q'\n" + q + "\nQ\nelse cat <<'H'\n"
                 "Sun Nov 22 12:26:02 2026\n+-------+\n" + header + "\n+-------+\nH\nfi\n")
    s.chmod(0o755)
    return d


@pytest.mark.parametrize("header,want", list(HEADERS.items()))
def test_cuda_version_of_every_driver_format(tmp_path, header, want):
    assert run("cuda_version", fake_smi(tmp_path, header)) == want


def test_cuda_version_from_the_query_when_the_header_has_none(tmp_path):
    d = fake_smi(tmp_path, "| NVIDIA-SMI 999 |", q="CUDA Version                  : 13.1 [Deprecated]")
    assert run("cuda_version", d) == "131"


def test_no_driver_reads_zero(tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    smi = d / "nvidia-smi"
    smi.write_text("#!/bin/sh\nexit 127\n")
    smi.chmod(0o755)
    assert run("cuda_version", d) == "0"


@pytest.mark.parametrize("cuda,idx", [("134", "cu130"), ("130", "cu130"), ("129", "cu128"), ("128", "cu128"),
                                      ("126", "cu126"), ("124", "cu124"), ("122", ""), ("0", "")])
def test_torch_index_for_the_driver(cuda, idx):
    assert run(f"torch_index {cuda}") == idx


TOKEN = "hf_" + "a1B2" * 9


@pytest.mark.parametrize("content", [TOKEN, f"{TOKEN}\n", f"HF_TOKEN={TOKEN}\n", f"  HF_TOKEN = {TOKEN}\n",
                                     f'export HF_TOKEN="{TOKEN}"\n', f"HF_TOKEN='{TOKEN}'"])
def test_token_file_formats(tmp_path, content):
    f = tmp_path / "tok"
    f.write_text(content)
    assert run(f"read_hf_token '{f}'") == TOKEN


def test_token_from_env_wins_and_cli_login_is_the_fallback(tmp_path):
    f = tmp_path / "tok"
    f.write_text("HF_TOKEN=hf_fromfile")
    assert run(f"read_hf_token '{f}'", env={"HF_TOKEN": "hf_fromenv"}) == "hf_fromenv"
    (tmp_path / ".cache" / "huggingface").mkdir(parents=True)
    (tmp_path / ".cache" / "huggingface" / "token").write_text(TOKEN + "\n")
    assert run(f"read_hf_token '{tmp_path / 'missing'}'", home=tmp_path) == TOKEN
    assert run(f"read_hf_token '{tmp_path / 'missing'}'") == ""


def test_installer_syntax_and_help():
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "install.sh")], check=True)
    r = subprocess.run(["bash", str(ROOT / "scripts" / "install.sh"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "hybrid-african" in r.stdout


def test_installer_pins_the_torch_of_pyproject():
    import re
    pin = re.search(r'"torch==([0-9.]+)"', (ROOT / "pyproject.toml").read_text()).group(1)
    assert f"TORCH={pin}" in (ROOT / "scripts" / "install.sh").read_text()


def test_env_check_reports_missing_and_wrong_versions():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_env import mismatches
    got = {"torch": "2.13.0+cu130", "numpy": "2.4.0"}.get
    out = mismatches({"torch": "2.13.0", "numpy": "2.5.5", "pydantic": "2.14.4"}, got)
    assert out == ["numpy: 2.4.0 installed, 2.5.5 pinned", "pydantic: not installed (pinned 2.14.4)"]
    assert mismatches({"torch": "2.13.0"}, {"torch": "2.14.1+cu130"}.get) == ["torch: 2.14.1+cu130 installed, 2.13.0 pinned"]


def test_env_check_reads_every_pin_of_the_extras():
    tomllib = pytest.importorskip("tomllib")
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from check_env import IMPORTS, pins
    p = pins(["phonemes", "african"])
    assert p["torch"] == "2.13.0" and p["africa-tts"] == "0.5.2" and p["pydantic"] and "pytest" not in p
    assert set(IMPORTS) == {"", "phonemes", "african"}
    del tomllib
