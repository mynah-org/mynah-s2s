"""The GPU lab scripts parse, and make their output directory themselves (a given SMOKE_OUT / SOAK_OUT that did not
exist yet failed the first smoke on a clean machine)."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ["hybrid/lab/smoke.sh", "hybrid/lab/soak.sh", "hybrid/lab/fresh_box.sh", "scripts/install.sh"]


@pytest.mark.parametrize("path", SCRIPTS)
def test_script_parses(path):
    subprocess.run(["bash", "-n", str(ROOT / path)], check=True)


@pytest.mark.parametrize("path,var", [("hybrid/lab/smoke.sh", "SMOKE_OUT"), ("hybrid/lab/soak.sh", "SOAK_OUT")])
def test_output_directory_is_created(path, var):
    s = (ROOT / path).read_text()
    assert re.search(r'OUT=\$\{' + var + r':-.*\}; mkdir -p "\$OUT"', s), f"{path} must mkdir -p its {var}"


def test_soak_runs_the_african_profile_on_its_own_port():
    """africa-* configs start hybrid-african-serve (port 8773, AFRICAN_ARGS); the phoneme one only the languages the
    African phoneme model serves."""
    s = (ROOT / "hybrid/lab/soak.sh").read_text()
    assert "africa-tts|africa-phonemes)" in s and "PORT=8773; TARGET=hybrid-african-serve; ARGS=AFRICAN_ARGS" in s
    assert "A7=sw,lg,zu,ha,yo,rw,am" in s and "8772/v1" not in s and "127.0.0.1:$PORT " in s


def test_every_hybrid_server_writes_where_the_web_ui_and_make_traces_read():
    """The web UI's Traces tab and `make traces` read $(HYBRID_TRACE_DIR)/f2_traces.sqlite; a server started by
    `make hybrid-multi` once wrote to .f2-traces instead and the tab stayed empty."""
    mk = (ROOT / "Makefile").read_text()
    dirs = re.findall(r"hybrid/server/serve\.py[^\n]*?--trace-dir (\S+)", mk)
    dirs += re.findall(r"--port 8773 --trace-dir (\S+)", mk)
    assert len(dirs) >= 3 and set(dirs) == {'"$(HYBRID_TRACE_DIR)"'}, dirs
    assert "TRACE_DB = --trace-db $(HYBRID_TRACE_DIR)/f2_traces.sqlite" in mk
