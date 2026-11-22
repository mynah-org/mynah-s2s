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
