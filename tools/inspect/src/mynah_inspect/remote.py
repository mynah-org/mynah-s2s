"""Run the collector on a remote host over SSH (stdlib python3 there; nothing installed, no GPU touched).

The two stdlib modules are concatenated and piped to ``nice ionice python3 -`` on the host; only header bytes are
read there, and only the JSON bundle comes back. Host names and paths are NOT stored in the bundle.
"""
from __future__ import annotations

import json
import pathlib
import subprocess

_HERE = pathlib.Path(__file__).parent


def _payload(path):
    code = []
    for name in ("formats.py", "collect.py"):
        src = (_HERE / name).read_text()
        code.append("\n".join(l for l in src.splitlines() if not l.startswith("from __future__")))
    code.append(f"import json, sys\njson.dump(collect(LocalFS({path!r})), sys.stdout)\n")
    return "\n".join(code)


def collect_ssh(host, path, timeout=600):
    remote = ("if command -v ionice >/dev/null; then exec nice -n 19 ionice -c3 python3 -; "
              "else exec nice -n 19 python3 -; fi")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, remote]
    r = subprocess.run(cmd, input=_payload(path), capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"remote collect failed (rc={r.returncode}): {r.stderr.strip()[-800:]}")
    bundle = json.loads(r.stdout)
    bundle["source"]["kind"] = "ssh"  # host and path deliberately not recorded (public outputs)
    return bundle
