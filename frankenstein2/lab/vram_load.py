"""GPU memory of a running Frankenstein server with C concurrent sessions: the capacity numbers of docs/modes.md.

For each C in --cs, C store dialogues (the web UI's demo lines, languages cycled from --langs) run at once against
the server, while a thread samples `nvidia-smi --query-compute-apps` every half second and sums every process on
the GPU (one for v2, four for v3: server, ears, LLM, talker). Prints the idle total before the first load and, per C,
the peak total, the peak per process and how many dialogues passed (an overloaded server shows up as failures, not
only as memory):

    python frankenstein2/lab/vram_load.py --url ws://127.0.0.1:8772/v1/session --langs it,en,fr --cs 1,4,8 --out x.json

The server must accept C sessions (--max-sessions >= C; the LLM batches up to --qwen-slots sessions).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_apps(text: str) -> dict:
    """{pid: MiB} from `nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits` (pure)."""
    out = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit():
            try:
                out[int(parts[0])] = int(float(parts[1]))
            except ValueError:
                pass
    return out


def jobs_for(c: int, langs: list, script: dict) -> list:
    """C store-dialogue jobs, languages cycled (pure)."""
    have = [x for x in langs if x in script] or list(script)[:1]
    return [(have[i % len(have)], script[have[i % len(have)]], None) for i in range(c)]


class Sampler(threading.Thread):  # pragma: no cover - nvidia-smi
    def __init__(self, every_s: float = 0.5):
        super().__init__(daemon=True)
        self.every_s, self.stop, self.peak_total, self.peak_pid = every_s, threading.Event(), 0, {}

    def sample(self) -> dict:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return parse_apps(r.stdout)

    def run(self):
        while not self.stop.is_set():
            apps = self.sample()
            self.peak_total = max(self.peak_total, sum(apps.values()))
            for p, m in apps.items():
                self.peak_pid[p] = max(self.peak_pid.get(p, 0), m)
            self.stop.wait(self.every_s)


def main() -> None:  # pragma: no cover - needs a running server and a GPU
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--langs", default="it,en,fr")
    ap.add_argument("--cs", default="1,4,8")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "webui"))
    from server import DEMO_SCRIPT
    from frankenstein2.lab.demo_dialogue_check import run_many
    idle = Sampler().sample()
    print("VRAM_IDLE total_mib", sum(idle.values()), "per_process", json.dumps(idle), flush=True)
    res = {"idle_mib": sum(idle.values()), "idle_per_process": idle, "loads": []}
    out_dir = Path(tempfile.mkdtemp(prefix="vram-load-"))
    for c in [int(x) for x in a.cs.split(",") if x]:
        (out_dir / f"c{c}").mkdir(parents=True, exist_ok=True)   # run_lang saves each dialogue's audio there
        s = Sampler(); s.start()
        t0 = time.monotonic()
        r = asyncio.run(run_many(a.url, jobs_for(c, [x for x in a.langs.split(",") if x], DEMO_SCRIPT),
                                 out_dir / f"c{c}", parallel=c))
        s.stop.set(); s.join()
        good = {k for k, v in r.items() if not v.get("errors") and all(x.get("answered") for x in v.get("lines", []))}
        ok, missed = len(good), sorted(str(k) for k in r if k not in good)
        errs = sorted({str(e)[:120] for v in r.values() for e in v.get("errors", [])})
        row = {"c": c, "peak_mib": s.peak_total, "peak_per_process": s.peak_pid, "answered": ok, "of": c, "missed": missed, "errors": errs,
               "wall_s": round(time.monotonic() - t0, 1)}
        res["loads"].append(row)
        print("VRAM_LOAD c", c, "peak_mib", s.peak_total, "answered", f"{ok}/{c}", "per_process",
              json.dumps(s.peak_pid), "errors", json.dumps(errs), "missed", json.dumps(missed), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
