"""Opt-in end-to-end store dialogue for the African profile, the counterpart of test_e2e_samples.py for sw / sn / lg.

Start an African server (docs/hybrid-african.md) with a caller voice (--voice caller=WAV), then:

    HYBRID_AFRICA_E2E_URL=ws://127.0.0.1:8891/v1/session python -m pytest -q hybrid/tests/gpu/test_africa_dialogue_e2e.py --gpu

The web UI's three store lines (webui/server.py DEMO_SCRIPT) are spoken by the server's own talker as the caller and
streamed in as a microphone would (hybrid/lab/demo_dialogue_check.py), HYBRID_AFRICA_E2E_PARALLEL at once. Per
language: no errors, the first line heard (ASR ratio), every line answered with audio, a catalogue search, and the
price of the catalogue's three-seat sofa (499) in the first answer.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu
ROOT = Path(__file__).resolve().parents[3]
URL = os.environ.get("HYBRID_AFRICA_E2E_URL", "")
LANGS = [x for x in os.environ.get("HYBRID_AFRICA_E2E_LANGS", "sw,sn,lg,zu,xh,ha,ig,yo,rw,am").split(",") if x]
FIRST_LINE_RATIO = {"sw": 0.7}           # 0.6 elsewhere: Omni reads most of these languages less well than Swahili
PARALLEL = int(os.environ.get("HYBRID_AFRICA_E2E_PARALLEL", "3"))
_RESULTS: dict = {}
_SKIPPED: set = set()             # asked languages the server's talker does not serve


def results():
    if not _RESULTS and not _SKIPPED:
        sys.path.insert(0, str(ROOT / "webui"))
        sys.path.insert(0, str(ROOT))
        from server import DEMO_SCRIPT
        from hybrid.lab.demo_dialogue_check import run_many
        out = Path(os.environ.get("HYBRID_AFRICA_E2E_OUT", "") or tempfile.mkdtemp(prefix="f2-africa-e2e-"))
        out.mkdir(parents=True, exist_ok=True)
        from hybrid.lab.demo_dialogue_check import served_or_skip
        run, skip = served_or_skip(URL, LANGS)            # a talker serves only its own languages
        _SKIPPED.update(skip)
        print("AFRICA_E2E_LANGS run", run, "not served", skip, flush=True)
        jobs = [(lang, DEMO_SCRIPT[lang], None) for lang in run]
        from hybrid.lab.demo_dialogue_check import load_recorded
        smp = os.environ.get("HYBRID_AFRICA_SAMPLES", "")         # recorded caller lines (the e2e samples dataset)
        rec = load_recorded(smp) if smp else None
        print("AFRICA_CALLER", f"recorded from {smp}" if smp else "spoken by the server's talker", flush=True)
        _RESULTS.update(asyncio.run(run_many(URL, jobs, out, PARALLEL, recorded=rec,
                                             on_result=lambda r: print("AFRICA_E2E", r.get("lang"), r.get("pass"),
                                                                       r.get("tools"), r.get("said"), flush=True))))
    return _RESULTS


@pytest.mark.skipif(not URL, reason="set HYBRID_AFRICA_E2E_URL to a running African server")
@pytest.mark.parametrize("lang", LANGS)
def test_african_store_dialogue(lang):
    done = results()
    if lang in _SKIPPED:
        pytest.skip(f"{lang} is not served by this server's talker")
    r = done[f"store:{lang}"]
    assert not r["errors"], r["errors"]
    assert r["lines"][0].get("ratio", 0) >= FIRST_LINE_RATIO.get(lang, 0.6), ("ASR", r["lines"][0])
    assert all(x.get("answered") for x in r["lines"]), ("answers", r["lines"])
    assert "search_catalog" in r["tools"], r["tools"]
    said = " ".join(r.get("said") or [])
    assert "499" in said, ("price", r.get("said"))
