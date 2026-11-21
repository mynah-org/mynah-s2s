"""The store's return flow in African languages, end to end: the caller gives name and postcode (the order lookup),
asks to return the item, then confirms with a yes. The agent must call find_customer, prepare_return and, only after
the yes, commit_return; the backend refuses a commit without an explicit confirmation in the caller's words.

The caller lines are the translated store sentences (hybrid/lab/african/data/africa_texts_v6.json: order.q.0,
return.q.0, yes.q.0). AfricaTTS does not read digits, so the postcode is said in English, digit by digit, as callers
often do ("one zero one two one"). The server's talker speaks the caller. Needs a running African server:

    HYBRID_AFRICA_RET_URL=ws://127.0.0.1:8773/v1/session [HYBRID_AFRICA_RET_LANGS=sw,zu,...] [HYBRID_AFRICA_RET_OUT=dir] \\
        python -m pytest -q -s hybrid/tests/gpu/test_africa_return_e2e.py --gpu
"""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

URL = os.environ.get("HYBRID_AFRICA_RET_URL", "")
LANGS = [x for x in os.environ.get("HYBRID_AFRICA_RET_LANGS", "sw,sn,lg,zu,xh,ha,ig,yo,rw,am").split(",") if x]
PARALLEL = int(os.environ.get("HYBRID_AFRICA_RET_PARALLEL", "3"))
DIGITS = "one zero one two one"
_RESULTS: dict = {}


def lines(lang: str):
    from hybrid.lab.african.sft_data import load_texts_v6
    t = load_texts_v6().get(lang, {})
    keys = ("order.q.0", "return.q.0", "yes.q.0")
    if not all(k in t for k in keys):
        return None
    return [t["order.q.0"].replace("10121", DIGITS), t["return.q.0"], t["yes.q.0"]]


CASES = [lang for lang in LANGS if lines(lang)]


def results():
    if not _RESULTS:
        from hybrid.lab.demo_dialogue_check import run_many
        out = Path(os.environ.get("HYBRID_AFRICA_RET_OUT", "") or tempfile.mkdtemp(prefix="f2-africa-ret-"))
        out.mkdir(parents=True, exist_ok=True)
        jobs = [(lang, lines(lang), None) for lang in CASES]
        _RESULTS.update(asyncio.run(run_many(
            URL, jobs, out, PARALLEL,
            on_result=lambda r: print("AFRICA_RET", r.get("lang"), r.get("tools"),
                                      json.dumps([x.get("result", "")[:80] for x in r.get("results", [])],
                                                 ensure_ascii=False),
                                      [x.get("heard", "")[:60] for x in r.get("lines", [])], flush=True))))
    return _RESULTS


@pytest.mark.skipif(not URL, reason="set HYBRID_AFRICA_RET_URL to a running African server")
@pytest.mark.parametrize("lang", CASES)
def test_african_return_flow(lang):
    r = results()[f"store:{lang}"]
    assert not r["errors"], r["errors"]
    assert all(x.get("answered") for x in r["lines"]), ("answers", r["lines"])
    res = r.get("results") or []
    verified = [x for x in res if x["name"] == "find_customer" and '"verified"' in x.get("result", "")]
    assert verified, ("customer verified", res)
    assert any(x["name"] == "prepare_return" and "pending_confirmation" in x.get("result", "") for x in res), res
    assert any(x["name"] == "commit_return" and '"submitted"' in x.get("result", "") for x in res), res
