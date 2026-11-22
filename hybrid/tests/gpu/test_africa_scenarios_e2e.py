"""The demo scenarios (hybrid/scenarios.py: restaurant, weather, travel) in African languages, end to end.

Tools and flows the tool LoRA never saw in training: the restaurant books in several turns (availability, the
caller's name, confirmation, a booking code), weather and travel call live APIs. Each scenario's caller lines are
spoken by the server's own talker, heard by the ears and Omni, answered by the LLM. Needs a running African server:

    HYBRID_AFRICA_SCEN_URL=ws://127.0.0.1:8773/v1/session [HYBRID_AFRICA_SCEN_LANGS=sw,zu,...] \\
    [HYBRID_AFRICA_SCEN_IDS=restaurant,weather,travel] [HYBRID_AFRICA_SCEN_PARALLEL=3] [HYBRID_AFRICA_SCEN_OUT=dir] \\
        python -m pytest -q -s hybrid/tests/gpu/test_africa_scenarios_e2e.py --gpu
"""

import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from hybrid import scenarios as SC  # noqa: E402

URL = os.environ.get("HYBRID_AFRICA_SCEN_URL", "")
LANGS = [x for x in os.environ.get("HYBRID_AFRICA_SCEN_LANGS", "sw,sn,lg,zu,xh,ha,ig,yo,rw,am").split(",") if x]
IDS = [x for x in os.environ.get("HYBRID_AFRICA_SCEN_IDS", "restaurant,weather,travel").split(",") if x]
PARALLEL = int(os.environ.get("HYBRID_AFRICA_SCEN_PARALLEL", "3"))
CASES = [(sc, lang) for sc in IDS for lang in LANGS if SC.SCENARIOS[sc].demo.get(lang)]
_RESULTS: dict = {}
_SKIPPED: set = set()             # asked languages the server's talker does not serve

# what each scenario must have called (the tool names in order of first use do not matter)
NEEDS = {"restaurant": {"check_availability", "book_table"}, "weather": {"get_weather"},
         "travel": {"convert_currency", "get_weather"}}


def results():
    if not _RESULTS and not _SKIPPED:
        from hybrid.lab.demo_dialogue_check import run_many
        out = Path(os.environ.get("HYBRID_AFRICA_SCEN_OUT", "") or tempfile.mkdtemp(prefix="f2-africa-scen-"))
        out.mkdir(parents=True, exist_ok=True)
        from hybrid.lab.demo_dialogue_check import served_or_skip
        run, skip = served_or_skip(URL, LANGS)            # a talker serves only its own languages
        _SKIPPED.update(skip)
        print("AFRICA_SCEN_LANGS run", run, "not served", skip, flush=True)
        jobs = [(lang, SC.SCENARIOS[sc].demo[lang], sc) for sc, lang in CASES if lang in run]
        from hybrid.lab.demo_dialogue_check import load_recorded
        smp = os.environ.get("HYBRID_AFRICA_SAMPLES", "")         # recorded caller lines (the e2e samples dataset)
        rec = load_recorded(smp) if smp else None
        print("AFRICA_CALLER", f"recorded from {smp}" if smp else "spoken by the server's talker", flush=True)
        _RESULTS.update(asyncio.run(run_many(
            URL, jobs, out, PARALLEL, recorded=rec,
            on_result=lambda r: print("AFRICA_SCEN", r.get("scenario"), r.get("lang"), r.get("tools"),
                                      json.dumps([x.get("result", "")[:90] for x in r.get("results", [])],
                                                 ensure_ascii=False),
                                      r.get("said"), flush=True))))
    return _RESULTS


@pytest.mark.skipif(not URL, reason="set HYBRID_AFRICA_SCEN_URL to a running African server")
@pytest.mark.parametrize("sc,lang", CASES)
def test_african_scenario(sc, lang):
    done = results()
    if lang in _SKIPPED:
        pytest.skip(f"{lang} is not served by this server's talker")
    r = done[f"{sc}:{lang}"]
    assert not r["errors"], r["errors"]
    assert all(x.get("answered") for x in r["lines"]), ("answers", r["lines"])
    assert NEEDS[sc] <= set(r["tools"]), ("tools", r["tools"])
    res = r.get("results") or []
    assert not [x for x in res if '"error"' in x.get("result", "") and x["name"] != "check_availability"], res
    said = " ".join(r.get("said") or [])
    if sc == "restaurant":
        booked = [x for x in res if x["name"] == "book_table" and '"booked": true' in x.get("result", "")]
        assert len(booked) == 1, ("one booking", res)
        code = re.search(r"MH-(\d{4})", booked[0]["result"])
        assert code and code.group(1) in re.sub(r"\D", "", said), ("the booking code said", r.get("said"))
