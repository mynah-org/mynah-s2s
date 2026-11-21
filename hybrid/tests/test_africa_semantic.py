import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "labs" / "omni_duplex"))
from africa_semantic_check import CASES, assess  # noqa: E402


def events(lang, **override):
    c = CASES[lang]
    e = [
        {"ev": "asr.turn", "text": c["reference"]},
        {"ev": "tool.completed", "name": "search_catalog", "args": {"query": f"sofa {c['entity']}"}},
        {"ev": "llm.done", "text": f"{c['final_marker']} sofa {c['entity']} kwa bei ya euro {c['price']}."},
        {"ev": "tts.done", "sid": "0:0:1:agent"},
    ]
    return e


@pytest.mark.parametrize("lang", list(CASES))
def test_semantic_check_accepts_good_turn(lang):
    r = assess(lang, events(lang))
    assert r["pass"], r


def test_semantic_check_rejects_bad_final():
    e = events("sw")
    e[-2]["text"] = "SofayangoziQuestion:"
    r = assess("sw", e)
    assert not r["pass"]
    assert any("final" in x for x in r["issues"])


def test_semantic_check_rejects_lost_tool_argument():
    e = events("sn")
    e[1]["args"]["query"] = "unknown"
    r = assess("sn", e)
    assert not r["pass"]
    assert any("tool query" in x for x in r["issues"])
