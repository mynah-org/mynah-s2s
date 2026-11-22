"""The store backend behind the web UI's furniture scenario, as the hybrid engine drives it."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "labs/multilingual/scripts/agentbench"))

from tenant_backend import TenantBackend, keyword_match  # noqa: E402

from hybrid.llm.qwen import note_caller_turn  # noqa: E402


def backend():
    spec = json.load(open(ROOT / "labs/multilingual/scripts/agentbench/tenant_furniture.json"))
    said: list = []
    be = TenantBackend(spec, user_activity=lambda: len(said), user_transcript=lambda: said)   # as build.qwen_factory
    be._said = said
    return be


def test_plural_and_singular_keywords_find_the_product():
    assert keyword_match("divano", "avete dei divani") and keyword_match("divano", "un divano")
    assert keyword_match("armadio", "armadi bianchi") and keyword_match("lampada", "due lampade")
    assert keyword_match("three-seat", "a three seat sofa")
    assert not keyword_match("divano", "sedie") and not keyword_match("sofa", "so")
    hits = json.loads(backend().search_catalog({"query": "divani"}))["results"]
    assert {h["name"] for h in hits} == {"Fjordby three-seat sofa", "Fjordby two-seat sofa"}


def test_unproductive_call_budget_resets_on_each_caller_turn():
    """Two empty searches, then the caller speaks again: the next search runs (it was denied for the rest of the
    call, because the hybrid engine never told the backend about new caller turns)."""
    be = backend()
    for q in ("sedie", "tavoli"):
        note_caller_turn(be, [{"role": "user", "content": f"cerco {q}"}])
        assert json.loads(be.search_catalog({"query": q}))["results"] == []
    note_caller_turn(be, [{"role": "user", "content": "mi serve un divano"}])
    assert json.loads(be.search_catalog({"query": "divano"}))["results"]
    # without a new caller turn the budget still holds: two more empty searches, then denied
    assert json.loads(be.search_catalog({"query": "sedie"}))["results"] == []
    assert json.loads(be.search_catalog({"query": "tavoli"}))["results"] == []
    assert json.loads(be.search_catalog({"query": "sgabelli"}))["status"] == "denied"


def test_note_caller_turn_ignores_non_user_tails_and_missing_backends():
    be = backend()
    note_caller_turn(be, [{"role": "user", "content": "ciao"}, {"role": "tool", "content": "{}"}])
    note_caller_turn(None, [{"role": "user", "content": "ciao"}])
    note_caller_turn(be, [])
    assert be._said == []
