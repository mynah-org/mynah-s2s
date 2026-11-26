"""Malformed-call retries, required-parameter checks and result grounding of the Qwen client (African profile)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.llm.qwen import (MALFORMED, QwenLLM, confirmations_from_schemas, grounded, grounding_for,
                             missing_required, normalize_tool_call, result_numbers, side_effects_from_schemas,
                             tool_retry_for, validate_tool_args)  # noqa: E402
from hybrid.tests.test_llm_plugins import FakeQwenProc, drain  # noqa: E402

SEARCH = ("<tool_call>\n<function=search_catalog>\n<parameter=query>\nsofa\n</parameter>\n</function>\n"
          "</tool_call>")
SCHEMAS = [{"type": "function", "function": {"name": "search_catalog", "description": "",
                                             "parameters": {"type": "object", "required": ["query"]}}}]
RESULT = json.dumps({"items": [{"name": "Fjordby", "price_eur": 499}]})


def said(evs):
    return "".join(e["text"] for e in evs if e["ev"] == "text")


def client(replies, retry=2, ground=True, lang="yo"):
    proc = FakeQwenProc(replies)
    q = QwenLLM(proc, "s", "sys", SCHEMAS, {"search_catalog": lambda a: RESULT}, lang)
    q.tool_retry, q.ground = retry, ground
    return proc, q


def test_pure_helpers():
    assert missing_required(SCHEMAS, "search_catalog", {}) == ["query"]
    assert missing_required(SCHEMAS, "search_catalog", {"query": ""}) == ["query"]
    assert missing_required(SCHEMAS, "search_catalog", {"query": "sofa"}) == []
    assert missing_required(SCHEMAS, "nope", {}) == []
    assert result_numbers([RESULT, json.dumps({"error": "x", "code": 42})]) == {"499"}
    assert grounded("O jẹ́ euro 499.", {"499"}) and not grounded("Mi ò ní àga.", {"499"})
    assert grounded("4,55 euro", {"4.55"}) and grounded("499 euro", {"499.0"}) and grounded("anything", set())


def test_tool_schema_validation_is_tolerant_of_spoken_numeric_strings():
    schemas = [{"type": "function", "function": {"name": "book", "parameters": {
        "type": "object", "required": ["seats"],
        "properties": {"seats": {"type": "integer"}, "kind": {"type": "string", "enum": ["sofa", "chair"]}},
    }}}]
    assert validate_tool_args(schemas, "book", {"seats": "3", "kind": "sofa"}) == []
    assert "seats must be integer" in validate_tool_args(schemas, "book", {"seats": "many"})[0]
    assert validate_tool_args(schemas, "book", {}) == ["missing required parameter: seats"]


def test_nested_tool_schema_validation_catches_voice_parameter_drift():
    schemas = [{"type": "function", "function": {"name": "book", "parameters": {
        "type": "object", "additionalProperties": False, "required": ["guest", "slots"],
        "properties": {
            "guest": {"type": "object", "required": ["name"], "properties": {
                "name": {"type": "string", "minLength": 2},
            }},
            "slots": {"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 1}},
        },
    }}}]
    errors = validate_tool_args(schemas, "book", {"guest": {"name": "A"}, "slots": ["many"], "extra": True})
    assert any("guest.name" in x for x in errors)
    assert any("slots[0] must be integer" in x for x in errors)
    assert any("unexpected parameter: extra" in x for x in errors)


def test_tool_call_normalization_repairs_only_unique_schema_drift():
    schemas = [{"type": "function", "function": {"name": "search_catalog", "parameters": {
        "type": "object", "properties": {"full_name": {"type": "string"},
                                             "kind": {"type": "string", "enum": ["sofa", "chair"]},
                                             "active": {"type": "boolean"}},
    }}}]
    call, fixes = normalize_tool_call({"name": "searchCatalog", "arguments": {
        "fullName": "Mario Rossi", "kind": "SOFA", "active": "true"}}, schemas)
    assert call["name"] == "search_catalog"
    assert call["arguments"] == {"full_name": "Mario Rossi", "kind": "sofa", "active": True}
    assert len(fixes) == 4 and call["arguments_raw"]["fullName"] == "Mario Rossi"


def test_tool_call_normalization_does_not_guess_semantic_parameter_names():
    schemas = [{"type": "function", "function": {"name": "search_catalog", "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}},
    }}}]
    call, fixes = normalize_tool_call({"name": "searchCatalog", "arguments": {"searchTerm": "sofa"}}, schemas)
    assert call["name"] == "search_catalog" and call["arguments"] == {"searchTerm": "sofa"}
    assert any("tool name" in x for x in fixes) and not any("searchTerm" in x and "query" in x for x in fixes)


def test_normalized_call_reaches_backend_and_preserves_raw_args():
    schemas = [{"type": "function", "function": {"name": "search_catalog", "parameters": {
        "type": "object", "required": ["query"], "properties": {"query": {"type": "string"}},
    }}}]
    proc = FakeQwenProc(["<tool_call>\n<function=searchCatalog>\n<parameter=query>\nsofa\n</parameter>\n</function>\n</tool_call>", "Trovato."])
    seen = []
    q = QwenLLM(proc, "s", "sys", schemas, {"search_catalog": lambda a: (seen.append(a), RESULT)[1]}, "it")
    q.submit(1, [{"role": "user", "content": "cerca un divano"}])
    evs = drain(q)
    start = next(e for e in evs if e["ev"] == "tool_start")
    done = next(e for e in evs if e["ev"] == "tool")
    assert seen == [{"query": "sofa"}] and start["name"] == done["name"] == "search_catalog"
    assert start["fixes"] and done["args_raw"] == {"query": "sofa"}


def test_side_effect_schema_requires_key_and_deduplicates_completed_call():
    schemas = [{"type": "function", "function": {"name": "commit_return", "x-side-effect": True,
        "x-idempotency-key": "request_id", "parameters": {"type": "object", "required": ["request_id"],
        "properties": {"request_id": {"type": "string"}, "reason": {"type": "string"}}}}}]
    assert side_effects_from_schemas(schemas) == {"commit_return": "request_id"}
    calls = []
    call = "<tool_call>\n<function=commit_return>\n<parameter=request_id>R1</parameter>\n</function>\n</tool_call>"
    proc = FakeQwenProc([call, "Fatto.", call, "Già fatto."])
    q = QwenLLM(proc, "s", "sys", schemas, {"commit_return": lambda a: (calls.append(a), '{"status":"completed"}')[1]}, "it",
                max_rounds=1, side_effects={"commit_return": "request_id"})
    q.submit(1, [{"role": "user", "content": "fai il reso"}])
    first = drain(q)
    q.submit(2, [{"role": "user", "content": "ripeti il reso"}])
    second = drain(q)
    assert len(calls) == 1
    assert json.loads(next(e for e in second if e["ev"] == "tool")["result"])["status"] == "already_done"


def test_cancelled_side_effect_is_marked_unknown_and_not_retried():
    import threading
    gate = threading.Event()
    call = "<tool_call>\n<function=commit_return>\n<parameter=request_id>R2</parameter>\n</function>\n</tool_call>"
    schemas = [{"type": "function", "function": {"name": "commit_return", "parameters": {
        "type": "object", "properties": {"request_id": {"type": "string"}}}}}]
    proc = FakeQwenProc([call, call, "Non ripeto."])
    q = QwenLLM(proc, "s", "sys", schemas, {"commit_return": lambda a: (gate.wait(2), '{"status":"completed"}')[1]}, "it",
                max_rounds=1, side_effects={"commit_return": "request_id"})
    q.submit(1, [{"role": "user", "content": "fai"}])
    q.poll(); q.cancel(1); gate.set()
    q.submit(2, [{"role": "user", "content": "rifai"}])
    evs = drain(q)
    assert json.loads(next(e for e in evs if e["ev"] == "tool")["result"])["status"] == "unknown"


def test_confirmation_schema_blocks_then_allows_one_mutating_call():
    schemas = [{"type": "function", "function": {"name": "book_table", "x-side-effect": True,
        "x-confirmation": True, "parameters": {"type": "object", "required": ["slot"],
        "properties": {"slot": {"type": "string"}}}}}]
    assert confirmations_from_schemas(schemas) == {"book_table"}
    call = "<tool_call>\n<function=book_table>\n<parameter=slot>20:00</parameter>\n</function>\n</tool_call>"
    proc = FakeQwenProc([call, "Serve conferma.", call, "Prenotato."])
    calls = []
    q = QwenLLM(proc, "s", "sys", schemas, {"book_table": lambda a: (calls.append(a), '{"status":"completed"}')[1]},
                "it", max_rounds=1)
    q.submit(1, [{"role": "user", "content": "prenota"}])
    first = drain(q)
    needed = next(e for e in first if e["ev"] == "confirmation_required")
    assert not calls and q.confirm(needed["confirmation_id"])
    q.submit(2, [{"role": "user", "content": "confermo"}])
    second = drain(q)
    assert len(calls) == 1 and next(e for e in second if e["ev"] == "tool")["status"] == "completed"


def test_confirmation_expires_before_a_late_browser_click():
    now = [100.0]
    schemas = [{"type": "function", "function": {"name": "book_table", "x-side-effect": True,
        "x-confirmation": True, "parameters": {"type": "object", "required": ["slot"],
        "properties": {"slot": {"type": "string"}}}}}]
    call = "<tool_call>\n<function=book_table>\n<parameter=slot>20:00</parameter>\n</function>\n</tool_call>"
    proc = FakeQwenProc([call, "Serve conferma."])
    q = QwenLLM(proc, "s", "sys", schemas, {"book_table": lambda a: "{}"}, "it",
                max_rounds=1, clock=lambda: now[0], confirmation_ttl_s=5)
    q.submit(1, [{"role": "user", "content": "prenota"}])
    first = drain(q)
    confirmation_id = next(e for e in first if e["ev"] == "confirmation_required")["confirmation_id"]
    now[0] += 6
    assert not q.confirm(confirmation_id)


def test_invalid_mutating_args_are_rejected_before_confirmation():
    schemas = [{"type": "function", "function": {"name": "book_table", "x-side-effect": True,
        "x-confirmation": True, "parameters": {"type": "object", "required": ["slot"],
        "properties": {"slot": {"type": "string", "pattern": r"^\d{2}:\d{2}$"}}}}}]
    call = "<tool_call>\n<function=book_table>\n<parameter=slot>tomorrow</parameter>\n</function>\n</tool_call>"
    proc = FakeQwenProc([call, "Indico un orario valido."])
    calls = []
    q = QwenLLM(proc, "s", "sys", schemas, {"book_table": lambda a: calls.append(a) or "{}"}, "it", max_rounds=1)
    q.submit(1, [{"role": "user", "content": "prenota"}])
    evs = drain(q)
    assert not calls and not any(e["ev"] == "confirmation_required" for e in evs)
    assert any(e["ev"] == "validation_error" for e in evs)


def test_auto_settings_follow_the_profile():
    assert tool_retry_for(NS(talker="africa", tool_retry="auto")) == 2
    assert tool_retry_for(NS(talker="swap", tool_retry="auto")) == 1
    assert tool_retry_for(NS(talker="swap", tool_retry="1")) == 1
    assert grounding_for(NS(talker="africa", tool_grounding="auto"))
    assert grounding_for(NS(talker="swap", tool_grounding="auto"))
    assert grounding_for(NS(talker="swap", tool_grounding="on"))
    assert not grounding_for(NS(talker="africa", tool_grounding="off"))


def test_a_malformed_call_is_answered_and_retried():
    proc, q = client(["<tool_call>\n<function=search_catalog>\nsofa", SEARCH, "Fjordby jẹ́ euro 499."])
    q.submit(1, [{"role": "user", "content": "Ṣé ẹ ní àga?"}])
    evs = drain(q)
    assert q.retries == 1 and [e["name"] for e in evs if e["ev"] == "tool"] == ["search_catalog"]
    assert any(e["ev"] == "retry" for e in evs)
    assert proc.sent[1]["messages"][-1] == {"role": "tool", "content": MALFORMED}
    assert said(evs) == "Fjordby jẹ́ euro 499." and "<" not in said(evs)


def test_retries_stop_at_the_limit():
    bad = "<tool_call>\n<function=search_catalog>\nsofa"
    proc, q = client([bad, bad, bad], retry=2)
    q.submit(1, [{"role": "user", "content": "Ṣé ẹ ní àga?"}])
    evs = drain(q)
    assert q.retries == 2 and len(proc.sent) == 3 and evs[-1]["ev"] == "done"
    assert said(evs)                                         # never an empty turn (the out-of-scope phrase)


def test_no_retry_when_off():
    proc, q = client(["<tool_call>\n<function=search_catalog>\nsofa"], retry=0)
    q.submit(1, [{"role": "user", "content": "x"}])
    drain(q)
    assert q.retries == 0 and len(proc.sent) == 1


def test_a_missing_required_parameter_is_reported_without_calling_the_backend():
    calls = []
    proc = FakeQwenProc(["<tool_call>\n<function=search_catalog>\n</function>\n</tool_call>", SEARCH, "499 euro."])
    q = QwenLLM(proc, "s", "sys", SCHEMAS, {"search_catalog": lambda a: (calls.append(a), RESULT)[1]}, "yo")
    q.submit(1, [{"role": "user", "content": "x"}])
    evs = drain(q)
    first = [e for e in evs if e["ev"] == "tool"][0]
    assert json.loads(first["result"]) == {"error": "missing required parameter", "missing": ["query"]}
    assert calls == [{"query": "sofa"}]


def test_invalid_typed_parameter_is_reported_without_calling_the_backend():
    schemas = [{"type": "function", "function": {"name": "book", "parameters": {
        "type": "object", "properties": {"seats": {"type": "integer"}}, "required": ["seats"]}}}]
    calls = []
    proc = FakeQwenProc(["<tool_call>\n<function=book>\n<parameter=seats>many</parameter>\n</function>\n</tool_call>",
                         "I need the number of seats."])
    q = QwenLLM(proc, "s", "sys", schemas, {"book": lambda a: (calls.append(a), RESULT)[1]}, "en")
    q.submit(1, [{"role": "user", "content": "book it"}])
    evs = drain(q)
    first = [e for e in evs if e["ev"] == "tool"][0]
    assert json.loads(first["result"])["error"] == "invalid tool arguments"
    assert calls == []


def test_duplicate_tool_call_is_not_executed_twice():
    calls = []
    proc = FakeQwenProc([SEARCH, SEARCH, "Fjordby jẹ́ euro 499."])
    q = QwenLLM(proc, "s", "sys", SCHEMAS, {"search_catalog": lambda a: (calls.append(a), RESULT)[1]}, "yo")
    q.submit(1, [{"role": "user", "content": "x"}])
    evs = drain(q)
    assert calls == [{"query": "sofa"}]
    assert json.loads([e for e in evs if e["ev"] == "tool"][1]["result"])["error"] == "duplicate tool call"


def test_tool_circuit_breaker_limits_calls_and_extra_schema_parameters():
    calls = []
    schemas = [{"type": "function", "function": {"name": "search_catalog", "parameters": {
        "type": "object", "required": ["query"], "additionalProperties": False,
        "properties": {"query": {"type": "string"}}}}}]
    proc = FakeQwenProc([SEARCH, SEARCH, "Ho trovato un risultato."])
    q = QwenLLM(proc, "s", "sys", schemas, {"search_catalog": lambda a: (calls.append(a), RESULT)[1]}, "it",
                max_tool_calls=1)
    q.submit(1, [{"role": "user", "content": "x"}])
    evs = drain(q)
    assert len(calls) == 1
    assert json.loads([e for e in evs if e["ev"] == "tool"][1]["result"])["error"] == "tool call limit"
    assert "unexpected parameter" in validate_tool_args(schemas, "search_catalog", {"query": "x", "extra": 1})[0]


def test_a_reply_that_ignores_the_result_is_regenerated_and_never_spoken():
    proc, q = client([SEARCH, "Mi ò ní àga ìjọkọ.", "A ní Fjordby, euro 499."])
    q.submit(1, [{"role": "user", "content": "Ṣé ẹ ní àga?"}])
    evs = drain(q)
    assert q.regrounds == 1 and said(evs) == "A ní Fjordby, euro 499."
    assert "(Tell the caller the values" in proc.sent[2]["messages"][-1]["content"]


def test_the_regenerated_reply_is_spoken_even_if_still_ungrounded():
    proc, q = client([SEARCH, "Mi ò ní.", "Mi ò ní rárá."])
    q.submit(1, [{"role": "user", "content": "x"}])
    evs = drain(q)
    assert q.regrounds == 1 and said(evs) == "Mi ò ní rárá." and len(proc.sent) == 3


def test_a_grounded_reply_is_spoken_once_without_regeneration():
    proc, q = client([SEARCH, "Fjordby jẹ́ euro 499."])
    q.submit(1, [{"role": "user", "content": "x"}])
    evs = drain(q)
    assert q.regrounds == 0 and said(evs) == "Fjordby jẹ́ euro 499." and len(proc.sent) == 2


def test_grounding_off_speaks_as_it_streams():
    proc, q = client([SEARCH, "Mi ò ní àga."], ground=False)
    q.submit(1, [{"role": "user", "content": "x"}])
    evs = drain(q)
    assert q.regrounds == 0 and said(evs) == "Mi ò ní àga."
    assert len([e for e in evs if e["ev"] == "text"]) > 1     # streamed in pieces, not held


def test_the_stack_reports_what_is_active():
    from hybrid.server.build import tools_label
    assert tools_label(NS(talker="africa", tool_retry="auto", tool_grounding="auto")) == "retry 2, grounding on"
    assert tools_label(NS(talker="swap", tool_retry="auto", tool_grounding="auto")) == "retry 1, grounding on"


def test_a_server_without_its_setup_says_what_to_run(tmp_path):
    import pytest
    from hybrid.server.build import check_setup
    with pytest.raises(SystemExit, match="setup"):
        check_setup(NS(ears_bundle=""))
    with pytest.raises(SystemExit, match="setup"):
        check_setup(NS(ears_bundle=str(tmp_path)))
    (tmp_path / "nemotron").mkdir()
    (tmp_path / "nemotron" / "config.json").write_text("{}")
    check_setup(NS(ears_bundle=str(tmp_path)))


def test_talker_dependencies_never_touch_the_engines_torch():
    from hybrid.scripts.setup_african import other_deps
    req = ["torch>=2.5", "pydantic>=2", "fastapi>=0.100", "requests>=2.20.0", "Torchaudio", "triton; sys_platform == 'linux'",
           "pytest; extra == 'dev'", "numpy (>=1.26)"]
    assert other_deps(req) == ["pydantic>=2", "fastapi>=0.100", "requests>=2.20.0", "numpy (>=1.26)"]


def test_the_start_up_config_says_what_runs():
    from hybrid.server.build import config_summary
    a = NS(talker="swap", talker_mode="auto", llm_choice="qwen4b", qwen_mode="int8", pocket_precision="int4",
           pocket_base_precision="bf16", pocket_preload="it,en,fr", max_sessions=4, qwen_slots=4, min_free_vram_gb=2.0,
           min_free_ram_gb=1.0, talker_vram_langs=4, talker_vram_cap="hard", talker_host_langs=8, tool_retry="auto",
           tool_grounding="auto", omni_size="")
    c = config_summary(a)
    assert c["profile"] == "hybrid-multi" and c["precision"]["llm"] == "qwen4b int8"
    assert c["precision"]["talker"] == "delta packages int4, base bf16" and c["talker_cache"]["cap"] == "hard"
    assert c["tools"] == {"retry": 1, "grounding": True} and "asr" not in c["precision"]
    a.talker, a.talker_mode, a.phoneme_precision, a.omni_size, a.omni_precision = "africa", "phonemes-africa", "w4", "1b", "int4"
    c = config_summary(a)
    assert c["profile"] == "hybrid-african" and c["precision"]["talker"] == "phoneme model w4"
    assert c["precision"]["asr"] == "Omni CTC v2 1b int4" and "talker_cache" not in c and c["tools"]["retry"] == 2
