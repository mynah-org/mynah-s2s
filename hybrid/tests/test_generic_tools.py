"""Generic tool-use data for the African LoRA: well-formed calls on varied schemas, held-out tools kept out."""

from hybrid.lab.african import generic_tools as G
from hybrid.lab.african.text_master import accept_kept
from hybrid.llm.qwen import parse_calls

SYS = lambda p, lang: f"{p} ({lang})"   # noqa: E731


def test_master_keeps_what_the_calls_take():
    m = G.master()
    assert len(m) == 2 * len(G.EP)
    for e in G.EP:
        for k in e.get("keep", []):
            assert k in e["u"], (e["k"], k)
        if e["kind"] in ("call", "chain"):
            assert e["tool"] in G.TOOLS and set(e["args"]) <= set(G.TOOLS[e["tool"]][1]), e["k"]
            assert set(G.TOOLS[e["tool"]][2]) <= set(e["args"]), ("required", e["k"])


def test_cases_are_valid_calls_on_the_schemas_they_offer():
    cs = G.cases({}, ["en"], SYS, copies=2)
    assert cs and all(len(c) == 6 for c in cs)
    names_seen = set()
    for lang, msgs, target, tool, args, tools in cs:
        assert 3 <= len(tools) <= 9 and msgs[0]["role"] == "system"
        shown = {t["function"]["name"]: t["function"] for t in tools}
        if tool:
            assert parse_calls(target) == [{"name": tool, "arguments": {k: str(v) for k, v in args.items()}}] or \
                parse_calls(target)[0]["name"] == tool
            assert tool in shown and set(args) <= set(shown[tool]["parameters"]["properties"])
            assert set(shown[tool]["parameters"]["required"]) <= set(args)
            names_seen.add(tool)
        else:
            assert "<tool_call>" not in target
    assert len(names_seen) > len(G.TOOLS) - len(G.HELD_TOOLS)     # the names vary (aliases used)


def test_held_out_tools_never_reach_training():
    held_names = {n for h in G.HELD_TOOLS for n in [h] + G.TOOLS[h][3]}
    for _, _, target, tool, _, tools in G.cases({}, ["en"], SYS, copies=3):
        assert tool not in held_names
        assert not {t["function"]["name"] for t in tools} & held_names


def test_look_alikes_are_offered_with_the_right_tool():
    for _, msgs, target, tool, _, tools in G.cases({}, ["en"], SYS, copies=1):
        if tool and msgs[-1]["role"] == "user" and "weather" in msgs[-1]["content"].lower():
            descs = " ".join(t["function"]["description"] for t in tools).lower()
            assert "time" in descs                  # get_local_time sits next to get_weather


def test_heldout_rows_cover_held_tools_and_held_languages():
    m = G.master()
    texts = {"ny": {k: {"text": v["text"] + " (ny)", "ok": True} for k, v in m.items()}}
    rows = G.heldout_rows(texts, ["en", "ny"], SYS)
    held = [r for r in rows if r["split"] == "held_tool"]
    assert held and {r["tool"] for r in held if r["tool"]} == G.HELD_TOOLS
    assert any(r["split"] == "held_lang" and r["lang"] == "ny" for r in rows)
    assert all(r["tools"] and r["system"] for r in rows)


def test_translation_must_keep_call_values():
    ok, _ = accept_kept("What is the weather in Lagos?", "Hali ya hewa Lagos ikoje?", "What is the weather in Lagos?",
                        ["Lagos"])
    bad, why = accept_kept("What is the weather in Lagos?", "Hali ya hewa ikoje?", "What is the weather in Lagos?",
                           ["Lagos"])
    assert ok and not bad and "kept" in why
