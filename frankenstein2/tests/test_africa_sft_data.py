import json

from frankenstein2.lab import africa_sft_data as D


def test_every_language_has_multi_turn_dialogues_with_no_tool_follow_ups():
    for lang in D.LANGS:
        ds = [d for d in D.dialogues("train") if d.lang == lang]
        steps = [c for d in ds for c in d.cases]
        assert any(len([m for m in c[1] if m["role"] == "user"]) >= 3 for c in steps), lang     # a third user turn
        finals = [c[2] for c in steps if c[3] is None]
        assert D.FINAL_DELIVERY[lang] in finals and D.FINAL_BYE[lang] in finals and D.FINAL_HELLO[lang] in finals


def test_queries_use_catalogue_terms_and_results_match_the_backend_format():
    for c in D.cases("train") + D.cases("held"):
        if c[3] == "search_catalog":
            assert c[4]["query"].isascii(), c[4]          # the catalogue's English term, not the caller's words
    r = json.loads(D.search_result("Fjordby three-seat sofa", 499))
    assert r["results"][0] == {"name": "Fjordby three-seat sofa", "price_eur": 499}
    assert json.loads(D.search_result(None, None))["results"] == []
    v = json.loads(D.customer_result("C1001", "Mario Rossi", "Fjordby three-seat sofa", "2026-11-14"))
    assert v["status"] == "verified" and v["latest_order"]["item"] == "Fjordby three-seat sofa"


def test_held_out_products_and_phrases_never_appear_in_training():
    train = json.dumps([c[1] for c in D.cases("train")], ensure_ascii=False)
    for lang in D.LANGS:
        for p, *_ in D.PRODUCTS[lang]["held"]:
            assert p not in train, (lang, p)
        for q in D.DELIVERY_Q[lang]["held"] + D.BYE_Q[lang]["held"] + D.HELLO_Q[lang]["held"]:
            assert q not in train, (lang, q)


def test_targets_follow_from_their_messages():
    for lang, msgs, target, tool, args in D.cases("train", system="SYS"):
        assert msgs[-1]["role"] in ("user", "tool")
        if tool:
            assert target == D.call(tool, args)
    with_sys = [c for c in D.cases("train", system="SYS") if c[1][0]["role"] == "system"]
    assert 0 < len(with_sys) < len(D.cases("train"))
