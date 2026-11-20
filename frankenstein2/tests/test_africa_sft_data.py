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


def test_v6_covers_every_translated_language_with_disjoint_held_out():
    texts = D.load_texts_v6()
    assert {"sw", "sn", "lg", "zu", "xh", "ha", "ig", "yo", "rw", "am"} <= set(texts)
    train, held = D.cases_v6("train"), D.cases_v6("held")
    langs = {c[0] for c in train}
    assert set(texts) <= langs
    for lang in texts:                       # each language has tool calls and no-tool finals
        tools = {c[3] for c in train if c[0] == lang}
        assert "search_catalog" in tools and None in tools, lang
    tr = json.dumps([c[1] for c in train], ensure_ascii=False)
    for lang, t in texts.items():
        for k in ("catalog.q.sofa2.3", "catalog.q.lamp.3"):
            if k in t:
                assert t[k] not in tr, (lang, k)
    assert len(train) > 400 and len(held) > 200


def test_v6_skips_a_dialogue_whose_sentences_were_rejected():
    t = {"xx": {"catalog.q.sofa3.0": "q", "price.a.sofa3": "a"}}          # no delivery / bye: just the price turn
    ds = D.dialogues_v6("train", t)
    assert len(ds) == 1 and [c[3] for c in ds[0].cases] == ["search_catalog", None]


def test_v7_adds_asr_variants_of_user_sentences_only():
    texts = D.load_texts_v6()
    sw = texts["sw"]
    q = "catalog.q.sofa3.0"
    asr = {"sw": {q: ["habari mna sofa ya viti vitatu na bei yake ni ngapi".replace("sofa", "sofo"), "zzzz"]}}
    t0 = D.asr_texts(texts, asr, 0)
    assert set(t0) == {"sw"} and t0["sw"][q] != sw[q] and t0["sw"]["price.a.sofa3"] == sw["price.a.sofa3"]
    assert D.asr_texts(texts, asr, 1) == {}                     # "zzzz" is too far from the sentence: dropped
    v6, v7 = D.cases_v6("train", texts=texts), D.cases_v7("train", texts=texts, asr=asr)
    extra = v7[len(v6):]
    assert v7[:len(v6)] == v6 and extra and {c[0] for c in extra} == {"sw"}
    assert any(m["content"] == t0["sw"][q] for c in extra for m in c[1] if m["role"] == "user")
    assert not any(m["content"] == t0["sw"][q] for c in v6 for m in c[1])


def test_asr_augment_skips_sentences_with_protected_tokens():
    from frankenstein2.lab import africa_asr_augment as A
    keys = A.user_keys(D.load_texts_v6()["sw"])
    assert any(k.startswith("catalog.q.") for k in keys) and any(k.startswith("bye.q.") for k in keys)
    assert not any(k.startswith(("order.q.", "return.q.")) for k in keys)   # names, postcodes, product names
    assert not any(k.startswith(("price.a.", "delivery.a")) for k in keys)  # never the agent's sentences
