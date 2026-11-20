from frankenstein2.lab import africa_text_master as M


def test_master_covers_phrases_demo_and_every_product():
    for k in ("phrase.holding", "phrase.backchannel", "phrase.out_of_scope", "demo.0", "demo.2", "commit.a"):
        assert k in M.MASTER
    for p in M.PRODUCTS:
        assert f"catalog.q.{p}.0" in M.MASTER
        assert (f"price.a.{p}" in M.MASTER) != (f"missing.a.{p}" in M.MASTER)


def test_protected_tokens_and_acceptance():
    m = M.MASTER["order.a.0"]
    assert M.protected(m) == sorted(["Mario", "Fjordby", "2026-11-14"])
    good = "Asante Mario. Agizo lako, Fjordby three-seat sofa, linatarajiwa 2026-11-14."
    assert M.accept(m, good, "Thank you Mario. Your order, Fjordby three-seat sofa, is expected on 2026-11-14.")[0]
    assert M.accept(m, good.replace("2026-11-14", "kesho"), m)[1] == "protected tokens changed"
    assert M.accept(m, "", m)[1] == "empty"
    assert M.accept(m, m, m)[1] == "untranslated"
    assert not M.accept(m, good, "The weather is nice today.")[0]


def test_chrf_orders_similarity():
    a = "Hello, do you have a three-seat sofa and how much is it?"
    assert M.chrf(a, a) == 1.0
    assert M.chrf(a, "Hi, do you have a three seat sofa, what does it cost?") > M.chrf(a, "Goodbye and thanks.")
