from frankenstein2.lab import africa_flows as F


def test_master_and_flows_match():
    used = {k for d, v, s in F.FLOWS for k in F.keys_of(d, v, s)}
    assert used == set(F.MASTER)
    assert "restaurant" not in F.DOMAINS and all(d in F.DOMAINS for d, _, _ in F.FLOWS)


def test_cases_check_first_then_book_once():
    cs = F.cases({}, ["en"], lambda p, lang: "SYS " + p)
    assert len(cs) == sum(1 for _, _, s in F.FLOWS for x in s if x[0] in ("a", "call"))
    first = cs[0]
    assert first[0] == "en" and first[1][0]["role"] == "system" and first[3] == "check_slots"
    assert first[5] == F.DOMAINS["clinic"]["tools"]
    hotel_c = [c for c in cs if c[1][1]["content"].startswith("Hello, do you have a room")]
    assert hotel_c[0][3] is None and hotel_c[1][3] == "check_rooms" and hotel_c[1][4]["nights"] == 2
    books = [c for c in cs if c[3] and c[3].startswith(("book", "reserve"))]
    assert len(books) == len(F.FLOWS) and all(c[4]["date"] in (F.TODAY, F.TOMORROW) for c in books)


def test_a_language_needs_every_sentence_accepted():
    texts = {"sw": {k: {"text": "x " + k, "ok": True} for k in F.MASTER}}
    texts["sw"]["salon.a.u2"]["ok"] = False
    doms = [d for _, d, _ in F.dialogues(texts, ["sw"])]
    assert "salon" not in doms and len(doms) == len(F.FLOWS) - 1
