from frankenstein2.lab import africa_flows as F


def test_master_and_flows_match():
    used = {k for d, v, s in F.FLOWS for k in F.keys_of(d, v, s)}
    assert used == set(F.MASTER)
    assert "restaurant" not in F.DOMAINS and all(d in F.DOMAINS for d, _, _ in F.FLOWS)


def test_cases_check_first_then_book_once():
    cs = F.cases({}, ["en"], lambda p, lang: "SYS " + p)
    assert len(cs) == sum(1 for _, _, s in F.FLOWS for x in s if x[0] in ("a", "call"))
    first = cs[0]
    assert first[0] == "en" and first[1][0]["role"] == "system" and first[3] == "check_rooms"
    assert first[5] == F.DOMAINS["hotel"]["tools"]
    hotel_c = [c for c in cs if c[1][1]["content"].startswith("Hello, do you have a room")]
    assert len({c[4]["time"] for c in cs if c[3] == "book_trip"}) == 3          # one per variant, as HH:MM
    assert hotel_c[0][3] is None and hotel_c[1][3] == "check_rooms" and hotel_c[1][4]["nights"] == 2
    books = [c for c in cs if c[3] and c[3].startswith(("book", "reserve", "buy"))]
    booking = [f for f in F.FLOWS if f[0] != "city"]                    # v9 city questions book nothing
    assert len(books) == len(booking) and all(c[4]["date"] in (F.TODAY, F.TOMORROW) for c in books)


def test_a_language_needs_every_sentence_accepted():
    texts = {"sw": {k: {"text": "x " + k, "ok": True} for k in F.MASTER}}
    texts["sw"]["salon.a.u1"]["ok"] = False
    texts["sw"]["salon.b.u3"]["ok"] = False                     # a name-only line: taken as written anyway
    got = F.dialogues(texts, ["sw"])
    assert len(got) == len(F.FLOWS) - 1


def test_renamed_copies_change_name_and_code_everywhere():
    seq = F.dialogues({}, ["en"])[0][2]
    two = F.renamed(seq, 1)
    old = next(s[2]["name"] for s in seq if s[0] == "call" and "name" in s[2])
    new = next(s[2]["name"] for s in two if s[0] == "call" and "name" in s[2])
    assert old != new and new in F.NAMES and not any(old in str(s) for s in two)
    assert F.renamed(seq, 0) is seq


def test_city_flows_standard_names_retry_and_ask_again():
    import json
    from frankenstein2.lab import africa_flows as F
    cs = [c for c in F.cases({}, ["en"], lambda p, l: p, copies=3) if c[5] is F.DOMAINS["city"]["tools"]]
    calls = [(c[3], c[4]) for c in cs if c[3]]
    assert ("museum_hours", {"city": "Mombasa", "date": "tomorrow"}) in calls         # heard "Mombaza"
    b = [c for c in cs if c[3] == "pharmacy_hours" and c[4]["city"] == "Kigali"][0]
    assert json.loads(b[1][-1]["content"])["error"].startswith("no place")            # retried after the error
    ask = [c for c in cs if c[3] is None and "say it again" in c[2]]
    assert ask and ask[0][1][-1]["role"] == "tool"                                   # asks after the second failure
    assert len([c for c in cs if c[3] == "exchange_rate"]) == 2                       # one copy each (no name)
