from frankenstein2.lab import africa_unseen_tools as U

STORE = ("search_catalog", "find_customer", "prepare_return", "commit_return", "escalate_to_human")


def test_unseen_tools_are_new_except_the_distractor():
    names = {t["name"] for t in U.TOOLS}
    assert names & set(STORE) == {"search_catalog"}
    for key, (text, tool, args) in U.MASTER.items():
        assert tool is None or tool in names, key
        for v in args.values():                      # every checked argument is a protected token of the request
            assert v in U.protected(text), (key, v)


def test_rows_keep_only_translations_with_their_protected_tokens():
    tr = {"sw": {"weather.1": {"text": "Hali ya hewa ikoje Nairobi leo?", "ok": True},
                 "weather.2": {"text": "Je, kutanyesha kesho?", "ok": True},           # lost "Kampala"
                 "none.1": {"text": "Asante sana, kwaheri.", "ok": False}}}               # rejected upstream
    t = U.accepted(tr)
    assert t == {"sw": {"weather.1": "Hali ya hewa ikoje Nairobi leo?"}}
    r = U.rows(t)
    sw = [x for x in r if x["lang"] == "sw"]
    assert len(sw) == 1 and sw[0]["tool"] == "get_weather" and sw[0]["args"] == {"city": "Nairobi"}
    assert len([x for x in r if x["lang"] == "en"]) == len(U.MASTER)
    assert {x["tool"] for x in r} >= {None, "convert_currency", "set_reminder", "book_table"}
