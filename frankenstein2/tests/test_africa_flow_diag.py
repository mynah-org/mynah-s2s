from frankenstein2.lab import africa_flow_diag as D


def test_localize_swaps_the_foreign_cities():
    assert D.localize("Hali ya hewa New York kesho? Na London?") == "Hali ya hewa Nairobi kesho? Na Lagos?"
    assert D.localize("muNew York") == "muNairobi"


def test_scenario_ok_per_flow():
    av = {"name": "check_availability", "args": {}, "result": '{"free_times": []}'}
    bk = {"name": "book_table", "args": {}, "result": '{"booked": true, "code": "MH-1234"}'}
    assert D.scenario_ok("restaurant", [av, bk]) == (True, "booked")
    assert D.scenario_ok("restaurant", [bk])[0] is False
    w = {"name": "get_weather", "args": {"city": "x"}, "result": '{"place": "x"}'}
    assert D.scenario_ok("weather", [w, w])[0] and not D.scenario_ok("weather", [w])[0]
    cv = {"name": "convert_currency", "args": {"amount": 500.0}, "result": '{"result": 1}'}
    assert D.scenario_ok("travel", [cv, w])[0]
    assert not D.scenario_ok("travel", [dict(cv, args={"amount": 5}), w])[0]


def test_gen_text_takes_the_final_text_once():
    ev = [{"text": "Hel"}, {"text": "lo"}, {"done": True, "text": "Hello"}]
    assert D.gen_text(ev) == "Hello"
    assert D.gen_text([{"text": "a"}, {"text": "b"}]) == "ab"
