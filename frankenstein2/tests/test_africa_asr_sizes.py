from frankenstein2.lab import africa_asr_sizes as A


def test_paths_and_table():
    assert A.scenario_of("lines/sw/order_0.ogg") == "order" and A.lang_of("lines/sw/order_0.ogg") == "sw"
    assert A.scenario_of("lines/zu/travel_q_1.ogg") == "travel_q"
    t = A.table([{"tag": "1b", "scenario": "order", "wer": 0.5}, {"tag": "1b", "scenario": "order", "wer": 0.1}])
    assert t == {"1b": {"order": 0.3}}
