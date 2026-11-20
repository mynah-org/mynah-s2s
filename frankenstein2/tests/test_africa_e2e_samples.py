from frankenstein2.lab import africa_e2e_samples as A
from frankenstein2.lab.demo_dialogue_check import recorded_files


def test_plan_has_every_scenario_line_of_each_language():
    p = A.plan(["sw", "zu"])
    assert {(l, s) for l, s, _, _ in p} == {(l, s) for l in ("sw", "zu") for s in A.SCENARIOS}
    assert all(i in (0, 1, 2) and t for _, _, i, t in p)
    assert len(p) == 2 * 4 * 3


def test_recorded_files_groups_lines_by_language():
    m = {"lines": {"Habari": "lines/sw/store_0.ogg", "Sawubona": "lines/zu/weather_0.ogg", "x": "bad.ogg"}}
    assert recorded_files(m) == {"sw": {"Habari": "lines/sw/store_0.ogg"}, "zu": {"Sawubona": "lines/zu/weather_0.ogg"}}
