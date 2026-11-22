from hybrid.lab import vram_load as V


def test_parse_apps_sums_processes():
    assert V.parse_apps("123, 5300\n456, 13500\n\n[N/A], x\n") == {123: 5300, 456: 13500}


def test_jobs_cycle_the_languages_that_have_lines():
    script = {"it": ["a"], "en": ["b"]}
    j = V.jobs_for(5, ["it", "en", "xx"], script)
    assert [x[0] for x in j] == ["it", "en", "it", "en", "it"] and j[1][1] == ["b"] and j[0][2] is None
    assert [x[0] for x in V.jobs_for(2, ["zz"], script)] == ["it", "it"]


def test_repeated_languages_keep_one_result_each():
    from hybrid.lab.demo_dialogue_check import job_keys
    jobs = V.jobs_for(8, ["it", "en", "fr"], {"it": [], "en": [], "fr": []})
    keys = job_keys(jobs)
    assert len(set(keys)) == 8 and keys[:4] == ["store:it", "store:en", "store:fr", "store:it#2"]


def test_unserved_languages_are_split_off_not_run():
    from hybrid.lab.demo_dialogue_check import split_served
    langs = ["sw", "sn", "lg", "xh", "ig", "yo"]
    assert split_served(langs, ["sw", "lg", "yo", "zu"]) == (["sw", "lg", "yo"], ["sn", "xh", "ig"])
    assert split_served(langs, None) == (langs, [])        # a server that does not list its languages: run all
    assert split_served(["sw"], []) == ([], ["sw"])
