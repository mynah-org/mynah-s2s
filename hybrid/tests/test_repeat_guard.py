import importlib.util
from pathlib import Path

# loaded by path: the package's __init__ imports the torch engine
_spec = importlib.util.spec_from_file_location(
    "qwen_repeat", Path(__file__).resolve().parents[1] / "llm" / "qwen_own" / "repeat.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_repeat_state_holds_the_copy_and_stops_on_it():
    first = "Habari, karibu dukani."
    assert R.repeat_state(first) == ("ok", None)
    assert R.repeat_state(first + " Hab") == ("hold", len(first))
    assert R.repeat_state(first + " " + first) == ("repeat", first)
    assert R.repeat_state(first + " Tuna viti vitatu.") == ("ok", None)
    assert R.repeat_state('<tool_call>{"name": "x"}') == ("ok", None)


def test_repeat_guard_sentence_marks_of_other_scripts():
    from hybrid.llm.qwen_own.repeat import repeat_state
    assert repeat_state("यह एक वाक्य है। यह एक वाक्य है।")[0] == "repeat"
    assert repeat_state("今日はいい天気ですね。今日はいい天気ですね。")[0] == "repeat"
    assert repeat_state("ሰላም ነው ወዳጄ፣ እንዴት ነህ። ሰላም ነው ወዳጄ፣ እንዴት ነህ።")[0] == "repeat"


def test_repeat_guard_is_on_for_every_profile_unless_off():
    from types import SimpleNamespace
    from hybrid.runtime import repeat_guard_on
    assert repeat_guard_on(SimpleNamespace(llm_choice="qwen4b")) and repeat_guard_on(SimpleNamespace(repeat_guard="on"))
    assert not repeat_guard_on(SimpleNamespace(repeat_guard="off"))


def test_a_failed_decode_ends_every_open_request():
    from hybrid.runtime import InProcLLM
    llm = InProcLLM.__new__(InProcLLM)
    put = []
    llm.box = type("B", (), {"put": lambda self, ss, m: put.append((ss, m))})()
    llm.active = {("s1", 1): {"n": 3, "t0": 0.0}, ("s2", 7): {"n": 0, "t0": 0.0}}
    llm.log = []
    assert llm.fail_all("RuntimeError('boom')") == 2 and not llm.active
    assert sorted((ss, m["ev"], m["rid"]) for ss, m in put) == [("s1", "end", 1), ("s2", "end", 7)]
    assert all("boom" in m["error"] for _, m in put)
