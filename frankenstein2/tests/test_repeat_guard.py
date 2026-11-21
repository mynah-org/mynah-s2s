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
