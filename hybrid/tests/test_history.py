import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.control.history import Conversation  # noqa: E402


def test_history_compacts_old_voice_context_and_keeps_recent_tool_exchange():
    c = Conversation(max_context_messages=4, max_context_chars=180)
    for i in range(8):
        c.open_turn(i, f"user question {i}")
        c.agent(f"answer {i}")
    c.tool("lookup", {"id": "last"}, '{"status":"completed"}')
    ctx = c.for_llm()
    assert ctx[0]["role"] == "system" and "Earlier conversation context" in ctx[0]["content"]
    assert any("last" in str(m) for m in ctx)
    assert sum(len(str(m.get("content", ""))) for m in ctx) <= 180


def test_history_does_not_insert_summary_for_short_sessions():
    c = Conversation()
    c.open_turn(1, "ciao")
    c.agent("come posso aiutarti?")
    assert c.for_llm() == c.messages
