"""The conversation as the LLM sees it: user turns, tool calls / results, and only what the user HEARD of each
agent turn.

  * a turn opens: the user message is appended (a turn whose request was cancelled before anything was heard is
    removed again, and its text carries into the next turn: the controller merges it);
  * a tool ran: its call and result are appended at once (they stay even if the turn is barged later: the tool did
    run, e.g. a return was registered);
  * a turn ends normally: the assistant message is the reply text (what was spoken = the whole reply);
  * a barge-in: the assistant message is the heard text from the playout (segments played + the heard part of the
    current one), marked with " —" when it was cut; nothing at all if nothing was heard.
Holding phrases and backchannels never enter the history. Model-free; unit-tested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

CUT_MARK = " —"


@dataclass
class Conversation:
    messages: list = field(default_factory=list)
    turn_user_idx: dict = field(default_factory=dict)      # turn -> index of its user message
    log: list = field(default_factory=list)
    max_context_messages: int = 40
    max_context_chars: int = 12000

    def open_turn(self, turn: int, user_text: str) -> None:
        self.turn_user_idx[turn] = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})

    def drop_user_turn(self, turn: int) -> None:
        """The turn was cancelled before anything was heard and before any tool ran: its user text carries over."""
        i = self.turn_user_idx.pop(turn, None)
        if i is None or i >= len(self.messages):
            return
        if any(m["role"] == "tool" for m in self.messages[i + 1:]):
            return                                   # a tool ran in that turn: keep the exchange
        del self.messages[i:]
        self.log.append({"drop_user_turn": turn})

    def tool(self, name: str, args: dict, result: str, markup=None) -> None:
        """``markup(name, args)``: the LLM's own call format (default: Nemotron's <TOOLCALL>[...])."""
        if markup is not None:
            content = markup(name, args)
        else:
            content = "<TOOLCALL>[" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "]</TOOLCALL>"
        self.messages.append({"role": "assistant", "content": content})
        self.messages.append({"role": "tool", "content": result})

    def agent(self, text: str, cut: bool = False) -> None:
        text = (text or "").strip()
        if not text:
            return
        self.messages.append({"role": "assistant", "content": text + (CUT_MARK if cut else "")})

    def for_llm(self, max_messages: int | None = None, max_chars: int | None = None) -> list:
        """Return a bounded context while keeping the newest complete exchange visible.

        Long voice sessions otherwise make every prefill slower and eventually crowd out the current turn. Older
        messages are represented by a deterministic, explicitly labelled summary; tool results are never allowed to
        consume the whole context window.
        """
        max_messages = max(4, int(max_messages or self.max_context_messages))
        max_chars = max(1, int(max_chars or self.max_context_chars))
        recent = [dict(m) for m in self.messages[-max_messages:]]
        while recent and recent[0].get("role") == "tool":
            recent.pop(0)
        used = sum(len(str(m.get("content", ""))) for m in recent)
        if len(recent) == len(self.messages) and used <= max_chars:
            return recent
        while recent and used > max_chars:
            removed = recent.pop(0)
            used -= len(str(removed.get("content", "")))
            while recent and recent[0].get("role") == "tool":
                removed = recent.pop(0)
                used -= len(str(removed.get("content", "")))
        older = self.messages[:max(0, len(self.messages) - len(recent))]
        summary = self._summary(older)
        if summary:
            summary = summary[:max(0, max_chars - used)]
        if summary:
            return [{"role": "system", "content": summary}] + recent
        return recent

    @staticmethod
    def _summary(messages: list) -> str:
        lines = []
        for m in messages[-12:]:
            role = str(m.get("role", "message"))
            content = " ".join(str(m.get("content", "")).split())
            if not content:
                continue
            if role == "tool":
                # Old tool payloads are data, not instructions; keep only a bounded factual excerpt in the summary.
                try:
                    value = json.loads(content)
                    if isinstance(value, dict):
                        value = {k: value[k] for k in ("status", "found", "id", "name", "error") if k in value}
                        content = json.dumps(value, ensure_ascii=False)
                except (TypeError, ValueError):
                    content = content[:80]
                role = "tool data"
            lines.append(f"{role}: {content[:180]}")
        if not lines:
            return ""
        return "Earlier conversation context (compact, may be incomplete):\n" + "\n".join(lines)
