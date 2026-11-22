"""Repeated-answer detection for the batch runner (pure, no torch)."""

from __future__ import annotations

import re

_FIRST = re.compile(r"^(.{10,}?(?:[.!?።።।؟](?=\s|$)|[。！？]))", re.S)   # CJK marks need no space


def repeat_state(text: str) -> tuple:
    """Whether an answer is repeating its first sentence (pure): ("repeat", first sentence) once the text after it is
    the same sentence again, ("hold", sent) while that text is still a prefix of it (do not stream it yet: it may be
    the copy), else ("ok", None). Some continued-pretraining finals repeat the whole answer before EOS."""
    if "<tool_call>" in text:
        return "ok", None
    m = _FIRST.match(text)
    if not m:
        return "ok", None
    head = m.group(1)
    rest = text[len(head):].lstrip()
    if not rest:
        return "ok", None
    if rest.startswith(head):
        return "repeat", head
    if head.startswith(rest):
        return "hold", len(head)
    return "ok", None
