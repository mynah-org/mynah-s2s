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


def repeat_guard_on(a) -> bool:
    """--repeat-guard on|off|auto (auto, the default: on for every profile; it holds back only a sentence that starts
    like the answer's first one, a few tokens) (pure)."""
    return str(getattr(a, "repeat_guard", "auto") or "auto") != "off"


def end_all(active: dict, put, log_end, err: str) -> int:
    """A decode step raised: every open request {(ss, rid): state} ends now with the error attached (pure)."""
    n = 0
    for key, a in list(active.items()):
        log_end(a, "error")
        put(key[0], {"ev": "end", "ss": key[0], "rid": key[1], "n": a.get("n", 0), "first_ms": a.get("first_ms"),
                     "error": str(err)[:300]})
        del active[key]
        n += 1
    return n
