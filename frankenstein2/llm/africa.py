"""African-profile policy fallback: a small deterministic tool router.

The AfriqueQwen checkpoint is continued-pretraining, not tool-tuned.  For the
catalogue demo, detect a product/price question in the caller text, run the
existing ToolRegistry handler through QwenLLM's wrapped tools, append the tool
result to the conversation and let AfriqueQwen answer in the caller language.

This is a router, not a model tool-call claim; it keeps session/rid events
identical to QwenLLM (decided / tool_start / tool), so the v2 controller and
ledger do not need to change.
"""
from __future__ import annotations

import json
import re

CATALOG = re.compile(
    r"\b(sofa|divano|divani|poltrona|canap[eé]|sof[aá]|catalog|katolog|bei|price|prezzo|mutengo|omuwendo|"
    r"kununua|kutsvaga|okugula|shop|store|negozio|magasin)\b",
    re.I,
)


class RoutedQwenLLM:
    def __init__(self, inner, lang: str):
        self.inner, self.lang = inner, lang
        self.lang = lang
        self.pending: list = []

    def submit(self, rid, messages):
        self.pending = []
        user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
        tool = "search_catalog" if "search_catalog" in getattr(self.inner, "tools", {}) else None
        if tool and CATALOG.search(user or ""):
            args = {"query": (user or "").strip()[:200]}
            call_id = f"africa-route-{len(getattr(self.inner, 'calls', [])) + 1}"
            self.pending.append({"ev": "decided", "rid": rid})
            self.pending.append({"ev": "tool_start", "rid": rid, "name": tool, "args": args, "call_id": call_id})
            try:
                result = self.inner.tools[tool](args)
                rec = self.inner.record[-1] if self.inner.record else {"args": args}
                self.pending.append({"ev": "tool", "rid": rid, "name": tool, "args": rec.get("args", args),
                                     "args_raw": args, "result": result, "call_id": call_id})
                messages = list(messages) + [{"role": "tool", "content": result}]
            except Exception as e:  # noqa: BLE001
                self.pending.append({"ev": "tool", "rid": rid, "name": tool, "args": args, "args_raw": args,
                                     "result": json.dumps({"error": str(e)}), "call_id": call_id})
        self.inner.submit(rid, messages)

    def cancel(self, rid):
        return self.inner.cancel(rid)

    def poll(self):
        out, self.pending = self.pending, []
        return out + self.inner.poll()

    def close(self):
        return self.inner.close()
