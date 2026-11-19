#!/usr/bin/env python3
"""Semantic assertions for the three African e2e samples.

This is the check the old event-count smoke was missing: ASR entity retention,
tool name/argument, final language/content and TTS presence.  Used by the
opt-in GPU test and by the offline trace checker.
"""
from __future__ import annotations
import json, re, string, sys
from pathlib import Path

CASES = {
    "sw": {"reference": "Nataka kununua sofa ya ngozi. Bei ni ngapi?",
           "product": "sofa", "entity": "ngozi", "final_marker": "Tunayo", "price": "499", "max_wer": 0.8},
    "sn": {"reference": "Ndiri kutsvaga sofa yematehwe. Mutengo wacho ndeyi?",
           "product": "sofa", "entity": "matewe", "final_marker": "Tine", "price": "499", "max_wer": 0.8},
    "lg": {"reference": "Njagala okugula sofaa y'eddiba. Omuwendo gwe guli wa?",
           "product": "sofa", "entity": "eddiba", "final_marker": "Tulina", "price": "499", "max_wer": 0.8},
}


def norm(s):
    return " ".join((s or "").lower().translate(str.maketrans("", "", string.punctuation)).split())


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (ca != cb)))
        d = nd
    return d[-1]


def wer(ref, hyp):
    r, h = norm(ref).split(), norm(hyp).split()
    return lev(r, h) / max(1, len(r))


def assess(lang: str, events: list, *, require_audio: bool = False, audio_bytes: int = 0) -> dict:
    case = CASES[lang]
    evs = [e for e in events if isinstance(e, dict)]
    asr = [e.get("text", "") for e in evs if (e.get("ev") or e.get("type")) == "asr.turn"]
    asr_text = asr[-1] if asr else ""
    tools = [e for e in evs if (e.get("ev") or e.get("type")) == "tool.completed"]
    tool = tools[-1] if tools else {}
    args = tool.get("args") or {}
    query = str(args.get("query", ""))
    finals = [e.get("text", "") for e in evs if (e.get("ev") or e.get("type")) == "llm.done"]
    final = finals[-1] if finals else ""
    kinds = [(e.get("ev") or e.get("type")) for e in evs]
    issues = []
    if not asr_text.strip():
        issues.append("no ASR transcript")
    if not any(x in norm(asr_text) for x in (case["product"], case["entity"])):
        issues.append("ASR lost product/entity")
    if wer(case["reference"], asr_text) > case.get("max_wer", 0.8):
        issues.append("ASR WER above threshold")
    if tool.get("name") != "search_catalog":
        issues.append(f"tool={tool.get('name')!r} expected search_catalog")
    if case["entity"] not in norm(query) and case["product"] not in norm(query):
        issues.append(f"tool query lost product: {query!r}")
    if not final.strip():
        issues.append("empty final")
    if any(x in final for x in ("<tool_call>", "Question:", "</think>", "Answer:")):
        issues.append("final contains markup/echo")
    if case["final_marker"].lower() not in final.lower():
        issues.append(f"final language marker {case['final_marker']!r} missing")
    if case["price"] not in final:
        issues.append(f"final price {case['price']} missing")
    if "llm.done" not in kinds:
        issues.append("no llm.done")
    if "tts.done" not in kinds:
        issues.append("no tts.done")
    if require_audio and audio_bytes < 16000:
        issues.append(f"too little agent audio: {audio_bytes}")
    return {"lang": lang, "pass": not issues, "issues": issues, "asr": asr_text,
            "asr_wer": round(wer(case["reference"], asr_text), 3), "tool": tool.get("name"),
            "query": query, "final": final, "audio_bytes": audio_bytes,
            "events": len(evs)}


def main():
    ap = __import__("argparse").ArgumentParser(); ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(); rows = []
    for lang in CASES:
        p = Path(a.trace_dir) / f"{lang}.json"
        events = json.loads(p.read_text())
        if isinstance(events, dict):
            events = events.get("events", [])
        rows.append(assess(lang, events, require_audio=False))
    out = {"pass": all(r["pass"] for r in rows), "rows": rows}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for r in rows: print(r["lang"], "PASS" if r["pass"] else "FAIL", r["issues"], "WER", r["asr_wer"])
    print("ALL", out["pass"])


if __name__ == "__main__": main()
