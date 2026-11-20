#!/usr/bin/env python3
"""Omni CTC v2 sizes / precisions on the recorded African caller lines (the e2e samples dataset's African part):
which lines each one hears wrong, per scenario, and the transcripts of the lines that carry names and numbers (the
return flow's name and postcode, the travel amount, the weather's second city).

    python frankenstein2/lab/africa_asr_sizes.py --samples DIR/frankenstein-v3-african --tokens omni_v2_tokens.txt \
        --model 1b_int4=omni1b_v2_int4.safetensors:int4 --model 3b_bf16=omni3b_v2.safetensors:bf16 [...] --out x.json

GPU, the engine's Python. WER with punctuation and case ignored (lab/asr_bench.py).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FOCUS = ("travel", "weather", "restaurant")   # lines with amounts, foreign cities, a name and a time


def scenario_of(path: str) -> str:
    """The scenario of a sample file (lines/<lang>/<scenario>_<i>.ogg -> scenario; pure)."""
    stem = Path(path).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def lang_of(path: str) -> str:
    """The language of a sample file (lines/<lang>/...; pure)."""
    parts = Path(path).parts
    return parts[1] if len(parts) >= 3 else ""


def table(rows: list) -> dict:
    """{tag: {scenario: mean WER}} from [{"tag", "scenario", "wer"}] (pure)."""
    acc: dict = {}
    for r in rows:
        acc.setdefault(r["tag"], {}).setdefault(r["scenario"], []).append(r["wer"])
    return {t: {s: round(sum(v) / len(v), 3) for s, v in sorted(d.items())} for t, d in acc.items()}


def main() -> None:  # pragma: no cover - model run
    from frankenstein2.lab.asr_bench import wer
    from frankenstein2.lab.africa_flow_diag import asr_texts
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--tokens", required=True)
    ap.add_argument("--model", action="append", required=True, help="TAG=file.safetensors:precision (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.samples)
    lines = json.loads((d / "manifest.json").read_text())["lines"]
    rows = []
    for spec in a.model:
        tag, rest = spec.split("=", 1)
        path, prec = rest.rsplit(":", 1)
        heard = asr_texts(d, path, a.tokens, prec)
        for text, f in lines.items():
            sc = scenario_of(f)
            r = {"tag": tag, "lang": lang_of(f), "scenario": sc, "text": text, "heard": heard.get(text, ""),
                 "wer": round(wer(text, heard.get(text, "")), 3)}
            rows.append(r)
            if sc.startswith(FOCUS):
                print("LINE", tag, r["lang"], sc, r["wer"], "|", r["heard"][:110], flush=True)
    for t, d2 in table(rows).items():
        print("WER", t, json.dumps(d2), flush=True)
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
