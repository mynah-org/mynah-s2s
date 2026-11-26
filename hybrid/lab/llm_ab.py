"""Self-hosted chat-quality A/B harness for a small and a larger text model.

Each command receives one prompt on stdin and writes one answer to stdout. The JSONL corpus carries human-review
fields such as ``expected_tool`` and ``must_include``. It never runs the tool path and is safe for a chat-only
comparison.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import time
from pathlib import Path


def measure_text(text: str, case: dict) -> dict:
    lowered = (text or "").casefold()
    required = [str(x).casefold() for x in case.get("must_include", [])]
    return {"chars": len(text or ""), "words": len((text or "").split()),
            "tool_markers": (text or "").count("<tool_call>"),
            "mentions_expected_tool": bool(case.get("expected_tool")) and
            str(case["expected_tool"]).casefold() in lowered,
            "required_hits": sum(x in lowered for x in required),
            "required_total": len(required)}


def run_command(command: str, prompt: str, timeout_s: float) -> dict:
    t0 = time.monotonic()
    try:
        p = subprocess.run(shlex.split(command), input=prompt, text=True, capture_output=True,
                           timeout=timeout_s, check=False)
        return {"ok": p.returncode == 0, "returncode": p.returncode, "text": p.stdout.strip(),
                "stderr": p.stderr[-500:], "latency_ms": round((time.monotonic() - t0) * 1000, 1)}
    except subprocess.TimeoutExpired as e:
        return {"ok": False, "returncode": None, "text": (e.stdout or "") if isinstance(e.stdout, str) else "",
                "stderr": "timeout", "latency_ms": round((time.monotonic() - t0) * 1000, 1)}


def aggregate(rows: list[dict]) -> dict:
    def avg(key):
        xs = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(xs) / len(xs), 1) if xs else None
    def percentile(key, q=0.95):
        xs = sorted(r[key] for r in rows if isinstance(r.get(key), (int, float)))
        if not xs:
            return None
        return round(xs[min(len(xs) - 1, max(0, math.ceil(len(xs) * q) - 1))], 1)
    return {"cases": len(rows), "ok": sum(bool(r.get("ok")) for r in rows), "avg_latency_ms": avg("latency_ms"),
            "p95_latency_ms": percentile("latency_ms"),
            "avg_words": avg("words"), "tool_marker_rate": round(sum(r.get("tool_markers", 0) > 0 for r in rows) / len(rows), 4)
            if rows else 0.0, "required_hit_rate": round(sum(r.get("required_hits", 0) for r in rows) /
            max(1, sum(r.get("required_total", 0) for r in rows)), 4)}


def recommend_model(small: dict, large: dict, latency_budget_ms: float = 1800.0,
                    quality_margin: float = 0.08) -> dict:
    """Choose a chat model only when its corpus gain justifies its latency; tools remain on the small path."""
    sq, lq = small.get("required_hit_rate", 0.0), large.get("required_hit_rate", 0.0)
    ll = large.get("p95_latency_ms", large.get("avg_latency_ms"))
    use_large = lq >= sq + quality_margin and isinstance(ll, (int, float)) and ll <= latency_budget_ms
    return {"chat_model": "large" if use_large else "small", "reason":
            "quality_gain_within_latency_budget" if use_large else "small_is_safer",
            "quality_delta": round(lq - sq, 4), "large_latency_ms": ll,
            "latency_budget_ms": latency_budget_ms}


def run(corpus: str, small_cmd: str, large_cmd: str, timeout_s: float) -> dict:
    cases = [json.loads(line) for line in Path(corpus).read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    models = {}
    for label, command in (("small", small_cmd), ("large", large_cmd)):
        rows = []
        for case in cases:
            raw = run_command(command, str(case.get("prompt", "")), timeout_s)
            rows.append({"id": case.get("id"), **raw, **measure_text(raw["text"], case)})
        models[label] = {"summary": aggregate(rows), "rows": rows}
    return {"corpus": corpus, "models": models,
            "recommendation": recommend_model(models["small"]["summary"], models["large"]["summary"])}


def main() -> None:  # pragma: no cover - CLI wrapper
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--small-cmd", required=True)
    ap.add_argument("--large-cmd", required=True)
    ap.add_argument("--timeout-s", type=float, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--latency-budget-ms", type=float, default=1800.0)
    ap.add_argument("--quality-margin", type=float, default=0.08)
    a = ap.parse_args()
    result = run(a.corpus, a.small_cmd, a.large_cmd, a.timeout_s)
    result["recommendation"] = recommend_model(result["models"]["small"]["summary"], result["models"]["large"]["summary"],
                                                 a.latency_budget_ms, a.quality_margin)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v["summary"] for k, v in result["models"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
