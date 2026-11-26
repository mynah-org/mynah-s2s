"""Deterministic replay of JSONL traces for offline WebUI and orchestration checks.

Trace files intentionally contain no audio, so replay validates event ordering, latency annotations and UI handling
without loading ASR, LLM or TTS models. ``speed=0`` is a fast deterministic replay; a positive speed preserves the
trace's relative wall time (1.0 = real time).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def read(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if isinstance(row, dict) and row.get("ev"):
                rows.append(row)
    return rows


def validate(rows: list[dict]) -> list[str]:
    """Return replay-safe structural errors instead of raising on a damaged trace."""
    errors, last_ns = [], None
    for i, row in enumerate(rows):
        if not isinstance(row.get("ev"), str):
            errors.append(f"row {i}: missing event name")
        t_ns = row.get("t_ns")
        if isinstance(t_ns, (int, float)):
            if last_ns is not None and t_ns < last_ns:
                errors.append(f"row {i}: timestamp moved backwards")
            last_ns = t_ns
    return errors


def replay(rows: list[dict], emit, speed: float = 0.0, sleep=time.sleep) -> dict:
    """Emit rows in trace order and return counts/duration; ``sleep`` is injectable for unit tests."""
    if speed < 0:
        raise ValueError("speed must be >= 0")
    errors = validate(rows)
    previous = None
    counts: dict[str, int] = {}
    for row in rows:
        t_ns = row.get("t_ns")
        if speed and isinstance(t_ns, (int, float)) and previous is not None:
            sleep(max(0.0, (t_ns - previous) / 1e9 / speed))
        if isinstance(t_ns, (int, float)):
            previous = t_ns
        emit(row.get("ev"), row)
        counts[row["ev"]] = counts.get(row["ev"], 0) + 1
    duration_s = round(max(0.0, (previous - rows[0].get("t_ns", previous)) / 1e9), 3) if rows and previous is not None else 0.0
    return {"events": len(rows), "duration_s": duration_s, "counts": counts, "errors": errors}


def main() -> None:  # pragma: no cover - CLI wrapper
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace")
    ap.add_argument("--speed", type=float, default=0.0)
    args = ap.parse_args()
    rows = read(args.trace)
    report = replay(rows, lambda ev, row: print(json.dumps(row, ensure_ascii=False)), args.speed)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
