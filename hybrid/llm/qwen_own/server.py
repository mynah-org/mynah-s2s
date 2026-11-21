"""QwenOwn as a JSON-lines process with continuous batching across sessions.

Protocol (unchanged):
  stdin   {"op":"gen","ss","rid","messages","tools"|"raw","assistant_prefix","stop","max_new"}
          {"op":"cancel","ss","rid"} | {"op":"close","ss"} | {"op":"quit"}
  stdout  {"ev":"ready"} | {"ev":"delta","ss","rid","text"} | {"ev":"end","ss","rid","n","first_ms"}
          | {"ev":"error",...}

`ss` is the session id, `rid` the request id. One BatchRunner/one QwenOwn engine
serves all sessions; a slot is keyed by `ss`, so a session keeps its prefix/state
across tool rounds, while different sessions/languages decode together.

  python -m hybrid.llm.qwen_own.server --model DIR --mode int8 --slots 8
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time


def main():  # pragma: no cover - model process
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mode", default="bf16")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--prefill-budget", type=int, default=256)
    ap.add_argument("--no-warm-graphs", action="store_true",
                    help="capture CUDA graphs lazily, under traffic (default: all before ready, as the one-process runtime)")
    ap.add_argument("--repeat-guard", action="store_true", help="stop an answer that repeats its first sentence")
    a = ap.parse_args()
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    lock = threading.Lock()

    def emit(o: dict) -> None:
        with lock:
            out.write(json.dumps(o, ensure_ascii=False) + "\n")
            out.flush()

    from .engine import QwenOwn
    from .batch import BatchRunner
    eng = QwenOwn(a.model, device=a.device, mode=a.mode, slots=a.slots, max_len=a.max_len)
    run = BatchRunner(eng, prefill_budget=a.prefill_budget, repeat_guard=a.repeat_guard)
    warm = {}
    if not a.no_warm_graphs and getattr(eng, "use_graphs", False) and str(a.device).startswith("cuda"):
        import time
        t0 = time.monotonic()
        warm = {"graphs_captured": eng.warm_graphs(a.max_len), "graphs_s": round(time.monotonic() - t0, 1)}
    emit({"ev": "ready", "load_s": eng.load_s, "batching": True, "slots": a.slots, **warm, **eng.footprint()})

    jobs: queue.Queue = queue.Queue()
    active: dict[str, dict] = {}          # ss -> {"rid", "cancelled"}

    def reader() -> None:
        for line in sys.stdin:
            try:
                c = json.loads(line)
            except ValueError:
                continue
            jobs.put(c)
        jobs.put({"op": "quit"})

    threading.Thread(target=reader, daemon=True, name="qwen-reader").start()

    def finish(ss: str, rid: str, reason: str, text: str = "", n: int = 0, first_ms=None, **extra) -> None:
        emit({"ev": "end", "ss": ss, "rid": rid, "n": n, "reason": reason,
              "first_ms": first_ms, "text": text, **extra})
        active.pop(ss, None)

    pending: list = []          # a command taken while idle: handled first, so commands keep their order
    while True:
        # Drain all queued protocol commands without blocking an active batch.
        while True:
            try:
                c = pending.pop(0) if pending else jobs.get_nowait()
            except queue.Empty:
                break
            op = c.get("op")
            if op == "quit":
                for ss in list(active):
                    run.close(ss)
                return
            ss = c.get("ss")
            if op == "cancel":
                cur = active.get(ss)
                if cur is not None and cur.get("rid") == c.get("rid"):
                    cur["cancelled"] = True
                    run.cancel(ss)
                continue
            if op == "close":
                run.close(ss)
                active.pop(ss, None)
                continue
            if op != "gen":
                emit({"ev": "error", "op": op, "ss": ss, "rid": c.get("rid"), "error": f"unknown op {op!r}"})
                continue
            if ss in active:
                # one live request per session; replace it explicitly
                emit({"ev": "end", "ss": ss, "rid": active[ss]["rid"], "n": 0, "reason": "superseded"})
                run.cancel(ss)
                run.close(ss)
                active.pop(ss, None)
            try:
                if c.get("raw"):
                    ids = eng.tok.encode(c["raw"])
                else:
                    ids = eng.chat_ids(c["messages"], c.get("tools"))
                if c.get("assistant_prefix"):
                    ids = ids + eng.tok.encode(c["assistant_prefix"])
                stop = tuple(c.get("stop") or ("</tool_call>",))
                max_new = int(c.get("max_new") or a.max_new)
                run.submit(ss, ids, max_new=max_new, stop=stop)
                active[ss] = {"rid": c["rid"], "cancelled": False}
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "gen", "ss": ss, "rid": c.get("rid"),
                      "error": f"{type(e).__name__}: {e}"})

        if run.busy():
            try:
                evs = run.step()
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "step", "error": f"{type(e).__name__}: {e}"})
                # do not leave the process spinning on a poisoned batch
                for ss in list(active):
                    finish(ss, active[ss]["rid"], "error")
                    run.close(ss)
                continue
            for ev in evs:
                ss = ev.get("key")
                cur = active.get(ss)
                if cur is None:
                    continue
                rid = cur["rid"]
                if ev.get("done"):
                    reason = ev.get("reason", "done")
                    finish(ss, rid, reason, ev.get("text", ""), ev.get("n", 0),
                           round(ev["first_token_s"] * 1e3, 1) if ev.get("first_token_s") else None)
                else:
                    emit({"ev": "delta", "ss": ss, "rid": rid, "text": ev.get("text", "")})
        else:
            # No active generation: block for the next command, but wake on cancel/close.
            try:
                pending.append(jobs.get(timeout=0.25))
            except queue.Empty:
                continue


if __name__ == "__main__":
    main()
