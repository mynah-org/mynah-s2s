#!/usr/bin/env python3
"""Africa TTS (AfriSpeech/africa-tts) as a JSON-lines talker process.

Same wire protocol as ``pocket_server.py``.  A small pool of independent
``AfricaTTS`` instances gives **parallel session segments**: one session is
pinned to one worker (so its segments stay ordered), while different sessions
run concurrently on different workers.  This is not Pocket's tensor/CrossStep
batch; the Africa 110M model exposes a one-stream generator per instance.

    --workers N   loaded model instances (default 2; ~0.4 GB each on CUDA)

stdin   voice / say / cancel / mem / quit
stdout  ready / voice / audio / done / cancelled / error / mem
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time

from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[2]))   # run by path in its own Python: find the repo
from frankenstein2.tts.africa_langs import lang3, session_codes


def rss_gb(key: str = "VmRSS") -> float:
    try:
        for line in open("/proc/self/status"):
            if line.startswith(key + ":"):
                return round(int(line.split()[1]) / 2 ** 20, 3)
    except OSError:
        pass
    return -1.0


def main() -> None:  # pragma: no cover - model process
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="africa-tts", help="HF repo id or a local model folder")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--emit-ms", type=float, default=160.0)
    ap.add_argument("--langs", default="", help="served session codes, e.g. sw,sn,lg")
    ap.add_argument("--codeswitch", default="on", choices=["on", "off"])
    ap.add_argument("--workers", type=int, default=2, help="independent model instances")
    ap.add_argument("--download", action="store_true", help="allow the first HF model download")
    a = ap.parse_args()

    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    out_lock = threading.Lock()

    def emit(o: dict) -> None:
        with out_lock:
            out.write(json.dumps(o, ensure_ascii=False) + "\n")
            out.flush()

    import numpy as np
    import torch
    from africa_tts import AfricaTTS
    from africa_tts.frontend import to_ipa

    if a.threads:
        torch.set_num_threads(a.threads)
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    allowed = set(session_codes(a.langs))
    allowed3 = {lang3(x) for x in allowed}
    n_workers = max(1, int(a.workers))
    engines = []
    try:
        for i in range(n_workers):
            engines.append(AfricaTTS.load(name=a.model, device=dev, download=(True if a.download else False)))
    except Exception as e:  # noqa: BLE001 - clean startup error, never a hung wait_ready
        emit({"ev": "error", "op": "load", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return
    sr = int(engines[0].sample_rate)

    def mem() -> dict:
        d = {"rss_gb": rss_gb(), "rss_peak_gb": rss_gb("VmHWM"), "workers": n_workers}
        if dev != "cpu":
            d.update(cuda_allocated_gb=round(torch.cuda.memory_allocated() / 2 ** 30, 3),
                     cuda_reserved_gb=round(torch.cuda.memory_reserved() / 2 ** 30, 3),
                     cuda_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
        return d

    # One queue per worker. A session is pinned to one worker, preserving segment order.
    worker_q = [queue.Queue() for _ in range(n_workers)]
    current = [{"job": None, "stop": None} for _ in range(n_workers)]
    states = [dict() for _ in range(n_workers)]
    floor: dict = {}
    session_worker: dict = {}
    session_count = [0] * n_workers

    def worker_for(ss: str) -> int:
        w = session_worker.get(ss)
        if w is None:
            w = min(range(n_workers), key=lambda i: (session_count[i], i))
            session_worker[ss] = w
            session_count[w] += 1
        return w

    def state_for(w: int, code: str, voice: str):
        key = (code, voice or "")
        if key not in states[w]:
            tts = engines[w]
            v = voice or str(tts.default_voice(code))
            states[w][key] = tts.engine._state(v)
        return states[w][key]

    def run_worker(w: int) -> None:
        tts = engines[w]
        while True:
            c = worker_q[w].get()
            op = c.get("op")
            if op == "quit":
                return
            try:
                if op == "voice":
                    code = lang3(c["lang"])
                    if code not in allowed3:
                        raise ValueError(f"language {c['lang']!r} not enabled")
                    t0 = time.monotonic()
                    state_for(w, code, c.get("voice", ""))
                    emit({"ev": "voice", "id": c.get("id"), "lang": c["lang"], "lang3": code,
                          "worker": w, "load_s": round(time.monotonic() - t0, 3), "sr": sr, **mem()})
                elif op == "say":
                    ss = c["ss"]
                    if int(c["epoch"]) < floor.get(ss, 0):
                        emit({"ev": "cancelled", "ss": ss, "sid": c["sid"], "worker": w})
                        continue
                    code = lang3(c["lang"])
                    if code not in allowed3:
                        raise ValueError(f"language {c['lang']!r} not enabled")
                    state = state_for(w, code, c.get("voice", ""))
                    ipa = to_ipa(c.get("text", ""), code, codeswitch=(a.codeswitch == "on"))
                    stop = threading.Event()
                    current[w].update(job={"ss": ss, "epoch": int(c["epoch"])}, stop=stop)
                    t = time.monotonic(); first = None; n = 0; acc = []
                    emit_n = max(1, int(sr * a.emit_ms / 1000))

                    def flush() -> None:
                        nonlocal acc
                        if not acc:
                            return
                        pcm = np.concatenate([x.reshape(-1) for x in acc])
                        acc = []
                        emit({"ev": "audio", "ss": ss, "sid": c["sid"], "sr": sr, "worker": w,
                              "pcm16": base64.b64encode((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()).decode()})

                    for x in tts.engine.model.generate_audio_stream(state, ipa, stop=stop):
                        if stop.is_set():
                            break
                        z = x.detach().float().cpu().numpy().reshape(-1)
                        if first is None:
                            first = time.monotonic() - t
                        n += int(z.size); acc.append(z)
                        if sum(int(y.size) for y in acc) >= emit_n:
                            flush()
                    if not stop.is_set():
                        flush()
                    current[w].update(job=None, stop=None)
                    emit({"ev": "cancelled" if stop.is_set() else "done", "ss": ss, "sid": c["sid"],
                          "worker": w, "first_audio_ms": round(first * 1e3, 1) if first is not None else None,
                          "audio_s": round(n / sr, 3), "gen_s": round(time.monotonic() - t, 3)})
                elif op == "mem":
                    emit({"ev": "mem", "id": c.get("id"), "worker": w, **mem()})
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                emit({"ev": "error", "op": op, "id": c.get("id"), "ss": c.get("ss"), "sid": c.get("sid"),
                      "worker": w, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            finally:
                worker_q[w].task_done()

    threads = [threading.Thread(target=run_worker, args=(i,), daemon=True, name=f"africa-tts-{i}")
               for i in range(n_workers)]
    for t in threads:
        t.start()

    emit({"ev": "ready", "backend": "africa-tts", "device": dev, "sr": sr, "workers": n_workers,
          "languages": sorted(allowed), **mem()})

    def reader() -> None:
        for line in sys.stdin:
            try:
                c = json.loads(line)
            except ValueError:
                continue
            op = c.get("op")
            if op == "cancel":
                ss = c["ss"]
                floor[ss] = max(floor.get(ss, 0), int(c["epoch"]))
                w = session_worker.get(ss)
                if w is not None:
                    j, st = current[w].get("job"), current[w].get("stop")
                    if j is not None and j["ss"] == ss and j["epoch"] < floor[ss] and st is not None:
                        st.set()
                emit({"ev": "cancelled", "ss": ss, "epoch": c["epoch"]})
                continue
            if op == "quit":
                for q in worker_q:
                    q.put({"op": "quit"})
                return
            if op == "close":
                # talker client teardown; there is no per-session model to release here
                continue
            if op in ("voice", "say"):
                w = worker_for(c.get("ss") or c.get("id") or f"anon-{time.monotonic_ns()}")
                c["worker"] = w
                worker_q[w].put(c)
            elif op == "mem":
                emit({"ev": "mem", "id": c.get("id"), **mem()})
            else:
                emit({"ev": "error", "op": op, "error": f"unknown op {op!r}"})
        for q in worker_q:
            q.put({"op": "quit"})

    threading.Thread(target=reader, daemon=True, name="africa-reader").start()
    for t in threads:
        t.join()
    try:
        emit({"ev": "bye", **mem()})
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()
