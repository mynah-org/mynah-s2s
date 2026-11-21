#!/usr/bin/env python3
"""AfricaTTS JSON-lines talker with true tensor batching across sessions.

Same protocol as africa_server.py; `say` jobs from different sessions are collected
into one AfricaBatchTTS forward (one 110M model, B rows).  `voice` warms the state
cache; `cancel` marks the session floor (a batch already in flight cannot be aborted
at frame granularity yet).
"""
from __future__ import annotations
import argparse, base64, json, os, queue, sys, threading, time
import numpy as np
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[2]))   # run by path in its own Python: find the repo
from frankenstein2.tts.africa_langs import lang3, session_codes
from frankenstein2.tts.phoneme_batch import collect_batch


def rss_gb(key="VmRSS"):
    try:
        for line in open("/proc/self/status"):
            if line.startswith(key + ":"): return round(int(line.split()[1]) / 2 ** 20, 3)
    except OSError: pass
    return -1.0


def main():  # pragma: no cover - model process
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="africa-tts"); ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--temperature", type=float, default=0.3); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--emit-ms", type=float, default=160.0); ap.add_argument("--langs", default="")
    ap.add_argument("--codeswitch", default="on", choices=["on", "off"])
    ap.add_argument("--batch-size", type=int, default=4); ap.add_argument("--batch-wait-ms", type=float, default=12.0)
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1); sys.stdout = sys.stderr
    lock = threading.Lock()
    def emit(o):
        with lock: out.write(json.dumps(o, ensure_ascii=False) + "\n"); out.flush()
    import torch
    from africa_tts import AfricaTTS
    from africa_tts.frontend import to_ipa
    from frankenstein2.tts.africa_batch import AfricaBatchTTS
    if a.threads: torch.set_num_threads(a.threads)
    dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
    allowed = set(session_codes(a.langs)); allowed3 = {lang3(x) for x in allowed}
    try:
        tts = AfricaTTS.load(name=a.model, device=dev, download=(True if a.download else False))
    except Exception as e:  # noqa: BLE001
        emit({"ev": "error", "op": "load", "error": f"{type(e).__name__}: {str(e)[:300]}"}); return
    model = AfricaBatchTTS(tts); sr = int(tts.sample_rate); states = {}
    def mem():
        d = {"rss_gb": rss_gb(), "rss_peak_gb": rss_gb("VmHWM"), "tensor_batch": True, "batch_size": a.batch_size}
        if dev != "cpu":
            d.update(cuda_allocated_gb=round(torch.cuda.memory_allocated()/2**30,3),
                     cuda_reserved_gb=round(torch.cuda.memory_reserved()/2**30,3),
                     cuda_peak_gb=round(torch.cuda.max_memory_allocated()/2**30,3))
        return d
    def state_for(code, voice):
        key = (code, voice or "")
        if key not in states:
            states[key] = tts.engine._state(voice or str(tts.default_voice(code)))
        return states[key]
    emit({"ev": "ready", "backend": "africa-tts-batch", "device": dev, "sr": sr,
          "languages": sorted(allowed), "batch_size": a.batch_size, **mem()})
    jobs: queue.Queue = queue.Queue(); floor = {}
    def reader():
        for line in sys.stdin:
            try: c = json.loads(line)
            except ValueError: continue
            op = c.get("op")
            if op == "cancel":
                ss = c["ss"]; floor[ss] = max(floor.get(ss, 0), int(c["epoch"]))
                emit({"ev": "cancelled", "ss": ss, "epoch": c["epoch"]}); continue
            if op == "close": continue
            if op == "quit": jobs.put({"op": "quit"}); return
            jobs.put(c)
        jobs.put({"op": "quit"})          # stdin closed (the server is gone): exit instead of waiting forever
    threading.Thread(target=reader, daemon=True).start()
    pushback = None                       # a control op that ended a batch: handled next, in order
    while True:
        c, pushback = (pushback, None) if pushback is not None else (jobs.get(), None)
        if c.get("op") == "quit": break
        op = c.get("op")
        if op == "mem": emit({"ev": "mem", "id": c.get("id"), **mem()}); continue
        if op == "voice":
            try:
                code = lang3(c["lang"])
                if code not in allowed3: raise ValueError(f"language {c['lang']!r} not enabled")
                t0 = time.monotonic(); state_for(code, c.get("voice", ""))
                emit({"ev": "voice", "id": c.get("id"), "lang": c["lang"], "load_s": round(time.monotonic()-t0,3), **mem()})
            except Exception as e: emit({"ev": "error", "op": "voice", "id": c.get("id"), "error": f"{type(e).__name__}: {e}"})
            continue
        if op != "say":
            emit({"ev": "error", "op": op, "error": f"unknown op {op!r}"}); continue
        batch, pushback = collect_batch(c, lambda t: jobs.get(timeout=t), a.batch_size, a.batch_wait_ms / 1000.0,
                                        time.monotonic)
        items, meta = [], []
        for x in batch:                   # one bad row (language, G2P) fails only its own session
            try:
                ss = x["ss"]
                if int(x["epoch"]) < floor.get(ss, 0):
                    emit({"ev": "cancelled", "ss": ss, "sid": x["sid"]}); continue
                code = lang3(x["lang"])
                if code not in allowed3: raise ValueError(f"language {x['lang']!r} not enabled")
                ipa = to_ipa(x.get("text", ""), code, codeswitch=(a.codeswitch == "on"))
                items.append((ipa, code, x.get("voice", ""))); meta.append(x)
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "say", "ss": x.get("ss"), "sid": x.get("sid"), "error": f"{type(e).__name__}: {str(e)[:300]}"})
        if not items: continue
        try:
            t0 = time.monotonic(); audios = model.generate(items); dt = time.monotonic() - t0
            for x, au in zip(meta, audios):
                if int(x["epoch"]) < floor.get(x["ss"], 0):        # cancelled (barge-in) while it was generated
                    emit({"ev": "cancelled", "ss": x["ss"], "sid": x["sid"]}); continue
                pcm = (np.clip(au, -1, 1) * 32767).astype("<i2").tobytes()
                emit({"ev": "audio", "ss": x["ss"], "sid": x["sid"], "sr": sr,
                      "pcm16": base64.b64encode(pcm).decode()})
                emit({"ev": "done", "ss": x["ss"], "sid": x["sid"], "first_audio_ms": round(dt*1e3,1),
                      "audio_s": round(len(au)/sr,3), "gen_s": round(dt,3), "batch_n": len(items)})
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            for x in meta: emit({"ev": "error", "op": "say", "ss": x.get("ss"), "sid": x.get("sid"), "error": f"{type(e).__name__}: {str(e)[:300]}"})
    try: emit({"ev": "bye", **mem()})
    except BrokenPipeError: pass


if __name__ == "__main__": main()
