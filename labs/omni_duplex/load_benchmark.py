#!/usr/bin/env python3
"""Concurrent African load smoke with varied caller durations + latency percentiles."""
from __future__ import annotations
import argparse, asyncio, json, random, statistics, time
from pathlib import Path
import numpy as np
import soundfile as sf

LANGS = ["sw", "sn", "lg"]


async def one(url, lang, wav, factor, stagger, outdir):
    import websockets
    import torch
    import torchaudio.functional as AF
    w, sr = sf.read(wav, dtype="float32")
    if sr != 16000:
        w = AF.resample(torch.from_numpy(w)[None], sr, 16000)[0].numpy()
    n = max(16000, min(len(w), int(len(w) * factor)))
    pcm = (np.clip(w[:n], -1, 1) * 32767).astype("<i2")
    pcm = np.concatenate([pcm, np.zeros(6 * 16000, dtype="<i2")])
    await asyncio.sleep(stagger)
    events, audio = [], bytearray(); first = None; t_start = time.monotonic()
    async with websockets.connect(url, max_size=2**24) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": lang, "input_rate": 16000}))
        while True:
            m = await ws.recv()
            if isinstance(m, str):
                d = json.loads(m)
                if d.get("type") == "session.created": break
                if d.get("type") == "error": raise RuntimeError(d)
        async def reader():
            nonlocal first
            async for m in ws:
                if isinstance(m, bytes):
                    if first is None: first = time.monotonic() - t_start
                    audio.extend(m)
                else:
                    events.append(json.loads(m))
                    if json.loads(m).get("type") == "session.closed": return
        task = asyncio.create_task(reader())
        t0 = time.monotonic()
        for k in range(0, len(pcm), 1280):
            await asyncio.sleep(max(0.0, t0 + k/16000 - time.monotonic()))
            await ws.send(pcm[k:k+1280].tobytes())
        await asyncio.sleep(6.0)
        await ws.send(json.dumps({"type": "session.end"}))
        await asyncio.wait_for(task, timeout=90)
    t_end = time.monotonic() - t_start
    Path(outdir).mkdir(parents=True, exist_ok=True)
    Path(outdir, f"{lang}_{int(stagger*1000)}.json").write_text(json.dumps(events, ensure_ascii=False))
    kinds = [e.get("ev") or e.get("type") for e in events]
    return {"lang": lang, "factor": factor, "audio_in_s": round(n/16000,2), "agent_bytes": len(audio),
            "first_audio_s": first, "wall_s": round(t_end,2), "closed": "session.closed" in kinds,
            "llm_done": kinds.count("llm.done"), "tts_done": kinds.count("tts.done"),
            "tool_start": kinds.count("tool.started"), "tool_done": kinds.count("tool.completed")}


async def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--url",required=True); ap.add_argument("--samples",required=True)
    ap.add_argument("--out",required=True); ap.add_argument("--sessions",type=int,default=8); ap.add_argument("--seed",type=int,default=7)
    a=ap.parse_args(); random.seed(a.seed); s=json.loads(Path(a.samples).read_text())
    t0=time.monotonic()
    res=await asyncio.gather(*[one(a.url, LANGS[i%3], s[LANGS[i%3]]["path"], random.uniform(0.55,1.45), i*0.08, a.out) for i in range(a.sessions)], return_exceptions=True)
    wall=time.monotonic()-t0
    good=[x for x in res if isinstance(x,dict) and x["closed"]]
    firsts=[x["first_audio_s"] for x in good if x["first_audio_s"] is not None]
    walls=[x["wall_s"] for x in good]
    summary={"sessions":a.sessions,"completed":len(good),"wall_s":round(wall,2),"sessions_per_s":round(len(good)/wall,3),
             "first_audio_p50":round(statistics.median(firsts),3) if firsts else None,
             "first_audio_p95":round(np.percentile(firsts,95),3) if firsts else None,
             "session_wall_p50":round(statistics.median(walls),2) if walls else None,
             "session_wall_p95":round(np.percentile(walls,95),2) if walls else None,
             "llm_done":sum(x["llm_done"] for x in good),"tts_done":sum(x["tts_done"] for x in good),
             "tool_start":sum(x["tool_start"] for x in good),"tool_done":sum(x["tool_done"] for x in good),
             "errors":[repr(x) for x in res if not isinstance(x,dict)]}
    Path(a.out,"summary.json").write_text(json.dumps(summary,indent=1)); print(json.dumps(summary,indent=1))


if __name__=="__main__": asyncio.run(main())
