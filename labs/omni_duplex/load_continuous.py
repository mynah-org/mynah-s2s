#!/usr/bin/env python3
"""Closed-loop continuous-arrival load smoke for the African profile.

Sessions arrive as a Poisson process, stream variable-duration caller audio, and close
independently. Reports arrival->first audio, session wall, throughput and active peak.
"""
from __future__ import annotations
import argparse, asyncio, json, random, statistics, time
from pathlib import Path
import numpy as np
import soundfile as sf

LANGS = ["sw", "sn", "lg"]


async def one(url, lang, wav, factor, delay, outdir, sem, stats, idx, final_timeout):
    import websockets
    import torch
    import torchaudio.functional as AF
    await asyncio.sleep(delay)
    async with sem:
        t_arrive = time.monotonic()
        stats["active"] += 1; stats["peak"] = max(stats["peak"], stats["active"])
        try:
            w, sr = sf.read(wav, dtype="float32")
            if sr != 16000:
                w = AF.resample(torch.from_numpy(w)[None], sr, 16000)[0].numpy()
            n = max(16000, min(len(w), int(len(w) * factor)))
            pcm = (np.clip(w[:n], -1, 1) * 32767).astype("<i2")
            pcm = np.concatenate([pcm, np.zeros(6 * 16000, dtype="<i2")])
            events, audio = [], bytearray(); first = None; t_conn = time.monotonic()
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
                            if first is None: first = time.monotonic() - t_conn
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
                # Wait for the turn's LLM/final TTS instead of cutting the session at
                # a fixed tail: under saturation this is exactly the interesting wait.
                deadline = time.monotonic() + final_timeout
                while time.monotonic() < deadline:
                    if any((e.get("ev") or e.get("type")) == "llm.done" for e in events):
                        break
                    await asyncio.sleep(0.1)
                await asyncio.sleep(0.5)
                await ws.send(json.dumps({"type": "session.end"}))
                await asyncio.wait_for(task, timeout=90)
            t_end = time.monotonic() - t_conn
            kinds = [e.get("ev") or e.get("type") for e in events]
            rec = {"idx": idx, "lang": lang, "factor": round(factor,2), "audio_in_s": round(n/16000,2),
                   "agent_bytes": len(audio), "first_audio_s": first, "wall_s": round(t_end,2),
                   "closed": "session.closed" in kinds, "llm_done": kinds.count("llm.done"),
                   "tts_done": kinds.count("tts.done"), "tool_start": kinds.count("tool.started"),
                   "tool_done": kinds.count("tool.completed"), "llm_timeout": kinds.count("llm.done") == 0}
            Path(outdir, f"s{idx:03d}.json").write_text(json.dumps(events, ensure_ascii=False))
            stats["rows"].append(rec)
        except Exception as e:  # noqa: BLE001
            stats["rows"].append({"idx": idx, "lang": lang, "error": repr(e)})
            stats["errors"].append(repr(e))
        finally:
            stats["active"] -= 1


async def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--url",required=True); ap.add_argument("--samples",required=True)
    ap.add_argument("--out",required=True); ap.add_argument("--sessions",type=int,default=30)
    ap.add_argument("--rate",type=float,default=0.8,help="arrivals/s (Poisson)")
    ap.add_argument("--seed",type=int,default=11); ap.add_argument("--max-concurrent",type=int,default=12)
    ap.add_argument("--final-timeout",type=float,default=25.0)
    a=ap.parse_args(); random.seed(a.seed); Path(a.out).mkdir(parents=True, exist_ok=True)
    s=json.loads(Path(a.samples).read_text()); stats={"active":0,"peak":0,"rows":[],"errors":[]}
    sem=asyncio.Semaphore(a.max_concurrent); tasks=[]; t0=time.monotonic(); delay=0.0
    for i in range(a.sessions):
        delay += random.expovariate(a.rate)
        lang=LANGS[i%3]; factor=random.uniform(0.55,1.45)
        tasks.append(asyncio.create_task(one(a.url,lang,s[lang]["path"],factor,delay,a.out,sem,stats,i,a.final_timeout)))
    await asyncio.gather(*tasks)
    wall=time.monotonic()-t0; good=[r for r in stats["rows"] if r.get("closed")]
    firsts=[r["first_audio_s"] for r in good if r.get("first_audio_s") is not None]
    walls=[r["wall_s"] for r in good]
    summary={"sessions":a.sessions,"completed":len(good),"wall_s":round(wall,2),
             "arrival_s":round(delay,2),"offered_rate":a.rate,"sessions_per_s":round(len(good)/wall,3),
             "peak_active":stats["peak"],"first_audio_p50":round(statistics.median(firsts),3) if firsts else None,
             "first_audio_p95":round(float(np.percentile(firsts,95)),3) if firsts else None,
             "session_wall_p50":round(statistics.median(walls),2) if walls else None,
             "session_wall_p95":round(float(np.percentile(walls,95)),2) if walls else None,
             "llm_done":sum(r.get("llm_done",0) for r in good),"tts_done":sum(r.get("tts_done",0) for r in good),
             "llm_timeouts":sum(1 for r in good if r.get("llm_timeout")),
             "tool_done":sum(r.get("tool_done",0) for r in good),"errors":stats["errors"][:20]}
    Path(a.out,"summary.json").write_text(json.dumps(summary,indent=1)); print(json.dumps(summary,indent=1))


if __name__=="__main__": asyncio.run(main())
