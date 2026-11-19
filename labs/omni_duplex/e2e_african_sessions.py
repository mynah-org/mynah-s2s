#!/usr/bin/env python3
"""Run several African WebSocket sessions concurrently against v3 and report batching/tools."""
from __future__ import annotations
import argparse, asyncio, json
from pathlib import Path
import numpy as np
import soundfile as sf


async def one(url: str, lang: str, wav: str, out: Path):
    import websockets
    w, sr = sf.read(wav, dtype="float32")
    if sr != 16000:
        import torch
        import torchaudio.functional as AF
        w = AF.resample(torch.from_numpy(w)[None], sr, 16000)[0].numpy()
    pcm = (np.clip(w, -1, 1) * 32767).astype("<i2")
    pcm = np.concatenate([pcm, np.zeros(6 * 16000, dtype="<i2")])
    events, audio = [], bytearray(); first = None
    async with websockets.connect(url, max_size=2**24) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": lang, "input_rate": 16000}))
        while True:
            m = await ws.recv()
            if isinstance(m, str):
                d = json.loads(m)
                if d.get("type") == "session.created":
                    break
                if d.get("type") == "error":
                    raise RuntimeError(d)
                # engine.session / trace events can precede session.created
        async def reader():
            nonlocal first
            async for m in ws:
                if isinstance(m, bytes):
                    if first is None: first = True
                    audio.extend(m)
                else:
                    d = json.loads(m); events.append(d)
                    if d.get("type") == "session.closed": return
        task = asyncio.create_task(reader())
        t0 = asyncio.get_event_loop().time()
        for k in range(0, len(pcm), 1280):
            await asyncio.sleep(max(0.0, t0 + k / 16000 - asyncio.get_event_loop().time()))
            await ws.send(pcm[k:k+1280].tobytes())
        await asyncio.sleep(8.0)
        await ws.send(json.dumps({"type": "session.end"}))
        await asyncio.wait_for(task, timeout=90)
    kinds = [e.get("ev") or e.get("type") for e in events]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{lang}.json").write_text(json.dumps({"lang": lang, "events": events}, ensure_ascii=False, indent=1))
    return {"lang": lang, "agent_bytes": len(audio), "events": len(events),
            "endpoints": sum(1 for e in events if e.get("ev") == "ears.event" and e.get("kind") == "ENDPOINT"),
            "llm_done": kinds.count("llm.done"), "tts_done": kinds.count("tts.done"),
            "tool_start": kinds.count("tool.started"), "tool_done": kinds.count("tool.completed"),
            "closed": "session.closed" in kinds, "first_audio": first}


async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--url", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--langs", default="sw,sn,lg")
    a = ap.parse_args(); samples = json.loads(Path(a.samples).read_text())
    langs = [x for x in a.langs.split(",") if x]
    res = await asyncio.gather(*[one(a.url, l, samples[l]["path"], Path(a.out)) for l in langs], return_exceptions=True)
    for r in res:
        if isinstance(r, dict): print("SESSION", r)
        else: print("SESSION_ERR", type(r).__name__, repr(r))
    print("SUMMARY", json.dumps({"ok": all(isinstance(r, dict) and r["closed"] for r in res), "n": len(langs)}))


if __name__ == "__main__":
    asyncio.run(main())
