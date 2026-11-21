"""Opt-in full-duplex African session test against a running v3 server.

Start the server with the African profile, then run:

    HYBRID_AFRICA_E2E_URL=ws://127.0.0.1:8891/v1/session \
    HYBRID_AFRICA_E2E_LANGS=sw,sn,lg \
    python -m pytest -q hybrid/tests/gpu/test_africa_e2e.py --gpu

It sends one real Waxal caller clip per language at realtime pace, receives the agent
PCM stream and requires an ENDPOINT, an LLM done and at least one TTS segment/done.
No server is started by the test and no wildcard/network defaults are assumed.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import time

import pytest

pytestmark = pytest.mark.gpu

LANGS = {
    "sw": ("google/WaxalNLP", "swa_tts", "text"),
    "sn": ("google/WaxalNLP", "sna_asr", "transcription"),
    "lg": ("google/WaxalNLP", "lug_asr", "transcription"),
}


def _url():
    return os.environ.get("HYBRID_AFRICA_E2E_URL", "")


async def _one(url: str, lang: str):
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    import websockets
    from datasets import load_dataset, Audio

    repo, config, field = LANGS[lang]
    ds = load_dataset(repo, config, split="test", streaming=True).cast_column("audio", Audio(decode=False))
    row = next(iter(ds))
    au = row["audio"]
    wav, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
    if sr != 16000:
        wav = resample_poly(wav, 16000 // gcd(16000, sr), sr // gcd(16000, sr)).astype("float32")
    pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2")
    pcm = np.concatenate([pcm, np.zeros(6 * 16000, dtype="<i2")])  # trailing turn silence

    events, audio = [], bytearray()
    first_audio = None
    async with websockets.connect(url, max_size=2**24) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": lang, "input_rate": 16000}))
        while True:
            m = await ws.recv()
            if isinstance(m, str):
                d = json.loads(m)
                if d.get("type") == "session.created":
                    break
                raise AssertionError(f"expected session.created, got {d}")
        async def reader():
            nonlocal first_audio
            async for m in ws:
                if isinstance(m, bytes):
                    if first_audio is None:
                        first_audio = time.monotonic()
                    audio.extend(m)
                else:
                    d = json.loads(m)
                    events.append(d)
                    if d.get("type") == "session.closed":
                        return
        task = asyncio.create_task(reader())
        t0 = time.monotonic()
        for k in range(0, len(pcm), 1280):
            await asyncio.sleep(max(0.0, t0 + k / 16000 - time.monotonic()))
            await ws.send(pcm[k:k + 1280].tobytes())
        await asyncio.sleep(2.0)
        await ws.send(json.dumps({"type": "session.end"}))
        await asyncio.wait_for(task, timeout=90)

    kinds = {e.get("ev") or e.get("type") for e in events}
    assert "ears.event" in kinds
    assert any(e.get("kind") == "ENDPOINT" for e in events if e.get("ev") == "ears.event")
    assert "llm.done" in kinds
    assert "tts.done" in kinds or "tts.first_audio" in kinds
    assert len(audio) > 0, "agent produced no PCM"
    assert first_audio is not None
    assert not any(e.get("type") == "error" for e in events)
    return {"lang": lang, "audio_samples_22k": len(audio) // 2, "events": len(events)}


@pytest.mark.skipif(not _url(), reason="set HYBRID_AFRICA_E2E_URL to run against an African-profile server")
@pytest.mark.parametrize("lang", [x for x in (os.environ.get("HYBRID_AFRICA_E2E_LANGS") or "sw,sn,lg").split(",") if x])
def test_african_full_duplex_session(lang):
    if lang not in LANGS:
        pytest.skip(f"no test audio mapping for {lang}")
    out = asyncio.run(_one(_url(), lang))
    print("AFRICA_E2E", out)
