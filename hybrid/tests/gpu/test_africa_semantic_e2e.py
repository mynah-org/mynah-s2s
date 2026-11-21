"""Opt-in semantic African e2e: three languages, tool + final + audio assertions.

Start the African server (prefer lora4) then:

    HYBRID_AFRICA_SEMANTIC_URL=ws://127.0.0.1:8891/v1/session \
    HYBRID_AFRICA_SEMANTIC_SAMPLES=/path/to/e2e_samples/samples.json \
    python -m pytest -q hybrid/tests/gpu/test_africa_semantic_e2e.py --gpu

Unlike test_africa_e2e.py this asserts what was said, not only that events arrived.
"""
from __future__ import annotations
import asyncio, json, os, sys, time
from pathlib import Path
import pytest

pytestmark = pytest.mark.gpu
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "labs" / "omni_duplex"))
from africa_semantic_check import CASES, assess  # noqa: E402


def _env():
    return os.environ.get("HYBRID_AFRICA_SEMANTIC_URL", ""), os.environ.get("HYBRID_AFRICA_SEMANTIC_SAMPLES", "")


async def _one(url, lang, wav):
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    import websockets
    w, sr = sf.read(wav, dtype="float32")
    if sr != 16000:
        w = resample_poly(w, 16000 // gcd(16000, sr), sr // gcd(16000, sr)).astype("float32")
    pcm = (np.clip(w, -1, 1) * 32767).astype("<i2")
    pcm = np.concatenate([pcm, np.zeros(6 * 16000, dtype="<i2")])
    events, audio = [], bytearray()
    async with websockets.connect(url, max_size=2**24) as ws:
        await ws.send(json.dumps({"type": "session.start", "language": lang, "input_rate": 16000}))
        while True:
            m = await ws.recv()
            if isinstance(m, str):
                d = json.loads(m)
                if d.get("type") == "session.created": break
                if d.get("type") == "error": raise AssertionError(d)
        async def reader():
            async for m in ws:
                if isinstance(m, bytes): audio.extend(m)
                else:
                    d = json.loads(m); events.append(d)
                    if d.get("type") == "session.closed": return
        task = asyncio.create_task(reader()); t0 = time.monotonic()
        for k in range(0, len(pcm), 1280):
            await asyncio.sleep(max(0.0, t0 + k / 16000 - time.monotonic()))
            await ws.send(pcm[k:k + 1280].tobytes())
        await asyncio.sleep(8.0)
        await ws.send(json.dumps({"type": "session.end"}))
        await asyncio.wait_for(task, timeout=90)
    return assess(lang, events, require_audio=True, audio_bytes=len(audio))


@pytest.mark.skipif(not all(_env()), reason="set HYBRID_AFRICA_SEMANTIC_URL and HYBRID_AFRICA_SEMANTIC_SAMPLES")
@pytest.mark.parametrize("lang", list(CASES))
def test_african_semantic_session(lang):
    url, samples_path = _env(); samples = json.loads(Path(samples_path).read_text())
    r = asyncio.run(_one(url, lang, samples[lang]["path"]))
    print("AFRICA_SEMANTIC", r)
    assert r["pass"], r
