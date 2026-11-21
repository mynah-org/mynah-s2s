"""Opt-in real-Waxal ASR regression for sw/sn/lg (1B int4 default candidate).

    HYBRID_OMNI_1B_SAFETENSORS=... HYBRID_OMNI_TOKENS=... \
    python -m pytest -q hybrid/tests/gpu/test_africa_real_asr.py --gpu

The references are checked in (labs/omni_duplex/real_clips/clips.json); the audio is not:
fetch it once with labs/omni_duplex/fetch_real_clips.py --out DIR (Waxal test split: swa_tts /
sna_asr / lug_asr, three clips per language) and point HYBRID_AFRICA_CLIPS at DIR.
"""
from __future__ import annotations
import json, os, string, sys
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.gpu
ROOT = Path(__file__).resolve().parents[3]
CLIPS = ROOT / "labs" / "omni_duplex" / "real_clips" / "clips.json"
AUDIO = Path(os.environ.get("HYBRID_AFRICA_CLIPS", "") or CLIPS.parent)


def norm(s): return " ".join(s.lower().translate(str.maketrans("", "", string.punctuation)).split())
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (ca != cb)))
        d = nd
    return d[-1]
def wer(r, h): return lev(norm(r).split(), norm(h).split()) / max(1, len(norm(r).split()))
def cer(r, h): return lev(norm(r).replace(" ", ""), norm(h).replace(" ", "")) / max(1, len(norm(r).replace(" ", "")))


@pytest.mark.skipif(not (os.environ.get("HYBRID_OMNI_1B_SAFETENSORS") and os.environ.get("HYBRID_OMNI_TOKENS")),
                    reason="set HYBRID_OMNI_1B_SAFETENSORS and HYBRID_OMNI_TOKENS")
@pytest.mark.skipif(not (AUDIO / "sw_00.wav").exists(), reason="fetch the clips, set HYBRID_AFRICA_CLIPS")
def test_real_waxal_asr_thresholds():
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    from hybrid.asr.omni.torch_asr import OmniTorchASR
    asr = OmniTorchASR(os.environ["HYBRID_OMNI_1B_SAFETENSORS"], os.environ["HYBRID_OMNI_TOKENS"],
                       device="cuda", precision="int4", batch_size=4)
    rows = json.loads(CLIPS.read_text())
    per = {}
    try:
        for c in rows:
            x, sr = sf.read(AUDIO / c["wav"], dtype="float32")
            if sr != 16000:
                x = resample_poly(x, 16000 // gcd(16000, sr), sr // gcd(16000, sr)).astype("float32")
            hyp = asr(x)
            per.setdefault(c["lang"], []).append((wer(c["ref"], hyp), cer(c["ref"], hyp), hyp))
    finally:
        asr.close()
    limits = {"sw": (0.35, 0.15), "sn": (0.20, 0.10), "lg": (0.80, 0.30)}
    for lang, rr in per.items():
        w = np.mean([x[0] for x in rr]); c = np.mean([x[1] for x in rr])
        print("REAL_ASR", lang, "n", len(rr), "WER", round(float(w), 3), "CER", round(float(c), 3))
        assert w <= limits[lang][0], (lang, w, rr)
        assert c <= limits[lang][1], (lang, c, rr)
