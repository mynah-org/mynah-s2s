"""Recorded caller lines for the African e2e tests: the same audio every run, and a caller that is not the agent's
own talker process.

    tts   (AfricaTTS's Python)  : every caller line of the store dialogue (webui/server.py DEMO_SCRIPT) and of the
                                  restaurant / weather / travel scenarios (frankenstein2/scenarios.py) in each language,
                                  spoken by one caller voice -> <out>/lines/<lang>/<scenario>_<i>.ogg (Opus)
    check (the engine's Python) : Omni CTC transcribes every line; manifest.json gets the lines whose transcript is
                                  close enough to the text (the e2e test needs the first line heard), the others are
                                  listed under "rejected" with what Omni heard

manifest.json has the web UI samples' layout ({"lines": {text: file}}), so the e2e tests and the page read both the
same way (demo_dialogue_check.load_recorded). The audio is AfricaTTS output (CC-BY-NC-4.0 weights): it goes to the
non-commercial part of the e2e samples dataset, never into this repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SCENARIOS = ("store", "restaurant", "weather", "travel")


def plan(langs: list) -> list:
    """[(lang, scenario, i, text)] for every caller line that exists (pure Python)."""
    sys.path.insert(0, str(ROOT / "webui"))
    from server import DEMO_SCRIPT
    from frankenstein2 import scenarios as SC
    out = []
    for lang in langs:
        for sc in SCENARIOS:
            lines = DEMO_SCRIPT.get(lang) if sc == "store" else SC.SCENARIOS[sc].demo.get(lang)
            for i, t in enumerate(lines or []):
                out.append((lang, sc, i, t))
    return out


def tts_main(a) -> None:  # pragma: no cover - model run
    import threading
    import numpy as np
    import soundfile as sf
    from africa_tts import AfricaTTS
    from africa_tts.frontend import to_ipa
    from frankenstein2.tts.africa_langs import lang3
    tts = AfricaTTS.load(name=a.model, device="cuda", download=False)
    sr = int(tts.sample_rate)
    out = Path(a.out)
    states = {}
    rows = []
    for lang, sc, i, text in plan([x for x in a.langs.split(",") if x]):
        code = lang3(lang)
        if code not in states:                  # "default": the language's own voice (most intelligible, see
            v = str(tts.default_voice(code)) if a.voice in ("", "default") else a.voice   # africa_tts_intelligibility)
            states[code] = tts.engine._state(v)
        pcm = np.concatenate([x.detach().float().cpu().numpy().reshape(-1) for x in
                              tts.engine.model.generate_audio_stream(states[code], to_ipa(text, code, codeswitch=True),
                                                                     stop=threading.Event())])
        if len(pcm) and np.abs(pcm).max() > 0:
            pcm = pcm / np.abs(pcm).max() * 0.7
        f = out / "lines" / lang / f"{sc}_{i}.ogg"
        f.parent.mkdir(parents=True, exist_ok=True)
        sf.write(f, pcm.astype(np.float32), sr, format="OGG", subtype="OPUS", compression_level=0.95)
        rows.append({"lang": lang, "scenario": sc, "i": i, "text": text, "file": str(f.relative_to(out)),
                     "seconds": round(len(pcm) / sr, 2)})
    (out / "tts.json").write_text(json.dumps({"voice": Path(a.voice).name if a.voice not in ("", "default")
                                              else "default (per language)", "sr": sr, "rows": rows},
                                             ensure_ascii=False, indent=1))
    print("TTS_LINES", len(rows), flush=True)


def check_main(a) -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from frankenstein2.lab.demo_dialogue_check import ratio
    from frankenstein2.omni.torch_asr import OmniTorchASR
    out = Path(a.out)
    t = json.loads((out / "tts.json").read_text())
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision="bf16")
    lines, rejected, per = {}, [], {}
    for r in t["rows"]:
        x, sr = sf.read(out / r["file"], dtype="float32")
        g = gcd(16000, sr)
        heard = asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()
        q = ratio(heard, r["text"])
        p = per.setdefault(r["lang"], [0, 0])
        p[1] += 1
        if q >= a.min_ratio:
            lines[r["text"]] = r["file"]
            p[0] += 1
        else:
            rejected.append({**r, "heard": heard, "ratio": q})
    asr.close()
    man = {"lines": lines, "rejected": rejected, "voice": t["voice"], "sr": t["sr"],
           "check": {"asr": "Omni CTC v2 3B bf16", "min_ratio": a.min_ratio}}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    for lang, (ok, n) in per.items():
        print("CHECK", lang, f"{ok}/{n}", flush=True)
    for r in rejected:
        print("REJECTED", r["lang"], r["scenario"], r["i"], r["ratio"], "|", r["text"][:60], "|", r["heard"][:60])


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tts", "check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="sw,sn,lg,zu,xh,ha,ig,yo,rw,am")
    ap.add_argument("--model", default="AfriSpeech/africa-tts")
    ap.add_argument("--voice", default="default", help="'default': each language's own AfricaTTS voice (the most "
                    "intelligible, africa_tts_intelligibility.py); or one voice file for every language")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--min-ratio", type=float, default=0.6)
    a = ap.parse_args()
    (tts_main if a.step == "tts" else check_main)(a)


if __name__ == "__main__":
    main()
