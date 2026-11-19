#!/usr/bin/env python3
"""Generate African caller WAVs with Africa TTS for e2e concurrency/tool tests."""
from __future__ import annotations
import argparse, json
from pathlib import Path

TEXTS = {
    "sw": "Nataka kununua sofa ya ngozi. Bei ni ngapi?",
    "sn": "Ndiri kutsvaga sofa yematehwe. Mutengo wacho ndeyi?",
    "lg": "Njagala okugula sofaa y'eddiba. Omuwendo gwe guli wa?",
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from africa_tts import AfricaTTS
    tts = AfricaTTS.load(device=a.device, download=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = {}
    for code, text in TEXTS.items():
        lang3 = {"sw": "swh", "sn": "sna", "lg": "lug"}[code]
        audio = tts.generate(text, lang=lang3)
        p = out / f"{code}.wav"; tts.save(audio, str(p))
        rows[code] = {"path": str(p), "text": text, "seconds": round(len(audio) / tts.sample_rate, 2)}
        print(code, rows[code], flush=True)
    (out / "samples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
