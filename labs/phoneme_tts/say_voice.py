#!/usr/bin/env python3
"""Speak sentences with a phoneme-input Pocket TTS checkpoint in a chosen voice (a WAV prompt), instead of the
trainer's samples, which use the first training clip of the run as the voice.

    PYTHONPATH=AFRICA_TTS_REPO:labs/phoneme_tts PHONEMIZER_ESPEAK_LIBRARY=... \
    python labs/phoneme_tts/say_voice.py --run RUN_DIR --checkpoint RUN_DIR/checkpoint_00004000.pt \
        --voice it_prompt.wav --samples samples.json --langs it --out DIR [--voice-sec 5] [--temp 0.3] [--cfg 2.0]

samples.json is smoke_config.py's ({"text", "ipa", "langs"}): the sentences of the chosen languages are spoken from
their IPA. Writes DIR/<lang>_<i>.wav (24 kHz). GPU or CPU; uses the africa-tts trainer's eval loader (training.eval).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pick(meta: dict, langs: list) -> list:
    """[(lang, index within the language, text, ipa)] of the chosen languages (pure)."""
    seen: dict = {}
    out = []
    for text, ipa, lang in zip(meta["text"], meta["ipa"], meta.get("langs") or [meta.get("lang")] * len(meta["text"])):
        if lang in langs:
            i = seen.get(lang, 0)
            seen[lang] = i + 1
            out.append((lang, i, text, ipa))
    return out


def main() -> None:  # pragma: no cover - model run
    import soundfile as sf
    import torch
    from training.eval.librispeech import latents_to_wav, load_mono, load_run
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--voice", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--langs", default="it"); ap.add_argument("--out", required=True)
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--temp", type=float, default=0.3); ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--device", default="cuda", help="cpu works too (a 100M model): no GPU lock needed")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model, mimi, step = load_run(a.run, dev, checkpoint=a.checkpoint)
    tokenize = model.flow_lm.conditioner.tokenizer.encode
    wav = load_mono(a.voice, mimi.sample_rate)[: int(a.voice_sec * mimi.sample_rate)]
    with torch.no_grad():
        voice = mimi.encode_to_latent(wav[None, None].to(dev))[0]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items = pick(json.loads(Path(a.samples).read_text()), [x for x in a.langs.split(",") if x])
    tokens = [torch.tensor(tokenize(ipa), dtype=torch.long) for _, _, _, ipa in items]
    with torch.no_grad():
        outs = model.generate(tokens, [voice] * len(tokens), temp=a.temp, cfg_coef=a.cfg)
        for (lang, i, text, _), lat in zip(items, outs):
            w = latents_to_wav(mimi, lat, dev)
            if w is None:
                print("EMPTY", lang, i, flush=True)
                continue
            w = w.float().cpu().numpy() if hasattr(w, "cpu") else w
            sf.write(str(out / f"{lang}_{i}.wav"), w.reshape(-1), mimi.sample_rate)
            print("SAID", step, lang, i, "|", text, flush=True)


if __name__ == "__main__":
    main()
