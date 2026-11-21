#!/usr/bin/env python3
"""Other TTS systems speaking the same FLEURS sentences as fleurs_eval.py, in the same cloned voice (5 s of the real
FLEURS recording of the next sentence: another speaker; 5 s for Pocket-style models, the whole clip with its
transcript for VoxCPM2 / OmniVoice, their best cloning mode), so `fleurs_eval.py asr` scores every system the same way.

    python labs/phoneme_tts/compare_say.py --out DIR --system omnivoice [--langs sw,am] [--voice-sec 5]

DIR holds fleurs_eval.py's texts.json; writes DIR/wav/<system>/<lang>/<i>.clone.wav. Systems (each in its own Python
environment, a GPU):
    africatts  AfriSpeech/africa-tts (weights CC-BY-NC-4.0: lab comparison only), IPA from its own frontend
    voxcpm     openbmb/VoxCPM2 (Apache-2.0), 30 languages (African: Swahili only), reference audio + its text
    omnivoice  k2-fsa/OmniVoice (code Apache-2.0), 600+ languages, reference audio + its text
FLEURS voices are used for the lab measurement only (never published).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def prompts(items: list) -> list:
    """For each item, the (prompt audio path, prompt text) of the next item of the same language (pure): the same
    cloned voice fleurs_eval.py gives our model."""
    by: dict = {}
    for x in items:
        by.setdefault(x["lang"], []).append(x)
    out = {}
    for lang, li in by.items():
        for k, x in enumerate(li):
            nxt = li[(k + 1) % len(li)]
            out[(lang, x["i"])] = (nxt["real"], nxt["text"])
    return [out[(x["lang"], x["i"])] for x in items]


def cut_prompt(path: str, seconds: float, out: Path) -> str:  # pragma: no cover - audio
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    x = x if x.ndim == 1 else x.mean(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), x[: int(seconds * sr)], sr)
    return str(out)


def main() -> None:  # pragma: no cover - model runs
    import numpy as np
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", required=True, choices=["africatts", "voxcpm", "omnivoice"])
    ap.add_argument("--langs", default="")
    ap.add_argument("--voice-sec", type=float, default=5.0)
    ap.add_argument("--africa-model", default="africa-tts", help="AfricaTTS model name or a local snapshot folder")
    a = ap.parse_args()
    out = Path(a.out)
    items = json.loads((out / "texts.json").read_text())
    pr = prompts(items)
    want = set(a.langs.split(",")) if a.langs else None
    pick = [(x, p) for x, p in zip(items, pr) if want is None or x["lang"] in want]
    tmp = out / "prompts"
    if a.system == "africatts":
        import threading
        from africa_tts import AfricaTTS
        from africa_tts.frontend import to_ipa
        from frankenstein2.tts.africa_langs import lang3
        tts = AfricaTTS.load(name=a.africa_model, device="cuda", download=False)
        sr = int(tts.sample_rate)

        def say(x, wav, text):
            st = tts.engine._state(wav)
            return np.concatenate([c.detach().float().cpu().numpy().reshape(-1) for c in
                                   tts.engine.model.generate_audio_stream(st, to_ipa(x["text"], lang3(x["lang"]),
                                                                                     codeswitch=True),
                                                                          stop=threading.Event())]), sr
    elif a.system == "voxcpm":
        from voxcpm import VoxCPM
        model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False)
        sr = int(model.tts_model.sample_rate)

        def say(x, wav, text):
            return np.asarray(model.generate(text=x["text"], prompt_wav_path=wav, prompt_text=text, cfg_value=2.0,
                                             inference_timesteps=10), np.float32).reshape(-1), sr
    else:
        import torch
        from omnivoice import OmniVoice
        model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)

        def say(x, wav, text):
            return np.asarray(model.generate(text=x["text"], ref_audio=wav, ref_text=text)[0], np.float32), 24000
    n = 0
    for x, (p, ptext) in pick:
        # Pocket-style models (ours, AfricaTTS) get 5 s of the prompt; VoxCPM2 and OmniVoice get the whole clip with
        # its transcript, their best cloning mode (the text must match the audio)
        wav = cut_prompt(p, a.voice_sec, tmp / x["lang"] / f"{x['i']}.wav") if a.system == "africatts" else p
        f = out / "wav" / a.system / x["lang"] / f"{x['i']}.clone.wav"
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            audio, sr = say(x, wav, ptext)
        except Exception as e:  # noqa: BLE001 - one sentence must not stop the system's run
            print("FAIL", a.system, x["lang"], x["i"], type(e).__name__, str(e)[:120], flush=True)
            continue
        sf.write(str(f), audio, sr)
        n += 1
    print("SAID", a.system, n, "of", len(pick), flush=True)


if __name__ == "__main__":
    main()
