#!/usr/bin/env python3
"""How a phoneme-input Pocket TTS checkpoint holds on varied text and voices: FLEURS test sentences (distinct, no
digits: the model has no number normaliser), each spoken in a fixed native voice and in a cloned voice (5 s of the
real FLEURS recording of ANOTHER sentence: another speaker), then the real and the synthetic audio transcribed by
Omni CTC. The gap to the real recordings' WER is what the talker loses; the same measure as the Pocket + delta
baseline (frankenstein2/lab/africa_tts_intelligibility.py on v2).

    texts : python labs/phoneme_tts/fleurs_eval.py texts --langs it,es,fr,de --n 30 --cache CACHE --out DIR [--cv rw]
    say   : PYTHONPATH=AFRICA_TTS_REPO:labs/phoneme_tts PHONEMIZER_ESPEAK_LIBRARY=... python labs/phoneme_tts/fleurs_eval.py \
            say --out DIR --ckpt TAG=RUN_DIR:CHECKPOINT [--ckpt ...] --native it=it.wav --native es=es.wav ...
    asr   : python labs/phoneme_tts/fleurs_eval.py asr --out DIR --omni W --omni-tokens T

FLEURS voices are used for the lab measurement only (never published). GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DIGITS = re.compile(r"\d")


def distinct(rows: list, n: int) -> list:
    """The first n rows with a new sentence and no digit (pure). rows: [{"ref", ...}]."""
    seen, out = set(), []
    for r in rows:
        key = r["ref"].strip().lower()
        if key in seen or DIGITS.search(key):
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= n:
            break
    return out


def summary(rows: list) -> dict:
    """{tag: {lang: {voice: {"wer", "cer", "n"}}}} from rows {tag, lang, voice, wer, cer}; real audio has tag "real"
    (pure)."""
    out: dict = {}
    for r in rows:
        g = out.setdefault(r["tag"], {}).setdefault(r["lang"], {}).setdefault(r["voice"], [0.0, 0.0, 0])
        g[0] += r["wer"]; g[1] += r["cer"]; g[2] += 1
    return {t: {lg: {v: {"wer": round(g[0] / g[2], 3), "cer": round(g[1] / g[2], 3), "n": g[2]} for v, g in d.items()}
                for lg, d in L.items()} for t, L in out.items()}


def texts_main(a) -> None:  # pragma: no cover - download
    from frankenstein2.lab.asr_bench import fleurs_clips
    out = []
    cv = set(a.cv.split(",")) if a.cv else set()
    for lang in a.langs.split(","):
        if lang in cv:                         # a language FLEURS lacks: Common Voice test clips (prepare_cv.py)
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from prepare_cv import test_clips
            clips = test_clips(lang, 400, Path(a.cache))
        else:
            clips = fleurs_clips(lang, 400, Path(a.cache))
        rows = distinct(clips, a.n)
        out += [{"lang": lang, "i": i, "text": r["ref"], "real": r["path"]} for i, r in enumerate(rows)]
        print("TEXTS", lang, len(rows), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "texts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def say_main(a) -> None:  # pragma: no cover - model run
    import soundfile as sf
    import torch
    from training.eval.librispeech import latents_to_wav, load_mono, load_run
    from ipa_words import to_ipa
    out = Path(a.out)
    items = json.loads((out / "texts.json").read_text())
    native = dict(x.split("=", 1) for x in a.native)
    g2p = dict(x.split("=", 1) for x in a.g2p)
    dev = torch.device("cuda")
    for spec in a.ckpt:
        tag, rest = spec.split("=", 1)
        run, ck = rest.split(":", 1)
        model, mimi, step = load_run(run, dev, checkpoint=ck)
        tok = model.flow_lm.conditioner.tokenizer.encode
        langs = sorted({x["lang"] for x in items} & set(a.langs.split(","))) if a.langs else sorted({x["lang"] for x in items})

        def prompt(path):
            w = load_mono(path, mimi.sample_rate)[: int(a.voice_sec * mimi.sample_rate)]
            with torch.no_grad():
                return mimi.encode_to_latent(w[None, None].to(dev))[0]
        for lang in langs:
            li = [x for x in items if x["lang"] == lang]
            ipa = [to_ipa(x["text"], lang, g2p=g2p.get(lang, "espeak")) for x in li]
            voices = {"native": [prompt(native[lang])] * len(li)} if lang in native else {}
            voices["clone"] = [prompt(li[(k + 1) % len(li)]["real"]) for k in range(len(li))]
            for vname, vl in voices.items():
                d = out / "wav" / tag / lang
                d.mkdir(parents=True, exist_ok=True)
                for b in range(0, len(li), a.batch):
                    toks = [torch.tensor(tok(s), dtype=torch.long) for s in ipa[b:b + a.batch]]
                    with torch.no_grad():
                        gens = model.generate(toks, vl[b:b + a.batch], temp=a.temp, cfg_coef=a.cfg)
                    for k, lat in enumerate(gens):
                        w = latents_to_wav(mimi, lat, dev)
                        if w is not None:
                            sf.write(str(d / f"{li[b + k]['i']}.{vname}.wav"), w.float().cpu().numpy().reshape(-1),
                                     mimi.sample_rate)
                print("SAID", tag, step, lang, vname, len(li), flush=True)
        del model, mimi
        torch.cuda.empty_cache()


def asr_main(a) -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from frankenstein2.lab.asr_bench import cer, wer
    from frankenstein2.omni.torch_asr import OmniTorchASR
    out = Path(a.out)
    items = json.loads((out / "texts.json").read_text())
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision="bf16")

    def hear(path):
        x, sr = sf.read(str(path), dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        g = gcd(16000, sr)
        return asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()
    rows = []
    tags = sorted(p.name for p in (out / "wav").iterdir()) if (out / "wav").exists() else []
    for x in items:
        srcs = [("real", "real", x["real"])] + [(t, v, out / "wav" / t / x["lang"] / f"{x['i']}.{v}.wav")
                                                for t in tags for v in ("native", "clone")]
        for tag, v, p in srcs:
            if not Path(p).exists():
                continue
            h = hear(p)
            rows.append({"tag": tag, "lang": x["lang"], "i": x["i"], "voice": v, "ref": x["text"], "hyp": h,
                         "wer": wer(x["text"], h), "cer": cer(x["text"], h)})
    asr.close()
    s = summary(rows)
    (out / "report.json").write_text(json.dumps({"summary": s, "rows": rows}, ensure_ascii=False, indent=1))
    for tag, L in sorted(s.items()):
        for lang, V in sorted(L.items()):
            real = s.get("real", {}).get(lang, {}).get("real", {}).get("wer")
            for v, g in V.items():
                gap = "" if real is None or tag == "real" else f" gap {round(g['wer'] - real, 3)}"
                print("RESULT", tag, lang, v, "WER", g["wer"], "CER", g["cer"], "n", g["n"], gap, flush=True)


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["texts", "say", "asr"])
    ap.add_argument("--out", required=True); ap.add_argument("--langs", default="")
    ap.add_argument("--n", type=int, default=30); ap.add_argument("--cache", default="")
    ap.add_argument("--ckpt", action="append", default=[], help="TAG=RUN_DIR:CHECKPOINT (repeatable)")
    ap.add_argument("--native", action="append", default=[], help="LANG=voice.wav (repeatable)")
    ap.add_argument("--g2p", action="append", default=[], help="LANG=espeak|africa-g2p (default espeak; repeatable)")
    ap.add_argument("--voice-sec", type=float, default=5.0); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.3); ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--cv", default="", help="texts: languages taken from Common Voice test instead of FLEURS (rw)")
    a = ap.parse_args()
    {"texts": texts_main, "say": say_main, "asr": asr_main}[a.step](a)


if __name__ == "__main__":
    main()
