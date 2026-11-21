#!/usr/bin/env python3
"""Pick a native reference voice per language for the phoneme talker among consented recordings (GPU, lab).

    python scripts/pick_phoneme_voices.py --voices DIR --model DIR --lexicon DIR --omni M --omni-tokens T \
        --baseline caller.wav --out OUT

The phoneme model takes the accent of its reference voice: one English voice for every language gives accented
speech. For each recording under --voices (e.g. Kyutai's CC0 voice donations): Omni transcribes it, and its language
is the one whose word table (--lexicon/<lang>.tsv) holds most of the transcript's words. Then, per language, the
phoneme talker speaks the demo lines (webui/server.py DEMO_SCRIPT, else held-out sample sentences) with each of the
best candidates and Omni scores them: the voice with the lowest WER is the language's pick (and the baseline voice
is scored the same way for comparison).
"""

from __future__ import annotations

import argparse
import json
import sys
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))


def language_of(words: list, tables: dict) -> tuple:
    """The language whose table holds the largest share of ``words`` -> (lang, share) (pure)."""
    best, share = "", 0.0
    ws = [w.lower().strip(".,!?;:\"'") for w in words if w.strip()]
    if not ws:
        return best, share
    for lang, t in tables.items():
        s = sum(1 for w in ws if w in t) / len(ws)
        if s > share:
            best, share = lang, s
    return best, share


def main() -> None:  # pragma: no cover - GPU
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--lexicon", required=True); ap.add_argument("--omni", required=True)
    ap.add_argument("--omni-tokens", required=True); ap.add_argument("--baseline", default="")
    ap.add_argument("--langs", default="it,es,fr,de,en,nl,pt,pl,cs,ru,tr,et,hi,ko")
    ap.add_argument("--candidates", type=int, default=4); ap.add_argument("--min-share", type=float, default=0.6)
    ap.add_argument("--reps", type=int, default=2); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from hybrid.asr.omni.torch_asr import OmniTorchASR
    from hybrid.lab.asr_bench import wer
    from hybrid.tts.phonemes import frontend as PF
    langs = [x for x in a.langs.split(",") if x]
    tables = {lang: {w.lower() for w in PF.read_lexicon(Path(a.lexicon) / f"{lang}.tsv")} for lang in langs}
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision="bf16")

    def hear(x, sr):
        x = x.mean(1) if x.ndim > 1 else x
        g = gcd(16000, sr)
        return asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()

    found = []
    wavs = sorted(p for p in Path(a.voices).rglob("*.wav") if "_enhanced" not in p.name)
    for p in wavs:
        enh = p.with_name(p.stem + "_enhanced.wav")
        use = enh if enh.exists() else p
        x, sr = sf.read(str(use), dtype="float32")
        x = x[: sr * 12]
        text = hear(x, sr)
        lang, share = language_of(text.split(), tables)
        found.append({"voice": str(use), "lang": lang, "share": round(share, 2), "seconds": round(len(x) / sr, 1),
                      "text": text[:160]})
    by_lang = {}
    for f in sorted(found, key=lambda f: -f["share"]):
        if f["share"] >= a.min_share and f["seconds"] >= 5:
            by_lang.setdefault(f["lang"], []).append(f)
    print("FOUND", json.dumps({k: len(v) for k, v in sorted(by_lang.items())}), "of", len(found), flush=True)
    (out / "voices_lang.json").write_text(json.dumps(found, ensure_ascii=False, indent=1))
    del asr
    torch.cuda.empty_cache()

    from server import DEMO_SCRIPT
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS
    from hybrid.tts.phonemes.server import manifest_keep_stress
    sys.path.insert(0, str(ROOT / "labs" / "phoneme_tts"))
    from smoke_config import SAMPLES
    front = PF.PhonemeFrontend({c: "lexicon" for c in langs}, backends={"lexicon": PF.lexicon_factory(a.lexicon)},
                               keep_stress=manifest_keep_stress(a.model))
    tts = PhonemeBatchTTS.load(a.model, device="cuda", temp=0.3, cfg=2.0)
    jobs = []                                                     # (lang, voice, text)
    for lang in langs:
        lines = (DEMO_SCRIPT.get(lang) or []) + list(SAMPLES.get(lang) or [])[:3]
        cands = [f["voice"] for f in by_lang.get(lang, [])[:a.candidates]] + ([a.baseline] if a.baseline else [])
        for v in cands:
            for t in lines:
                for r in range(a.reps):
                    jobs.append((lang, v, t, r))
    audio = []
    for lang, v, t, r in jobs:
        audio.append(tts.generate([(front.ipa(t, lang), tts.voice_latents(v))], seed=r)[0])
    del tts
    torch.cuda.empty_cache()
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision="bf16")
    score: dict = {}
    for (lang, v, t, r), x in zip(jobs, audio):
        score.setdefault((lang, v), []).append(wer(t, hear(x, 24000)) if len(x) else 1.0)
    picks = {}
    for lang in langs:
        rows = sorted(((sum(s) / len(s), v) for (l2, v), s in score.items() if l2 == lang and v != a.baseline))
        base = score.get((lang, a.baseline))
        b = round(sum(base) / len(base), 3) if base else None
        if rows:
            picks[lang] = {"voice": rows[0][1], "wer": round(rows[0][0], 3), "baseline_wer": b,
                           "others": [[round(w, 3), Path(v).name] for w, v in rows[1:]]}
        print("PICK", lang, json.dumps(picks.get(lang, {"voice": None, "baseline_wer": b})), flush=True)
    (out / "picks.json").write_text(json.dumps(picks, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
