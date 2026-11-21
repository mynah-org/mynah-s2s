#!/usr/bin/env python3
"""Is the word stress where it should be? For every word of two syllables or more, espeak-ng's IPA says which vowel
carries the stress (ˈ); the audio is force-aligned to the sentence's phones with a phone recogniser
(facebook/wav2vec2-lv-60-espeak-cv-ft, CTC Viterbi from omni_align.py), and the stressed vowel heard is the one with
the most energy over its duration (a stressed vowel is longer and louder). Stress accuracy = share of words whose
loudest-longest vowel is espeak's stressed one. The real recordings give the baseline (the measure's own ceiling).

    python labs/phoneme_tts/stress_eval.py --out DIR [--tags s7_12000,s9_15000] [--voice native] [--real]

DIR is a fleurs_eval.py / stress_suite.py folder. Writes DIR/stress.json; prints STRESS tag lang acc n. GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

VOWELS = set("aeiouyɑɐɒæɛɜəɘɪɨɔøœɵʉʊʌɯɤ")


def word_targets(ipa_stressed: str, inventory: set) -> list:
    """[(phones, vowel indexes in phones, stressed vowel ordinal or None)] per word of an IPA sentence with stress
    marks (pure). Phones the recogniser does not know are dropped."""
    from pron_eval import phones
    import re
    out = []
    for w in re.sub(r"\([a-z-]+\)", "", ipa_stressed).split():     # espeak's language switch marks, "(en)"
        ph, stressed, mark = [], None, False
        for chunk in w.replace("ˌ", "").split("ˈ"):
            ps = [p for p in phones(chunk, inventory) if p in inventory]
            if mark:
                first = next((k for k, p in enumerate(ps) if p[0] in VOWELS), None)
                if first is not None:
                    stressed = len([p for p in ph if p[0] in VOWELS]) + len([p for p in ps[:first] if p[0] in VOWELS])
            ph += ps
            mark = True
        vow = [k for k, p in enumerate(ph) if p[0] in VOWELS]
        out.append((ph, vow, stressed))
    return out


def heard_stress(spans: list, vow: list, energy, offset: int):
    """The ordinal of the vowel with the most energy summed over its frames (pure but numpy)."""
    scores = []
    for k in vow:
        s, e = spans[offset + k]
        scores.append(float(energy[s:e + 1].sum()))
    return max(range(len(scores)), key=lambda j: scores[j]) if scores else None


def main() -> None:  # pragma: no cover - model run
    import numpy as np
    import soundfile as sf
    import torch
    from math import gcd
    from scipy.signal import resample_poly
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    from ipa_words import to_ipa
    from omni_align import ctc_align
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--tags", default="")
    ap.add_argument("--voice", default="native"); ap.add_argument("--real", action="store_true")
    ap.add_argument("--model", default="facebook/wav2vec2-lv-60-espeak-cv-ft")
    a = ap.parse_args()
    out = Path(a.out)
    items = json.loads((out / "texts.json").read_text())
    proc = AutoProcessor.from_pretrained(a.model)
    model = Wav2Vec2ForCTC.from_pretrained(a.model).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    vocab = proc.tokenizer.get_vocab()
    inv = {v for v in vocab if len(v) < 6 and not v.startswith("<")}
    blank = proc.tokenizer.pad_token_id
    tags = a.tags.split(",") if a.tags else sorted(p.name for p in (out / "wav").iterdir())
    rows = []
    for x in items:
        words = word_targets(to_ipa(x["text"], x["lang"], keep_stress=True), inv)
        ids = [vocab[p] for ph, _, _ in words for p in ph]
        srcs = [(t, out / "wav" / t / x["lang"] / f"{x['i']}.{a.voice}.wav") for t in tags]
        if a.real and x.get("real"):
            srcs.append(("real", Path(x["real"])))
        for tag, f in srcs:
            if not f.exists():
                continue
            w, sr = sf.read(str(f), dtype="float32")
            w = w if w.ndim == 1 else w.mean(1)
            g = gcd(16000, sr)
            w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
            with torch.no_grad():
                iv = proc(w, sampling_rate=16000, return_tensors="pt").input_values.to(model.device)
                logp = torch.log_softmax(model(iv).logits[0].float(), -1).cpu().numpy()
            spans = ctc_align(logp, ids, blank)
            if spans is None:
                continue
            hop = 320                                       # 20 ms frames at 16 kHz, as the recogniser's
            energy = np.array([float(np.sqrt(np.mean(w[k * hop:(k + 1) * hop] ** 2) + 1e-9))
                               for k in range(logp.shape[0])])
            off, ok, n = 0, 0, 0
            for ph, vow, st in words:
                if st is not None and len(vow) >= 2:
                    h = heard_stress(spans, vow, energy, off)
                    n += 1; ok += int(h == st)
                off += len(ph)
            if n:
                rows.append({"tag": tag, "lang": x["lang"], "i": x["i"], "ok": ok, "n": n})
    (out / "stress.json").write_text(json.dumps(rows, indent=1))
    for tag in tags + (["real"] if a.real else []):
        for lang in sorted({r["lang"] for r in rows}):
            rs = [r for r in rows if r["tag"] == tag and r["lang"] == lang]
            if rs:
                print("STRESS", tag, lang, "acc", round(sum(r["ok"] for r in rs) / sum(r["n"] for r in rs), 3),
                      "words", sum(r["n"] for r in rs), flush=True)


if __name__ == "__main__":
    main()
