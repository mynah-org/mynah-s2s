#!/usr/bin/env python3
"""Pronunciation beyond WER: a phone recogniser (wav2vec2 fine-tuned to espeak-ng phones,
facebook/wav2vec2-lv-60-espeak-cv-ft, Apache-2.0) transcribes the synthetic audio into phones; the phone error rate
(PER) against the IPA the talker was given, and the most frequent substitutions (e -> ɛ, o -> ɔ, a dropped
consonant...), show WHAT is mispronounced, in any language the recogniser knows, also the ones we cannot judge by ear.

    python labs/phoneme_tts/pron_eval.py --out DIR [--tags s7_12000,s8_13500] [--voice native] [--model ...]

DIR is a fleurs_eval.py / stress_suite.py folder (texts.json, wav/<tag>/<lang>/<i>.<voice>.wav). Writes
DIR/pron.json and prints PRON lines per tag and language, and TOP substitutions. GPU (or CPU, slowly).
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

STRIP = set("ˈˌ.‿|")                   # stress, syllable and linking marks: the recogniser writes none


def phones(ipa: str, inventory: set) -> list:
    """An IPA string -> phones, longest match against the recogniser's phone inventory; unknown characters are
    phones of their own, spaces and stress marks are dropped (pure)."""
    s = unicodedata.normalize("NFD", ipa)
    s = "".join(c for c in s if c not in STRIP)
    s = unicodedata.normalize("NFC", s).replace("͡", "")
    out, i, longest = [], 0, max((len(p) for p in inventory), default=1)
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        for n in range(min(longest, len(s) - i), 0, -1):
            if s[i:i + n] in inventory or n == 1:
                out.append(s[i:i + n]); i += n
                break
    return out


def align_ops(ref: list, hyp: list) -> list:
    """Levenshtein alignment of two phone lists -> [(op, ref_phone, hyp_phone)], op in = S D I (pure)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], "")); i -= 1
        else:
            ops.append(("I", "", hyp[j - 1])); j -= 1
    return ops[::-1]


def per(ops: list) -> float:
    n = sum(1 for o in ops if o[0] != "I")
    return round(sum(1 for o in ops if o[0] != "=") / max(1, n), 4)


def main() -> None:  # pragma: no cover - model run
    import numpy as np
    import soundfile as sf
    import torch
    from math import gcd
    from scipy.signal import resample_poly
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    from ipa_words import to_ipa
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--tags", default="")
    ap.add_argument("--voice", default="native")
    ap.add_argument("--real", action="store_true", help="also the real recordings: the recogniser's own error, the baseline")
    ap.add_argument("--model", default="facebook/wav2vec2-lv-60-espeak-cv-ft"); ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    items = json.loads((out / "texts.json").read_text())
    proc = AutoProcessor.from_pretrained(a.model)
    model = Wav2Vec2ForCTC.from_pretrained(a.model).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    vocab = {v for v in proc.tokenizer.get_vocab() if len(v) < 6 and not v.startswith("<")}
    tags = a.tags.split(",") if a.tags else sorted(p.name for p in (out / "wav").iterdir())
    rows = []
    for x in items:
        target = phones(to_ipa(x["text"], x["lang"]), vocab)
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
                ids = model(iv).logits.argmax(-1)[0]
            heard = phones(proc.batch_decode(ids[None])[0], vocab)
            ops = align_ops(target, heard)
            rows.append({"tag": tag, "lang": x["lang"], "i": x["i"], "per": per(ops),
                         "subs": [[o[1], o[2]] for o in ops if o[0] == "S"],
                         "dels": [o[1] for o in ops if o[0] == "D"], "target": " ".join(target), "heard": " ".join(heard)})
    (out / "pron.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    for tag in tags + (["real"] if a.real else []):
        for lang in sorted({r["lang"] for r in rows}):
            rs = [r for r in rows if r["tag"] == tag and r["lang"] == lang]
            if not rs:
                continue
            c = Counter(f"{s}->{h}" for r in rs for s, h in r["subs"]) + Counter(f"{d}->_" for r in rs for d in r["dels"])
            print("PRON", tag, lang, "PER", round(sum(r["per"] for r in rs) / len(rs), 3), "n", len(rs),
                  "TOP", " ".join(f"{k}:{v}" for k, v in c.most_common(a.top)), flush=True)


if __name__ == "__main__":
    main()
