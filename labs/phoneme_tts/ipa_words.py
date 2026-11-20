#!/usr/bin/env python3
"""Aligned manifest (words with timestamps in the normal spelling) -> the same manifest with every word in IPA, the
input of a phoneme-input Pocket TTS (AfricaTTS's recipe, with espeak-ng instead of africa-g2p for our languages).

    PHONEMIZER_ESPEAK_LIBRARY=/path/libespeak-ng.so.1 \
    python labs/phoneme_tts/ipa_words.py IN.jsonl OUT.jsonl --lang it [--keep-stress]

Each word is phonemized on its own (the trainer cuts the voice prompt at a word boundary, so words must stay one to
one with their timestamps); affricates get the tie bar (t͡ʃ d͡ʒ t͡s d͡z) as in the IPA tokenizer, stress marks are
dropped by default. An entry with a word espeak cannot read is dropped. `to_ipa(text, lang)` is the same conversion for
sentences (sample sentences, evaluation).
"""

from __future__ import annotations

import argparse
import json
import re
import sys

ESPEAK = {"fr": "fr-fr", "en": "en-us", "pt": "pt", "nl": "nl", "es": "es", "it": "it", "de": "de"}   # code -> voice
TIES = [("tʃ", "t͡ʃ"), ("dʒ", "d͡ʒ"), ("ts", "t͡s"), ("dz", "d͡z")]
STRESS = re.compile("[ˈˌ]")


def tie(ipa: str) -> str:
    """Affricates in tie-bar form, never doubling a tie already there (pure)."""
    for a, b in TIES:
        ipa = re.sub(f"(?<!͡){re.escape(a[0])}(?!͡){re.escape(a[1])}", b, ipa)
    return ipa


def clean(ipa: str, keep_stress: bool = False) -> str:
    """espeak's IPA for one word -> the form the tokenizer reads (pure)."""
    ipa = ipa.strip().replace(" ", "").replace("-", "")       # espeak marks French liaison with a hyphen
    if not keep_stress:
        ipa = STRESS.sub("", ipa)
    return tie(ipa)


def backend(lang: str):  # pragma: no cover - espeak
    from phonemizer.backend import EspeakBackend
    return EspeakBackend(ESPEAK.get(lang, lang), preserve_punctuation=False, with_stress=True)


def phonemize_words(be, words: list, keep_stress: bool = False) -> list:  # pragma: no cover - espeak
    from phonemizer.separator import Separator
    out = be.phonemize(words, separator=Separator(phone="", word=" ", syllable=""), strip=True)
    return [clean(x, keep_stress) for x in out]


def to_ipa(text: str, lang: str, keep_stress: bool = False) -> str:  # pragma: no cover - espeak
    words = [w for w in re.findall(r"[\w'’-]+", text) if w]
    return " ".join(x for x in phonemize_words(backend(lang), words, keep_stress) if x)


def main() -> None:  # pragma: no cover - espeak
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--lang", required=True, help="espeak-ng voice: it, es, de, ...")
    ap.add_argument("--keep-stress", action="store_true")
    a = ap.parse_args()
    be = backend(a.lang)
    kept = dropped = 0
    with open(a.inp) as fi, open(a.out, "w") as fo:
        for line in fi:
            e = json.loads(line)
            ws = e.get("words") or []
            if not ws:
                dropped += 1
                continue
            ipa = phonemize_words(be, [w["word"] for w in ws], a.keep_stress)
            if not all(ipa):
                dropped += 1
                continue
            e["words"] = [dict(w, word=p) for w, p in zip(ws, ipa)]
            e["transcript_orig"] = e.get("transcript", "")
            e["transcript"] = " ".join(ipa)
            fo.write(json.dumps(e, ensure_ascii=False) + "\n")
            kept += 1
    print("IPA_WORDS kept", kept, "dropped", dropped, file=sys.stderr, flush=True)
    print("IPA_WORDS", kept, dropped, flush=True)


if __name__ == "__main__":
    main()
