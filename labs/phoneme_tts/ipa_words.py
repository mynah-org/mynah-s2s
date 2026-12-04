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
# africa-g2p (Apache-2.0 code; its rule tables are "for research and language-technology use", check each language
# file's source before a commercial release) takes ISO 639-3 codes.
AFRICA_G2P = {"sw": "swh", "zu": "zul", "xh": "xho", "yo": "yor", "ha": "hau", "ig": "ibo", "rw": "kin", "lg": "lug",
              "sn": "sna", "am": "amh", "ny": "nya", "wo": "wol", "ln": "lin", "nso": "nso", "ff": "fuc", "kam": "kam",
              "umb": "umb"}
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


class AfricaG2P:  # pragma: no cover - optional package
    """africa-g2p as a word phonemizer with the espeak backend's interface."""

    def __init__(self, lang: str):
        from africa_g2p import AfricaPipeline
        self.pipe = AfricaPipeline(lang=AFRICA_G2P.get(lang, lang), output="ipa")

    def phonemize(self, words, separator=None, strip=True):
        return [self.pipe.run(w, sep="") for w in words]


class RuleG2P:
    """Our own rule tables (labs/phoneme_tts/g2p/<lang>.csv, MIT) as a word phonemizer: the languages espeak-ng does
    not read. Their symbols match the IPA the African model was trained on (rule_g2p.py compare)."""

    def __init__(self, lang: str, tables=None):
        from pathlib import Path
        from rule_g2p import load_map
        d = Path(tables) if tables else Path(__file__).resolve().parent / "g2p"
        self.rules = load_map((d / f"{lang}.csv").read_text(encoding="utf-8"))
        rw = d / f"{lang}.rewrites.json"               # optional [[regex, replacement], ...] after the rules
        self.rewrites = [(re.compile(a), b) for a, b in json.loads(rw.read_text(encoding="utf-8"))] if rw.exists() else []
        pre = d / f"{lang}.pre.json"                   # optional [[regex, replacement], ...] on the spelling first
        from rule_g2p import load_pre
        self.pre = load_pre(pre.read_text(encoding="utf-8")) if pre.exists() else []

    def phonemize(self, words, separator=None, strip=True):
        from rule_g2p import apply_rules
        out = [apply_rules(w, self.rules, pre=self.pre) for w in words]
        for rx, b in self.rewrites:
            out = [rx.sub(b, x) for x in out]
        return out


def backend(lang: str, g2p: str = "espeak"):  # pragma: no cover - espeak / africa-g2p
    if g2p == "rules":
        return RuleG2P(lang)
    if g2p == "africa-g2p":
        return AfricaG2P(lang)
    from phonemizer.backend import EspeakBackend
    return EspeakBackend(ESPEAK.get(lang, lang), preserve_punctuation=False, with_stress=True)


def phonemize_words(be, words: list, keep_stress: bool = False) -> list:  # pragma: no cover - espeak
    if isinstance(be, (AfricaG2P, RuleG2P)):
        return [clean(x, keep_stress) for x in be.phonemize(words)]
    from phonemizer.separator import Separator
    out = be.phonemize(words, separator=Separator(phone="", word=" ", syllable=""), strip=True)
    return [clean(x, keep_stress) for x in out]


KEEP_LEADING = {"ha": re.compile("^['’‘`ʼ][yY]")}   # Hausa 'y is the letter ƴ, not an opening quote mark


def words_of(text: str, lang: str | None = None) -> list:
    """The words of a sentence: split on spaces, punctuation stripped at both ends (pure). Not a \\w regex: vowel
    signs of Devanagari and other scripts are combining marks, which \\w does not match, and would split words.
    `lang` keeps a leading mark that is part of a letter in that language (Hausa 'y)."""
    import unicodedata
    out, keep = [], KEEP_LEADING.get(lang or "")
    for w in text.split():
        while w and unicodedata.category(w[0]).startswith(("P", "S")) and not (keep and keep.match(w)):
            w = w[1:]
        while w and unicodedata.category(w[-1]).startswith(("P", "S")):
            w = w[:-1]
        if w:
            out.append(w)
    return out


def to_ipa(text: str, lang: str, keep_stress: bool = False, g2p: str = "espeak") -> str:  # pragma: no cover
    words = words_of(text, lang)
    return " ".join(x for x in phonemize_words(backend(lang, g2p), words, keep_stress) if x)


def main() -> None:  # pragma: no cover - espeak
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--lang", required=True, help="espeak-ng voice: it, es, de, ...")
    ap.add_argument("--keep-stress", action="store_true")
    ap.add_argument("--g2p", default="espeak", choices=["espeak", "africa-g2p", "rules"])
    a = ap.parse_args()
    be = backend(a.lang, a.g2p)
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
