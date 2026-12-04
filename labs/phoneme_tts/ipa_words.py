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
from pathlib import Path

ESPEAK = {"fr": "fr-fr", "en": "en-us", "pt": "pt", "nl": "nl", "es": "es", "it": "it", "de": "de"}   # code -> voice
# africa-g2p (Apache-2.0 code; its rule tables are "for research and language-technology use", check each language
# file's source before a commercial release) takes ISO 639-3 codes.
AFRICA_G2P = {"sw": "swh", "zu": "zul", "xh": "xho", "yo": "yor", "ha": "hau", "ig": "ibo", "rw": "kin", "lg": "lug",
              "sn": "sna", "am": "amh", "ny": "nya", "wo": "wol", "ln": "lin", "nso": "nso", "ff": "fuc", "kam": "kam",
              "umb": "umb"}
# Our rule tables are versioned (g2p/<version>/): a model is served with the tables it was trained on.
# v1 = the tables of the released models (frozen); v2 = the frontend of the next models (g2p/v2/PROVENANCE.md).
G2P_ROOT = Path(__file__).resolve().parent / "g2p"
G2P_TABLES = ("v1", "v2")
DEFAULT_G2P_TABLES = "v1"


def g2p_tables_dir(version: str | None = None) -> Path:
    """The rule-table folder of a version (None = v1, the released models' tables) (pure)."""
    v = version or DEFAULT_G2P_TABLES
    if v not in G2P_TABLES:
        raise ValueError(f"unknown G2P table version {v!r} (known: {list(G2P_TABLES)})")
    return G2P_ROOT / v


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
    """Our own rule tables (labs/phoneme_tts/g2p/<version>/<lang>.csv, MIT) as a word phonemizer. ``version``: the
    table version (default v1, the tables of the released models); ``tables``: a folder instead."""

    def __init__(self, lang: str, tables=None, version: str | None = None):
        from rule_g2p import load_map
        d = Path(tables) if tables else g2p_tables_dir(version)
        self.version = None if tables else (version or DEFAULT_G2P_TABLES)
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
        if self.version == "v2":                       # v2 labels carry no punctuation, digit or symbol inside a word
            out = [drop_symbols(x) for x in out]
        return out


def drop_symbols(ipa: str) -> str:
    """A word's IPA without punctuation, digits and math / currency / other symbols (U.S. -> us, sera/mkataba ->
    seramkataba), as the v2 training labels were cleaned; tone letters and modifier letters stay (pure)."""
    import unicodedata
    return "".join(c for c in ipa if not unicodedata.category(c).startswith(("P", "N"))
                   and unicodedata.category(c) not in ("Sm", "Sc", "So"))


def backend(lang: str, g2p: str = "espeak", g2p_tables: str | None = None):  # pragma: no cover - espeak
    """A word G2P; ``g2p_tables`` is the rule-table version of "rules" (default v1)."""
    if g2p == "rules":
        return RuleG2P(lang, version=g2p_tables)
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


# A leading mark that is part of a letter, per table version and language (v1 keeps none: the released models'
# word split). v2: Hausa 'y is the letter ƴ, not an opening quote mark.
KEEP_LEADING = {"v1": {}, "v2": {"ha": re.compile("^['’‘`ʼ][yY]")}}


def words_of(text: str, lang: str | None = None, g2p_tables: str | None = None) -> list:
    """The words of a sentence: split on spaces, punctuation stripped at both ends (pure). Not a \\w regex: vowel
    signs of Devanagari and other scripts are combining marks, which \\w does not match, and would split words.
    `lang` + `g2p_tables` keep a leading mark that is part of a letter in that language (v2: Hausa 'y)."""
    import unicodedata
    out, keep = [], KEEP_LEADING[g2p_tables or DEFAULT_G2P_TABLES].get(lang or "")
    for w in text.split():
        while w and unicodedata.category(w[0]).startswith(("P", "S")) and not (keep and keep.match(w)):
            w = w[1:]
        while w and unicodedata.category(w[-1]).startswith(("P", "S")):
            w = w[:-1]
        if w:
            out.append(w)
    return out


def to_ipa(text: str, lang: str, keep_stress: bool = False, g2p: str = "espeak",
           g2p_tables: str | None = None) -> str:  # pragma: no cover
    words = words_of(text, lang, g2p_tables)
    be = backend(lang, g2p, g2p_tables) if g2p_tables else backend(lang, g2p)
    return " ".join(x for x in phonemize_words(be, words, keep_stress) if x)


def main() -> None:  # pragma: no cover - espeak
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--lang", required=True, help="espeak-ng voice: it, es, de, ...")
    ap.add_argument("--keep-stress", action="store_true")
    ap.add_argument("--g2p", default="espeak", choices=["espeak", "africa-g2p", "rules"])
    ap.add_argument("--g2p-tables", default=DEFAULT_G2P_TABLES, choices=list(G2P_TABLES),
                    help="rule-table version of --g2p rules (v1: the released models' tables)")
    a = ap.parse_args()
    be = backend(a.lang, a.g2p, a.g2p_tables)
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
