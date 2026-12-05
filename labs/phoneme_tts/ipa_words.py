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
import unicodedata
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


def _ipa_atoms(ipa: str) -> list[str]:
    """Group an IPA string into a base character plus following combining marks."""
    atoms: list[str] = []
    for ch in ipa:
        if atoms and unicodedata.combining(ch):
            atoms[-1] += ch
        else:
            atoms.append(ch)
    return atoms


def swahili_penultimate_stress(ipa: str) -> str:
    """Attach predictable Swahili stress before the onset of the penultimate syllable.

    Standard Swahili counts each vowel as a syllable; a preconsonantal syllabic
    nasal can also be the nucleus. This is deliberately opt-in: ordinary v2
    training labels remain stress-free, while ``keep_stress`` callers get
    predictable word stress. The stress mark is placed at the syllable onset,
    not immediately before the nucleus: ``m̩ˈtoto``, not ``m̩tˈoto``.
    """
    atoms = _ipa_atoms(STRESS.sub("", ipa))
    vowels = set("aeiouəɛɔɑɨɪʊ")
    def is_nucleus(atom: str) -> bool:
        return atom[0] in vowels or any(c in "\u0329\u030d" for c in atom)

    nuclei = [i for i, atom in enumerate(atoms) if is_nucleus(atom)]
    if not nuclei:
        return ipa
    target = nuclei[-2] if len(nuclei) > 1 else nuclei[-1]
    onset = target
    while onset > 0 and not is_nucleus(atoms[onset - 1]):
        onset -= 1
    atoms.insert(onset, "ˈ")
    return "".join(atoms)


def amharic_sixth_order(ipa: str) -> str:
    """Apply the conservative v2 policy for ambiguous Amharic sixth-order ɨ.

    Ethiopic sixth-order fidel can encode either a pronounced /ɨ/ or a bare
    consonant. Text alone cannot resolve every occurrence. We retain a single
    sixth-order nucleus (including standalone words) and suppress only a
    word-final sixth-order vowel when another vowel is already present.
    Lexical/contextual exceptions are supplied by the table postprocess.
    """
    atoms = _ipa_atoms(ipa)
    if not atoms or atoms[-1][0] != "ɨ":
        return ipa
    vowel_bases = set("aeiouəɛɔɑɨɪʊ")
    nuclei = [a for a in atoms if a[0] in vowel_bases]
    if len(nuclei) > 1:
        atoms.pop()
    return "".join(atoms)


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
        known = Path(tables).resolve().parent == G2P_ROOT.resolve() and Path(tables).name in G2P_TABLES if tables \
            else False
        self.version = (Path(tables).name if known else None) if tables else (version or DEFAULT_G2P_TABLES)
        self.rules = load_map((d / f"{lang}.csv").read_text(encoding="utf-8"))
        rw = d / f"{lang}.rewrites.json"               # optional [[regex, replacement], ...] after the rules
        self.rewrites = [(re.compile(a), b) for a, b in json.loads(rw.read_text(encoding="utf-8"))] if rw.exists() else []
        pre = d / f"{lang}.pre.json"                   # optional [[regex, replacement], ...] on the spelling first
        from rule_g2p import load_pre
        self.pre = load_pre(pre.read_text(encoding="utf-8")) if pre.exists() else []
        post = d / f"{lang}.post.json"                 # optional explicit language-specific postprocessing
        self.post = json.loads(post.read_text(encoding="utf-8")) if post.exists() else {}

    def phonemize(self, words, separator=None, strip=True, keep_stress=False):
        from rule_g2p import apply_rules
        out = []
        for w in words:
            key = unicodedata.normalize("NFC", w)
            ipa = self.post.get("overrides", {}).get(key)
            out.append(ipa if ipa is not None else apply_rules(w, self.rules, pre=self.pre))
        handler = self.post.get("handler")
        # Amharic's sixth-order policy must run before the b→β rewrite: deleting
        # a final ɨ can otherwise make a preceding b appear prevocalic and
        # silently change it to β. Swahili stress runs after segmental rewrites.
        if handler == "amharic_sixth_order":
            out = [amharic_sixth_order(x) for x in out]
        for rx, b in self.rewrites:
            out = [rx.sub(b, x) for x in out]
        if handler == "swahili_penultimate_stress" and keep_stress:
            out = [swahili_penultimate_stress(x) for x in out]
        return out


def drop_symbols(ipa: str) -> str:
    """A word's IPA without punctuation, digits and math / currency / other symbols (U.S. -> us, sera/mkataba ->
    seramkataba), as the v2 training labels were cleaned (after the tie bars: Mbit/s -> mbits, not mbit͡s); tone
    letters and modifier letters stay (pure)."""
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
    if isinstance(be, RuleG2P):
        out = [clean(x, keep_stress) for x in be.phonemize(words, keep_stress=keep_stress)]
        if getattr(be, "version", None) == "v2":     # v2 labels carry no punctuation, digit or symbol inside a word
            out = [drop_symbols(x) for x in out]     # (after clean, as the labels were made: Mbit/s -> mbits)
        return out
    if isinstance(be, AfricaG2P):
        out = [clean(x, keep_stress) for x in be.phonemize(words)]
        if getattr(be, "version", None) == "v2":     # v2 labels carry no punctuation, digit or symbol inside a word
            out = [drop_symbols(x) for x in out]     # (after clean, as the labels were made: Mbit/s -> mbits)
        return out
    from phonemizer.separator import Separator
    out = be.phonemize(words, separator=Separator(phone="", word=" ", syllable=""), strip=True)
    return [clean(x, keep_stress) for x in out]


# A leading mark that is part of a letter, per table version and language (v1 keeps none: the released models'
# word split). v2: Hausa 'y is the letter ƴ, not an opening quote mark.
KEEP_LEADING = {"v1": {}, "v2": {"ha": re.compile("^['’‘`ʼ][yY]")}}

# v2 word boundaries (resolved before the G2P): double quotes are never part of a word; a single quote pair around a
# token is a quote pair; inside a word, hyphens join (the rules drop them) and apostrophes stay apostrophes (U+02BC
# too); any other punctuation or symbol separates words (a/b -> a, b; "ofisini,kibwebwe" -> two words). A token with
# a digit is kept whole: it is a numeral, for the number expander or the caller to route, never split into pieces.
V2_JOIN = "-‐‑"
V2_APOS = "'’‘`ʼ"
V2_QUOTES = '"“”„‟«»‹›'


def split_token_v2(token: str, lang: str | None = None) -> list:
    """One space-separated token -> its words under the v2 boundary rules (pure)."""
    import unicodedata
    t = "".join(c for c in token if c not in V2_QUOTES)
    if any(c.isdigit() for c in t):
        t = t.strip("".join(c for c in set(t) if unicodedata.category(c).startswith(("P", "S")) and c not in "%"))
        return [t] if t else []
    t = re.sub(r"^\W*?(['‘`])(.*?)(['’])\W*$", lambda m: m.group(2), t) if re.fullmatch(r"\W*['‘`].*['’]\W*", t) \
        and len(t) > 2 else t                    # ‘yaro’ / 'yaro': a quote pair, not Hausa 'y + a final glottal stop
    keep = KEEP_LEADING["v2"].get(lang or "")
    parts, cur = [], ""
    for c in t:
        cat = unicodedata.category(c)
        if c in V2_JOIN or c in V2_APOS:
            cur += "'" if c == "ʼ" else c
        elif cat.startswith("P") or cat in ("Sm", "Sc", "So"):
            parts.append(cur); cur = ""
        else:
            cur += c
    parts.append(cur)
    out = []
    for w in parts:
        while w and (w[0] in V2_APOS + V2_JOIN) and not (keep and keep.match(w)):
            w = w[1:]
        while w and w[-1] in V2_APOS + V2_JOIN:
            w = w[:-1]
        if w:
            out.append(w)
    return out


def words_of(text: str, lang: str | None = None, g2p_tables: str | None = None) -> list:
    """The words of a sentence: split on spaces, punctuation stripped at both ends (pure). Not a \\w regex: vowel
    signs of Devanagari and other scripts are combining marks, which \\w does not match, and would split words.
    v1 (default): exactly the split the released models were trained with. v2: boundaries resolved before the G2P
    (split_token_v2: punctuation inside a token separates words, quotes are quotes, Hausa 'y kept)."""
    import unicodedata
    if (g2p_tables or DEFAULT_G2P_TABLES) == "v2":
        return [w for tok in text.split() for w in split_token_v2(tok, lang)]
    out = []
    for w in text.split():
        while w and unicodedata.category(w[0]).startswith(("P", "S")):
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
