"""Ambiguity flags: spellings a pack reads with a default but cannot resolve (pure python).

flags(lang, word) -> sorted list of flag names; an empty list means the reading is not flagged. A pipeline routes or
excludes flagged words from cells that target the flagged feature. The packs' output for a flagged word is the
documented default (see <lang>/AMBIGUITY.md).
"""
from __future__ import annotations
import re, sys, unicodedata
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))      # labs/phoneme_tts (the engine, rule_g2p.py)
import rule_g2p  # noqa: E402

MARKS = "̀́̂̌̄"
_STRIP = re.compile(r"[^\w'ʼ̀-ͯ]+")


def _w(word: str) -> str:
    return _STRIP.sub("", rule_g2p.norm_word(word))


def flags(lang: str, word: str) -> list[str]:
    w, out = _w(word), set()
    d = unicodedata.normalize("NFD", w)
    if lang == "zu":
        from g2p import g2p
        ipa = g2p("zu", word)
        # m + non-labial consonant that the morphological contexts did not mark syllabic
        if re.search(r"m(?![̩])(?=[^aeiouɛɔbpfvwjmʼʰʱ̩])", unicodedata.normalize("NFD", ipa).replace("mb", "").replace("mp", "")):
            out.add("zu_unresolved_syllabic_m")
    elif lang == "yo":
        if re.search(f"[{MARKS}][{MARKS}]", d):
            same = all(a == b for a, b in re.findall(f"([{MARKS}])([{MARKS}])", d))
            out.add("yo_duplicate_tone_mark" if same else "yo_conflicting_tone_marks")
    elif lang == "ha":
        if re.search(r"([aeiou])[̀́̂]?\1|̄", d) and re.search(r"[̀́̂]", d):
            out.add("ha_combined_length_tone")    # parsed, but a convention-dependent annotation
        raw = "".join("'" if c in rule_g2p.APOS + "ʼ" else c for c in unicodedata.normalize("NFC", word).lower())
        if len(raw) > 2 and raw.startswith("'") and raw.endswith("'"):
            out.add("ha_quote_pair_stripped")
    elif lang == "lg":
        if re.match(r"ng'[aeiou]", w):
            out.add("lg_initial_ng_apostrophe")  # letter ŋ (default) vs elided clitic nga [ŋɡa]
    return sorted(out)


if __name__ == "__main__":
    for x in sys.argv[2:]:
        print(x, flags(sys.argv[1], x))
