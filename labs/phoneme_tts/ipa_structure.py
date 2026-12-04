"""Word-level structure check of an IPA label (pure; no segmenter or model needed).

A character the tokenizer or the phonetic segmenter recognises is not yet a valid segment: a tie bar, a length mark or
a click prefix needs its base, an ejective mark belongs to a consonant. ``problems(word)`` lists what is wrong with
one word's IPA; an empty list = structurally valid. Used as a preflight of the v2 labels (a row with an invalid word
is excluded from every arm and counted) and by the tests.

Checks (each a problem code):
  empty            the word has no IPA at all
  foreign_char     punctuation, digit or a math / currency / other symbol
  baseless         a modifier, length mark, diacritic or tone letter with no base letter before it (word start)
  tie              a tie bar not between two base letters (standalone, at an edge, doubled)
  click_prefix     ᵑ / ᶢ not followed (through other prefixes) by a click
  ejective_vowel   the ejective mark ʼ after a vowel (jamaʼa read as aʼ)
"""

from __future__ import annotations

import unicodedata

TIES = "͜͡"
CLICKS = "ǀǁǃǂʘ"
CLICK_PREFIX = "ᵑᶢ"
PRENASAL_PREFIX = "ᵐⁿᵑᶬ"          # written before the stop they prenasalise (ᵑ also before clicks)
TONE = "˥˦˧˨˩"
LENGTH = "ːˑ"
EJECTIVE = "ʼ"
STRESS = "ˈˌ"
VOWELS = set("aeiouyæøœɐɑɒɔɘəɚɛɜɝɞɤɨɪɯɵɶʉʊʌʏäëïöüÿ")


def _is_base(c: str) -> bool:
    """A segment base: a letter that is not a modifier letter (pure)."""
    cat = unicodedata.category(c)
    return cat.startswith("L") and cat != "Lm" and c not in CLICK_PREFIX + PRENASAL_PREFIX


def problems(word: str) -> list:
    """Structural problems of one word's IPA (pure); [] = valid."""
    w = unicodedata.normalize("NFD", word)
    if not w:
        return ["empty"]
    out = []
    prev_base = None                       # the last base letter seen in the current segment (None at the start)
    pending_prefix = ""
    for i, c in enumerate(w):
        cat = unicodedata.category(c)
        if cat.startswith(("P", "N")) or cat in ("Sm", "Sc", "So"):
            out.append("foreign_char")
            continue
        if c in STRESS:
            continue
        if c in CLICK_PREFIX or c in PRENASAL_PREFIX:
            pending_prefix += c
            continue
        if c in TIES:
            if not (prev_base and i + 1 < len(w) and _is_base(w[i + 1])):
                out.append("tie")
            continue
        if _is_base(c):
            if pending_prefix and any(p in CLICK_PREFIX for p in pending_prefix) and c not in CLICKS \
                    and not (pending_prefix == "ᵑ" and c not in VOWELS):   # ᵑ is also a prenasal before a stop
                out.append("click_prefix")
            pending_prefix = ""
            prev_base = c
            continue
        # a modifier: combining mark, modifier letter, length, tone, ejective
        if prev_base is None:
            out.append("baseless")
            continue
        if c == EJECTIVE and prev_base in VOWELS:
            out.append("ejective_vowel")
    if pending_prefix:
        out.append("click_prefix" if any(p in CLICK_PREFIX for p in pending_prefix) else "baseless")
    return sorted(set(out))
