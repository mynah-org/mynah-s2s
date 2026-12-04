"""Word-level labelling with outcomes, for relabelling a manifest with the v2 tables (pure apart from the G2P).

    analyse(text, lang, be, expand=None) -> [WordLabel, ...]   (one per word ID of the text)

Word IDs are the words the aligner saw: the space-separated tokens that keep a letter after the v1 edge stripping
(the split every existing manifest was aligned with), so a row's `words[]` stay one to one with them. Each ID word
then goes through the v2 rules: boundaries resolved inside the token (`ipa_words.split_token_v2`: a/b -> a, b;
quotes stripped as quotes), numerals expanded by ``expand(token, lang)`` when given (a permissive, verified number
expander) or else flagged, every resulting word phonemized by the production path (`ipa_words.phonemize_words`, the
same RuleG2P + clean + symbol drop as serving) and validated by `ipa_structure.problems`. The ID word's label is its
pieces' IPA joined by spaces (one timestamp, several IPA words).

Outcomes (`status`): ok | split (ok, several pieces) | expanded (ok, a numeral read by the expander) | numeral (no
expander: routed out) | empty (letters, but no IPA) | invalid (a structural problem, listed). A row is usable only if
every word ID is ok / split / expanded; the caller counts every outcome against the same denominator in every arm.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

import ipa_structure
import ipa_words as IW

USABLE = ("ok", "split", "expanded")


@dataclass
class WordLabel:
    id: int
    orth: str
    status: str
    ipa: str = ""
    pieces: list = field(default_factory=list)
    problems: list = field(default_factory=list)


def id_words(text: str) -> list:
    """The raw tokens that are word IDs (they keep something after the v1 edge stripping) (pure)."""
    return [tok for tok in text.split() if IW.words_of(tok)]


def analyse(text: str, lang: str, be, expand=None, g2p_tables: str = "v2") -> list:
    """The labels of every word ID of ``text`` with their outcome (see the module docstring)."""
    out = []
    for i, tok in enumerate(id_words(text)):
        pieces = IW.split_token_v2(tok, lang) if g2p_tables == "v2" else IW.words_of(tok)
        words, status = [], "split" if len(pieces) > 1 else "ok"
        for p in pieces:
            if any(unicodedata.category(c) == "Nd" for c in p):
                spoken = expand(p, lang) if expand else None
                if not spoken:
                    status = "numeral"
                    break
                words += IW.words_of(spoken, lang, g2p_tables)
                status = "expanded"
            else:
                words.append(p)
        if status == "numeral":
            out.append(WordLabel(i, tok, "numeral", pieces=pieces))
            continue
        ipa = IW.phonemize_words(be, words) if words else []
        ipa = [x for x in ipa if x]
        if not ipa:
            out.append(WordLabel(i, tok, "empty", pieces=words))
            continue
        probs = sorted({q for x in ipa for q in ipa_structure.problems(x)})
        out.append(WordLabel(i, tok, "invalid" if probs else status, " ".join(ipa), words, probs))
    return out


def usable(labels: list) -> bool:
    return bool(labels) and all(w.status in USABLE for w in labels)
