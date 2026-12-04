#!/usr/bin/env python3
"""Generate the five clean-room G2P packs (zu yo ha lg rw) as `Orth,Phon` CSV + pre-rule JSON.

Original work, MIT licence. Written independently from public descriptions of each language's standard orthography
and phonology (see packs/<lang>/PROVENANCE.md); no third-party G2P table or IPA label was used.

    python3 packs/tools/build_packs.py          # rewrites packs/<lang>/<lang>.csv and <lang>.pre.json
"""
from __future__ import annotations

import csv
import io
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NFC = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731
HI, MID, LO = "˥", "˧", "˩"
SYL = "̩"      # syllabic
NAS = "̃"      # nasalised
LONG = "ː"
DROP = ",.;:!?/\\()[]{}<>%&*+\"“”„«»–—…"


# First pre-rule of every pack: drop everything that is not a letter, a combining mark or an apostrophe, so the
# reading never depends on punctuation surviving (word-finality, quote pairs). Boundary routing is upstream.
STRIP = ["[^\\w'ʼ\u0300-\u036f]+", ""]


def write(lang: str, rows: dict, pre: list | None = None, variants: dict | None = None) -> None:
    d = ROOT / lang
    d.mkdir(parents=True, exist_ok=True)
    rows = {**{c: "" for c in DROP}, "ç": "s", **rows}    # punctuation inside a token carries no sound
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["Orth", "Phon"])
    for k in sorted(rows, key=lambda k: (-len(k), k)):
        w.writerow([NFC(k), NFC(rows[k])])
    (d / f"{lang}.csv").write_text(buf.getvalue(), encoding="utf-8")
    for name, rules in {"": pre or [], **(variants or {})}.items():
        p = d / f"{lang}.pre{'.' + name if name else ''}.json"
        p.write_text(json.dumps([STRIP] + rules, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------------- Zulu (zu)
def zulu() -> None:
    r = {
        # vowels: five phonemes, mid vowels open-mid by default
        "a": "a", "e": "ɛ", "i": "i", "o": "ɔ", "u": "u",
        # plain voiceless stops/affricate are ejective; aspirated series; implosive b vs slack-voiced bh
        "p": "pʼ", "t": "tʼ", "k": "kʼ", "tsh": "t͡ʃʼ",
        "ph": "pʰ", "th": "tʰ", "kh": "kʰ",
        "b": "ɓ", "bh": "bʱ", "d": "d", "g": "ɡ",
        # prenasalised: aspiration lost, ɓ -> slack-voiced b, velar nasal before velars
        "mb": "mb", "mbh": "mbʱ", "mp": "mp", "mph": "mp", "nt": "nt", "nth": "nt", "nk": "ŋk", "nkh": "ŋk",
        "nd": "nd", "ng": "ŋɡ", "nj": "ɲd͡ʒ", "ntsh": "nt͡ʃʼ", "nhl": "nt͡ɬ", "ndl": "ndɮ",
        # fricatives, laterals, affricates
        "f": "f", "v": "v", "s": "s", "z": "z", "sh": "ʃ", "hl": "ɬ", "dl": "ɮ", "h": "h", "hh": "ɦ",
        "j": "d͡ʒ", "ts": "t͡s",
        # sonorants
        "m": "m", "n": "n", "ny": "ɲ", "l": "l", "r": "r", "w": "w", "y": "j",
        # syllabic m of the um- prefix (pre-rule placeholder)
        "M": "m" + SYL,
    }
    for letter, click in (("c", "ǀ"), ("q", "ǃ"), ("x", "ǁ")):
        r[letter] = click                      # tenuis (ejective-like) click
        r[letter + "h"] = click + "ʰ"          # aspirated
        r["g" + letter] = "ᶢ" + click + "ʱ"    # slack-voiced (depressor) oral
        r["n" + letter] = "ᵑ" + click          # nasal
        r["ng" + letter] = "ᵑ" + click + "ʱ"   # slack-voiced (breathy) nasal
    # syllabic m of class 1/3 um- (m̩ before a consonant; umu- keeps a plain m). Recognised contexts only:
    # word-initial um-; copulative ngu-; a+u coalescence (no- ngo- njengo- lo- wo- yo- zo- so- bo-); locative e-.
    # Outside word-initial um-, labials are excluded (class 9 im-/em-/nem- give homorganic mb mp mf mv).
    # Anything else (m + consonant) stays plain m and is flagged unresolved by tools/flags.py.
    pre = [["^um(?=[bcdfghjklnpqrstvxz])", "uM"],
           ["^(ngu|no|ngo|njengo|lo|wo|yo|zo|so|bo|e)m(?=[cdghjklnqrstxz])", "\\1M"]]
    write("zu", r, pre)


# --------------------------------------------------------------------------------------------------- Yoruba (yo)
YO_V = {"a": "a", "e": "e", "ẹ": "ɛ", "i": "i", "o": "o", "ọ": "ɔ", "u": "u"}
YO_NASAL = {"a": "ã", "e": "ɛ̃", "ẹ": "ɛ̃", "i": "ĩ", "o": "ɔ̃", "ọ": "ɔ̃", "u": "ũ"}
YO_TONE = {"": "", "=": MID, "́": HI, "̀": LO, "̄": MID, "̂": HI + LO, "̌": LO + HI}
YO_VOWEL_CLASS = "aeiouẹọáàéèíìóòúùâêîôûǎěǐǒǔāēīōū"
YO_MARKS = "̀́̂̌̄"


def yoruba() -> None:
    r = {"b": "b", "d": "d", "f": "f", "g": "ɡ", "gb": "ɡ͡b", "h": "h", "j": "ɟ", "k": "k", "l": "l", "m": "m",
         "n": "n", "N": "n", "p": "k͡p", "r": "ɾ", "s": "s", "ṣ": "ʃ", "t": "t", "w": "w", "y": "j",
         # loan letters (not in the native alphabet)
         "c": "k", "ch": "t͡ʃ", "v": "v", "z": "z", "x": "ks", "q": "k", "ph": "f", "th": "t", "sh": "ʃ",
         # stray marks with no base (typing artefacts) carry nothing
         "´": "", "̀": "", "́": "", "̣": ""}
    for v, ipa in YO_V.items():
        for mark, tone in YO_TONE.items():
            key = NFC(v + mark)
            r[key] = ipa + tone
            r[key + "n"] = YO_NASAL[v] + tone
    # syllabic nasals: placeholder Q (alveolar), P (labial), K (velar) + tone tag H/L/M from the pre-rules
    for ph, ipa in (("Q", "n"), ("P", "m"), ("K", "ŋ")):
        r[ph] = ipa + SYL
        for tag, tone in (("H", HI), ("L", LO), ("M", MID)):
            r[ph + tag] = ipa + SYL + tone
    V = "aeiouẹọáàéèíìóòúùâêîôûǎěǐǒǔāēīōū"
    TONED = "áàéèíìóòúùâêîôûǎěǐǒǔāēīōūńǹḿ"            # precomposed tone-marked letters (NFC)
    M = "[" + YO_MARKS + "]"
    head = [
        ["ę", "ẹ"],                                                     # ogonek typed for underdot
        # tone-mark hygiene before any Vn analysis: identical repeated marks collapse to one; a second, different
        # mark on the same nucleus is dropped (the first mark wins; tools/flags.py reports it as conflicting)
        ["(" + M + ")\\1+", "\\1"],
        ["(" + M + ")" + M + "+", "\\1"],
        ["([" + TONED + "])" + M + "+", "\\1"],
    ]
    mid_on = [["^(.*[" + YO_MARKS + TONED + "].*)$", "\\1§"]]       # fully-marked regime: word has a tone mark
    core = [
        # written syllabic m keeps its labial place: ḿ m̀ m̄ -> m̩ + tone
        ["ḿ|m\u0301", "PH"], ["m\u0300", "PL"], ["m\u0304", "PM"],
        ["n(?=[" + V + "])", "N"],                                       # onset n before a vowel
        ["ń", "nH"], ["ǹ", "nL"], ["n\u0304", "nM"],
        ["n(?=[HLM])", "Q"],                                             # tone-marked n: syllabic
        ["(?<![" + V + YO_MARKS + "])n", "Q"],                           # n with no vowel before it: syllabic
    ]
    mid_fill = [["Q(?![HLM])(?=.*§)", "QM"],                            # unmarked syllabic n in a marked word
                ["([aeiouẹọ])(?!" + M + ")(?=.*§)", "\\1="]]          # unmarked vowel in a marked word: mid
    place = [["Q(?=[HLM]?[bfm])", "P"],                                  # homorganic place of n: labial
             ["Q(?=[HLM]?[kgp])", "K"]]                                  # velar / labial-velar
    pre = head + core + place                                            # default: unmarked tone = unspecified
    full = head + mid_on + core + mid_fill + place + [["§", ""]]         # corpus declared fully tone-marked
    write("yo", r, pre, {"fullymarked": full})


# --------------------------------------------------------------------------------------------------- Hausa (ha)
def hausa() -> None:
    cons = {"b": "b", "ɓ": "ɓ", "c": "t͡ʃ", "d": "d", "ɗ": "ɗ", "f": "ɸ", "g": "ɡ", "h": "h", "j": "d͡ʒ", "k": "k",
            "ƙ": "kʼ", "l": "l", "m": "m", "n": "n", "r": "ɽ", "s": "s", "sh": "ʃ", "t": "t", "ts": "t͡sʼ",
            "w": "w", "y": "j", "ƴ": "j̰", "z": "z", "'": "ʔ",
            # loan letters
            "p": "p", "v": "v", "x": "ks", "q": "k"}
    r = dict(cons)
    # labialised / palatalised velars (and fy) as unit consonants
    for c in ("k", "g", "ƙ"):
        r[c + "w"] = cons[c] + "ʷ"
        r[c + "y"] = cons[c] + "ʲ"
    r["fy"] = "ɸʲ"
    # written geminates
    for c in ("b", "ɓ", "c", "d", "ɗ", "f", "g", "h", "j", "k", "ƙ", "l", "m", "n", "r", "s", "t", "w", "y", "z"):
        r[c + c] = cons[c] + LONG
    r["shsh"] = "ʃː"; r["tts"] = "t͡sʼː"
    # nasal place assimilation before velars
    r["nk"] = "ŋk"; r["ng"] = "ŋɡ"; r["nƙ"] = "ŋkʼ"; r["nkw"] = "ŋkʷ"; r["ngw"] = "ŋɡʷ"; r["nƙw"] = "ŋkʼʷ"
    r["nky"] = "ŋkʲ"; r["ngy"] = "ŋɡʲ"; r["nƙy"] = "ŋkʼʲ"
    # vowels: quality only (length and tone unwritten). Pedagogical annotation, where a text writes it:
    # length = doubled vowel or macron; tone = grave low, circumflex falling, acute high. Both on one nucleus are
    # parsed together: àa / àà -> aː˩, áà -> aː˥˩, ā̀ -> aː˩. A plain vowel carries neither.
    T = {"": "", "\u0300": LO, "\u0302": HI + LO, "\u0301": HI}
    for v in "aeiou":
        for t, tone in T.items():
            r[NFC(v + t)] = v + tone
            r[NFC(v + "\u0304" + t)] = v + LONG + tone
            for t2, tone2 in T.items():
                both = "".join(c for i, c in enumerate(tone + tone2) if i == 0 or c != (tone + tone2)[i - 1])
                if len(both) > 2:                  # a contour beyond two levels is not Hausa: first mark wins
                    both = tone
                r[NFC(v + t) + NFC(v + t2)] = v + LONG + both
    pre = [["ʼ", "'"],                            # U+02BC folded like the other apostrophes
           ["^'(.*)'$", "\\1"],                  # a pair of quotation marks around the word is not lexical
           ["'$", ""],                            # a closing quote mark (no word-final glottal stop in the pack)
           ["'y", "ƴ"]]                           # lexical 'y / ’y / ‘y / ʼy = ƴ; other medial ' = ʔ
    write("ha", r, pre)


# --------------------------------------------------------------------------------------------------- Luganda (lg)
def luganda() -> None:
    cons = {"b": "b", "c": "c", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "ɟ", "k": "k", "l": "l", "m": "m",
            "n": "n", "p": "p", "r": "ɾ", "s": "s", "t": "t", "v": "v", "w": "w", "y": "j", "z": "z", "ŋ": "ŋ"}
    r = dict(cons)
    for c in "bcdfgjkmnpstvzŋ":
        r[c + c] = cons[c] + LONG
    r.update({
        "ny": "ɲ", "nny": "ɲː", "ng'": "ŋ", "nng'": "ŋː",   # word-initial ng'+V (letter ŋ vs elided nga) flagged
        # soft k/g: palatal before i / y
        "ki": "ci", "ky": "c", "kki": "cːi", "kky": "cː", "gi": "ɟi", "gy": "ɟ", "ggi": "ɟːi", "ggy": "ɟː",
        # prenasalised: homorganic nasal
        "mb": "mb", "mp": "mp", "mf": "mf", "mv": "mv", "nd": "nd", "nt": "nt", "ns": "ns", "nz": "nz",
        "nj": "ɲɟ", "nc": "ɲc", "nk": "ŋk", "ng": "ŋɡ", "nki": "ɲci", "nky": "ɲc", "ngi": "ɲɟi", "ngy": "ɲɟ",
        "x": "ks", "q": "k",
    })
    for k in [k for k in r if k.endswith("i")]:   # soft k/g before a long i (written or implicit ii)
        r[k + "i"] = r[k] + LONG
    for v in "aeiou":
        r[v] = v
        r[v + v] = v + LONG
    # implicit vowel length: before a prenasalised consonant, after consonant + glide; never before a geminate,
    # never word-final, never on a vowel already written double. Realised by doubling the vowel in the spelling.
    gem = "(?!(?:bb|cc|dd|ff|gg|jj|kk|mm|nn|pp|ss|tt|vv|zz|ŋŋ))"
    pre = []
    for v in "aeiou":
        pre.append([f"(?<!{v}){v}(?!{v})(?=m[bpfv]|n[dtszjck]|ng(?!'))", v + v])
        pre.append([f"(?<=[bcdfgjklmnprstvzŋ]w){v}(?!{v}){gem}(?=.)", v + v])
        pre.append([f"(?<=[bcdfgjklmprstvzŋ]y){v}(?!{v}){gem}(?=.)", v + v])
    write("lg", r, pre)


# --------------------------------------------------------------------------------------------------- Kinyarwanda (rw)
def kinyarwanda() -> None:
    cons = {"b": "β", "c": "t͡ʃ", "cy": "c", "d": "d", "f": "f", "g": "ɡ", "h": "h", "j": "ʒ", "jy": "ɟ", "k": "k",
            "l": "l", "m": "m", "n": "n", "ny": "ɲ", "p": "p", "pf": "p͡f", "r": "ɾ", "s": "s", "sh": "ʃ",
            "shy": "ç", "t": "t", "ts": "t͡s", "v": "v", "z": "z",
            # prenasalised (homorganic nasal; b is a stop after m)
            "mb": "mb", "mp": "mp", "mpf": "mp͡f", "mf": "mf", "mv": "mv", "nd": "nd", "nt": "nt", "nts": "nt͡s",
            "ns": "ns", "nz": "nz", "nk": "ŋk", "ng": "ŋɡ", "nc": "ɲt͡ʃ", "ncy": "ɲc", "nj": "ɲʒ", "njy": "ɲɟ",
            "nsh": "nʃ", "nshy": "nç"}
    r = dict(cons)
    r.update({"w": "w", "y": "j", "x": "ks", "q": "k"})
    # consonant + w: labialised unit; consonant + y: palatalised unit (letters cy jy shy ny are already palatal)
    for c, ipa in cons.items():
        r[c + "w"] = ipa + "ʷ"
        if not (c.endswith("y") or c in ("c", "j", "sh", "n", "nc", "nj", "nsh")):
            r[c + "y"] = ipa + "ʲ"
    for v in "aeiou":
        r[v] = v
        r[v + v] = v + LONG
    write("rw", r)


if __name__ == "__main__":
    zulu(); yoruba(); hausa(); luganda(); kinyarwanda()
    print("packs written to", ROOT)
