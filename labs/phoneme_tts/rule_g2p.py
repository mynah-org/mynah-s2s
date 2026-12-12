#!/usr/bin/env python3
"""A small rule G2P (longest match of spelling -> IPA rules, then symbol rewrites), and its agreement with the IPA a
model was trained on, so a rule table can replace the G2P used in training without retraining the model.

Rule tables are CSV `Orth,Phon` (the Epitran map format; Epitran is MIT: its maps can be a starting point, keep the
attribution) or our own. `rewrites` turn the table's symbols into the trained ones (g -> ɡ, tʃ -> t͡ʃ, ...).

    python labs/phoneme_tts/rule_g2p.py compare --map zul-Latn.csv --pairs DATA/zu --top 30 [--rewrites zu.json]

--pairs DIR reads DIR/train_aligned.jsonl (words as written) and DIR/train_ipa.jsonl (the same words in the trained
IPA), word by word; prints the word agreement and the most frequent (trained, ours) differences. CPU, text only.
"""

from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from collections import Counter
from pathlib import Path


def load_map(text: str) -> dict:
    """{spelling: IPA} from an `Orth,Phon` CSV (pure); the header line is skipped, later rows win."""
    rows = list(csv.reader(text.splitlines()))
    out = {}
    for r in rows[1:]:
        if len(r) >= 2 and r[0]:
            out[unicodedata.normalize("NFC", r[0])] = r[1]
    return out


APOS = "'’‘`"


def norm_word(word: str, pre: list | None = None) -> str:
    """The spelling the rules read: NFC, lower case, hyphens out, apostrophes as "'" (a table may read them, e.g. as
    a glottal stop; else they are dropped) (pure). `pre` is a language's [(compiled regex, replacement), ...] run on
    that spelling before a leading apostrophe is stripped (Hausa 'y -> ƴ; Yoruba onset n -> N, a table row)."""
    w = unicodedata.normalize("NFC", word).lower()
    w = "".join("'" if c in APOS else c for c in w if c != "-")
    for rx, b in pre or []:
        w = rx.sub(b, w)
    return w.lstrip("'")                    # an opening quote mark, not an apostrophe (word-final ' can be ʔ)


def load_pre(text: str) -> list:
    """A `<lang>.pre.json` ([[regex, replacement], ...]) as compiled pairs for norm_word (pure)."""
    import re
    return [(re.compile(a), b) for a, b in json.loads(text)]


def apply_rules(word: str, rules: dict, rewrites: list | None = None, pre: list | None = None) -> str:
    """Longest-match left-to-right rewrite of a word; a character no rule covers is kept (pure)."""
    w, out, i = norm_word(word, pre), [], 0
    longest = max((len(k) for k in rules), default=1)
    while i < len(w):
        for n in range(min(longest, len(w) - i), 0, -1):
            piece = w[i:i + n]
            if piece in rules:
                out.append(rules[piece]); i += n
                break
        else:                                  # no rule: a foreign letter with a diacritic reads as its base letter
            base = "".join(c for c in unicodedata.normalize("NFD", w[i]) if unicodedata.category(c) != "Mn")
            out.append(rules.get(base, base)); i += 1
    ipa = "".join(out).replace("'", "")
    for a, b in rewrites or []:
        ipa = ipa.replace(a, b)
    return unicodedata.normalize("NFC", ipa)


def word_pairs(aligned: list, ipa: list, stats: dict | None = None) -> list:
    """[(written word, trained IPA word)] from the aligned and IPA manifests, entries matched by audio path and words
    one to one (pure). An entry with no IPA row or whose word counts differ cannot be compared: it is counted in
    ``stats`` (entries, compared, missing_path, word_count_mismatch, words), never silently dropped from the record."""
    by = {r["path"]: r for r in ipa}
    st = stats if stats is not None else {}
    for k in ("entries", "compared", "missing_path", "word_count_mismatch", "words"):
        st.setdefault(k, 0)
    out = []
    for r in aligned:
        st["entries"] += 1
        q = by.get(r["path"])
        if q is None:
            st["missing_path"] += 1
            continue
        if len(q["words"]) != len(r["words"]):
            st["word_count_mismatch"] += 1
            continue
        st["compared"] += 1
        st["words"] += len(r["words"])
        out += [(a["word"], b["word"]) for a, b in zip(r["words"], q["words"])]
    return out


def backend_for_map(map_path, rewrites_json: str = ""):
    """The word G2P the comparison uses for a table file: the production RuleG2P over the table's folder (its
    ``<lang>.pre.json`` and ``<lang>.rewrites.json`` included), so compare / agreement read every word exactly as
    labelling and serving do. ``rewrites_json`` (legacy --rewrites: plain [from, to] replacements) adds those after."""
    import ipa_words as IW
    p = Path(map_path)
    be = IW.RuleG2P(p.stem.split(".")[0], tables=p.parent)
    if rewrites_json:
        extra = json.loads(Path(rewrites_json).read_text())
        base = be.phonemize

        def phonemize(words, separator=None, strip=True, keep_stress=False):     # the signature RuleG2P.phonemize has: callers pass keep_stress
            out = base(words, keep_stress=keep_stress)
            for a, b in extra:
                out = [x.replace(a, b) for x in out]
            return out
        be.phonemize = phonemize
    return be


def ours_of(words: list, be) -> list:
    """The production IPA of words (ipa_words.phonemize_words: rules, pre-rules, rewrites, cleaning) (pure given be)."""
    import ipa_words as IW
    return IW.phonemize_words(be, list(words))


COARSE = str.maketrans({"ɛ": "e", "ɔ": "o", "ä": "a", "ɡ": "g", "ɓ": "b", "ɗ": "d", "ʄ": "j", "ɠ": "g", "ŋ": "n",
                        "ɲ": "n", "ɾ": "r", "ɽ": "r", "β": "b", "ɟ": "j", "c": "k", "ʃ": "s", "ʒ": "z", "ɬ": "l",
                        "ɮ": "l", "ɦ": "h", "ɸ": "f", "ʔ": None, "ʼ": None, "ʰ": None, "ʱ": None, "ʲ": None,
                        "ʷ": None, "ː": None, "ˑ": None, "˥": None, "˦": None, "˧": None, "˨": None, "˩": None,
                        "͡": None, "ᵑ": None, "ᶢ": None, "ⁿ": None, "ᵐ": None, "ɹ": "r", "ɐ": "a", "ɑ": "a",
                        "ɪ": "i", "ʊ": "u", "ə": "e", "ʋ": "v", "ᵝ": None, "ᶲ": None, "ɣ": "g", "x": "h", "ð": "z"})


def coarse(ipa: str) -> str:
    """A broad form for cross-checking against another G2P with other conventions (pure): diacritics, tone, length,
    aspiration, ejective and tie marks dropped, close symbols merged, a k before a click dropped."""
    s = "".join(c for c in unicodedata.normalize("NFD", ipa) if unicodedata.category(c) != "Mn").translate(COARSE)
    for click in "ǀǁǃǂ":
        s = s.replace("k" + click, click).replace("n" + click, click).replace("g" + click, click)
    s = s.replace("y", "j").replace("dj", "j").replace("tsh", "ts").replace("sh", "s")
    for a, b in (("mb", "b"), ("mp", "p"), ("nd", "d"), ("nt", "t"), ("ng", "g"), ("nk", "k"), ("nj", "j"),
                 ("nz", "z"), ("ns", "s"), ("mv", "v"), ("mf", "f")):
        s = s.replace(a, b)                    # prenasalised stops: written with or without the nasal
    return "".join(c for i, c in enumerate(s) if i == 0 or c != s[i - 1])     # length / gemination as one


def agreement(pairs: list, rules: dict, rewrites: list | None = None, top: int = 20, broad: bool = False,
              pre: list | None = None, be=None) -> dict:
    """Word agreement of the rules with the trained IPA, and the most frequent differing (trained, ours) pairs
    (pure). Words are compared after stripping punctuation the trained IPA kept. ``be`` (backend_for_map / RuleG2P):
    read every word through the production path (pre-rules, regex rewrites, cleaning); else apply_rules with
    ``pre`` (the language's pre-rules, never omitted for a table that has them) and plain ``rewrites``."""
    strip = lambda s: "".join(c for c in s if unicodedata.category(c)[0] != "P")  # noqa: E731
    same, diff = 0, Counter()
    got = {}
    if be is not None:
        uniq = list(dict.fromkeys(w for w, _ in pairs))
        got = dict(zip(uniq, ours_of(uniq, be)))
    for w, ref in pairs:
        o = got[w] if be is not None else apply_rules(w, rules, rewrites, pre=pre)
        ours, ref = strip(o), strip(unicodedata.normalize("NFC", ref))
        if broad:
            ours, ref = coarse(ours), coarse(ref)
        if ours == ref:
            same += 1
        else:
            diff[(ref, ours)] += 1
    return {"words": len(pairs), "same": same, "agreement": round(same / max(1, len(pairs)), 4),
            "top": diff.most_common(top)}


def main() -> None:  # pragma: no cover - files
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["compare"])
    ap.add_argument("--map", required=True); ap.add_argument("--pairs", default="")
    ap.add_argument("--pairs-json", default="", help="[[word, reference IPA, count], ...] instead of --pairs")
    ap.add_argument("--pairs-tsv", default="", help="a WikiPron-style TSV (word, IPA with spaces between phones)")
    ap.add_argument("--rewrites", default="", help="JSON [[from, to], ...] applied after the rules")
    ap.add_argument("--top", type=int, default=30); ap.add_argument("--max-entries", type=int, default=3000)
    ap.add_argument("--broad", action="store_true", help="compare broad forms (another G2P's conventions)")
    a = ap.parse_args()
    rules = load_map(Path(a.map).read_text(encoding="utf-8"))
    be = backend_for_map(a.map, a.rewrites)          # the production path, pre-rules and rewrites included
    if a.pairs_tsv:
        d = Path(a.pairs_tsv)
        pairs = [(r[0], r[1].replace(" ", "")) for r in (x.split("\t") for x in d.read_text(encoding="utf-8").splitlines())
                 if len(r) >= 2 and " " not in r[0].strip()]
    elif a.pairs_json:
        d = Path(a.pairs_json)
        pairs = [(w, r) for w, r, n in json.loads(d.read_text(encoding="utf-8")) for _ in range(int(n))]
    else:
        d = Path(a.pairs)
        read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()[:a.max_entries] if x.strip()]  # noqa: E731
        st: dict = {}
        pairs = word_pairs(read(d / "train_aligned.jsonl"), read(d / "train_ipa.jsonl"), st)
        print("PAIRS", d.name, st, flush=True)       # entries not compared are reported, not dropped silently
    r = agreement(pairs, rules, top=a.top, broad=a.broad, be=be)
    print("AGREEMENT", d.name, r["agreement"], "words", r["words"], flush=True)
    for (ref, ours), n in r["top"]:
        print(f"DIFF {n:6d}  trained {ref!r:28} ours {ours!r}", flush=True)


if __name__ == "__main__":
    main()
