#!/usr/bin/env python3
"""Pack checks (pure python): v2 parse of every emitted segment, feature collisions, corpus coverage.

    python3 packs/tools/checks.py [lang ...]
"""
from __future__ import annotations

import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g2p import ROOT, g2p, load  # noqa: E402

sys.path.insert(0, str(ROOT / "engine"))
import rule_g2p  # noqa: E402
import upb_phonetics as up  # noqa: E402

CFG = up.SegmenterConfig(feature_version=2)
LANGS = ["zu", "yo", "ha", "lg", "rw"]


def fallthrough(word: str, rules: dict, pre) -> list[str]:
    """Characters of the normalised word that no rule consumed (mirrors apply_rules)."""
    w, i, miss = rule_g2p.norm_word(word, pre), 0, []
    longest = max(len(k) for k in rules)
    while i < len(w):
        for n in range(min(longest, len(w) - i), 0, -1):
            if w[i:i + n] in rules:
                i += n
                break
        else:
            if w[i] != "'":
                miss.append(w[i])
            i += 1
    return miss


def segments(ipa: str) -> list[str]:
    return [t.text for t in up.segment_utterance(ipa, CFG)] if ipa.strip() else []


def check(lang: str, variant: str | None = None) -> dict:
    from flags import flags
    rules, _, pre = load(lang, variant)
    seg_count: Counter = Counter()
    bad: dict = {}
    for phon in rules.values():                          # every rule output on its own
        for s in segments(phon):
            seg_count[s] += 0
    miss: Counter = Counter(); flagged: Counter = Counter(); punct_diff = []
    toks = 0
    for line in (ROOT / "corpus_words" / f"words_{lang}.tsv").read_text(encoding="utf-8").splitlines():
        w, n = line.split("\t")
        n = int(n); toks += n
        for c in fallthrough(w, rules, pre):
            miss[c] += n
        ipa = g2p(lang, w, variant)
        for s in segments(ipa):
            seg_count[s] += n
        for f in flags(lang, w):
            flagged[f] += n
        for p in ("!", "?", ".", ",", "”"):                     # reading must not depend on punctuation
            if g2p(lang, w + p, variant) != ipa:
                punct_diff.append(w + p)
    for s in seg_count:
        p = up._parse_segment(s, 2)
        if p.unknown or not p.bases:
            bad[s] = p.unknown
    vec = defaultdict(list)
    for s in seg_count:
        if s in bad:
            continue
        vec[tuple(up.segment_feature_vector(s, version=2))].append(s)
    coll = [v for v in vec.values() if len(v) > 1]
    return {"inventory": seg_count, "unknown": bad, "collisions": coll, "miss": miss, "tokens": toks,
            "flagged": flagged, "punct_diff": punct_diff}


def main(langs: list[str]) -> None:
    for lang in langs:
      for variant in ([None, "fullymarked"] if lang == "yo" else [None]):
        r = check(lang, variant)
        if variant:
            lang = f"{lang}[{variant}]"
        inv = r["inventory"]
        native = sorted(s for s in inv)
        print(f"== {lang}: {len(native)} segments")
        print("  inventory:", " ".join(native))
        print("  unknown under v2:", r["unknown"] or "none")
        print("  collisions:", r["collisions"] or "none")
        print("  flagged tokens:", dict(r["flagged"]) or "none")
        print("  punctuation-dependent readings:", r["punct_diff"][:10] or "none")
        tot = sum(r["miss"].values())
        print(f"  fall-through chars: {tot} char-tokens / {r['tokens']} word tokens:",
              " ".join(f"{unicodedata.name(c, hex(ord(c)))}({c})={n}" for c, n in r["miss"].most_common()))


if __name__ == "__main__":
    main(sys.argv[1:] or LANGS)
