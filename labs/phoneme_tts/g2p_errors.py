"""Where learned letter-to-sound rules go wrong for one language: held-out words read wrong, stress apart.

    python labs/phoneme_tts/g2p_errors.py --lexicon DIR --lang sw [--n 40] [--limit 0]

Prints the held-out words whose phones are wrong and, separately, those whose phones are right but whose stress is
not, with the table's stress position and the predicted one (counted from the end among the vowels), and counts how
often the table puts the stress mark before a consonant, marks secondary stress or more than one primary stress.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main() -> None:
    from hybrid.tts.phonemes.context_g2p import (STRESS, ContextG2P, _is_vowel, fit, phones, stress_index,
                                                  usable)
    from hybrid.tts.phonemes.frontend import read_lexicon
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    table = read_lexicon(Path(a.lexicon) / f"{a.lang}.tsv")
    items = [(w, p) for w, p in table.items() if usable(w, p)]
    random.Random(0).shuffle(items)
    if a.limit:
        items = items[:a.limit]
    k = max(1, int(len(items) * 0.02))
    test, tr = items[:k], items[k:]
    g = ContextG2P(fit(tr))
    stats = Counter()
    for w, p in items[:20000]:
        ps = phones(p)
        stats["words"] += 1
        stats["primary>1"] += int(sum(1 for x in ps if x == "ˈ") > 1)
        stats["secondary"] += int("ˌ" in ps)
        stats["no_stress"] += int("ˈ" not in ps)
        for i, x in enumerate(ps[:-1]):
            if x == "ˈ":
                stats["mark_before_consonant" if not _is_vowel(ps[i + 1]) else "mark_before_vowel"] += 1
    print("TABLE", dict(stats), flush=True)
    strip = lambda s: "".join(c for c in s if c not in STRESS)  # noqa: E731
    seg, st = [], []
    for w, p in test:
        h = g.word(w)
        if strip(h) != strip(p):
            seg.append((w, p, h))
        elif h != p:
            st.append((w, p, h, stress_index(phones(p)), stress_index(phones(h))))
    print("HELD", len(test), "phones_wrong", len(seg), "stress_only_wrong", len(st), flush=True)
    for w, p, h in seg[:a.n]:
        print("SEG", w, p, h, flush=True)
    for w, p, h, ki, kh in st[:a.n]:
        print("STRESS", w, p, h, "want", ki, "got", kh, flush=True)


if __name__ == "__main__":
    main()
