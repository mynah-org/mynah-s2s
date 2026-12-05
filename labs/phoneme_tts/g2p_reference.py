#!/usr/bin/env python3
"""Reference word pairs for writing a rule table: the words of a language's FLEURS transcripts (train + dev + test,
text only) with a reference G2P's IPA (africa-g2p or espeak-ng, through ipa_words.py, in the trained form), as
[[word, IPA, count], ...] for `rule_g2p.py compare --pairs-json`. Network (FLEURS .tsv files only), CPU.

    python labs/phoneme_tts/g2p_reference.py --fleurs xh_za --lang xh --g2p africa-g2p --out xh_pairs.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def words_counted(texts: list) -> Counter:
    """Word counts over sentences, words as ipa_words.words_of gives them, lower case (pure)."""
    from ipa_words import words_of
    c = Counter()
    for t in texts:
        c.update(w.lower() for w in words_of(t))
    return c


def main() -> None:  # pragma: no cover - network, G2P
    from huggingface_hub import hf_hub_download
    from ipa_words import backend, phonemize_words
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleurs", required=True); ap.add_argument("--lang", required=True)
    ap.add_argument("--g2p", default="espeak", choices=["espeak"]); ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    texts = []
    for split in ("train", "dev", "test"):
        tsv = hf_hub_download("google/fleurs", f"data/{a.fleurs}/{split}.tsv", repo_type="dataset", cache_dir=a.cache)
        texts += [r[2] for r in csv.reader(open(tsv, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)
                  if len(r) > 2]
    c = words_counted(texts)
    words = sorted(c)
    ipa = phonemize_words(backend(a.lang, a.g2p), words)
    out = [[w, p, c[w]] for w, p in sorted(zip(words, ipa), key=lambda x: -c[x[0]]) if p]
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False))
    print("REFERENCE", a.lang, a.g2p, "words", len(out), "of", len(words), flush=True)


if __name__ == "__main__":
    main()
