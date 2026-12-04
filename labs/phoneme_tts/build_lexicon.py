#!/usr/bin/env python3
"""Text corpora -> a word -> IPA table per language, made with the training-time conversion (ipa_words.py), so the
served model reads exactly the IPA it was trained on without any G2P program at serving time.

    PHONEMIZER_ESPEAK_LIBRARY=/path/libespeak-ng.so.1 \
    python labs/phoneme_tts/build_lexicon.py --lang it --keep-stress --text a.jsonl b.txt --numbers 10000 \
        --out lexicon/it.tsv

Training phonemized each word on its own (ipa_words.phonemize_words), so a table of words gives the same IPA as the
G2P for every word it holds. Inputs: .jsonl (fields transcript_orig / transcript / text / sentence, the first one
present) or plain text (one sentence per line). ``--numbers N`` adds 0..N (the engine leaves digits to the G2P),
and the capital letters A..Z are always added (spelled codes).
Output: UTF-8 TSV ``word<TAB>ipa``, sorted, one line per distinct word as spelled (the reader also tries lower case);
words the G2P cannot read are left out and counted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FIELDS = ("transcript_orig", "transcript", "text", "sentence")


def sentences(path: Path):
    """The sentences of one corpus file (pure: reads the file)."""
    with open(path, encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                for k in FIELDS:
                    if isinstance(e.get(k), str) and e[k].strip():
                        yield e[k]
                        break
        else:
            for line in f:
                if line.strip():
                    yield line.strip()


def vocabulary(texts, words_of, numbers: int = 0, min_count: int = 1) -> list:
    """Distinct words of the sentences (and 0..numbers), most frequent first (pure)."""
    from collections import Counter
    c: Counter = Counter()
    for t in texts:
        c.update(words_of(t))
    for n in range(numbers + 1):
        c[str(n)] += min_count
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":           # spelled letters (codes, postcodes): their names
        c[ch] += min_count
    return [w for w, k in c.most_common() if k >= min_count]


def write_table(path: Path, rows: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for w in sorted(rows):
            f.write(f"{w}\t{rows[w]}\n")


def main() -> None:  # pragma: no cover - espeak
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--g2p", default="espeak", choices=["espeak", "africa-g2p", "rules"])
    ap.add_argument("--g2p-tables", default="v1", choices=["v1", "v2"],
                    help="rule-table version of --g2p rules; also the word split serving uses with it")
    ap.add_argument("--keep-stress", action="store_true")
    ap.add_argument("--text", nargs="+", required=True)
    ap.add_argument("--numbers", type=int, default=10000)
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--max-words", type=int, default=0, help="keep the N most frequent (0 = all)")
    ap.add_argument("--batch", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ipa_words as I
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: pick a new --out")
    texts = (s for p in a.text for s in sentences(Path(p)))
    words = vocabulary(texts, lambda t: I.words_of(t, a.lang, a.g2p_tables), a.numbers, a.min_count)
    if a.max_words:
        words = words[:a.max_words]
    be = I.backend(a.lang, a.g2p, a.g2p_tables)
    rows, missing = {}, 0
    for i in range(0, len(words), a.batch):
        part = words[i:i + a.batch]
        for w, p in zip(part, I.phonemize_words(be, part, a.keep_stress)):
            if p:
                rows[w] = p
            else:
                missing += 1
    write_table(out, rows)
    print("LEXICON", a.lang, "words", len(rows), "unreadable", missing, "out", out, flush=True)


if __name__ == "__main__":
    main()
