#!/usr/bin/env python3
"""IPA of words from the espeak-ng program (a separate process: no phonemizer, nothing of espeak-ng linked or copied
here), in the form the phoneme models were trained on (ipa_words.clean: stress dropped, tie bars), and its agreement
with that training IPA, so phonemizer can be dropped without changing the model's input.

    python labs/phoneme_tts/espeak_ipa.py compare --lang it --pairs DATA/it [--max-entries 3000] [--top 20]

Words are sent one per line, so espeak-ng reads each as its own clause, as phonemizer did word by word.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ipa_words import ESPEAK, clean  # noqa: E402

FLAGS = re.compile(r"\([a-z-]+\)")          # espeak-ng language-switch marks, "(en)hˈaʊs(it)"


def parse(out: str, n: int) -> list | None:
    """espeak-ng --ipa output (one line per input line) -> n raw IPA strings, or None if the lines do not match
    (pure)."""
    lines = [x.strip() for x in out.splitlines() if x.strip() != ""]
    return lines if len(lines) == n else None


def to_trained(raw: str, keep_stress: bool = False, flags: str = "keep") -> str:
    """Raw espeak-ng IPA of one word -> the trained form (pure). flags "keep" leaves language-switch marks as
    phonemizer's default did; "drop" removes them."""
    if flags == "drop":
        raw = FLAGS.sub("", raw)
    return clean(raw.replace("_", ""), keep_stress)


class EspeakIPA:  # pragma: no cover - runs espeak-ng
    def __init__(self, lang: str, binary: str = ""):
        self.voice = ESPEAK.get(lang, lang)
        self.bin = binary or shutil.which("espeak-ng") or "espeak-ng"

    def version(self) -> str:
        return subprocess.run([self.bin, "--version"], capture_output=True, text=True).stdout.strip()

    def raw(self, words: list) -> list:
        if not words:
            return []
        cmd = [self.bin, "-q", "--ipa", "-v", self.voice]
        got = parse(subprocess.run(cmd, input="\n".join(words) + "\n", capture_output=True, text=True).stdout,
                    len(words))
        if got is None:       # a word that espeak splits or drops: one call per word
            got = [subprocess.run(cmd + [w], capture_output=True, text=True).stdout.strip() for w in words]
        return got

    def words(self, words: list, keep_stress: bool = False) -> list:
        return [to_trained(x, keep_stress) for x in self.raw(words)]


def main() -> None:  # pragma: no cover - files, espeak-ng
    import json
    from collections import Counter
    from rule_g2p import word_pairs
    from ipa_words import words_of
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["compare"])
    ap.add_argument("--lang", required=True); ap.add_argument("--pairs", required=True)
    ap.add_argument("--max-entries", type=int, default=3000); ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    d = Path(a.pairs)
    read = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()[:a.max_entries] if x.strip()]  # noqa: E731
    pairs = word_pairs(read(d / "train_aligned.jsonl"), read(d / "train_ipa.jsonl"))
    e = EspeakIPA(a.lang)
    print("ESPEAK", e.version(), flush=True)
    uniq = sorted({w for w, _ in pairs})
    words = [words_of(w)[0] if words_of(w) else w for w in uniq]
    ours = dict(zip(uniq, e.words(words)))
    same, diff = 0, Counter()
    for w, ref in pairs:
        if ours[w] == ref:
            same += 1
        else:
            diff[(ref, ours[w])] += 1
    print("AGREEMENT", a.lang, round(same / max(1, len(pairs)), 4), "words", len(pairs), flush=True)
    for (ref, o), n in diff.most_common(a.top):
        print(f"DIFF {n:6d}  trained {ref!r:28} ours {o!r}", flush=True)


if __name__ == "__main__":
    main()
