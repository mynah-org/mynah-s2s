"""Letter-to-sound rules learned from a language's own word table: the G2P for the words the table lacks.

A word table (``lexicon/<lang>.tsv``, the training G2P's IPA for ~300k words) holds the language's spelling rules
implicitly. ``train`` aligns every word's letters with its phones (hard EM: a letter gives 0..3 phones) and counts,
for each letter in its context (up to 3 letters on each side), which phones it gave. ``ContextG2P`` reads a new word
letter by letter, taking the answer of the most specific context it has seen. Pure Python, no G2P program at serving
time; the rules file is ``rules/<lang>.json`` next to the table (``hybrid/tts/phonemes/frontend.py`` uses it for the
words the table lacks, before spelling them). ``evaluate`` measures it on words held out of training.
"""

from __future__ import annotations

import json
import math
import random
import unicodedata
from collections import Counter, defaultdict

# contexts (letters left, letters right), from the least to the most specific; a prediction takes the most specific
# context seen in training
CHAIN = ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3))
MAX_PHONES = 3
STRESS = "ˈˌ"
_JOIN_AFTER = set("ːˑʰʲʷˠˤʼ̃˞ʱ")                       # modifiers that belong to the phone before them
TIE = "͡"


def phones(ipa: str) -> list:
    """IPA of one word -> phone tokens: a base letter with its combining marks / length / aspiration, tie bars joining
    two letters (t͡ʃ), stress marks as tokens of their own (pure)."""
    out = []
    for ch in unicodedata.normalize("NFD", ipa):
        if ch.isspace():
            continue
        if out and (unicodedata.combining(ch) or ch in _JOIN_AFTER or out[-1].endswith(TIE)) and out[-1] not in STRESS:
            out[-1] += ch
        elif ch == TIE and out:
            out[-1] += ch
        else:
            out.append(ch)
    return [unicodedata.normalize("NFC", p) for p in out]


def letters(word: str) -> list:
    """A word -> its letters, lower case, each with its combining marks (Devanagari vowel signs, accents) (pure)."""
    out = []
    for ch in unicodedata.normalize("NFC", word.lower()):
        if out and unicodedata.category(ch).startswith("M"):   # vowel signs / virama / nukta of their letter
            out[-1] += ch
        else:
            out.append(ch)
    return out


def _align(ls: list, ps: list, logp) -> list | None:
    """Viterbi split of the phones ps among the letters ls (each 0..MAX_PHONES) -> [chunk per letter] or None."""
    n, m = len(ls), len(ps)
    neg = -1e18
    dp = [[neg] * (m + 1) for _ in range(n + 1)]
    bk = [[0] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n):
        row, nxt, bnx = dp[i], dp[i + 1], bk[i + 1]
        for j in range(m + 1):
            s = row[j]
            if s <= neg:
                continue
            for k in range(0, min(MAX_PHONES, m - j) + 1):
                v = s + logp(ls[i], "".join(ps[j:j + k]) if k else "", k)
                if v > nxt[j + k]:
                    nxt[j + k] = v
                    bnx[j + k] = k
    if dp[n][m] <= neg:
        return None
    out, j = [], m
    for i in range(n, 0, -1):
        k = bk[i][j]
        out.append("".join(ps[j - k:j]))
        j -= k
    return out[::-1]


def align_all(pairs: list, iters: int = 4) -> list:
    """[(letters, phones)] -> [(letters, chunks)] by hard EM over P(chunk | letter) (pure)."""
    counts: dict = defaultdict(Counter)
    prior = {0: math.log(0.15), 1: math.log(0.7), 2: math.log(0.13), 3: math.log(0.02)}

    def logp0(letter, chunk, k):
        return prior[k]

    def make_logp():
        tot = {l: sum(c.values()) for l, c in counts.items()}

        def logp(letter, chunk, k):
            c = counts.get(letter)
            if not c:
                return prior[k] - 5.0
            return math.log((c.get(chunk, 0) + 0.01) / (tot[letter] + 1.0)) + 0.2 * prior[k]
        return logp

    logp = logp0
    out = []
    for _ in range(iters):
        new: dict = defaultdict(Counter)
        out = []
        for ls, ps in pairs:
            a = _align(ls, ps, logp)
            if a is None:
                continue
            out.append((ls, a))
            for l, c in zip(ls, a):
                new[l][c] += 1
        counts = new
        logp = make_logp()
    return out


VOWELS = set("aeiouyɑɐɒæɛɜəɘɵɤɔʌʊʉɪʏøœɯɨɶɚɝ")


def _is_vowel(p: str) -> bool:
    return bool(p) and unicodedata.normalize("NFD", p)[0] in VOWELS


def unstressed(ps: list) -> list:
    return [p for p in ps if p not in STRESS]


def stress_index(ps: list):
    """The stressed vowel, counted from the end among the vowels (0 = last), from stress-marked phones; None if no
    primary stress (pure)."""
    k = None
    vow = 0
    for n, p in enumerate(ps):
        if p == "ˈ":
            k = vow                                       # the next vowel is stressed
        elif _is_vowel(p):
            vow += 1
    if k is None:
        return None
    return vow - 1 - k if vow > k else None


def train_stress(items: list) -> dict:
    """[(letters, stress-marked phones)] -> {word ending (1..4 letters, "" = any): stressed vowel from the end}."""
    c: dict = defaultdict(Counter)
    marked = 0
    for ls, ps in items:
        k = stress_index(ps)
        if k is None:
            continue
        marked += 1
        for n in range(0, 5):
            c["".join(ls[-n:]) if n else ""][k] += 1
    if marked < 0.5 * max(1, len(items)):
        return None                                       # a table without word stress (rule G2P): none placed
    best = {k: v.most_common(1)[0][0] for k, v in c.items()}
    keep = {"": best.get("", 1)}
    for k, v in best.items():                             # only the endings that change the answer
        if k and v != best.get(k[1:], keep[""]):
            keep[k] = v
    return keep


def train_secondary(items: list) -> dict:
    """[(letters, stress-marked phones)] -> {vowel count: vowel (from the start) with secondary stress}, kept only
    for the vowel counts where most table words have one (espeak-ng's Swahili: the first syllable) (pure)."""
    c: dict = defaultdict(Counter)
    for _, ps in items:
        vow, k = 0, None
        for p in ps:
            if p == "ˌ" and k is None:
                k = vow
            elif _is_vowel(p):
                vow += 1
        c[vow][k] += 1
    out = {}
    for n, cnt in c.items():
        best, num = cnt.most_common(1)[0]
        if best is not None and num > 0.5 * sum(cnt.values()):
            out[str(n)] = best
    return out


def _place_secondary(ps: list, sec: dict) -> list:
    vow = [i for i, p in enumerate(ps) if _is_vowel(p)]
    k = sec.get(str(len(vow)))
    if k is None or k >= len(vow) or (vow[k] > 0 and ps[vow[k] - 1] in STRESS):
        return ps
    i = vow[k]
    return ps[:i] + ["ˌ"] + ps[i:]


def _place_stress(ps: list, stress: dict, ls: list) -> list:
    k = stress.get("", 1)
    for n in range(4, 0, -1):
        e = "".join(ls[-n:])
        if e in stress:
            k = stress[e]
            break
    vow = [i for i, p in enumerate(ps) if _is_vowel(p)]
    if not vow:
        return ps
    i = vow[max(0, len(vow) - 1 - k)]
    return ps[:i] + ["ˈ"] + ps[i:]


def _ctx(ls: list, i: int, left: int, right: int) -> str:
    pad = ["#"] * 3 + ls + ["#"] * 3
    j = i + 3
    return "".join(pad[j - left:j]) + "|" + pad[j] + "|" + "".join(pad[j + 1:j + 1 + right])


def train(aligned: list, min_count: int = 1) -> dict:
    """Aligned words -> {"ctx": {context: phones}} keeping a context only where its answer differs from the less
    specific one (pure)."""
    tables = [defaultdict(Counter) for _ in CHAIN]
    for ls, chunks in aligned:
        for i, c in enumerate(chunks):
            for t, (a, b) in zip(tables, CHAIN):
                t[_ctx(ls, i, a, b)][c] += 1
    keep = {}
    best = [{k: c.most_common(1)[0][0] for k, c in t.items() if sum(c.values()) >= (1 if n == 0 else min_count)}
            for n, t in enumerate(tables)]
    for n, (a, b) in enumerate(CHAIN):
        for k, v in best[n].items():
            if n == 0:
                keep[k] = v
                continue
            parent = _parent_answer(k, n, best)
            if parent != v:
                keep[k] = v
    return {"chain": [list(x) for x in CHAIN], "ctx": keep}


def fit(pairs: list, iters: int = 4) -> dict:
    """[(word, ipa)] -> a rules file: letter contexts over stress-free phones, and the stress endings (pure)."""
    lp = [(letters(w), phones(p)) for w, p in pairs]
    model = train(align_all([(ls, unstressed(ps)) for ls, ps in lp], iters))
    model["stress"] = train_stress(lp)
    if model["stress"] is not None:
        model["secondary"] = train_secondary(lp)
    return model


def _parent_answer(key: str, n: int, best: list):
    left, mid, right = key.split("|")
    for m in range(n - 1, -1, -1):
        a, b = CHAIN[m]
        k = (left[-a:] if a else "") + "|" + mid + "|" + right[:b]
        if k in best[m]:
            return best[m][k]
    return None


class ContextG2P:
    """Word -> IPA from a trained rules file (the most specific context seen for each letter) (pure)."""

    def __init__(self, model: dict, keep_stress: bool = True):
        self.ctx = model["ctx"]
        self.stress = model.get("stress")
        self.secondary = model.get("secondary") or {}
        self.chain = [tuple(x) for x in model.get("chain", CHAIN)]
        self.keep_stress = keep_stress

    @classmethod
    def load(cls, path, keep_stress: bool = True):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f), keep_stress)

    def word(self, w: str) -> str:
        ls = letters(w)
        out = []
        for i in range(len(ls)):
            got = None
            for a, b in reversed(self.chain):
                got = self.ctx.get(_ctx(ls, i, a, b))
                if got is not None:
                    break
            out.append(got or "")
        ps = phones("".join(out))
        if self.keep_stress and self.stress:
            ps = _place_stress(ps, self.stress, ls)
            if self.secondary:
                ps = _place_secondary(ps, self.secondary)
        return "".join(ps)

    def phonemize(self, words: list) -> list:
        return [self.word(w) if any(c.isalpha() for c in w) else "" for w in words]


def usable(word: str, ipa: str) -> bool:
    """A table entry fit for training: one alphabetic word, one IPA word (pure)."""
    letters_only = all(c.isalpha() or unicodedata.category(c).startswith("M") for c in word)
    return bool(word) and letters_only and " " not in ipa.strip() and len(word) <= 30


def evaluate(table: dict, held: float = 0.02, seed: int = 0, iters: int = 4, limit: int = 0) -> dict:
    """Train on the table minus ``held`` of its words, read the held-out words -> word accuracy and phone error rate
    (stress ignored and counted) (pure)."""
    items = [(w, p) for w, p in table.items() if usable(w, p)]
    random.Random(seed).shuffle(items)
    if limit:
        items = items[:limit]
    k = max(1, int(len(items) * held))
    test, tr = items[:k], items[k:]
    model = fit(tr, iters)
    g = ContextG2P(model)
    ok = ok_ns = 0
    edits = total = 0
    for w, p in test:
        h = g.word(w)
        ok += int(h == p)
        strip = lambda s: "".join(c for c in s if c not in STRESS)  # noqa: E731
        ok_ns += int(strip(h) == strip(p))
        a, b = phones(strip(p)), phones(strip(h))
        edits += _lev(a, b)
        total += len(a)
    return {"words": len(items), "test": len(test), "word_acc": round(ok / len(test), 4),
            "word_acc_no_stress": round(ok_ns / len(test), 4), "per": round(edits / max(1, total), 4),
            "contexts": len(model["ctx"])}


def _lev(a: list, b: list) -> int:
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]
