"""Learned letter-to-sound rules (pure): a regular toy spelling is learned exactly, stress included."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from hybrid.tts.phonemes.context_g2p import ContextG2P, evaluate, fit, phones, stress_index  # noqa: E402
from hybrid.tts.phonemes.frontend import ChainFallback, LexiconG2P  # noqa: E402

M = {"a": "a", "e": "e", "i": "i", "o": "o", "u": "u", "l": "l", "m": "m", "n": "n", "p": "p", "r": "r", "s": "s",
     "t": "t", "v": "v", "z": "ts"}


def toy_ipa(w):
    """An Italian-like spelling: c / g soft before e, i, hard with h; gn = ɲ; stress on the last but one vowel."""
    out, i = [], 0
    while i < len(w):
        c, n = w[i], w[i + 1] if i + 1 < len(w) else ""
        if c == "c":
            out.append("tʃ" if n in "ei" else "k"); i += 2 if n == "h" else 1; continue
        if c == "g":
            if n == "n":
                out.append("ɲ"); i += 2; continue
            out.append("dʒ" if n in "ei" else "ɡ"); i += 2 if n == "h" else 1; continue
        out.append(M[c]); i += 1
    s = "".join(out)
    vs = [k for k, ch in enumerate(s) if ch in "aeiou"]
    k = vs[-2] if len(vs) > 1 else vs[0]
    return s[:k] + "ˈ" + s[k:]


def toy_table(n=4000, seed=1):
    r = random.Random(seed)
    syl = "ca ce ci co ga ge gi gno chi ghe ta to ri la me na pe so vu za".split()
    t = {}
    while len(t) < n:
        w = "".join(r.choice(syl) for _ in range(r.randint(2, 4)))
        t[w] = toy_ipa(w)
    return t


def test_phones_and_stress_index():
    assert phones("ˈtʃiaɲo") == ["ˈ", "t", "ʃ", "i", "a", "ɲ", "o"]
    assert phones("t͡ʃaː") == ["t͡ʃ", "aː"]
    assert stress_index(phones("kaˈzetta")) == 1 and stress_index(phones("ˈkasa")) == 1
    assert stress_index(phones("tʃitˈta")) == 0


def test_a_regular_spelling_is_learned_exactly():
    ev = evaluate(toy_table(), held=0.05)
    assert ev["word_acc"] == 1.0 and ev["per"] == 0.0, ev


def test_rules_read_unseen_words_and_chain_after_the_table():
    t = toy_table()
    g = ContextG2P(fit(list(t.items())))
    assert g.word("cighegnoca") == toy_ipa("cighegnoca")
    lex = LexiconG2P({"ciao": "tʃˈao"}, fallback=ChainFallback([g]))
    assert lex.phonemize(["ciao", "gnocchiche"[:0] + "chigeta"]) == ["tʃˈao", toy_ipa("chigeta")]


def test_a_table_without_stress_gets_no_stress():
    t = {w: toy_ipa(w).replace("ˈ", "") for w in toy_table()}
    ev = evaluate(t, held=0.05)
    assert ev["word_acc"] == 1.0, ev


def test_words_with_combining_vowel_signs_are_used_for_training():
    from hybrid.tts.phonemes.context_g2p import usable
    assert usable("नमस्ते", "nəməsteː") and usable("किताब", "kɪtaːb") and not usable("abc1", "x")


def test_secondary_stress_is_learned_where_the_table_marks_it():
    def sec(ipa):                                       # espeak-ng's Swahili habit: secondary stress on the first vowel
        v = [k for k, ch in enumerate(ipa) if ch in "aeiou"]
        return ipa[:v[0]] + "ˌ" + ipa[v[0]:] if ipa.count("ˈ") and len(v) >= 4 else ipa
    t = {w: sec(toy_ipa(w)) for w in toy_table()}
    ev = evaluate(t, held=0.05)
    assert ev["word_acc"] >= 0.98, ev
