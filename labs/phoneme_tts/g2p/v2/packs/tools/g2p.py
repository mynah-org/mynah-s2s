"""Load a pack and transcribe words with the clean-room engine (pure python).

    python3 g2p.py LANG [--variant fullymarked] WORD ...

A variant selects `<lang>.pre.<variant>.json` instead of `<lang>.pre.json` (Yoruba: `fullymarked` for a corpus
declared fully tone-marked, where an unmarked nucleus is mid; the default leaves it unspecified).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
# In the repository (integrated 2026-12-04): the tables are flat in g2p/v2/ (what ipa_words.RuleG2P reads), a variant
# pre-rule file stays in packs/<lang>/, and the engine is labs/phoneme_tts/rule_g2p.py.
V2 = Path(__file__).resolve().parents[2]
ROOT = V2 / "packs"
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import rule_g2p  # noqa: E402

def load(lang: str, variant: str | None = None):
    d = V2
    rules = rule_g2p.load_map((d / f"{lang}.csv").read_text(encoding="utf-8"))
    rw = d / f"{lang}.rewrites.json"
    pre = (ROOT / lang / f"{lang}.pre.{variant}.json") if variant else d / f"{lang}.pre.json"
    if variant and not pre.exists():
        raise FileNotFoundError(pre)
    return (rules, json.loads(rw.read_text()) if rw.exists() else None,
            rule_g2p.load_pre(pre.read_text(encoding="utf-8")) if pre.exists() else None)

def g2p(lang: str, word: str, variant: str | None = None, _cache={}) -> str:
    key = (lang, variant)
    if key not in _cache:
        _cache[key] = load(lang, variant)
    rules, rw, pre = _cache[key]
    return rule_g2p.apply_rules(word, rules, rw, pre)

if __name__ == "__main__":
    args = sys.argv[2:]
    var = None
    if args[:1] == ["--variant"]:
        var, args = args[1], args[2:]
    for w in args:
        print(w, g2p(sys.argv[1], w, var))
