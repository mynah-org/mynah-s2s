"""Numbers as words from CLDR rule-based number format (RBNF) rules: a small pure-Python interpreter.

The rules are Unicode CLDR's spellout rule sets (``common/rbnf/<lang>.xml``, the data ICU formats numbers with),
converted to ``hybrid/text/data/numbers/<lang>.json`` by ``hybrid/scripts/build_numbers.py``; languages CLDR has no
spellout rules for get rule files of ours in the same format. Plural forms inside a rule (``$(cardinal,one{..}..)$``)
use CLDR's plural rules (``plurals`` / ``ordinals`` in the same file). The result is checked against ICU's own output
(``hybrid/tests/data/rbnf_golden``).

  spell(n, lang)              cardinal words ("21" -> "ventuno", "einundzwanzig", "ishirini na moja")
  spell(n, lang, "ordinal")   ordinal words where the language has ordinal rules
  spell(n, lang, "year")      a year as spoken ("1999" -> "nineteen ninety-nine")
  rule_sets(lang)             the public rule sets of a language

Syntax handled (ICU NFRule): ``←←`` / ``→→`` / ``→→→`` / ``=%set=`` / ``←%set←`` / ``→%%set→`` / ``=#,##0=``,
``[optional]`` text, ``$(cardinal|ordinal,...)$`` plurals, ``-x`` / ``x.x`` / ``0.x`` rules, rollback on even multiples,
radix. Soft hyphens of the CLDR data are dropped from the output. Stdlib only.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "numbers"
KIND = {
    "cardinal": ("spellout-cardinal", "spellout-cardinal-masculine", "spellout-numbering"),
    "numbering": ("spellout-numbering", "spellout-cardinal", "spellout-cardinal-masculine"),
    "feminine": ("spellout-cardinal-feminine", "spellout-cardinal", "spellout-numbering"),
    "neuter": ("spellout-cardinal-neuter", "spellout-cardinal", "spellout-numbering"),
    "native": ("spellout-cardinal-native-attributive", "spellout-cardinal-native", "spellout-numbering"),
    "year": ("spellout-numbering-year", "spellout-numbering", "spellout-cardinal"),
    "ordinal": ("spellout-ordinal", "spellout-ordinal-masculine"),
    "ordinal-feminine": ("spellout-ordinal-feminine", "spellout-ordinal"),
    "ordinal-neuter": ("spellout-ordinal-neuter", "spellout-ordinal"),
}
_SOFT = "­"


# ---------------------------------------------------------------------------------------------------------------
# CLDR plural rules (integers only: v = f = t = 0)
def _plural_ok(cond: str, n: int) -> bool:
    if not cond.strip():
        return True
    ops = {"n": n, "i": n, "v": 0, "w": 0, "f": 0, "t": 0, "e": 0, "c": 0}
    for alt in cond.split(" or "):
        if all(_rel(r.strip(), ops) for r in alt.split(" and ")):
            return True
    return False


def _rel(rel: str, ops: dict) -> bool:
    m = re.fullmatch(r"([nivwftec])\s*(?:%\s*(\d+))?\s*(!=|=)\s*(.+)", rel)
    if not m:
        raise ValueError(f"plural rule {rel!r}")
    x = ops[m.group(1)]
    if m.group(2):
        x %= int(m.group(2))
    hit = False
    for part in m.group(4).split(","):
        a, _, b = part.strip().partition("..")
        hit |= (int(a) <= x <= int(b)) if b else x == int(a)
    return hit if m.group(3) == "=" else not hit


def plural(n: int, rules: dict) -> str:
    """{category: condition} (CLDR order, 'other' last) -> the category of the integer n."""
    for cat, cond in rules.items():
        if cat != "other" and _plural_ok(cond, abs(n)):
            return cat
    return "other"


# ---------------------------------------------------------------------------------------------------------------
class Rule:
    __slots__ = ("base", "radix", "divisor", "kind", "body")

    def __init__(self, value: str, body: str, radix: int = 10):
        self.kind, self.radix, self.body = "normal", radix, body
        if value in ("-x", "x.x", "0.x", "x.0", "Inf", "NaN"):
            self.kind, self.base, self.divisor = value, 0, 1
            return
        self.base = int(value)
        if self.base > 0:
            exp = int(math.log(self.base) / math.log(radix))
            if radix ** (exp + 1) <= self.base:
                exp += 1
            while exp > 0 and radix ** exp > self.base:
                exp -= 1
            self.divisor = radix ** exp
        else:
            self.divisor = 1

    def has_modulus(self) -> bool:
        return "→" in self.body

    def rollback(self, n: int) -> bool:
        """ICU: a rule with a modulus substitution, for an even multiple of its divisor that its base value is not,
        gives way to the rule before it."""
        return self.has_modulus() and n % self.divisor == 0 and self.base % self.divisor != 0


class Spellout:
    def __init__(self, data: dict):
        self.sets = {name: [Rule(v, b, int(r[0]) if r else 10) for v, b, *r in rules]
                     for name, rules in data["rulesets"].items()}
        self.public = [k for k in data["rulesets"] if not k.startswith("%")]
        self.plurals = data.get("plurals", {})
        self.ordinals = data.get("ordinals", {})

    # rule choice ------------------------------------------------------------------------------------------------
    def _rule(self, rs: str, n: int) -> tuple:
        rules = self.sets[rs]
        if n < 0:
            for i, r in enumerate(rules):
                if r.kind == "-x":
                    return i, r
            for i, r in enumerate(rules):                 # ICU: no negative rule -> the first normal rule
                if r.kind == "normal":
                    return i, r
            raise ValueError(f"{rs}: no rule for negative numbers")
        best = None
        for i, r in enumerate(rules):
            if r.kind == "normal" and r.base <= n:
                best = i
        if best is None:
            raise ValueError(f"{rs}: no rule for {n}")
        if best > 0 and rules[best].rollback(n) and rules[best - 1].kind == "normal":
            best -= 1
        return best, rules[best]

    def format(self, n: int, rs: str) -> str:
        rs = rs.lstrip("%")
        rs = rs if rs in self.sets else "%" + rs if "%" + rs in self.sets else rs
        i, r = self._rule(rs, n)
        return self._apply(rs, i, r, n).replace(_SOFT, "")

    # rule body --------------------------------------------------------------------------------------------------
    def _apply(self, rs: str, i: int, r: Rule, n: int) -> str:
        body = r.body
        if body.startswith("'"):
            body = body[1:]
        if r.kind == "-x":
            return self._subst(body, rs, i, r, -n, neg=True)
        return self._subst(body, rs, i, r, n)

    def _subst(self, body: str, rs: str, i: int, r: Rule, n: int, neg: bool = False) -> str:
        div = r.divisor
        out, k = [], 0
        while k < len(body):
            c = body[k]
            if c == "[":
                end = body.index("]", k)
                inner = body[k + 1:end]
                omit = (n % div == 0) if "→" in inner else (n // div == 0 if "←" in inner else n % div == 0)
                if not omit:
                    out.append(self._subst(inner, rs, i, r, n, neg))
                k = end + 1
                continue
            if c == "$" and body.startswith("$(", k):
                end = body.index(")$", k)
                out.append(self._plural_text(body[k + 2:end], n // div if div > 1 else n))
                k = end + 2
                continue
            if c in "←→=":
                j = k + 1
                triple = c == "→" and body.startswith("→→→", k)
                if triple:
                    j = k + 3
                    out.append(self._format_prev(rs, i, n % div))
                    k = j
                    continue
                end = body.index(c, j)
                ref = body[j:end]
                k = end + 1
                if c == "←":
                    val = n // div
                elif c == "→":
                    val = n if neg else n % div
                else:
                    val = n
                if ref.startswith("#") or ref.startswith("0"):
                    out.append(str(val))
                elif ref:
                    out.append(self.format(val, ref.lstrip("%")) if ref.lstrip("%") in self.sets
                               else self.format(val, ref))
                else:
                    if c == "=":
                        raise ValueError(f"{rs}: '==' would recurse")
                    out.append(self.format(val, rs))
                continue
            out.append(c)
            k += 1
        return "".join(out)

    def _format_prev(self, rs: str, i: int, n: int) -> str:
        """→→→: the remainder with the rule before this one, bypassing rule search (ICU)."""
        if i == 0:
            raise ValueError(f"{rs}: →→→ in the first rule")
        return self._apply(rs, i - 1, self.sets[rs][i - 1], n)

    def _plural_text(self, spec: str, q: int) -> str:
        kind, _, forms = spec.partition(",")
        table = self.ordinals if kind.strip() == "ordinal" else self.plurals
        opts = dict(re.findall(r"(\w+)\{([^}]*)\}", forms))
        cat = plural(q, table) if table else "other"
        return opts.get(cat, opts.get("other", ""))


@lru_cache(maxsize=None)
def _load(lang: str) -> Spellout | None:
    p = DATA / f"{lang}.json"
    if not p.is_file():
        return None
    return Spellout(json.loads(p.read_text(encoding="utf-8")))


def languages() -> list:
    return sorted(p.stem for p in DATA.glob("*.json"))


def rule_sets(lang: str) -> list:
    s = _load(lang)
    return list(s.public) if s else []


def has(lang: str, kind: str = "cardinal") -> bool:
    s = _load(lang)
    return bool(s) and any(k in s.sets for k in KIND[kind])


def spell(n: int, lang: str, kind: str = "cardinal") -> str:
    """n in words in ``lang`` (KIND: cardinal / numbering / feminine / year / ordinal / ordinal-feminine)."""
    s = _load(lang)
    if s is None:
        raise KeyError(f"no number rules for {lang!r}")
    for name in KIND[kind]:
        if name in s.sets:
            return re.sub(r"\s{2,}", " ", s.format(int(n), name)).strip()
    raise KeyError(f"{lang}: no {kind} rule set")


def spell_with(n: int, lang: str, rule_set: str) -> str:
    s = _load(lang)
    if s is None:
        raise KeyError(f"no number rules for {lang!r}")
    return s.format(int(n), rule_set)
