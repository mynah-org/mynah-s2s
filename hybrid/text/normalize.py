"""Deterministic spoken-form text normaliser for TTS input, every engine language. No dependencies (stdlib only).

`normalize(text, lang)` rewrites what a TTS cannot be trusted to read into words in the session language:

  phone numbers     "+39 333 123 4567"   -> digits one by one per group ("più tre nove, tre tre tre, ...")
  times             "10:30", "9.05 pm", "alle 9.30", "10pm"  -> "dieci e trenta" / "zehn Uhr dreißig" / ...
  dates             "14/11", "14/11/2026", "2026-11-14", "14 novembre 2026", "22 Nov", "22. November", "1er mai"
  prices            "49,90 €", "€49.90", "$5", "12 EUR", "KSh 500", "₦2,000", "R150"  -> amount + currency name
  percentages       "15%", "2,5 %"
  units             "5 kg", "20°C", "3,5 km", "100 km/h"  (CLDR unit names with the plural form of the amount)
  ordinals          "3°", "2ª", "1er", "2e", "3rd", "21st"
  codes             "XYZ123", "A1B2", "AB-1234", "10121", "0039"  -> letters spaced + digits one by one
  decimals          "3,5" / "3.5" with the locale's separators; "1.234" / "1 234" / "1,234,567" thousands
  negatives         "-42" -> "meno quarantadue" / "minus zweiundvierzig"
  integers          "42" -> words, any size (CLDR rules up to 10^18)
  symbols           e-mail addresses, web addresses, "&", "@", "+", emoji (dropped)

Number words: Italian / French / English keep this module's hand-tuned functions; every other language uses the
CLDR rule-based number format (``hybrid.text.rbnf``, checked against ICU) and the CLDR locale data
(``hybrid/text/data/locale``: month names, currency names, unit patterns, separators), with the spoken patterns of
``hybrid.text.locales``. After every pass no digit is left: a digit no rule took is read one by one.

`split_safe(text)` tells how much of a growing text can be committed without cutting a number, time, code or price
in two (a progressive talker must commit only up to that point).
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from . import rbnf
from . import lexis
from .locales import CURRENCY_CODES, CURRENCY_SIGNS, SPEC, spec

__all__ = ["normalize", "number_words", "ordinal_words", "split_safe", "LANGS", "languages"]
HAND = ("it", "fr", "en")
_LOCALE_DIR = Path(__file__).resolve().parent / "data" / "locale"


@lru_cache(maxsize=None)
def locale(lang: str) -> dict:
    p = _LOCALE_DIR / f"{lang}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def languages() -> tuple:
    """The languages this normaliser speaks: it / fr / en, and every language with number rules (CLDR or ours); the
    ones without a hand-written spoken spec use locales.spec's generic patterns."""
    return HAND + tuple(sorted(lang for lang in rbnf.languages() if rbnf.has(lang, "numbering") and lang not in HAND))


LANGS = languages()


@lru_cache(maxsize=1)
def _borrow_table() -> dict:
    p = Path(__file__).resolve().parent / "data" / "borrow.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"alias": {}, "borrow": {}}


def resolve(lang: str):
    """The language whose words this language's numbers are said in, and how: (lang, "own") for a language with
    number rules (an ISO 639-3 code is read as its CLDR code: "swa" -> "sw"), (donor, "borrowed") for one without,
    said in the official language of its likely region ("wo" -> "fr", "om" -> "am"); None for an unknown code."""
    t = _borrow_table()
    c = t["alias"].get(lang, lang)
    if c in LANGS:
        return c, "own"
    b = t["borrow"].get(c)
    if b and b.get("from") in LANGS:
        return b["from"], "borrowed"
    return None


def covered() -> set:
    """Every code the normaliser accepts: its own languages, the borrowed ones and their ISO 639-3 aliases."""
    t = _borrow_table()
    return set(LANGS) | {k for k in t["borrow"] if resolve(k)} | {k for k in t["alias"] if resolve(k)}


# ---------------------------------------------------------------------------------------------------------------
# cardinals
_EN_U = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_EN_T = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_IT_U = "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici " \
        "sedici diciassette diciotto diciannove".split()
_IT_T = "_ _ venti trenta quaranta cinquanta sessanta settanta ottanta novanta".split()
_FR_U = "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept " \
        "dix-huit dix-neuf".split()
_FR_T = "_ _ vingt trente quarante cinquante soixante".split()


def _en(n: int) -> str:
    if n < 20:
        return _EN_U[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _EN_T[t] + ("-" + _EN_U[u] if u else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return _EN_U[h] + " hundred" + (" " + _en(r) if r else "")
    for div, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= div:
            q, r = divmod(n, div)
            return _en(q) + " " + name + (" " + _en(r) if r else "")
    raise ValueError(n)


def _it(n: int) -> str:
    if n < 20:
        return _IT_U[n]
    if n < 100:
        t, u = divmod(n, 10)
        tens = _IT_T[t]
        if u in (1, 8):
            tens = tens[:-1]                        # ventuno, ventotto
        return tens + ("tré" if u == 3 else _IT_U[u] if u else "")
    if n < 1000:
        h, r = divmod(n, 100)
        head = "cento" if h == 1 else _IT_U[h] + "cento"
        if r and r // 10 == 8:                      # centottanta, trecentottanta
            head = head[:-1]
        return head + (_it(r) if r else "")
    if n < 1_000_000:
        q, r = divmod(n, 1000)
        head = "mille" if q == 1 else _it(q) + "mila"
        return head + (_it(r) if r else "")
    for div, one, many in ((10 ** 9, "un miliardo", "miliardi"), (10 ** 6, "un milione", "milioni")):
        if n >= div:
            q, r = divmod(n, div)
            head = one if q == 1 else _it(q) + " " + many
            return head + (" " + _it(r) if r else "")
    raise ValueError(n)


def _fr_below_100(n: int) -> str:
    if n < 20:
        return _FR_U[n]
    t, u = divmod(n, 10)
    if t in (7, 9):                                 # soixante-dix, quatre-vingt-dix
        base = "soixante" if t == 7 else "quatre-vingt"
        r = 10 + u
        if t == 7 and u == 1:
            return "soixante et onze"
        return base + "-" + _FR_U[r]
    if t == 8:
        return "quatre-vingts" if u == 0 else "quatre-vingt-" + _FR_U[u]
    tens = _FR_T[t]
    if u == 0:
        return tens
    if u == 1:
        return tens + " et un"
    return tens + "-" + _FR_U[u]


def _fr(n: int) -> str:
    if n < 100:
        return _fr_below_100(n)
    if n < 1000:
        h, r = divmod(n, 100)
        head = "cent" if h == 1 else _FR_U[h] + " cent" + ("s" if r == 0 else "")
        return head + (" " + _fr_below_100(r) if r else "")
    if n < 1_000_000:
        q, r = divmod(n, 1000)
        w = _fr(q)
        if w.endswith(("cents", "vingts")):
            w = w[:-1]                              # deux cent mille, quatre-vingt mille
        head = "mille" if q == 1 else w + " mille"
        return head + (" " + _fr(r) if r else "")
    for div, name in ((10 ** 9, "milliard"), (10 ** 6, "million")):
        if n >= div:
            q, r = divmod(n, div)
            head = ("un " + name) if q == 1 else _fr(q) + " " + name + "s"
            return head + (" " + _fr(r) if r else "")
    raise ValueError(n)


_CARD = {"en": _en, "it": _it, "fr": _fr}


def _hand_number_words(n: int, lang: str) -> str:
    if n < 0:
        return {"en": "minus ", "it": "meno ", "fr": "moins "}[lang] + _CARD[lang](-n)
    return _CARD[lang](n)


def _hand_digits(s: str, lang: str) -> str:
    return " ".join(_CARD[lang](int(c)) for c in s if c.isdigit())


# ---------------------------------------------------------------------------------------------------------------
# ordinals
_EN_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
           "twelve": "twelfth"}
_IT_ORD = ["", "primo", "secondo", "terzo", "quarto", "quinto", "sesto", "settimo", "ottavo", "nono", "decimo"]


def _hand_ordinal_words(n: int, lang: str, fem: bool = False) -> str:
    if lang == "en":
        w = _en(n)
        head, _, last = w.rpartition("-") if "-" in w.split(" ")[-1] else w.rpartition(" ")
        sep = "-" if "-" in w.split(" ")[-1] else " "
        if last in _EN_ORD:
            last = _EN_ORD[last]
        elif last.endswith("y"):
            last = last[:-1] + "ieth"
        else:
            last = last + "th"
        return (head + sep + last) if head else last
    if lang == "it":
        if n <= 10:
            w = _IT_ORD[n]
        else:
            c = _it(n)
            if c.endswith("tré"):
                w = c[:-1] + "eesimo"               # ventitreesimo
            elif c.endswith("sei"):
                w = c + "esimo"                     # ventiseiesimo
            else:
                w = c[:-1] + "esimo"                # undicesimo, ventesimo, centesimo
        return w[:-1] + "a" if fem else w
    if lang == "fr":
        if n == 1:
            return "première" if fem else "premier"
        c = _fr(n)
        if c.endswith("cinq"):
            return c + "uième"
        if c.endswith("neuf"):
            return c[:-1] + "vième"
        if c.endswith("e"):
            return c[:-1] + "ième"
        if c.endswith("s") and (c.endswith("vingts") or c.endswith("cents")):
            return c[:-1] + "ième"
        return c + "ième"
    raise ValueError(lang)


# ---------------------------------------------------------------------------------------------------------------
# decimals / amounts
def _hand_decimal_words(ip: int, dp: str, lang: str) -> str:
    w = _hand_number_words(ip, lang)
    if not dp:
        return w
    point = {"en": "point", "it": "virgola", "fr": "virgule"}[lang]
    if lang == "en" or dp.startswith("0") or len(dp) > 2:
        tail = _hand_digits(dp, lang)
    else:
        tail = _hand_number_words(int(dp), lang)
    return f"{w} {point} {tail}"


_CUR = {"€": "eur", "eur": "eur", "euro": "eur", "euros": "eur", "$": "usd", "usd": "usd", "£": "gbp", "gbp": "gbp"}
_CUR_NAMES = {
    "it": {"eur": ("euro", "euro", "centesimo", "centesimi"), "usd": ("dollaro", "dollari", "centesimo", "centesimi"),
           "gbp": ("sterlina", "sterline", "penny", "pence")},
    "fr": {"eur": ("euro", "euros", "centime", "centimes"), "usd": ("dollar", "dollars", "cent", "cents"),
           "gbp": ("livre", "livres", "penny", "pence")},
    "en": {"eur": ("euro", "euros", "cent", "cents"), "usd": ("dollar", "dollars", "cent", "cents"),
           "gbp": ("pound", "pounds", "penny", "pence")},
}


def _hand_money(num: str, cur: str, lang: str):
    p = _parse_number(num, lang)
    if p is None:
        return None
    ip, dp = p
    one, many, c1, cn = _CUR_NAMES[lang][_CUR[cur.lower()]]
    unit = one if ip == 1 else many
    if lang == "it" and ip == 1:
        head = "un " + unit
    elif lang == "fr" and ip == 1:
        head = "un " + unit
    elif lang == "en" and ip == 1:
        head = "one " + unit
    else:
        head = _hand_number_words(ip, lang) + " " + unit
    if not dp or int(dp) == 0:
        return head
    cents = int((dp + "0")[:2])
    if lang == "it":
        return f"{head} e {_hand_number_words(cents, lang)}"          # "quarantanove euro e novanta"
    if lang == "fr":
        return f"{head} {_hand_number_words(cents, lang)}"            # "quarante-neuf euros quatre-vingt-dix"
    return f"{head} and {_hand_number_words(cents, lang)} {c1 if cents == 1 else cn}"


# ---------------------------------------------------------------------------------------------------------------
# times and dates
_MONTHS = {
    "it": "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre".split(),
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "en": "January February March April May June July August September October November December".split(),
}


def _hand_time(h: int, m: int, lang: str, ampm: str = "") -> str | None:
    if h > 24 or m > 59:
        return None
    if lang == "it":
        hw = "mezzanotte" if h in (0, 24) else ("una" if h == 1 else _hand_number_words(h, lang))
        return hw if m == 0 else f"{hw} e {_hand_number_words(m, lang)}"
    if lang == "fr":
        hw = "minuit" if h in (0, 24) else ("midi" if h == 12 and not ampm else
                                            ("une heure" if h == 1 else _hand_number_words(h, lang) + " heures"))
        return hw if m == 0 else f"{hw} {_hand_number_words(m, lang)}"
    suffix = {"a": " a m", "p": " p m"}.get(ampm[:1].lower(), "") if ampm else ""
    hw = _hand_number_words((h % 12 or 12) if ampm else h, lang)
    if m == 0:
        return f"{hw}{suffix}" if ampm else f"{hw} o'clock"
    mw = ("oh " + _hand_number_words(m, lang)) if m < 10 else _hand_number_words(m, lang)
    return f"{hw} {mw}{suffix}"


def _hand_year(y: int, lang: str) -> str:
    if lang == "en" and 1100 <= y <= 2099 and not (2000 <= y <= 2009):
        hi, lo = divmod(y, 100)
        if lo == 0:
            return _en(hi) + " hundred"
        return _en(hi) + " " + (("oh " + _en(lo)) if lo < 10 else _en(lo))
    return _hand_number_words(y, lang)


def _hand_date(d: int, mo: int, y: int | None, lang: str) -> str | None:
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return None
    month = _MONTHS[lang][mo - 1]
    if lang == "it":
        dw = "primo" if d == 1 else _hand_number_words(d, lang)
        s = f"{dw} {month}"
    elif lang == "fr":
        dw = "premier" if d == 1 else _hand_number_words(d, lang)
        s = f"{dw} {month}"
    else:
        s = f"{month} {_hand_ordinal_words(d, lang)}"
    if y is not None:
        s += (", " if lang == "en" else " ") + _hand_year(y, lang)
    return s




# ---------------------------------------------------------------------------------------------------------------
# every language: words from CLDR (rbnf + locale data) and the spoken patterns of locales.SPEC
def _spell(n: int, lang: str, kind: str = "numbering") -> str:
    try:
        return rbnf.spell(n, lang, kind)
    except KeyError:
        return rbnf.spell(n, lang, "numbering")


def number_words(n: int, lang: str) -> str:
    """n in words in `lang` (negative numbers with the language's minus word)."""
    if lang not in LANGS and resolve(lang):
        lang = resolve(lang)[0]
    if lang in HAND:
        return _hand_number_words(n, lang)
    if n < 0:
        return f"{spec(lang)['minus']} {number_words(-n, lang)}"
    w = _spell(n, lang)
    for a, b in spec(lang).get("fixes", ()):
        w = re.sub(a, b, w)
    return w


def ordinal_words(n: int, lang: str, fem: bool = False) -> str:
    if lang in HAND:
        return _hand_ordinal_words(n, lang, fem)
    return _spell(n, lang, "ordinal-feminine" if fem else "ordinal")


def _digits(s: str, lang: str) -> str:
    return " ".join(number_words(int(c), lang) for c in s if c.isdigit())


def _plural(n: int, lang: str) -> str:
    s = rbnf._load(lang)
    return rbnf.plural(n, s.plurals) if s is not None and s.plurals else "other"


def _dec_sep(lang: str) -> str:
    if lang in HAND:
        return "." if lang == "en" else ","
    return locale(lang).get("symbols", {}).get("decimal", ".")


def _parse_number(s: str, lang: str):
    """'1.234,5' / '1 234,5' / '1,234.5' / '1,234,567' -> (int part, decimal digits str or '') or None. A last group
    that is not 3 digits long is a decimal whatever the locale; several groups are thousands whatever the locale."""
    s = s.replace(" ", " ").replace(" ", " ")
    ds = _dec_sep(lang)
    ts = "," if ds == "." else "."
    seps = re.findall(r"[.,]", s)
    m = re.search(r"[.,](\d+)$", s)
    if m and len(m.group(1)) != 3 and s[m.start()] == ts:
        ds, ts = ts, ds                  # "49,90" in English text, "3.5" in Italian text: a decimal, not thousands
    elif len(seps) >= 2 and len(set(seps)) == 1 and seps[0] == ds:
        ds, ts = ts, ds                  # "1,234,567" in Italian text, "1.234.567" in English text: thousands
    if ds in s:
        ip, _, dp = s.rpartition(ds)
    else:
        ip, dp = s, ""
    ip = ip.replace(ts, "").replace(" ", "").replace("'", "")
    if not ip.isdigit() or (dp and not dp.isdigit()):
        return None
    return int(ip), dp


def _decimal_words(ip: int, dp: str, lang: str) -> str:
    if lang in HAND:
        return _hand_decimal_words(ip, dp, lang)
    w = number_words(ip, lang)
    if not dp:
        return w
    tail = _digits(dp, lang) if dp.startswith("0") or len(dp) > 2 else number_words(int(dp), lang)
    return f"{w} {spec(lang)['point']} {tail}"


def _currency_name(code: str, n: int, lang: str) -> str:
    said = spec(lang).get("currency", {}).get(code)
    if said:
        return said
    c = locale(lang).get("currencies", {}).get(code) or locale("en").get("currencies", {}).get(code) or {}
    forms = c.get("count", {})
    return forms.get(_plural(n, lang)) or forms.get("other") or c.get("name") or code


def _money(num: str, code: str, lang: str):
    p = _parse_number(num, lang)
    if p is None:
        return None
    ip, dp = p
    if dp and len(dp) == 3:                                # "5,000" before / after a currency: never 5 point 000
        ip, dp = ip * 1000 + int(dp), ""
        num = str(ip)
    if lang in HAND and code in ("EUR", "USD", "GBP"):
        return _hand_money(num, code.lower(), lang)
    name = _currency_name(code, ip, lang)
    if lang in HAND:
        head = f"{_hand_number_words(ip, lang)} {name}"
        cents = int((dp + "0")[:2]) if dp else 0
        return head + (f" {_hand_number_words(cents, lang)}" if cents else "")
    sp = spec(lang)
    amount = number_words(ip, lang)
    head = f"{name} {amount}" if sp.get("cur_first") else f"{amount} {name}"
    cents = int((dp + "0")[:2]) if dp else 0
    if not cents:
        return head
    return f"{head} {sp['and_']} {number_words(cents, lang)}" if sp.get("cur_first") else \
        f"{head} {number_words(cents, lang)}"


def _unit(num: str, unit: str, lang: str):
    p = _parse_number(num, lang)
    if p is None:
        return None
    ip, dp = p
    words = _decimal_words(ip, dp, lang)
    sp = spec(lang)
    pats = locale(lang).get("units", {}).get(unit)
    if not pats and unit in sp.get("units", {}):
        pats = {"other": sp["units"][unit]}
    if not pats and unit == "%" and sp.get("percent"):
        pats = {"other": sp["percent"]}
    if not pats:                                           # no unit name in this language: CLDR's English one
        pats = locale("en").get("units", {}).get(unit)
    if not pats:
        return None
    form = sp.get("unit_form") or ("other" if dp else _plural(ip, lang))
    pat = pats.get(form) or pats.get("other") or next(iter(pats.values()))
    return pat.replace("{0}", words).replace(" ", " ")


def _time(h: int, m: int, lang: str, ampm: str = "") -> str | None:
    if h > 24 or m > 59:
        return None
    if lang in HAND:
        return _hand_time(h, m, lang, ampm)
    a = (ampm or "")[:1].lower()
    if a == "p" and h < 12:
        h += 12
    elif a == "a" and h == 12:
        h = 0
    t = spec(lang)["time"]
    if t.get("offset"):
        h = ((h - t["offset"]) % 12) or 12
    hw = _spell(h, lang, t.get("hour_kind", "numbering"))
    if m == 30 and t.get("half"):
        return t["half"].format(h=hw)
    if m == 15 and t.get("quarter"):
        return t["quarter"].format(h=hw)
    units = locale(lang).get("units", {})

    def amount(n, u, words):
        pats = units.get(u)
        if not pats:
            return words
        return (pats.get(_plural(n, lang)) or pats.get("other") or "{0}").replace("{0}", words).replace(" ", " ")
    vals = dict(h=hw, m=number_words(m, lang), H=amount(h, "h", hw), M=amount(m, "min", number_words(m, lang)))
    return (t["h0"] if m == 0 else t["hm"]).format(**vals)


def _month_name(mo: int, lang: str) -> str:
    months = locale(lang).get("months") or []
    name = months[mo - 1] if len(months) == 12 and months[mo - 1] else str(mo)
    return re.sub(r"\d+", lambda x: number_words(int(x.group(0)), lang), name)     # "11月" -> "十一月"


def _year(y: int, lang: str) -> str:
    return _hand_year(y, lang) if lang in HAND else _spell(y, lang, spec(lang).get("year_kind", "year"))


def _date(d: int, mo: int, y: int | None, lang: str) -> str | None:
    if not (1 <= d <= 31 and 1 <= mo <= 12):
        return None
    if lang in HAND:
        return _hand_date(d, mo, y, lang)
    sp = spec(lang)
    pat = sp["date"]
    if y is None:
        pat = re.sub(r"\s*(?:de\s+)?\{y\}[^{}]*$", "", pat)              # "... {y} года" -> "..."
        pat = re.sub(r"^\{y\}[^{}]*?(?=\{)", "", pat).strip()             # "{y}年{month}..." -> "{month}..."
    return pat.format(d=_spell(d, lang, sp.get("day", "numbering")), month=_month_name(mo, lang),
                      y=_year(y, lang) if y is not None else "").strip()


def _months(lang: str) -> list:
    """(regex alternative, month number) of the month names and abbreviations a text may use."""
    if lang in HAND:
        names = [(m, i + 1) for i, m in enumerate(_MONTHS[lang])]
    else:
        names = [(m, i + 1) for i, m in enumerate(locale(lang).get("months") or []) if m and not re.search(r"\d", m)]
    names += [(m.rstrip("."), i + 1) for i, m in enumerate(locale(lang).get("months_abbr") or [])
              if m and len(m.rstrip(".")) >= 3 and not re.search(r"\d", m)]
    return sorted(set(names), key=lambda x: -len(x[0]))


def _words(lang: str) -> dict:
    if lang in HAND:
        return {"it": dict(plus="più", at="chiocciola", dot="punto", and_="e", minus="meno"),
                "fr": dict(plus="plus", at="arobase", dot="point", and_="et", minus="moins"),
                "en": dict(plus="plus", at="at", dot="dot", and_="and", minus="minus")}[lang]
    return spec(lang)


_TIME_WORDS = {"it": "alle ore dalle le entro", "fr": "à vers dès", "en": "at by from"}
_ORD_DOT = ("de", "cs", "pl", "et", "tr", "sk", "sl", "hr", "da", "no", "fi", "hu")
_UNIT_ALIAS = {"км": "km", "кг": "kg", "м": "m", "г": "g", "л": "l", "мин": "min", "ч": "h", "см": "cm", "мм": "mm",
               "км/ч": "km/h", "°С": "°C", "° C": "°C", "mq": "m²", "m2": "m²", "m3": "m³", "cm2": "cm²",
               "м²": "m²", "м³": "m³"}


def _pattern_words(lang: str) -> list:
    """The fixed first words of the spoken time / date patterns ("saa", "tarehe", "ƙarfe", "ngo")."""
    sp = spec(lang)
    pats = [sp.get("date", "")] + [v for k, v in sp.get("time", {}).items() if isinstance(v, str) and "{" in v]
    out = set()
    for p in pats:
        head = p.split(" ", 1)[0] if p else ""
        if head and "{" not in head:
            out.add(head)
    return sorted(out, key=len, reverse=True)


def _dedupe(t: str, lang: str) -> str:
    """A pattern word the text already had before the number: "saa saa nne" -> "saa nne", "ngo-ngo" -> "ngo",
    "n'elekere elekere" -> "n'elekere", "nge-ngentsimbi" -> "ngentsimbi"."""
    for w in _pattern_words(lang):
        e = re.escape(w)
        t = re.sub(rf"(?i)((?<!\w)|n')({e})[\s-]+{e}(?!\w)", r"\1\2", t)
        t = re.sub(rf"(?i)(?<!\w)(\w+)-\s?({e})(?!\w)",
                   lambda m: m.group(2) if w.lower().startswith(m.group(1).lower()) else m.group(0), t)
    return t


# ---------------------------------------------------------------------------------------------------------------
# the rewrite passes
_NUM = r"\d{1,3}(?:[.,'   ]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?"
_UNITS = ["km/h", "km²", "m²", "cm²", "m³", "km", "kg", "mm", "cm", "ml", "°C", "GB", "MB", "min", "m", "g", "l", "h"]
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_URL = re.compile(r"\b(?:https?://)?(?:www\.)?[a-zA-Z][\w-]*(?:\.[\w-]+)*\.(?:com|org|net|edu|gov|io|ai|eu|it|fr|de|es"
                  r"|pt|nl|ch|uk|us|ke|ng|za|tz|ug|rw|et|gh|co|info|app|shop)\b(?:/[\w\-./?=&%]*)?")


_RESPELL: dict = {}                                   # lang (or "*") -> {written: spoken}


def set_respell(table: dict) -> None:
    """Pronunciation overrides, applied before every other pass: {lang or "*": {written: spoken}} (brand and product
    names, a tenant's own words). ``load_respell`` reads them from a TSV (lang <TAB> written <TAB> spoken)."""
    _RESPELL.clear()
    for lang, words in (table or {}).items():
        _RESPELL[lang] = dict(words)


def load_respell(path) -> dict:
    table: dict = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        lang, written, spoken = (line.split("\t") + ["", ""])[:3]
        if written and spoken:
            table.setdefault(lang.strip() or "*", {})[written.strip()] = spoken.strip()
    set_respell(table)
    return table


def _respell(t: str, lang: str) -> str:
    words = {**_RESPELL.get("*", {}), **_RESPELL.get(lang, {})}
    for wr in sorted(words, key=len, reverse=True):
        flags = re.I if wr == wr.lower() else 0
        t = re.sub(rf"(?<!\w){re.escape(wr)}(?!\w)", lambda m, sp=words[wr]: sp, t, flags=flags)
    return t


_LOOK_CYR = str.maketrans("АВЕКМНОРСТХаеорсху", "ABEKMHOPCTXaeopcxy")
_LOOK_LAT = {v: k for k, v in zip("АВЕКМНОРСТХаеорсху", "ABEKMHOPCTXaeopcxy")}


def _script_fix(word: str) -> str:
    """A word mixing Latin and Cyrillic lookalike letters ("Сiao", "Moсква") is written in the script most of its
    letters use."""
    lat = sum(1 for c in word if "a" <= c.lower() <= "z")
    cyr = sum(1 for c in word if "\u0400" <= c <= "\u04ff")
    if not lat or not cyr:
        return word
    if lat >= cyr:
        return word.translate(_LOOK_CYR)
    return "".join(_LOOK_LAT.get(c, c) for c in word)


def clean(t: str) -> str:
    """Text a TTS stumbles on, made plain: Unicode composed, invisible characters removed, typographic quotes,
    repeated marks ("!!!", "?!", "....."), dashes and parentheses as pauses, mixed-script lookalikes, and shouted
    text (three or more words in capitals) in lower case (pure)."""
    t = unicodedata.normalize("NFC", t)
    t = re.sub("[\u200b\u200c\u200d\u2060\ufeff\u00ad]", "", t)
    t = t.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201c": '"', "\u201d": '"',
                                   "\u201e": '"', "\u00ab": '"', "\u00bb": '"', "\u2032": "'", "\u00a0": " "}))
    t = re.sub(r"([!?])[!?]+", r"\1", t)
    t = re.sub(r"\.{4,}", "…", t)
    t = re.sub(r"\s+[—–]\s+", ", ", t)
    t = re.sub(r"\s*\(([^()]{1,120})\)", r", \1,", t)
    t = re.sub(r",\s*([,.!?;:])", r"\1", t)
    t = re.sub(r"([.!?…])\s*,\s*", r"\1 ", t)
    t = re.sub(r"[^\W\d_]+", lambda m: _script_fix(m.group(0)), t)

    def shout(m):
        return m.group(0).lower()
    t = re.sub(r"\b(?:[A-ZÀ-ÖØ-Þ]{2,}[\s,]+){2,}[A-ZÀ-ÖØ-Þ]{2,}\b", shout, t)
    return t


_ROMAN = r"(?=[MDCLXVI])M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"


def roman(s: str):
    """A Roman numeral -> int, None if it is not one (pure)."""
    if not s or not re.fullmatch(_ROMAN, s):
        return None
    v = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    n = 0
    for a, b in zip(s, s[1:] + " "):
        n += -v[a] if b != " " and v[a] < v[b] else v[a]
    return n


def _regnal(n: int, lang: str) -> str:
    """'Carlo III' -> 'Carlo terzo', 'Charles III' -> 'Charles the third', 'Louis XIV' -> 'Louis quatorze'."""
    if lang == "fr":
        return "premier" if n == 1 else number_words(n, lang)
    if lang == "es" and n > 10:
        return number_words(n, lang)
    o = ordinal_words(n, lang)
    if lang == "en":
        return "the " + o
    if lang == "de":
        return "der " + o[:1].upper() + o[1:]
    if lang == "nl":
        return "de " + o
    return o


def _letters(s: str, lang: str) -> str:
    names = lexis.letters(lang)
    return " ".join(names.get(c.upper(), c) for c in s if c.isalpha())


_KEEP_CAPS = set(CURRENCY_CODES) | {"GB", "MB", "KB", "TB", "OK"}


def _sub(pattern, fn, text, flags=0):
    def rep(m):
        r = fn(m)
        return m.group(0) if r is None else r
    return re.sub(pattern, rep, text, flags=flags)


def _code(s: str, lang: str) -> str:
    out = []
    for ch in s:
        if ch.isdigit():
            out.append(number_words(int(ch), lang))
        elif ch.isalpha():
            out.append(lexis.letters(lang).get(ch.upper(), ch.upper()))
    return " ".join(out)


def _say_address(s: str, lang: str) -> str:
    w = _words(lang)
    s = re.sub(r"^https?://", "", s)
    s = s.replace("@", f" {w['at']} ").replace(".", f" {w['dot']} ").replace("/", " ")
    s = re.sub(r"\d+", lambda m: _digits(m.group(0), lang), s)
    return re.sub(r"[_-]", " ", re.sub(r"\s{2,}", " ", s)).strip()


def normalize(text: str, lang: str) -> str:
    """The spoken form of `text` in `lang` (one of LANGS). Idempotent on text without digits or symbols."""
    r = resolve(lang)
    if r is None:
        raise ValueError(f"unsupported language {lang!r}")
    lang = r[0]
    t = _EMOJI.sub(" ", text)
    w = _words(lang)
    t = _respell(t, lang)                              # a tenant's own words first: nothing else may touch them
    t = clean(t)
    for ab, said in sorted(lexis.ABBR.get(lang, {}).items(), key=lambda x: -len(x[0])):
        end = "." if ab.endswith(".") and said in lexis.SENTENCE_END else ""   # "ecc." ends a sentence, "Sig." does not
        t = re.sub(rf"(?<!\w){re.escape(ab)}(?=(\s+[A-ZÀ-Ý]|\s*$))", said + end, t)
        t = re.sub(rf"(?<!\w){re.escape(ab)}(?!\w)", said, t)
    num_word = lexis.NUMBER.get(lang, "number")
    t = _sub(r"(?:(?<![A-Za-z0-9_])[nN][°º.]|(?<![A-Za-z0-9_])No\.|(?<![\w&])#|№)\s?(?=\d)", lambda m: num_word + " ", t)
    for uf, f in lexis.UNICODE_FRACTIONS.items():           # "1½" -> "1 1/2"
        t = re.sub(rf"(\d){uf}", rf"\1 {f}", t).replace(uf, f)

    # e-mail and web addresses: before any number pass can see their digits or dots
    t = _EMAIL.sub(lambda m: _say_address(m.group(0), lang), t)
    t = _URL.sub(lambda m: _say_address(m.group(0), lang), t)

    # ISO dates (2026-11-14): LLMs copy them from tool results; read as a date, not as phone-number groups
    t = _sub(r"(?<![A-Za-z0-9_])(\d{4})-(\d{1,2})-(\d{1,2})\b",
             lambda m: _date(int(m.group(3)), int(m.group(2)), int(m.group(1)), lang), t)

    # fractions: "2 1/2", "1/2 kg", "3/4 di" (a date otherwise)
    fr = lexis.FRACTIONS.get(lang, {})
    if fr:
        and_ = w.get("and_", "and")

        def frac(m):
            whole, f = m.group(1), m.group(2)
            if f not in fr:
                return None
            said = fr[f]
            if lang == "en" and whole:
                said = said.replace("one half", "a half").replace("one quarter", "a quarter")
            return (number_words(int(whole), lang) + f" {and_} " if whole else "") + said
        unit_after = r"(?=\s*(?:[a-zA-Zµ°]{1,3}\b|di\b|of\b|de\b|du\b|von\b|del\b|da\b))"
        t = _sub(rf"(?<![A-Za-z0-9_/.,])(?:(\d+)\s+)(\d/\d)(?![\d/])", frac, t)
        t = _sub(rf"(?<![A-Za-z0-9_/.,])()(\d/\d)(?![\d/]){unit_after}", frac, t)

    # numeric dates: 14/11, 14/11/2026, 14-11-2026, 14.11.2026 (day first; month first in en when it can be)
    def nd(m):
        a, b = int(m.group(1)), int(m.group(2))
        y = m.group(3)
        y = int(y) + (2000 if y and len(y) == 2 else 0) if y else None
        d, mo = (b, a) if lang == "en" and a <= 12 else (a, b)
        return _date(d, mo, y, lang)
    t = _sub(r"(?<![A-Za-z0-9_])(\d{1,2})[/](\d{1,2})(?:[/](\d{4}|\d{2}))?(?![0-9])", nd, t)
    if lang in _ORD_DOT:                               # "5. 12.", "5.12." (Czech, German, Polish ...)
        t = _sub(r"(?<![A-Za-z0-9_.])(\d{1,2})\.\s?(\d{1,2})\.(?:\s?(\d{4}))?(?![0-9])", nd, t)
    if lang == "ko":
        t = _sub(r"(?<![0-9])(\d{1,2})월\s*(\d{1,2})일", lambda m: _date(int(m.group(2)), int(m.group(1)), None, lang),
                 t)
    if lang == "ja":
        t = _sub(r"(?<![0-9])(\d{1,2})月(\d{1,2})日", lambda m: _date(int(m.group(2)), int(m.group(1)), None, lang),
                 t)
    t = _sub(r"(?<![A-Za-z0-9_])(\d{1,2})[-.](\d{1,2})[-.](\d{4})(?![0-9])", nd, t)

    # phone numbers: +CC and groups, or 3+ groups of digits joined by spaces / dashes / dots
    def phone(m):
        s = m.group(0)
        groups = re.findall(r"\+?\d+", s)
        if sum(len(g.lstrip("+")) for g in groups) < 8:
            return None
        return ", ".join(((w["plus"] + " ") if g.startswith("+") else "") + _digits(g, lang) for g in groups)
    t = _sub(r"(?<![A-Za-z0-9_.,])\+\d{1,3}(?:[ \-.]?\d{1,4}){2,6}(?![A-Za-z0-9_])|(?<![A-Za-z0-9_.,])\d{2,4}(?:[ \-.]\d{2,4}){2,4}(?![\w.,]\d)",
             phone, t)

    # codes with a dash: AB-1234, MH-1234-X (letters spaced, digits one by one)
    t = _sub(r"\b[A-Z]{1,4}(?:-[A-Z0-9]{1,6})+\b|\b\d{1,6}-[A-Z]{1,4}\b",
             lambda m: _code(m.group(0), lang) if any(c.isdigit() for c in m.group(0)) else None, t)

    # ranges: "10-12 €", "9:00-17:00", "3-5 giorni", "lun-ven" (the numbers / times / days are read by later passes)
    rng = lexis.RANGE.get(lang, "{a} - {b}")
    trng = lexis.TIME_RANGE.get(lang, rng)
    tok = r"\d{1,2}:\d{2}|\d+(?:[.,]\d+)?"
    _RANGE_UNIT = "|".join(re.escape(u) for u in sorted(list(_UNITS) + list(_UNIT_ALIAS) + CURRENCY_CODES + ["Uhr", "h"],
                                                         key=len, reverse=True))

    def rg(m):
        a, b = m.group(1), m.group(2)
        if a.isdigit() and b.isdigit() and len(a) >= 3 and len(b) >= 4 and not m.group(3):
            return f"{_digits(a, lang)}, {_digits(b, lang)}"   # 555-1234: a phone or a code, digit by digit
        pat = trng if ":" in a or ":" in b else rng
        return pat.format(a=a, b=b + (m.group(3) or ""))   # the unit stays with the second number
    t = _sub(rf"(?<![A-Za-z0-9_.,:/\-])({tok})\s?[-–—]\s?({tok})(?![\w:/\-]|[.,]\d)(\s?(?:[€$£%°₦]|{_RANGE_UNIT})(?![\w]))?",
             rg, t)
    days = [d for d in (locale(lang).get("days") or []) if d]
    abbr = [d.rstrip(".") for d in (locale(lang).get("days_abbr") or [])]
    if len(days) == 7:
        full = {x.lower(): days[i] for i, x in enumerate(days)}
        full.update({x.lower(): days[i] for i, x in enumerate(abbr[:7]) if x and len(x) >= 2})
        alt = "|".join(re.escape(x) for x in sorted(full, key=len, reverse=True))
        t = _sub(rf"(?<!\w)({alt})\.?\s?[-–]\s?({alt})\.?(?!\w)",
                 lambda m: rng.format(a=full[m.group(1).lower()], b=full[m.group(2).lower()]), t, re.I)

    # dimensions: "200x90 cm", "60 × 40 × 30 cm" (the unit is read by the units pass)
    by = lexis.BY.get(lang, "x")
    num = r"\d+(?:[.,]\d+)?"
    t = _sub(rf"(?<![A-Za-z0-9_.,])({num})\s?[x×X]\s?({num})(?:\s?[x×X]\s?({num}))?(?![\w.,]|[.,]\d)",
             lambda m: f"{m.group(1)} {by} {m.group(2)}" + (f" {by} {m.group(3)}" if m.group(3) else ""), t)

    # times: 10:30, 9:05 pm, 10pm; 9.30 after a time word ("alle 9.30", "um 9.30") or before am/pm; fr 10h30
    def tm(m):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        return _time(h, mi, lang, (m.group(3) or "").replace(".", "").strip())
    ab = spec(lang).get("time", {}).get("absorb", "")
    ab_re = rf"(?:\s*(?:{'|'.join(re.escape(x) for x in ab.split())})(?!\w))?" if ab else ""
    t = _sub(rf"(?<![A-Za-z0-9_])(\d{{1,2}}):(\d{{2}})(?:\s*([ap]\.?m\.?)(?![a-z]))?(?!\d){ab_re}", tm, t, re.I)
    tw = (_TIME_WORDS.get(lang, "") + " " + (spec(lang).get("time_words", ""))).split()
    if tw:
        alt = "|".join(re.escape(x) for x in sorted(set(tw), key=len, reverse=True))
        t = _sub(rf"(?<!\w)((?:{alt})\s+)(\d{{1,2}})\.(\d{{2}})(?![\d]|[.,]\d)",
                 lambda m: (m.group(1) + r) if (r := _time(int(m.group(2)), int(m.group(3)), lang)) else None, t,
                 re.I)
    t = _sub(r"(?<![A-Za-z0-9_])(\d{1,2})\.(\d{2})\s*([ap]\.?m\.?)(?![a-z])", tm, t, re.I)
    if lang == "fr":
        t = _sub(r"(?<![A-Za-z0-9_])(\d{1,2})\s?h\s?(\d{2})?\b()", tm, t)
    t = _sub(r"(?<![A-Za-z0-9_])(\d{1,2})()\s*([ap]\.?m\.?)(?![a-z])", tm, t, re.I)

    # written dates: "14 novembre 2026", "22 Nov", "22. November", "22 de noviembre de 2026", "1° maggio", "1er mai",
    # "November 14(th), 2026", "14th of November"
    months = _months(lang)
    if months:
        mre = "|".join(re.escape(n) for n, _ in months)
        num = {n.lower(): i for n, i in months}

        full = {n.lower() for n in (_MONTHS[lang] if lang in HAND else (locale(lang).get("months") or []))}

        def wd(m):
            d = int(m.group(1)); y = m.group(3)
            r = _date(d, num[m.group(2).lower()], int(y) if y else None, lang)
            keep = "." if r and m.group(0).endswith(".") and not y and m.group(2).lower() in full else ""
            return r + keep if r else r
        if lang != "en":
            t = _sub(rf"(?<![A-Za-z0-9_])(\d{{1,2}})(?:°|º|er|re|\.)?\s+(?:de\s+)?({mre})\.?(?:,?\s+(?:de\s+)?(\d{{4}}))?(?!\w)", wd,
                     t, re.I)
        else:
            def wd_en(m):
                y = m.group(3)
                return _date(int(m.group(2)), num[m.group(1).lower()], int(y) if y else None, lang)
            t = _sub(rf"\b({mre})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", wd_en, t, re.I)

            def wd_en2(m):
                mo = num[m.group(2).lower()]
                y = m.group(3)
                return (ordinal_words(int(m.group(1)), lang) + " of " + _MONTHS["en"][mo - 1]
                        + (", " + _year(int(y), lang) if y else ""))
            t = _sub(rf"(?<![A-Za-z0-9_])(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({mre})\.?(?:,?\s+(\d{{4}}))?\b", wd_en2, t, re.I)

    t = _dedupe(t, lang)

    # prices: "49,90 €", "€ 49,90", "$5", "12 EUR", "12 euro", "KSh 500", "500 KSh", "₦2,000", "R150"
    signs = sorted(CURRENCY_SIGNS, key=len, reverse=True)
    sign_re = "|".join(re.escape(s) for s in signs)
    code_re = "|".join(CURRENCY_CODES)

    def cur_of(s):
        s2 = s.strip()
        if s2.upper() in CURRENCY_CODES:
            return s2.upper()
        if s2.lower() in ("euro", "euros"):
            return "EUR"
        return CURRENCY_SIGNS.get(s2)
    t = _sub(rf"(?<![A-Za-z0-9_.,])({_NUM})\s?({sign_re}|{code_re}|euros?)(?![A-Za-z0-9_])",
             lambda m: _money(m.group(1), cur_of(m.group(2)), lang) if cur_of(m.group(2)) else None, t, re.I)
    t = _sub(rf"(?<![A-Za-z0-9_])({sign_re}|{code_re})\s?({_NUM})(?![\d])",
             lambda m: _money(m.group(2), cur_of(m.group(1)), lang) if cur_of(m.group(1)) else None, t)

    # percentages
    def pc(m):
        if lang in HAND:
            p = _parse_number(m.group(1), lang)
            pct = {"it": "per cento", "fr": "pour cent", "en": "percent"}[lang]
            return None if p is None else _decimal_words(*p, lang) + " " + pct
        return _unit(m.group(1), "%", lang)
    t = _sub(rf"(?<![A-Za-z0-9_.,])({_NUM})\s?%", pc, t)

    # units: 5 kg, 20°C, 3,5 km, 100 km/h
    ure = "|".join(re.escape(u) for u in sorted(list(_UNITS) + list(_UNIT_ALIAS), key=len, reverse=True))
    t = _sub(rf"(?<![A-Za-z0-9_.,])(-?)({_NUM})\s?({ure})(?![A-Za-z0-9_/])",
             lambda m: ((w["minus"] + " ") if m.group(1) else "") + r
             if (r := _unit(m.group(2), _UNIT_ALIAS.get(m.group(3), m.group(3)), lang)) else None, t)

    def bare_unit(m):
        u = _UNIT_ALIAS.get(m.group(1), m.group(1))
        sp_ = spec(lang)
        pats = locale(lang).get("units", {}).get(u) or ({"other": sp_["units"][u]} if u in sp_.get("units", {}) else
                                                        locale("en").get("units", {}).get(u))
        if not pats:
            return None
        pat = pats.get("one") or pats.get("other") or next(iter(pats.values()))
        return re.sub(r"\s*\{0\}\s*", " ", pat).strip().replace("\u00a0", " ")
    t = _sub(r"(?<=[^\W\d_] )(kg|km|cm|mm|ml|m²|m³|cm²|km²|km/h|°C|mq)(?![\w/])", bare_unit, t)

    # ordinals
    if lang == "it":
        t = _sub(r"(?<![A-Za-z0-9_])(\d{1,4})\s?([°º])(?!C)", lambda m: ordinal_words(int(m.group(1)), lang), t)
        t = _sub(r"(?<![A-Za-z0-9_])(\d{1,4})\s?ª", lambda m: ordinal_words(int(m.group(1)), lang, fem=True), t)
    elif lang == "fr":
        t = _sub(r"\b1(er|re)\b", lambda m: "premier" if m.group(1) == "er" else "première", t)
        t = _sub(r"(?<![A-Za-z0-9_])(\d{1,4})(?:e|ème|eme)\b", lambda m: ordinal_words(int(m.group(1)), lang), t)
    elif lang == "en":
        t = _sub(r"(?<![A-Za-z0-9_])(\d{1,4})(?:st|nd|rd|th)\b", lambda m: ordinal_words(int(m.group(1)), lang), t, re.I)
    elif lang in ("es", "pt"):
        t = _sub(r"(?<![A-Za-z0-9_])(\d{1,4})\s?[°º]", lambda m: ordinal_words(int(m.group(1)), lang), t)
        t = _sub(r"(?<![A-Za-z0-9_])(\d{1,4})\s?ª", lambda m: ordinal_words(int(m.group(1)), lang, fem=True), t)

    # numbers with thousands separators ("1.234", "200 000", "1,234,567") before codes, so "000" is not a code
    def thou(m):
        p = _parse_number(m.group(0), lang)
        return None if p is None else _decimal_words(*p, lang)
    t = _sub(r"(?<![A-Za-z0-9_.,])\d{1,3}(?:[.,   ']\d{3})+(?:[.,]\d+)?(?![\w]|[.,]\d)", thou, t)

    # Roman numerals: a ruler ("Carlo III", "Louis XIV") or a century ("XX secolo", "XXe siècle")
    cw = lexis.CENTURY.get(lang)
    if cw:
        t = _sub(rf"(?<![\w])([MDCLXVI]+)(?:e|ème)?\s+({re.escape(cw)})\b",
                 lambda m: ordinal_words(roman(m.group(1)), lang) + " " + m.group(2) if roman(m.group(1)) else None, t)
    def ruler(m):
        name, r = m.group(1), m.group(2)
        n = roman(r)
        if not n or n > 40 or not (name[0].isupper() and name[1:].islower()) or (r == "I" and lang == "en"):
            return None
        return f"{name} {_regnal(n, lang)}"
    t = _sub(r"(?<!\w)([^\W\d_]{3,}) ([MDCLXVI]{1,6})(?![\w])", ruler, t)

    # words in capitals (no digit): up to three letters, or up to five without a vowel, are spelled with the
    # language's letter names (USA, SKU, PDF); longer ones are read as a word (NATO, IKEA, KALLAX), and a list of
    # short ones too (IVA, PIN: lexis.AS_WORD)
    as_word = lexis.AS_WORD.get("*", set()) | lexis.AS_WORD.get(lang, set())

    def acro(m):
        a = m.group(0)
        if a in _KEEP_CAPS:
            return None if a != "OK" else "ok"
        if a in as_word:
            return a.lower()
        if len(a) <= 3 or (len(a) <= 5 and not re.search(r"[AEIOUY]", a)):
            return _letters(a, lang)
        return a.lower()                                   # NATO, IKEA, a product name in capitals (KALLAX)
    t = _sub(r"(?<![\w-])[A-Z]{2,14}(?![\w-])", acro, t)

    # codes: letters and digits mixed (XYZ123, A1B2, 2B), or digit strings that are not quantities (leading zero,
    # 5+ digits without separators): letters spaced, digits one by one
    t = _sub(r"\b(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]*[A-Z0-9][A-Za-z0-9]*\b",
             lambda m: _code(m.group(0), lang) if (any(c.isupper() for c in m.group(0)) or len(m.group(0)) <= 6)
             else None, t)
    t = _sub(r"(?<![A-Za-z0-9_.,])(?:0\d+|\d{5,})(?![\w.,]\d)", lambda m: _code(m.group(0), lang), t)

    # negative numbers, decimals and integers
    t = _sub(rf"(?<![A-Za-z0-9_\-−])[-−–]({_NUM})(?![A-Za-z0-9_])",
             lambda m: None if (p := _parse_number(m.group(1), lang)) is None else w["minus"] + " " +
             _decimal_words(*p, lang), t)

    def num(m):
        p = _parse_number(m.group(0), lang)
        return None if p is None else _decimal_words(*p, lang)
    t = _sub(rf"(?<![A-Za-z0-9_])({_NUM})(?![A-Za-z0-9_])", num, t)

    # symbols left alone between words
    t = re.sub(r"(^|\s)&(?=\s|$)", rf"\1{w['and_']}", t)
    t = re.sub(r"(^|\s)\+(?=\s|$)", rf"\1{w['plus']}", t)
    t = re.sub(r"(^|\s)@(?=\s|$)", rf"\1{w['at']}", t)
    t = re.sub(r"(^|\s)[#*~^|\\]+(?=\s|$)", r"\1", t)

    # whatever digit no rule took (stuck to letters, too long, odd separators): one by one, never left raw
    t = re.sub(r"\d+", lambda m: " " + _digits(m.group(0), lang) + " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def split_safe(text: str) -> int:
    """How many characters of a GROWING text can be committed to a progressive talker without cutting a number,
    price, time, date, code or phone number: up to the last whitespace that is not followed by more of a numeric
    expression still being written. Text after the returned index must wait for more input (or the end)."""
    i = len(text)
    while i > 0 and not text[i - 1].isspace():
        i -= 1
    head = text[:i]
    # a trailing token like "49," "10:" "+39" "14/" "3" may continue across a space: hold back the last numeric run
    m = re.search(r"(?:[+€$£₦]?\d[\d.,:/'\-]*\s?(?:€|EUR|%|°)?\s*)+$", head)
    return m.start() if m else i
