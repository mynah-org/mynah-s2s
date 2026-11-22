"""How each language SAYS times, dates, amounts and symbols: the hand-written part of the number normaliser.

CLDR (``hybrid/text/data``) gives the words: numbers (``rbnf``), month and day names, decimal / group signs, currency
names with their plural forms and unit patterns ("{0} Kilogramm"). This table adds what CLDR does not have: the
spoken time and date patterns, the decimal-point / minus / plus / at / dot / and words, the words before an
ambiguous dot time ("alle 9.30"), and whether the currency is said before the amount ("shilingi mia tano").

``verified``: "cldr" (words from CLDR, patterns ours and unit-tested), or False (patterns and, for the African
languages without CLDR number rules, the number words too, written by us and not yet checked by a native speaker).

Time patterns: {h} hour words, {m} minute words, {H} / {M} the hour / minute amount with the language's duration
unit ("zehn Stunden"); ``offset`` is the Swahili / Luganda / Kinyarwanda / Amharic day count (hour 7 = 1).
``currency``: the everyday word for a currency ("shilingi", "amafaranga") over CLDR's formal name; ``fixes``:
regex fixes of CLDR number words; ``time.absorb``: an hour word written after the time that the pattern already says.
``percent`` / ``units``: patterns where CLDR has none for the language (loanword unit names); ``unit_form``: one
CLDR plural form used for every amount (where CLDR's other form is wrong); ``year_kind``: rbnf kind of years.
Date patterns: {d} day, {month}, {y} year; ``day`` = rbnf kind of the day ("numbering", "ordinal", ...).
"""

from __future__ import annotations

EU = {
    "de": dict(point="Komma", minus="minus", plus="plus", at="at", dot="Punkt", and_="und",
               time=dict(hm="{h} Uhr {m}", h0="{h} Uhr", hour_kind="neuter", absorb="Uhr"), date="{d} {month} {y}",
               day="ordinal", time_words="um ab bis gegen", verified="cldr"),
    "es": dict(point="coma", minus="menos", plus="más", at="arroba", dot="punto", and_="y",
               time=dict(hm="{h} y {m}", h0="{h} en punto", hour_kind="feminine", absorb="horas h"), date="{d} de {month} de {y}",
               day="numbering", time_words="a las la desde hasta", verified="cldr"),
    "pt": dict(point="vírgula", minus="menos", plus="mais", at="arroba", dot="ponto", and_="e",
               time=dict(hm="{h} e {m}", h0="{h} horas", hour_kind="feminine", absorb="horas h"), date="{d} de {month} de {y}",
               day="numbering", time_words="às as das até", verified="cldr"),
    "nl": dict(point="komma", minus="min", plus="plus", at="apenstaartje", dot="punt", and_="en",
               time=dict(hm="{h} uur {m}", h0="{h} uur", absorb="uur"), date="{d} {month} {y}", day="numbering",
               time_words="om vanaf tot", verified="cldr"),
    "tr": dict(point="virgül", minus="eksi", plus="artı", at="et", dot="nokta", and_="ve",
               time=dict(hm="saat {h} {m}", h0="saat {h}"), date="{d} {month} {y}", day="numbering",
               time_words="saat", verified="cldr"),
    "cs": dict(fixes=((r"\bjedna tisíc", "tisíc"),), point="celá", minus="minus", plus="plus", at="zavináč", dot="tečka", and_="a",
               time=dict(hm="{h} {m}", h0="{H}", hour_kind="feminine"), date="{d} {month} {y}", day="numbering",
               time_words="v ve od do", verified="cldr"),
    "pl": dict(point="przecinek", minus="minus", plus="plus", at="małpa", dot="kropka", and_="i",
               time=dict(hm="{h} {m}", h0="{h}"), date="{d} {month} {y}",
               day="numbering", time_words="o od do", verified="cldr"),
    "ru": dict(point="запятая", minus="минус", plus="плюс", at="собака", dot="точка", and_="и",
               time=dict(hm="{h} {m}", h0="{H}"), date="{d} {month} {y} года", day="ordinal-neuter",
               time_words="в с до", verified="cldr"),
    "et": dict(point="koma", minus="miinus", plus="pluss", at="ät", dot="punkt", and_="ja",
               time=dict(hm="{h} {m}", h0="kell {h}"), date="{d} {month} {y}", day="numbering", year_kind="numbering",
               time_words="kell", verified="cldr"),
    "hi": dict(point="दशमलव", minus="ऋण", plus="प्लस", at="एट", dot="डॉट", and_="और",
               time=dict(hm="{h} बजकर {m} मिनट", h0="{h} बजे", absorb="बजे"), date="{d} {month} {y}", day="numbering",
               verified="cldr"),
    "ko": dict(percent="{0}퍼센트", point="점", minus="마이너스", plus="플러스", at="골뱅이", dot="점", and_="그리고",
               time=dict(hm="{h}시 {m}분", h0="{h}시", hour_kind="native"), date="{y}년 {month} {d}일",
               day="numbering", ymd=True, verified="cldr"),
    "ja": dict(point="点", minus="マイナス", plus="プラス", at="アット", dot="ドット", and_="と",
               time=dict(hm="{h}時{m}分", h0="{h}時"), date="{y}年{month}{d}日", day="numbering", ymd=True, year_kind="numbering",
               verified="cldr"),
}

AFRICA = {
    "sw": dict(currency={'KES': 'shilingi', 'TZS': 'shilingi', 'UGX': 'shilingi', 'USD': 'dola', 'EUR': 'yuro'}, units={'l': 'lita {0}', 'm': 'mita {0}', 'g': 'gramu {0}', 'cm': 'sentimita {0}', 'mm': 'milimita {0}', 'm²': 'mita za mraba {0}'}, percent="asilimia {0}", point="nukta", minus="hasi", plus="plus", at="at", dot="nukta", and_="na", cur_first=True,
               time=dict(hm="saa {h} na dakika {m}", h0="saa {h}", half="saa {h} na nusu",
                         quarter="saa {h} na robo", offset=6),
               date="tarehe {d} {month} {y}", day="numbering", verified="cldr"),
    "am": dict(currency={'ETB': 'ብር', 'USD': 'ዶላር'}, point="ነጥብ", minus="ሲቀነስ", plus="ፕላስ", at="at", dot="ነጥብ", and_="እና",
               time=dict(hm="{h} ሰዓት ከ{m} ደቂቃ", h0="{h} ሰዓት", offset=6), date="{month} {d} {y}", day="numbering",
               verified=False),
    "ha": dict(currency={'NGN': 'Naira'}, percent="kashi {0} cikin ɗari", point="digo", minus="debe", plus="plus", at="at", dot="digo", and_="da", cur_first=True,
               time=dict(hm="ƙarfe {h} da minti {m}", h0="ƙarfe {h}"), date="{d} ga {month} {y}", day="numbering", unit_form="one",
               verified=False),
    "ig": dict(currency={'NGN': 'naịra'}, units={'kg': 'kilogram {0}', 'km': 'kilomita {0}', '°C': 'digrii {0}', 'l': 'lita {0}', 'm': 'mita {0}', 'g': 'gram {0}'}, percent="pasentị {0}", point="ntụpọ", minus="mwepu", plus="plus", at="at", dot="ntụpọ", and_="na", cur_first=True,
               time=dict(hm="elekere {h} na nkeji {m}", h0="elekere {h}"), date="{d} {month} {y}",
               day="numbering", verified=False),
    "yo": dict(currency={'NGN': 'náírà'}, units={'kg': 'kìlógíráàmù {0}', 'km': 'kìlómítà {0}', '°C': 'dìgíríì {0}', 'l': 'lítà {0}', 'm': 'mítà {0}', 'g': 'gíráàmù {0}'}, percent="ìdá {0} nínú ọgọ́rùn-ún", point="ààmì", minus="yọ", plus="plus", at="at", dot="ààmì", and_="àti", cur_first=True,
               time=dict(hm="aago {h} ó lé ìṣẹ́jú {m}", h0="aago {h}"), date="{d} {month} {y}", day="numbering",
               verified=False),
    "zu": dict(currency={'ZAR': 'amarandi'}, units={'kg': 'amakhilogremu angu-{0}', 'km': 'amakhilomitha angu-{0}', '°C': 'amadigri angu-{0}', 'l': 'amalitha angu-{0}', 'm': 'amamitha angu-{0}', 'g': 'amagremu angu-{0}'}, percent="amaphesenti angu-{0}", point="iphoyinti", minus="khipha", plus="plus", at="at", dot="ichashazi", and_="futhi",
               cur_first=True, time=dict(hm="ngo {h} nemizuzu engu {m}", h0="ngo {h}"), date="{d} {month} {y}",
               day="numbering", verified=False),
    "xh": dict(currency={'ZAR': 'iirandi'}, units={'kg': 'iikhilogram ezi-{0}', 'km': 'iikhilomitha ezi-{0}', '°C': 'iidigri ezi-{0}', 'l': 'iilitha ezi-{0}', 'm': 'iimitha ezi-{0}', 'g': 'iigram ezi-{0}'}, percent="iipesenti ezi-{0}", point="ipoyinti", minus="thabatha", plus="plus", at="at", dot="ichaphaza", and_="kunye",
               cur_first=True, time=dict(hm="ngentsimbi {h} nemizuzu {m}", h0="ngentsimbi {h}"),
               date="{d} {month} {y}", day="numbering", verified=False),
    "sn": dict(currency={'USD': 'madhora', 'ZAR': 'marandi'}, units={'kg': 'makirogiramu {0}', 'km': 'makiromita {0}', '°C': 'madhigirii {0}', 'l': 'marita {0}', 'm': 'mamita {0}', 'g': 'magiramu {0}'}, percent="{0} muzana", point="poindi", minus="minasi", plus="plus", at="at", dot="dhoti", and_="uye", cur_first=True,
               time=dict(hm="nguva {h} nemaminitsi {m}", h0="nguva {h}"), date="{d} {month} {y}",
               day="numbering", verified=False),
    "lg": dict(currency={'UGX': 'silingi', 'USD': 'doola'}, units={'kg': 'kilo {0}', 'km': 'kilomita {0}', '°C': 'diguli {0}', 'l': 'liita {0}', 'm': 'mita {0}', 'g': 'gulaamu {0}'}, percent="ebitundu {0} ku kikumi", point="akatonnyeze", minus="kuggyako", plus="plus", at="at", dot="akatonnyeze", and_="ne",
               cur_first=True, time=dict(hm="ssaawa {h} n'eddakiika {m}", h0="ssaawa {h}", offset=6),
               date="{d} {month} {y}", day="numbering", verified=False),
    "rw": dict(currency={'RWF': 'amafaranga', 'USD': 'amadolari'}, units={'kg': 'ibiro {0}', 'km': 'kilometero {0}', '°C': 'dogere {0}', 'l': 'litiro {0}', 'm': 'metero {0}', 'g': 'garama {0}'}, percent="ijanisha {0}", point="akadomo", minus="gukuramo", plus="plus", at="at", dot="akadomo", and_="na", cur_first=True,
               time=dict(hm="saa {h} n'iminota {m}", h0="saa {h}", offset=6), date="{d} {month} {y}",
               day="numbering", verified=False),
}

SPEC = {**EU, **AFRICA}

# currency signs and codes -> ISO code (a sign only before / after a number)
CURRENCY_SIGNS = {"€": "EUR", "$": "USD", "US$": "USD", "£": "GBP", "¥": "JPY", "₩": "KRW", "₹": "INR", "₽": "RUB",
                  "zł": "PLN", "Kč": "CZK", "₺": "TRY", "KSh": "KES", "Ksh": "KES", "TSh": "TZS", "USh": "UGX",
                  "FRw": "RWF", "RF": "RWF", "₦": "NGN", "R": "ZAR", "Br": "ETB", "GH₵": "GHS", "₵": "GHS",
                  "FCFA": "XOF", "F CFA": "XOF", "CFA": "XOF", "CHF": "CHF", "Fr.": "CHF"}
CURRENCY_CODES = "EUR USD GBP CHF JPY KRW INR RUB PLN CZK TRY KES TZS UGX RWF NGN ZAR ETB GHS XOF".split()


def spec(lang: str) -> dict:
    """The spoken patterns of ``lang``: the table above, else a generic one for any language with number rules
    (minus / decimal-point words from its own CLDR rules, times as "{h} {m}", dates as "{d} {month} {y}"), marked
    ``verified="generic"`` so the server's start report names it."""
    if lang in SPEC:
        return SPEC[lang]
    return _generic(lang)


_GENERIC: dict = {}


def _generic(lang: str) -> dict:
    if lang not in _GENERIC:
        import json
        from pathlib import Path
        p = Path(__file__).resolve().parent / "data" / "numbers" / f"{lang}.json"
        words = json.loads(p.read_text(encoding="utf-8")).get("words", {}) if p.is_file() else {}
        q = Path(__file__).resolve().parent / "data" / "locale" / f"{lang}.json"
        and_ = (json.loads(q.read_text(encoding="utf-8")).get("and") if q.is_file() else None) or "and"
        _GENERIC[lang] = dict(point=words.get("point", "point"), minus=words.get("minus", "minus"), plus="plus",
                              at="at", dot="dot", and_=and_, time=dict(hm="{h} {m}", h0="{h}"),
                              date="{d} {month} {y}", day="numbering", verified="generic")
    return _GENERIC[lang]
