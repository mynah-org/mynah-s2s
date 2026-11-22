"""Build the engine's number rules (hybrid/text/data/numbers/<lang>.json) from Unicode CLDR.

    python hybrid/scripts/build_numbers.py --cldr DIR [--out hybrid/text/data/numbers] [--langs it,en,...]

DIR is a CLDR release checkout (or its subset): ``common/rbnf/<lang>.xml`` (the spellout rule sets),
``common/supplemental/plurals.xml`` and ``ordinals.xml`` (plural categories the rules refer to). CLDR data is under
the Unicode License v3 (``LICENSE`` of the release, copied next to the output as LICENSE-CLDR). Every CLDR language is
built (90 with spellout rules, 300+ locales), served by the engine today or not, so a language added later already
has its data. Languages CLDR has no spellout rules for (or wrong ones) keep their hand-written file in the output
folder (``"source": "ours"``), never overwritten.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

LANGS = "it en fr de es pt nl ko tr ja cs hi pl ru et sw am".split()


def plural_rules(path: Path, lang: str) -> dict:
    """{category: condition} for ``lang`` from a CLDR plurals / ordinals file, samples (@integer ...) removed."""
    if not path.is_file():
        return {}
    root = ET.parse(path).getroot()
    for pr in root.iter("pluralRules"):
        if lang in pr.get("locales", "").split():
            out = {}
            for r in pr.findall("pluralRule"):
                out[r.get("count")] = (r.text or "").split("@")[0].strip()
            return out
    return {}


def rbnf_rules(path: Path) -> dict:
    """{rule set: [[value, body] or [value, body, radix]]} of the SpelloutRules grouping; private sets as '%name'."""
    root = ET.parse(path).getroot()
    out = {}
    for grp in root.iter("rulesetGrouping"):
        if grp.get("type") != "SpelloutRules":
            continue
        for rs in grp.findall("ruleset"):
            name = rs.get("type")
            if name == "lenient-parse":
                continue
            key = ("%" + name) if rs.get("access") == "private" else name
            rules = []
            for r in rs.findall("rbnfrule"):
                value = r.get("value")
                if re.fullmatch(r"[\d,]+", value or ""):
                    value = value.replace(",", "")         # "1,000" in a few CLDR files
                if value == "x,x":                       # the comma-decimal twin of x.x
                    continue
                body = re.sub(r";\s*$", "", (r.text or "").strip())
                radix = (r.get("radix") or "").replace(",", "")
                rules.append([value, body] + ([radix] if radix else []))
            out[key] = rules
    return out


CURRENCIES = "EUR USD GBP CHF JPY KRW INR RUB PLN CZK TRY KES TZS UGX RWF NGN ZAR ETB GHS XOF".split()
UNITS = {"km": "length-kilometer", "m": "length-meter", "cm": "length-centimeter", "mm": "length-millimeter",
         "kg": "mass-kilogram", "g": "mass-gram", "l": "volume-liter", "ml": "volume-milliliter",
         "°C": "temperature-celsius", "%": "concentr-percent", "h": "duration-hour", "min": "duration-minute",
         "km/h": "speed-kilometer-per-hour", "GB": "digital-gigabyte", "MB": "digital-megabyte",
         "m²": "area-square-meter", "cm²": "area-square-centimeter", "km²": "area-square-kilometer",
         "m³": "volume-cubic-meter"}
UP = "↑↑↑"
PARENT = {"nb": "no", "nn": "no"}                         # a CLDR spellout file without rules inherits these                                                 # CLDR: inherit from the parent locale


def _text(el):
    raw = (el.text or "") if el is not None else ""
    t = raw.strip() or raw                                 # a space-like symbol (fr group U+202F) is the value
    return "" if t == UP else t


def locale_data(main: Path, lang: str) -> dict:
    """Months, weekdays, number symbols, currency names (with plural forms) and long unit patterns of a CLDR locale,
    with ``root`` / the count-less name as the fallback of every inherited (↑↑↑) value."""
    root = ET.parse(main / f"{lang}.xml").getroot()
    if PARENT.get(lang) and (main / f"{PARENT[lang]}.xml").is_file() and root.find(".//calendars") is None:
        root = ET.parse(main / f"{PARENT[lang]}.xml").getroot()            # nb / nn: CLDR inherits from no
    base = ET.parse(main / "root.xml").getroot() if (main / "root.xml").is_file() else root
    out = {"lang": lang}
    cal = root.find(".//calendars/calendar[@type='gregorian']")

    def names(kind, item, width, n):
        res = []
        for ctx in ("format", "stand-alone"):
            node = cal.find(f"{kind}s/{kind}Context[@type='{ctx}']/{kind}Width[@type='{width}']") if cal is not None \
                else None
            if node is None:
                continue
            got = {e.get("type"): _text(e) for e in node.findall(item) if not e.get("alt")}
            res = [got.get(k, "") for k in n]
            if all(res):
                return res
        return res
    out["months"] = names("month", "month", "wide", [str(i) for i in range(1, 13)])
    out["months_abbr"] = names("month", "month", "abbreviated", [str(i) for i in range(1, 13)])
    out["days"] = names("day", "day", "wide", ["mon", "tue", "wed", "thu", "fri", "sat", "sun"])
    out["days_abbr"] = names("day", "day", "abbreviated", ["mon", "tue", "wed", "thu", "fri", "sat", "sun"])
    sym = {}
    for tree in (root, base):
        s = tree.find(".//numbers/symbols[@numberSystem='latn']")
        for k in ("decimal", "group", "minusSign", "percentSign"):
            if k not in sym and _text(s.find(k) if s is not None else None):
                sym[k] = _text(s.find(k))
    out["symbols"] = sym
    lp = root.find(".//listPatterns/listPattern/listPatternPart[@type='2']")
    m = re.fullmatch(r"\{0\}\s*(.*?)\s*\{1\}", _text(lp)) if lp is not None and _text(lp) else None
    if m and m.group(1).strip(" ,"):
        out["and"] = m.group(1).strip()                    # "{0} e {1}" -> "e"
    cur = {}
    for code in CURRENCIES:
        c = root.find(f".//currencies/currency[@type='{code}']")
        if c is None:
            continue
        plain = next((_text(d) for d in c.findall("displayName") if not d.get("count")), "")
        forms = {d.get("count"): _text(d) or plain for d in c.findall("displayName") if d.get("count")}
        cur[code] = {"name": plain, **({"count": forms} if forms else {})}
    out["currencies"] = cur
    units = {}
    for short, key in UNITS.items():
        u = root.find(f".//units/unitLength[@type='long']/unit[@type='{key}']")
        if u is None:
            continue
        pats = {p.get("count"): _text(p) for p in u.findall("unitPattern") if not p.get("case")}
        pats = {k: v for k, v in pats.items() if v}
        if pats:
            units[short] = pats
    out["units"] = units
    return out


def build_locales(cldr: Path, out: Path, langs: list) -> list:
    out.mkdir(parents=True, exist_ok=True)
    main = cldr / "common" / "main"
    done = []
    if langs == ["all"]:
        langs = all_langs(main)
    for lang in langs:
        if not (main / f"{lang}.xml").is_file():
            continue
        (out / f"{lang}.json").write_text(json.dumps(locale_data(main, lang), ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")
        done.append(lang)
    return done


def rule_words(rulesets: dict) -> dict:
    """The language's own minus and decimal-point words, from its "-x" / "x.x" rules ("meno →→", "←← virgola →→")."""
    out = {}
    for name in ("spellout-numbering", "spellout-cardinal", "spellout-cardinal-masculine"):
        for v, body, *_ in rulesets.get(name, []):
            core = re.sub(r"[←→=][^←→=]*[←→=]|[\[\]]", " ", body).replace("\u00ad", "").strip()
            core = re.sub(r"\s+", " ", core.replace("\u200b", " ")).strip(" '")
            if not core or "$(" in core or any(c in core for c in "←→=%#"):
                continue
            if v == "-x" and core and "minus" not in out:
                out["minus"] = core
            if v == "x.x" and core and "point" not in out:
                out["point"] = core
    return out


def all_langs(folder: Path) -> list:
    """The base languages of a CLDR folder (no region / script variants, no root)."""
    return sorted(p.stem for p in folder.glob("*.xml") if "_" not in p.stem and p.stem != "root")


def build(cldr: Path, out: Path, langs: list) -> list:
    out.mkdir(parents=True, exist_ok=True)
    done = []
    if langs == ["all"]:
        langs = all_langs(cldr / "common" / "rbnf")
    for lang in langs:
        src = cldr / "common" / "rbnf" / f"{lang}.xml"
        dst = out / f"{lang}.json"
        if not src.is_file():
            continue
        if dst.is_file() and json.loads(dst.read_text(encoding="utf-8")).get("source") == "ours":
            continue
        rs = rbnf_rules(src)
        if not rs and PARENT.get(lang) and (cldr / "common" / "rbnf" / f"{PARENT[lang]}.xml").is_file():
            rs = rbnf_rules(cldr / "common" / "rbnf" / f"{PARENT[lang]}.xml")      # nb: CLDR inherits from no
        if not rs:
            continue
        data = {"source": "cldr", "lang": lang, "words": rule_words(rs), "rulesets": rs,
                "plurals": plural_rules(cldr / "common" / "supplemental" / "plurals.xml", lang),
                "ordinals": plural_rules(cldr / "common" / "supplemental" / "ordinals.xml", lang)}
        dst.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
        done.append(lang)
    lic = cldr / "LICENSE"
    if lic.is_file():
        shutil.copy(lic, out / "LICENSE-CLDR")
    return done


def language_aliases(cldr: Path) -> dict:
    """ISO 639-3 / overlong / deprecated code -> CLDR code ("swa" -> "sw", "ibo" -> "ig", "swh" -> "sw")."""
    root = ET.parse(cldr / "common" / "supplemental" / "supplementalMetadata.xml").getroot()
    out = {}
    for el in root.iter("languageAlias"):
        t, r = el.get("type", ""), (el.get("replacement") or "").split(" ")[0]
        if t and r and "_" not in t and re.fullmatch(r"[a-z]{2,3}", t) and re.fullmatch(r"[a-z]{2,3}(_\w+)?", r):
            out[t] = r.split("_")[0]
    return out


def likely_regions(cldr: Path) -> dict:
    """language -> its likely region ("wo" -> "SN") from CLDR likelySubtags."""
    root = ET.parse(cldr / "common" / "supplemental" / "likelySubtags.xml").getroot()
    out = {}
    for el in root.iter("likelySubtag"):
        f, t = el.get("from", ""), el.get("to", "")
        if re.fullmatch(r"[a-z]{2,3}", f):
            parts = t.split("_")
            reg = next((x for x in parts[1:] if re.fullmatch(r"[A-Z]{2}|\d{3}", x)), "")
            if reg:
                out[f] = reg
    return out


def territory_languages(cldr: Path) -> dict:
    """region -> [(language, official?, population %)] from CLDR territoryInfo."""
    root = ET.parse(cldr / "common" / "supplemental" / "supplementalData.xml").getroot()
    out = {}
    for t in root.iter("territory"):
        rows = []
        for lp in t.findall("languagePopulation"):
            st = lp.get("officialStatus", "")
            rows.append((lp.get("type", "").split("_")[0], st in ("official", "de_facto_official"),
                         float(lp.get("populationPercent", "0") or 0)))
        if rows:
            out[t.get("type")] = rows
    return out


def build_borrow(cldr: Path, numbers_dir: Path, out: Path, extra: dict) -> dict:
    """For every language without number rules of its own (CLDR locales, and the codes other components can serve),
    the language whose number words it borrows: the official language of its likely region that has number rules
    (wo -> fr, tw -> en, om -> am), else English. Also the code aliases (ISO 639-3 -> CLDR)."""
    alias = language_aliases(cldr)
    likely = likely_regions(cldr)
    terr = territory_languages(cldr)
    have = {p.stem for p in numbers_dir.glob("*.json")}
    cands = set(all_langs(cldr / "common" / "main"))
    for codes in extra.values():
        cands |= {alias.get(c, c) for c in codes}
    borrow = {}
    for lang in sorted(cands):
        if lang in have:
            continue
        reg = likely.get(lang, "")
        rows = sorted(terr.get(reg, []), key=lambda r: (not r[1], -r[2]))
        donor = next((r[0] for r in rows if r[0] in have and r[0] != lang), "en")
        borrow[lang] = {"from": donor, "region": reg or None}
    data = {"source": "cldr", "note": "numbers of a language without number rules, said in the official language of "
                                      "its likely region (CLDR likelySubtags / territoryInfo)",
            "alias": dict(sorted(alias.items())), "borrow": borrow,
            "known": {k: sorted({alias.get(c, c) for c in v}) for k, v in extra.items()}}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cldr", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "text" / "data" / "numbers"))
    ap.add_argument("--langs", default="all", help="'all' = every CLDR language with spellout rules")
    ap.add_argument("--locale-out", default=str(Path(__file__).resolve().parents[1] / "text" / "data" / "locale"))
    ap.add_argument("--locale-langs", default="all", help="'all' = every CLDR base locale")
    ap.add_argument("--extra-langs", default="", help='JSON {"component": [ISO 639-3 codes]}: languages other parts '
                    "can serve (AfricaTTS, OmniVoice), given number words borrowed from their region's language")
    a = ap.parse_args()
    print("numbers", build(Path(a.cldr), Path(a.out), a.langs.split(",")))
    print("locales", build_locales(Path(a.cldr), Path(a.locale_out), a.locale_langs.split(",")))
    prev = Path(a.out).parent / "borrow.json"
    extra = json.loads(Path(a.extra_langs).read_text()) if a.extra_langs else \
        (json.loads(prev.read_text()).get("known", {}) if prev.is_file() else {})   # the lists already shipped
    b = build_borrow(Path(a.cldr), Path(a.out), Path(a.out).parent / "borrow.json", extra)
    print("borrow", len(b["borrow"]), "languages,", len(b["alias"]), "aliases")


if __name__ == "__main__":
    main()
