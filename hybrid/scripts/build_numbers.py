"""Build the engine's number rules (hybrid/text/data/numbers/<lang>.json) from Unicode CLDR.

    python hybrid/scripts/build_numbers.py --cldr DIR [--out hybrid/text/data/numbers] [--langs it,en,...]

DIR is a CLDR release checkout (or its subset): ``common/rbnf/<lang>.xml`` (the spellout rule sets),
``common/supplemental/plurals.xml`` and ``ordinals.xml`` (plural categories the rules refer to). CLDR data is under
the Unicode License v3 (``LICENSE`` of the release, copied next to the output as LICENSE-CLDR). Languages CLDR has no
spellout rules for keep their hand-written file in the output folder (``"source": "ours"``), never overwritten.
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
                if value == "x,x":                       # the comma-decimal twin of x.x
                    continue
                body = re.sub(r";\s*$", "", (r.text or "").strip())
                rules.append([value, body] + ([r.get("radix")] if r.get("radix") else []))
            out[key] = rules
    return out


CURRENCIES = "EUR USD GBP CHF JPY KRW INR RUB PLN CZK TRY KES TZS UGX RWF NGN ZAR ETB GHS XOF".split()
UNITS = {"km": "length-kilometer", "m": "length-meter", "cm": "length-centimeter", "mm": "length-millimeter",
         "kg": "mass-kilogram", "g": "mass-gram", "l": "volume-liter", "ml": "volume-milliliter",
         "°C": "temperature-celsius", "%": "concentr-percent", "h": "duration-hour", "min": "duration-minute",
         "km/h": "speed-kilometer-per-hour", "GB": "digital-gigabyte", "MB": "digital-megabyte"}
UP = "↑↑↑"                                                 # CLDR: inherit from the parent locale


def _text(el):
    raw = (el.text or "") if el is not None else ""
    t = raw.strip() or raw                                 # a space-like symbol (fr group U+202F) is the value
    return "" if t == UP else t


def locale_data(main: Path, lang: str) -> dict:
    """Months, weekdays, number symbols, currency names (with plural forms) and long unit patterns of a CLDR locale,
    with ``root`` / the count-less name as the fallback of every inherited (↑↑↑) value."""
    root = ET.parse(main / f"{lang}.xml").getroot()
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
    sym = {}
    for tree in (root, base):
        s = tree.find(".//numbers/symbols[@numberSystem='latn']")
        for k in ("decimal", "group", "minusSign", "percentSign"):
            if k not in sym and _text(s.find(k) if s is not None else None):
                sym[k] = _text(s.find(k))
    out["symbols"] = sym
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
    for lang in langs:
        if not (main / f"{lang}.xml").is_file():
            continue
        (out / f"{lang}.json").write_text(json.dumps(locale_data(main, lang), ensure_ascii=False, indent=1) + "\n",
                                          encoding="utf-8")
        done.append(lang)
    return done


def build(cldr: Path, out: Path, langs: list) -> list:
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for lang in langs:
        src = cldr / "common" / "rbnf" / f"{lang}.xml"
        dst = out / f"{lang}.json"
        if not src.is_file():
            continue
        if dst.is_file() and json.loads(dst.read_text(encoding="utf-8")).get("source") == "ours":
            continue
        data = {"source": "cldr", "lang": lang, "rulesets": rbnf_rules(src),
                "plurals": plural_rules(cldr / "common" / "supplemental" / "plurals.xml", lang),
                "ordinals": plural_rules(cldr / "common" / "supplemental" / "ordinals.xml", lang)}
        dst.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
        done.append(lang)
    lic = cldr / "LICENSE"
    if lic.is_file():
        shutil.copy(lic, out / "LICENSE-CLDR")
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cldr", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "text" / "data" / "numbers"))
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--locale-out", default=str(Path(__file__).resolve().parents[1] / "text" / "data" / "locale"))
    ap.add_argument("--locale-langs", default=",".join(LANGS + "sn lg zu xh ha ig yo rw".split()))
    a = ap.parse_args()
    print("numbers", build(Path(a.cldr), Path(a.out), a.langs.split(",")))
    print("locales", build_locales(Path(a.cldr), Path(a.locale_out), a.locale_langs.split(",")))


if __name__ == "__main__":
    main()
