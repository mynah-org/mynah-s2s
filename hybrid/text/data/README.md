# Text data of the number normaliser

- `numbers/<lang>.json`: spellout rules (CLDR RBNF syntax) read by `hybrid/text/rbnf.py`.
  - `"source": "cldr"`: converted from Unicode CLDR 46 `common/rbnf/<lang>.xml` by `hybrid/scripts/build_numbers.py`
    (plural rules from `common/supplemental/plurals.xml` / `ordinals.xml`); checked against ICU4J 76.1
    (`hybrid/tests/data/rbnf_golden.tsv`, `hybrid/tests/test_text_all_langs.py`).
  - `"source": "ours"`: written by this project's authors in the same syntax where CLDR has no rules (ha, ig, lg, rw,
    sn, xh, yo, zu) or where CLDR's are wrong (am: "two ten" for twenty). `"verified": false` until a native speaker
    has checked them.
- `locale/<lang>.json`: month and day names, decimal / group signs, currency names with their plural forms and long
  unit patterns, from CLDR 46 `common/main/<lang>.xml` (same script).

CLDR data: Unicode License v3 (`LICENSE-CLDR`). The spoken patterns (times, dates, the words for point, minus, at,
...) are in `hybrid/text/locales.py`.
