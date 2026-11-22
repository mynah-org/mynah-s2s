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
- `borrow.json`: for each language without number rules of its own (CLDR locales and the codes AfricaTTS and
  OmniVoice can serve, listed under `"known"`), the language its numbers are said in: the official language of its
  likely region (CLDR `likelySubtags` / `territoryInfo`), else English; and the ISO 639-3 -> CLDR code aliases.

## Rebuilding

Everything here is rebuilt from a CLDR release, deterministically:

```
python hybrid/scripts/build_numbers.py --cldr cldr-release-46     # numbers/, locale/, borrow.json
```

`"source": "ours"` files are kept; the `"known"` code lists are read back from the current `borrow.json` unless
`--extra-langs FILE` gives new ones. The ICU reference spellouts of the tests come from
`hybrid/scripts/icu_golden.js` (ICU4J 76.1 under Java 8's `jjs`); `hybrid/tests/data/rbnf_golden.tsv` keeps a subset.

The phoneme models' letter-to-sound rules (`rules/<lang>.json` in their HF repos) are rebuilt from their word tables
with `labs/phoneme_tts/train_context_g2p.py` (same seed, same files) and uploaded with
`labs/phoneme_tts/hf_upload_rules.py`; `labs/phoneme_tts/hf_upload_tables.py` copies one model's tables and rules
into the other's repo as tables only.
