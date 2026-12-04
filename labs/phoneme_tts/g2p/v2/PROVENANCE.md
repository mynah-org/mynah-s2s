# G2P tables v2: provenance and status (in development)

**Purpose.** The phonetic frontend of the next phoneme models: labels chosen for phonological correctness, not for
agreement with earlier labels. No released model uses v2; a model trained on it must declare `"g2p_tables": "v2"`
in its manifest (and its profile), and ships its own `lexicon/` rebuilt with these tables.

**Independent implementation.** v2 is to be an implementation written independently of any third-party G2P, row by
row from each language's public spelling conventions.

**zu, yo, ha, lg, rw: independent clean-room implementation (integrated 2026-12-04).** Written in isolation from
the earlier tables, the earlier training labels and any third-party G2P table, from each language's public spelling
conventions; per-rule-group sources in `packs/<lang>/PROVENANCE.md`, unresolved readings in
`packs/<lang>/AMBIGUITY.md` (with per-word flags, `packs/tools/flags.py`), fixtures in `packs/<lang>/fixtures.tsv`
(build record: `packs/REPORT.md`, `packs/tools/`). Passed an independent review (791 tests, 0 unknown characters and
0 feature collisions under UPB feature v2). They replace the placeholder tables of the first v2 draft (v1 lineage +
review fixes), which no model was trained on. Yoruba: `yo.pre.json` is the default; `packs/yo/yo.pre.fullymarked.json`
is an alternative only for a corpus declared fully tone-marked (not loaded by RuleG2P).

## Status per language

Maturity levels (from `README.md`): experimental < structurally validated (every output parses with the phonetic
feature segmenter, unit tests) < phonologically reviewed (independent review, fixes applied) < acoustically validated
< training validated (a model trained on them scored on held-out audio).

| lang | origin of the current table | maturity | note |
|---|---|---|---|
| zu | clean-room pack (`packs/zu/`) | structurally validated + phonologically reviewed | flags: `packs/tools/flags.py` |
| yo | clean-room pack (`packs/yo/`) | structurally validated + phonologically reviewed | flags: `packs/tools/flags.py` |
| ha | clean-room pack (`packs/ha/`) | structurally validated + phonologically reviewed | flags: `packs/tools/flags.py` |
| lg | clean-room pack (`packs/lg/`) | structurally validated + phonologically reviewed | flags: `packs/tools/flags.py` |
| rw | clean-room pack (`packs/rw/`) | structurally validated + phonologically reviewed | flags: `packs/tools/flags.py` |
| xh | written for this repository + review fixes | structurally validated + phonologically reviewed | |
| sn | written for this repository + review fixes | structurally validated + phonologically reviewed | |
| sw | written for this repository + review fixes (`sw.rewrites.json`) | structurally validated + phonologically reviewed | replaces espeak-ng labels; no word stress |
| am | written for this repository + review fixes (`am.rewrites.json`) | structurally validated + phonologically reviewed | replaces espeak-ng labels; no word stress |
| ny ig wo ln nso ff kam umb | written for this repository; only clear fixes applied | experimental | no audio, no training |

None is acoustically or training validated yet. The training check is the matched micro-training (two twin
fine-tunes that differ only in the label source of the nine African languages): a table reaches "training
validated" only through its preregistered decision, and only for the version it was run with.

Used only to measure, never copied into the tables: the earlier training labels (africa-g2p 0.3.5 for zu yo ha lg
rw, espeak-ng 1.51 for sw am), espeak-ng, WikiPron (Wiktionary data) and the reference G2Ps of `g2p_reference.py`.
