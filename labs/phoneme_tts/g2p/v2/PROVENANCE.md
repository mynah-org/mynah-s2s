# G2P tables v2: provenance and status (in development)

**Purpose.** The phonetic frontend of the next phoneme models: labels chosen for phonological correctness, not for
agreement with earlier labels. No released model uses v2; a model trained on it must declare `"g2p_tables": "v2"`
in its manifest (and its profile), and ships its own `lexicon/` rebuilt with these tables.

**Independent implementation.** v2 is an implementation written from each language's public spelling conventions.
The source-owned rules and postprocessors are not copied from a third-party table. The five clean-room packs retain a
separate caveat: their integrated first versions were tuned against historical AfricaG2P output, so row-level
independence is not asserted until that history is fully audited.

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
| sw | written for this repository + review fixes (`sw.rewrites.json`, `sw.post.json`) | structurally validated + phonologically reviewed; prior table revision TESTED/INCONCLUSIVE | replaces historical eSpeak labels in the candidate relabel; current opt-in stress postprocess was not in the matched run |
| am | written for this repository + review fixes (`am.rewrites.json`, `am.post.json`) | structurally validated + phonologically reviewed; prior table revision TESTED/INCONCLUSIVE | ejective rows were in the matched run; current sixth-order rewrite/postprocess was not |
| ny ig wo ln nso ff kam umb | written for this repository; only clear fixes applied | experimental | no audio, no training |

The matched micro-training is not a blanket validation. It measured the exact
`3cab5b8` revision with twin 2,000-step fine-tunes from the same Mixed23 N@14250
checkpoint. `zu`, `xh` and `lg` passed the prespecified CER non-inferiority gate;
`sn`, `rw`, `ha`, `sw` and `am` were inconclusive; `yo` failed the duration gate.
The changed phonetic contrasts had no calibrated independent acoustic evaluators.
See the reconciled matrix for exact manifests, hashes, metrics and release gates.

## Postprocess provenance (2026-12-05)

- `sw.post.json`: the postprocessor is our implementation of the documented Standard Swahili penultimate-stress
  convention. It is opt-in and does not alter the stress-free v2 training labels. The stress mark is placed before
  the onset of the selected penultimate syllable, including a syllabic nasal nucleus. The implementation was checked
  against the independent table review and the Swahili Language Handbook; no external code or table was copied.
- `am.post.json`: the sixth-order handler and the `አስተማሪ` exception are our conservative implementation of the
  ambiguity documented in the independent review. The design is consistent with the published observation that the
  sixth-order fidel can be pronounced or vowelless depending on context; it is not a claim that the spelling-only
  heuristic resolves Amharic generally. No external code, lexicon or audio was copied.
- Both postprocessors are frontend-only, versioned with v2, and remain below acoustic/training validation maturity.

Used only to measure, never copied into the tables: the earlier training labels (africa-g2p 0.3.5 for zu yo ha lg
rw, espeak-ng 1.51 for sw am), espeak-ng, WikiPron (Wiktionary data) and the reference G2Ps of `g2p_reference.py`.
