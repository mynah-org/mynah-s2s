# G2P tables v2: provenance and status (in development)

**Purpose.** The phonetic frontend of the next phoneme models: labels chosen for phonological correctness, not for
agreement with earlier labels. No released model uses v2; a model trained on it must declare `"g2p_tables": "v2"`
in its manifest (and its profile), and ships its own `lexicon/` rebuilt with these tables.

**Independent implementation.** v2 is to be an implementation written independently of any third-party G2P, row by
row from each language's public spelling conventions.

> **PLACEHOLDER — zu, yo, ha, lg, rw.** The tables of these five languages are, for now, the reviewed tables of
> 2026-12 (v1 lineage plus the review fixes). Their first versions were tuned to reproduce africa-g2p 0.3.5 output,
> so their independence is NOT VERIFIED. They will be **replaced** by a separately developed clean-room
> implementation before any v2 model is released; until then they are for experiments only (e.g. the matched
> label-source micro-training) and must not ship with a model. Replacing them changes labels: every manifest,
> lexicon and evaluation made with these placeholders is regenerated with the replacement.

## Status per language

Maturity levels (from `README.md`): experimental < structurally validated (every output parses with the phonetic
feature segmenter, unit tests) < phonologically reviewed (independent review, fixes applied) < acoustically validated
< training validated (a model trained on them scored on held-out audio).

| lang | origin of the current table | maturity | note |
|---|---|---|---|
| zu | PLACEHOLDER (v1 lineage + review fixes) | structurally validated + phonologically reviewed | to be replaced (clean room) |
| yo | PLACEHOLDER (v1 lineage + review fixes) | structurally validated + phonologically reviewed | to be replaced (clean room) |
| ha | PLACEHOLDER (v1 lineage + review fixes) | structurally validated + phonologically reviewed | to be replaced (clean room) |
| lg | PLACEHOLDER (v1 lineage + review fixes) | structurally validated + phonologically reviewed | to be replaced (clean room) |
| rw | PLACEHOLDER (v1 lineage + review fixes) | structurally validated + phonologically reviewed | to be replaced (clean room) |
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
