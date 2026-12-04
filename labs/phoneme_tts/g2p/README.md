# G2P rule tables, versioned

Spelling -> IPA rule tables (MIT) read by `rule_g2p.py` through `ipa_words.RuleG2P`. A phoneme model must be served
with the tables its training labels were made with, so the tables are versioned and a model names its version:

| version | folder | status | used by |
|---|---|---|---|
| v1 | `v1/` | FROZEN: byte-identical to the tables before versioning (`v1/SHA256SUMS`, checked by the tests) | every released phoneme model; the default |
| v2 | `v2/` | in development: the reviewed tables (2026-12); five packs to be replaced, see `v2/PROVENANCE.md` | only a model or profile that declares it |

How the version is chosen:
- serving (`hybrid/tts/phonemes`): the model folder's `manifest.json` key `"g2p_tables"`; absent = `v1` (every model
  released so far has no such key). An unknown version stops the start; a model is never served with other tables.
  The rule-table fallback for words a model's `lexicon/` lacks reads the same version.
- training / labelling (`ipa_words.py`, `build_lexicon.py`, `smoke_config.py`, `fleurs_eval.py`): `--g2p-tables v1|v2`,
  default `v1`; `recipe.py` passes it when a profile declares a top-level `"g2p_tables"`.
- freezing (`freeze.py --g2p-tables v2`) writes the key into the model's manifest.

The version also fixes the word split that goes with the tables: v2 keeps a Hausa leading `'y` (the letter ƴ), v1
strips it as a quote mark, as before. espeak-ng languages are not affected by the version.

Rules for changing tables: `v1/` never changes. A fix goes into the version under development (`v2/` until a model is
released with it), or into a new version folder once a released model depends on it. Each version has a
`PROVENANCE.md`.
