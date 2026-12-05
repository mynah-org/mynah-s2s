# G2P v2 frontend and language packs

G2P v2 is an independently authored, versioned spelling-to-IPA frontend for
phoneme-input speech experiments. It contains rules and postprocessors, not a
speech checkpoint. A model trained with these tables must declare
`g2p_tables: v2` and provide a matching lexicon manifest.

## Scope and status

The tables are MIT-licensed repository-authored code and data. The five packs
under `packs/` (Zulu, Yoruba, Hausa, Luganda and Kinyarwanda) were implemented
in a clean-room workflow and include their fixtures, ambiguity notes and
provenance. Xhosa and Shona have reviewed repository-authored rules. Swahili
and Amharic include reviewed rule revisions and opt-in postprocessors. Chichewa,
Igbo, Wolof, Lingala, Northern Sotho, Fula, Kamba and Umbundu remain
experimental.

Structural and phonological checks passed for the reviewed packs. This does not
claim acoustic or training validation for every language. In particular,
Swahili and Amharic require matched adaptation and independent acoustic
evaluation for their changed contrasts; no checkpoint is represented here as
trained on the final v2 frontend.

## Provenance boundary

Historical checkpoints and historical labels retain their original lineage.
They are not relabelled as v2-trained. The current frontend does not require
AfricaG2P or AfricaTTS at runtime. eSpeak-ng-backed runtime paths, where used
by a consuming application, retain the applicable upstream licensing notice;
they are distinct from these repository-authored MIT tables.

## Use

Select the tables explicitly in a dataset/model manifest:

```json
{"g2p_tables": "v2"}
```

Review `PROVENANCE.md` and the per-pack `PROVENANCE.md` / `AMBIGUITY.md` files
before using an experimental pack in training or a commercial release.
