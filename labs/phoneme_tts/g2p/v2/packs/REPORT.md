# Clean-room G2P packs: zu, yo, ha, lg, rw (2026-12-04)

The implementer wrote these packs in isolation. It read only `engine/`, `CHECKLIST.md` (phonological points to verify)
and `corpus_words/` (orthography only). Its sources were its own linguistic knowledge plus one Wikipedia article per
language (accessed 2026-12-04; used for facts, never copied). No third-party G2P table and no historical label was
used. Per-rule-group sources are in each `PROVENANCE.md`; unresolved features are in `AMBIGUITY.md`.

| lang | rules | emitted segments | unknown (UPB v2) | v2 collisions | characters without a rule (tokens) | fixtures |
|---|---|---|---|---|---|---|
| zu | 94 | 56 | 0 | 0 | 13 (ü á ú) | 45 |
| yo | 172 | 105 | 0 | 0 | 21 (ü ë õ ṛ) | 44 |
| ha | 123 | 81 | 0 | 0 | 22 (ü õ ã) | 43 |
| lg | 112 | 47 | 0 | 0 | 0 | 43 |
| rw | 156 | 80 | 0 | 0 | 0 | 43 |

`pytest packs`: 441 passed. The tests cover the fixtures exactly and check that every emitted segment parses under
UPB feature v2. Only ɡ U+0261 and ʼ U+02BC are emitted; affricate tie bars are emitted by the rules.

## Main decisions

**Zulu**
- c / q / x are clicks in five series (x ǁ, xh ǁʰ, gx ᶢǁʱ, nx ᵑǁ, ngx ᵑǁʱ).
- Plain p t k are ejectives; tsh is t͡ʃʼ.
- b is ɓ and bh is bʱ; mb, mbh are mb, mbʱ.
- ʱ is used only where the spelling contrasts slack voice.
- The um- prefix gives syllabic m̩.

**Yoruba**
- Tones ˥ ˩ ˧ and contours. The mid tone ˧ is marked only in words that carry at least one tone mark.
- Nasal vowels come from vowel + n; prevocalic n stays an onset.
- Syllabic nasals take the place of the next consonant and carry the tone.
- gb is ɡ͡b, p is k͡p, j is ɟ.

**Hausa**
- ɓ ɗ as written; ƙ is kʼ; ts is t͡sʼ.
- 'y and its variants are ƴ, read j̰. Any other apostrophe is ʔ.
- kʷ / kʲ series as single consonants; geminates get ː; r is ɽ; f is ɸ.
- Tone and length are not marked; hooked letters typed plain are not restored.

**Luganda**
- Implicit vowel length is marked ː before NC and after C + w / y, with the exceptions documented.
- Initial ng' + vowel is ŋɡ (the elided nga); ng' elsewhere is ŋ.
- k and g are c and ɟ before i / y.
- nny is ɲː; ŋŋ is ŋː.

**Kinyarwanda**
- cy / jy / shy are c / ɟ / ç; pf is p͡f; ts is t͡s; j is ʒ; b is β except after m.
- C + w is written Cʷ and C + y is written Cʲ. This is an encoding choice; the surface stop insertion (rw as [ɾɡw]) is
  documented as an alternative.

## Divergences from the review checklist (documented)

- Zulu ʱ is restricted to the slack-voice contrast.
- Kinyarwanda uses Cʷ / Cʲ.
- Yoruba mid tone is marked only in tone-marked words.
- The Yoruba syllabic nasal before a labial-velar is simplified to ŋ̩.

## Left to the pipeline, not the packs

Numerals, splitting at punctuation, linking back to the manifest, and routing of foreign words.

## Update after the independent pack review (2026-12-04 night)

The review (`PACK_REVIEW.md`, `PACK_FIXES.tsv`) found 10 blocking pack issues, plus fixture and provenance items.
All are applied:
- ZU3: um- is syllabic only in listed contexts.
- YO1–YO4: unmarked tone is unspecified by default (a separate pre-rule set exists for fully marked corpora); macrons
  are tone marks; duplicated marks are collapsed and conflicting ones flagged; written ḿ m̀ m̄ give m̩.
- HA3–HA5: quotes vs 'y; ʼ → ʔ; nky / ngy / nƙy; the length + tone convention.
- LG2, LG4: word-finality is computed after punctuation; initial ng' → ŋ, flagged.
- Fixtures and DOC2.

| | result |
|---|---|
| tests | 791 passed |
| unknown symbols | 0 |
| baseless segments | 0 |
| v2 collisions | 0 |
| punctuation invariance | holds |

Per-word ambiguity flags (`tools/flags.py`):

| flag | words |
|---|---|
| zu, unresolved m | 156 |
| yo, repeated / conflicting tone | 60 |
| ha, quote pairs | 4 |
| lg, initial ng' | 166 |

These must be routed or excluded for feature-targeted cells.

Encoder limits, with the packs unchanged:
- UP4: p͡f has no bilabial closure;
- UP5: the ᵑ click prefix shares "nasalized" with nasal vowels.

The pipeline items (PIPE1 / PIPE2 / UP2 / UP3) are handled in the engine.
