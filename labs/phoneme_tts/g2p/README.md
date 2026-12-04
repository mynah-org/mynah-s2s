# Our African G2P rule tables (MIT)

`zu.csv`, `ha.csv`, `rw.csv`, `lg.csv`, `yo.csv`: spelling -> IPA rules for Zulu, Hausa, Kinyarwanda, Luganda and
Yoruba, read by `rule_g2p.py` (longest match left to right, lower case, hyphens dropped, an apostrophe inside a word
read as a glottal stop; a foreign letter with a diacritic reads as its base letter). Written for this repository
from the languages' public spelling conventions; licensed like the repository (MIT). espeak-ng reads Swahili and
Amharic, so they keep espeak-ng.

The symbol choices (e.g. `ɡ`, `tʰ`, `ᵑǂ`, tone letters `˥ ˩` after the Yoruba vowel, `ä` for Yoruba *a*) follow the
IPA the African phoneme model was first trained on, so the tables replace that G2P without retraining. Check:

```bash
python labs/phoneme_tts/rule_g2p.py compare --map labs/phoneme_tts/g2p/zu.csv --pairs DATA/zu --max-entries 100000
```

Word agreement with the training IPA on the training text: zu 0.9999, ha 0.9999, rw 0.9999, lg 0.9997, yo 0.998
(the Yoruba rest is mostly doubled tone marks in the source text).

Re-measured on the full multilingual training manifest, one entry per utterance. The tables now generate these
languages' training labels directly (relabel, 2026-12):

| lang | utterances | words | word agreement with the earlier labels | difference |
|---|---|---|---|---|
| zu | 1,776 | 24,155 | 0.9993 | |
| yo | 1,886 | 42,656 | 0.9989 | doubled tone marks |
| lg | 11,587 | 86,863 | 0.9999 | |
| rw | 13,495 | 87,964 | 0.9999 | |
| ha | 2,368 | 53,802 | 0.964 | deliberate: `sh` = ʃ; earlier labels kept the spelling `sh` |

Table fixes made for that relabel:
- `ha`: `y` = j, `g` = ɡ, `sh` = ʃ, `ƴ` = ʔʲ.
- `lg`: an apostrophe marks elision and is dropped, not read as a glottal stop; `ng'` = ŋ.
- `rw`: the apostrophe marks elision and is dropped.

Open point: a Hausa word written with a leading `'y` (for ƴ) loses the apostrophe before the rules run, so it reads as
j (81 words).

## Tables for languages no model was trained on yet

`xh`, `sn`, `ny`, `ig`, `wo`, `ln`, `nso`, `ff`, `kam`, `umb`: same symbol conventions, written from each language's
spelling. They are cross-checked on the words of the language's FLEURS transcripts against another G2P
(`g2p_reference.py`, then `rule_g2p.py compare --pairs-json ... --broad`: a broad comparison, since another G2P
writes other conventions). Broad word agreement and the open points:

| lang | broad agreement | open points (where the reference differs; ours kept unless noted) |
|---|---|---|
| xh | 0.85 | `ng` = ŋɡ (reference ŋ); `x` = ǁ (lateral click, correct for Xhosa) |
| sn | 0.89 | `ng` = ŋɡ (reference ŋ): to check with a native speaker |
| ny | 0.97 | loanword `c` |
| ig | 0.94 | reference drops `gb` / `kp` after `m`; tones as Yoruba (˥ ˩) |
| wo | 0.9997 | |
| ln | 0.98 | loanword `c`, `j` |
| nso | 0.53 | plain `e` / `o`: reference reads them as i / u; ours e / o (ê ô = ɛ ɔ): to check |
| ff | 0.86 | `j` = ɟ (reference dz) |
| kam | 0.72 | reference partly drafted by a language model; `ĩ ũ` = e o, `ky` `sy`: low confidence |
| umb | 0.96 | `j` |

A table is final for a language only after a model trained with it is scored on held-out audio (FLEURS WER).

## Check against WikiPron (Wiktionary pronunciations)

`rule_g2p.py compare --pairs-tsv <wikipron>.tsv --broad` scores a table on WikiPron's word pronunciations (an
independent reference; WikiPron code Apache-2.0, its data under Wiktionary's terms: used to measure, never copied
into the tables). Broad word agreement: zu 0.83, xh 0.80, ha 0.87, yo 0.90, ny 0.59. Most differences are
allophones the spelling does not write (Zulu intervocalic k as a voiced stop, Chichewa l / r) or narrow-vs-broad
conventions. One real error found: the Yoruba table nasalises a vowel before n + vowel (o-ni read as õ-i), as the
IPA the model was trained on does; keep it for that model, fix it (n + vowel = n) before the next training run.
