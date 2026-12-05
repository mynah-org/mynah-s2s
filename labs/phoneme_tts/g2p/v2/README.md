# Our African G2P rule tables, version 2 (MIT)

The tables of the next models (`g2p_tables: v2`); provenance and per-language status: `PROVENANCE.md`. The
released models use the frozen `../v1/`.

**zu yo ha lg rw are the clean-room packs (2026-12-04): their rules, provenance, ambiguities and fixtures are in
`packs/<lang>/` and `packs/REPORT.md`.** The review notes below about these five languages describe the earlier
(placeholder) tables they replaced and are kept as history; they apply as written to xh sn sw am and the untrained
tables.

`zu xh sn yo ha lg rw sw am` (`<lang>.csv`): spelling -> IPA rules for Zulu, Xhosa, Shona, Yoruba, Hausa, Luganda,
Kinyarwanda, Swahili and Amharic, read by `rule_g2p.py` (longest match left to right, lower case, hyphens dropped; an
apostrophe is read only where a table has a row for it; a foreign letter with a diacritic reads as its base letter).
Written for this repository from the languages' public spelling conventions; licensed like the repository (MIT).

Per language, optional files around the table include `<lang>.pre.json` (regex rewrites of the normalised spelling
before the rules: Hausa `'y` -> `ƴ` before a leading apostrophe is stripped; Yoruba prevocalic `n` -> `N`, a table row
read as alveolar n, so the vowel + n rows cannot take it) and `<lang>.rewrites.json` (regex rewrites of the IPA after
the rules: Swahili syllabic nasals and Amharic b lenition). `<lang>.post.json` contains explicit language-specific
postprocessing: Swahili's opt-in penultimate stress and Amharic's conservative sixth-order policy. For Hausa, `ipa_words.words_of(text, "ha")`
also keeps a leading `'y` that would otherwise be stripped as a quote mark.

The symbol choices (e.g. `ɡ`, `tʰ`, `ᵑǂ`, tone letters `˥ ˩` after the Yoruba vowel, `ä` for Yoruba *a*) are
explicitly versioned. The overnight matched adaptation measured whether the model could consume the v2 labels;
it did not retroactively change the historical model or prove every phonetic contrast. Check:

```bash
python labs/phoneme_tts/rule_g2p.py compare --map labs/phoneme_tts/g2p/v2/zu.csv --pairs DATA/zu --max-entries 100000
```

Before the 2026-12 review the tables reproduced the IPA the first African model was trained on (word agreement
zu 0.9999, ha 0.9999, rw 0.9999, lg 0.9997, yo 0.998). The review fixes below deliberately depart from it.

The matched v2 adaptation relabelled the nine African language streams in a frozen copy of Mixed23 `data_N`.
That candidate manifest is not the historical multilingual model: the historical Africa profile used rules for
`zu yo ha lg rw` and eSpeak-ng for `sw am`, with the other language stages recorded separately. No historical
checkpoint is being retroactively described as v2-trained. Labels are generated through `ipa_words.RuleG2P` (rules,
then regex rewrites, then the usual cleaning), with punctuation and symbols the phonetic-feature segmenter does not
read removed. Every relabelled segment parsed with the UPB feature segmenter in that run. Zulu and Xhosa clicks with
ᵑ / ᶢ need feature version 2, as before.

Word agreement with the earlier labels on the full training manifest (one entry per utterance, stress marks
ignored; tables after the 2026-12 review fixes; the column "before review" is the first relabel):

| lang | utterances | words | agreement | before review | where the tables now differ (all intended) |
|---|---|---|---|---|---|
| zu | 1,776 | 24,558 | 0.686 | 1.000 | `b` = ɓ, `ng` = ŋɡ, `x` click = ǁ (lateral), `mbh` = mbʱ |
| xh | 2,598 | 37,321 | 0.693 | 0.999 | `b` = ɓ, `ng` = ŋɡ, `nty` / `ndy` = ɲc / ɲɟ, `mbh` = mbʱ |
| sn | 1,880 | 29,249 | 0.808 | 1.000 | `mb` / `nd` = mb / nd (not implosive), `ng` = ŋɡ |
| yo | 1,886 | 44,332 | 0.816 | 1.000 | prevocalic `n` = n (was ŋ or taken into a nasal vowel); `ún` `ọ́n` ... = ũ˥ ɔ̃˥ (was u˥ŋ) |
| ha | 2,368 | 54,311 | 0.947 | 0.964 | `sh` = ʃ; `ts` = t͡sʼ; `'y` = ʔʲ again (the first relabel read it as j) |
| lg | 11,587 | 88,150 | 0.980 | 1.000 | `nny` = ɲː (was nɲ) |
| rw | 13,495 | 89,832 | 0.846 | 1.000 | `sh` = ʃ (was s h), `ng` / `nk` = ŋɡ / ŋk, `mb` = mb (was mβ) |
| sw | 14,954 | 156,135 | 0.968 | 0.969 | as before, plus class m̩ before ɟ ɡ d z (mji, mgeni, mdogo, mzuri) and `nk` = ŋk |
| am | 2,057 | 33,451 | 0.963 | 0.980 | as before (ህ = h), plus ጸ / ፀ series = t͡sʼ, ሏ = lwa |

Every relabelled segment parses with the UPB feature segmenter v2 (0 unknown characters in all nine languages).
New segments: ɓ (zu, xh), ǁ ǁʰ ǁʱ (zu, replacing ǂ), t͡sʼ (ha, am), ɲː (lg), n and the tone-bearing nasal vowels
ã˥ ã˩ ĩ˥ ĩ˩ ũ˥ ũ˩ ɛ̃˥ ɛ̃˩ ɔ̃˥ ɔ̃˩ (yo). A model trained on the earlier labels reads the old symbols: the new labels are
for the next training run.

Table fixes made for the relabel:
- `ha`: `y` = j, `g` = ɡ, `sh` = ʃ, `ƴ` = ʔʲ.
- `lg`, `rw`, `zu`, `xh`, `yo`: an apostrophe is dropped, not read as a glottal stop. It marks elision in these
  orthographies or is a quote mark.
- `lg`: `ng'` = ŋ; the look-alike letters ղ and η read as ŋ.
- `am`: the ejective mark is ʼ (was a backtick); the Latin letters c, y and q have readings.
- `sw`: `sw.rewrites.json` adds the syllabic nasal; `sw.post.json` restores predictable penultimate stress only when
  `keep_stress=True` / `--keep-stress` is requested.
- `am`: `am.post.json` preserves a standalone/initial sixth-order nucleus, drops only an ambiguous word-final `ɨ`
  when another vowel is present, and records the reviewed consonant-only reading of `አስተማሪ`. Internal sixth-order
  cases without lexical or acoustic evidence remain unresolved.

Fixes from the independent table review (2026-12), each covered by `test_rule_tables_review_fixes_2026_12`:
- `zu`, `xh`: plain `b` = ɓ (implosive), `mb` = mb, `bh` = bʱ, `mbh` = mbʱ; `ng` = ŋɡ (the click rows `ngc ngq ngx`
  stay longer matches); `zu` click letter `x` = lateral ǁ (`x xh gx nx ngx`); `xh` `nty ntyh ndy` = ɲc ɲcʰ ɲɟ.
- `sn`: `mb` = mb, `nd` = nd (prenasalised oral stops, not implosive), with `mbh mbv ndh ndz ndzv ndy` kept as before;
  `ng` = ŋɡ (`n'` = ŋ unchanged).
- `rw`: `sh` = ʃ (`shw` unchanged), `nk` = ŋk, `ng` = ŋɡ, `mb` = mb (`mbw` / `mby` keep their earlier reading).
- `lg`: `nny` = ɲː. `ha`: `ts` = t͡sʼ; `'y ’y ‘y ʼy` = ƴ (ʔʲ), also word-initially (`ha.pre.json`).
- `sw`: `nk` = ŋk (`nkh` = nx for loans); class m̩ before ɟ ɡ d z (`mbwa mvua ndio nj ng` stay prenasalised).
- `am`: ጸ / ፀ series = t͡sʼ (with ፂ ፄ added), ሏ = lwa, missing syllabograms added (ጬ ጯ ዠ ዤ ዧ, the ሐ ሠ ኀ ኸ ዐ ጰ
  series), the ፣ row removed.
- `yo`: prevocalic `n` = n; a vowel with an acute / grave before a non-prevocalic n = the tone-bearing nasal vowel;
  the duplicate `ẹ́n` row removed.
- Untrained tables: `ny ln ff kam wo` `ng` = ŋɡ; `wo` plain `e o` = ɛ ɔ, `ee oo` = ɛː ɔː, `ée óo` = eː oː; `ln` grave
  vowels = low tone; `ig` apostrophe no longer read as ʔ. Their broad agreement figures below predate these fixes.

Open debt (recorded, not implemented):
- `lg` vowel length not written before NC clusters and after C + glide (needs morphology); `ng'` that is elided
  `nga` (read ŋ, should be ŋɡ + vowel).
- `am` internal sixth order: C vs Cɨ still needs a broader lexicon or syllabification; intervocalic b -> β policy; Latin-script spans.
- Tone policies (unwritten tone in zu xh sn ha lg rw; Yoruba syllabic nasals m̩ n̩ with their tone, mid tone, doubled
  marks); Swahili phrase-level stress and loan/hiatus exceptions; Hausa unit labialised / palatalised velars and hooked-letter restoration.
- `sn` whistled `sv zv tsv dzv` (labialised proxy) and `pf bv` as affricates: both wait for the feature-encoder
  change below (a tied p͡f keeps only the labiodental place).
- Numerals (expand per language or flag), punctuation inside words (Ethiopic comma ፣ as a boundary), foreign spans,
  a per-word status carried through the relabel.
- UPB feature encoder (versioning needed): v1 splits ᵑ / ᶢ click prefixes and ç into unknown segments (pin v2);
  tied affricates keep only the release place (t͡ʃ = c͡ʃ, d͡ʒ = ɟ͡ʒ, p͡f has no bilabial onset), tied double stops
  lose their order (k͡p = p͡k); Chao tone letters keep only the endpoints; Yoruba ä is front a + centralised.
- The experimental Kabyle and Arabic donor G2Ps live with their research runs, not here; their review fixes are
  versioned there (new files, new manifests) so running experiments keep their frozen labels.

## Maturity, provenance, ambiguity

Maturity levels: experimental < structurally validated (every output parses with the feature segmenter, unit tests)
< phonologically reviewed (independent review, fixes applied) < acoustically validated (labels checked against audio)
< training validated (a model trained on them scored on held-out audio). Phonological correctness decides a row, not
agreement with earlier labels or espeak-ng.

| tables | level today |
|---|---|
| zu lg | structurally reviewed; **TESTED/PASS** for the measured 3cab5b8 matched CER gate; contrast cells remain INCONCLUSIVE and release validation is open |
| xh | structurally reviewed; **TESTED/PASS** for the measured 3cab5b8 matched CER gate; contrast cells remain INCONCLUSIVE and release validation is open |
| sn rw yo ha sw am | structurally reviewed; **TESTED/INCONCLUSIVE** or **TESTED/FAIL** in the measured 3cab5b8 campaign as recorded in `research/upb/reviews/20261205_report_update/G2P_COMPATIBILITY_MATRIX.md` |
| ny ig wo ln nso ff kam umb | experimental (reviewed; only the clear fixes applied; no audio, no training) |
| Kabyle, Arabic donor G2Ps (v2, research runs) | experimental |

The measured 3cab5b8 matched micro-training is evidence for that exact table
revision only. It returned per-language results rather than a blanket promotion:
`zu`, `xh` and `lg` passed the CER non-inferiority gate; `sn`, `rw`, `ha`,
`sw` and `am` were inconclusive; `yo` failed the preregistered duration gate.
No changed phonetic contrast has an independent calibrated acoustic result.
Thus a table can be TESTED without being a release-validated or universally
acoustically validated table. The exact manifest, checkpoint, label hashes and
metrics are in `research/upb/reviews/20261205_report_update/G2P_COMPATIBILITY_MATRIX.md`.

Provenance: every table is our own rules, written from each language's public spelling conventions (MIT). No
third-party table data is recorded as copied in; row-level independence is NOT VERIFIED for zu yo ha lg rw, whose
first versions were tuned until they reproduced africa-g2p 0.3.5 output word for word. Used only to measure, never
copied: the earlier training labels (africa-g2p 0.3.5 for zu yo ha lg rw, espeak-ng 1.51 for sw am), espeak-ng
(symbol conventions, reference IPA), WikiPron (Wiktionary data), and the reference G2Ps of `g2p_reference.py`.

Unresolved by the spelling (labels carry no claim): lexical tone where unwritten (zu xh sn ha lg rw ny ig ff kam umb;
Yoruba mid tone and syllabic nasals), vowel and consonant length where unwritten (Hausa, Luganda before NC and after
C + glide), Hausa hooked letters typed plain (ɓ ɗ ƙ ƴ cannot be restored from plain b d k y), Amharic internal sixth order
(C vs Cɨ) and gemination, Swahili phrase-level stress and loan/hiatus exceptions, dialect choices (Nguni plain-stop phonation, Wolof a / à, Northern Sotho e / o
heights, Kamba ky / sy, Umbundu j). The default reading is documented, never presented as verified.

Feature-v2 collision audit (2026-12-04, report only): the 161 distinct segments the 17 tables, their rewrites and the
two donor G2Ps can emit map to 161 distinct UPB feature-v2 vectors (no collision; no unknown character). Collisions
exist only against phones the tables do not emit (t͡ʃ = c͡ʃ, d͡ʒ = ɟ͡ʒ, k͡p = p͡k, ɡ͡b = b͡ɡ, a˥˩ = a˥˧˩), and pf
written as two segments keeps both places. Encoder changes are versioned separately.

## Cross-check against another G2P (first written as untrained tables)

`xh`, `sn`, `ny`, `ig`, `wo`, `ln`, `nso`, `ff`, `kam`, `umb`: same symbol conventions, written from each language's
spelling. They are cross-checked on the words of the language's FLEURS transcripts against another G2P
(`g2p_reference.py`, then `rule_g2p.py compare --pairs-json ... --broad`: a broad comparison, since another G2P
writes other conventions). Broad word agreement (measured before the 2026-12 review fixes) and the open points:

| lang | broad agreement | open points (where the reference differs; ours kept unless noted) |
|---|---|---|
| xh | 0.85 | `x` = ǁ (lateral click, correct for Xhosa); `ng` now ŋɡ (reference ŋ) |
| sn | 0.89 | `ng` now ŋɡ (reference ŋ): to check with a native speaker |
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
conventions. One real error found: the Yoruba table nasalised a vowel before n + vowel (o-ni read as õ-i), as the
IPA the first model was trained on does; fixed in the 2026-12 review (n + vowel = n).
