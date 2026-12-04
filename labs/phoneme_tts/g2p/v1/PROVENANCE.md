# G2P tables v1: provenance (frozen)

**What this folder is.** The rule tables exactly as they were in `labs/phoneme_tts/g2p/` before the tables were
versioned (identical at the local `main` and the published `main`; `SHA256SUMS` lists every file, the tests check
it, and `README.md` is the folder's README of that time, kept unchanged: its commands name the old path
`labs/phoneme_tts/g2p/<lang>.csv`, now `labs/phoneme_tts/g2p/v1/<lang>.csv`). Nothing here is edited again.

**Who depends on it.** The released phoneme models are served with these tables (their manifests carry no
`"g2p_tables"` key, so serving selects v1): the multilingual model (Mixed23, tag `v3-mixed23-n-14250`), the African
model (AFR7, `africa-a6-11000`), and the UPB encoders built on the Mixed23 backbone (UPB-23). Serving reads the
model's word tables first (`lexicon/<lang>.tsv`); these rule tables give the IPA of words a lexicon lacks.

## Where the training labels of the released models came from

- **zu, yo, ha, lg, rw**: the first frontend's labels were produced at training time by **africa-g2p 0.3.5**
  (Apache-2.0 code; its rule tables are published "for research and language-technology use"). The v1 tables were
  written for this repository (MIT) afterwards, so that serving reproduces those labels without africa-g2p: word
  agreement with the training IPA on the training text zu 0.9999, ha 0.9999, rw 0.9999, lg 0.9997, yo 0.998
  (`README.md`). They were tuned until they reproduced that output, so row-level independence from africa-g2p's
  tables is NOT VERIFIED.
  The v1 tables therefore reproduce the training labels **including their known errors**: Zulu click letter `x`
  written ǂ (Zulu x is lateral ǁ), plain Nguni `b` written b (implosive ɓ), `ng` written nɡ, Yoruba onset n
  written ŋ or merged into a nasal vowel, Hausa `sh` read s + h and `ts` without the ejective, Kinyarwanda `sh`,
  Luganda `nny` = nɲ. These stay, because the released weights were trained on them.
- **sw, am**: training labels from **espeak-ng 1.51** (with word stress for the stress-keeping models). `sw.csv`,
  `am.csv` and `am.rewrites.json` are not the training G2P: they are the serving fallback for words a model's
  lexicon lacks (approximations of the espeak-ng labels).
- **xh, sn** (Mixed23 only): labelled with these tables themselves (`xh.csv`, `sn.csv`; the multilingual model's
  `v3` revision ships byte-identical copies under `g2p/`).
- **ny, ig, wo, ln, nso, ff, kam, umb**: no model was trained with them.

## Known variant (recorded, not resolved here)

The lab code snapshot of the phoneme-training branch used for the Mixed23 evaluations carries a later edit of the
zu yo ha lg rw tables (an apostrophe dropped instead of read as ʔ; Hausa `y` = j, `ƴ` / `'y` = ʔʲ, `g` = ɡ; Luganda
`ng'` and the look-alike letters ղ η = ŋ). Those evaluations synthesised with that variant; serving with the engine
uses v1. Which of the two agrees better with the africa-g2p training labels on the affected words is NOT VERIFIED.
