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
