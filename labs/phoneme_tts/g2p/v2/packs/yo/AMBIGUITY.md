# Yoruba (yo) — what the spelling does not determine

Convention: unspecified = **unmarked** (no tone letter). Classes: P predictable allophony, R recoverable from the
environment (modelled), A genuine ambiguity.

| Feature | Class | Default (`yo.pre.json`) | `fullymarked` variant | Flag |
|---|---|---|---|---|
| Tone of an unmarked nucleus | A (regime-dependent) | unspecified | ˧ if the word has a mark | — |
| All-mid word (no mark anywhere) | A | unspecified | unspecified | — |
| Repeated identical tone mark | input defect | collapsed | collapsed | `yo_duplicate_tone_mark` (49 corpus tokens) |
| Two different marks on one nucleus | A | first mark wins | first mark wins | `yo_conflicting_tone_marks` (11) |
| Missing underdots (awon for àwọn) | A | e o oral; en on → ɛ̃ ɔ̃ | same | — |
| an [ã]~[ɔ̃] | P | ã | ã | — |
| Nasality after m / n onsets | P | oral | oral | — |
| Syllabic nasal place | R (assimilation) | n̩ m̩ ŋ̩ | same | — |
| Vowel length | written as two vowels with tones (náà) | two nuclei | same | — |
| Loan codas / foreign spans | A | read natively | same | routing upstream |
| Punctuation / numerals | — | stripped / upstream | same | — |
