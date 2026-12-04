# Zulu (zu) — what the spelling does not determine

Convention: an unspecified feature is **left unmarked** (no tone letter, no ː). Unmarked = no claim.
Classes: **P** predictable allophony (not modelled unless stated); **R** recoverable from a structural environment
(modelled); **A** genuine ambiguity needing lexical / prosodic / morphological information.

| Feature | Class | Default | Flag |
|---|---|---|---|
| Tone | A | no tone letters | — |
| Penultimate vowel length | P (prosodic) | no ː | — |
| Mid-vowel raising [e o] | P | ɛ ɔ | — |
| Syllabic m in the recognised contexts (see PROVENANCE) | R | m̩ | — |
| Syllabic m elsewhere (m + non-labial consonant outside those contexts) | A | plain m | `zu_unresolved_syllabic_m` (156 corpus tokens) |
| Morpheme boundary inside a digraph (n+g, n+h) | A | longest digraph | — |
| Foreign c q x r | A | read as clicks / trill | routing upstream |
| Depressor phonation on d g v z j dl hh mb | P | voiced, no ʱ | — |
| Medial k [ɠ]~[ɡ̊] | P | kʼ | — |
| Accented / foreign letters (ü á ú) | — | engine base-letter fallback | — |
| Punctuation / numerals | — | stripped by the first pre-rule / expanded upstream | — |
