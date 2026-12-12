# Related projects

mynah-s2s is one of several independent projects. They are separate repositories and are developed separately.

| project | owns | where |
|---|---|---|
| **mynah-s2s** (this repository) | runtime integration; streaming inference; serving and performance; duplex speech-to-speech (engines, web UI) | https://github.com/mynah-org/mynah-s2s |
| **UPB** — Universal Phonetic Backbone | phonetic representation learning; training and acquisition; the phonetic encoder; research checkpoints; model consolidation and releases | https://github.com/mynah-org/upb (start at its `AGENTS.md`, `STATE.md`; boundaries: `docs/ECOSYSTEM.md`) |
| **STIT** — Speech Training Integrity Toolkit | reusable phonetic and acoustic analysis; evaluator calibration; identity and modifier measurements; dataset and supervision integrity; completion and EOS diagnostics; regression and evaluation tooling | https://github.com/mynah-org/mynah-stit (start at its `AGENTS.md`, `docs/related-projects.md`) |
| model and checkpoint releases | published weights with their model cards | Hugging Face, under the organisation's account |

UPB develops its model on two tracks: supervised expansion (new languages from real speech with replay; one shared
checkpoint promoted generation by generation) and compositionality research. Only a PROMOTED and PUBLISHED
generation reaches this runtime, with its inference export, loader contract and capability matrix; research
checkpoints of either track never do. STIT is the model-agnostic analysis toolkit both projects use (dataset
checks, coverage and selection, calibrated measurements, regression gates).

How they relate:
- mynah-s2s does not contain UPB code and does not depend on it. The phoneme TTS path here (`labs/phoneme_tts`) uses
  its own G2P front end; where its documents mention the "UPB feature segmenter" they refer to the phonetic feature
  schema defined in the UPB repository, used there as a compatibility check for the G2P tables.
- Paths of the form `research/upb/...` in older documents of this repository refer to the UPB repository's root.
- UPB uses STIT for measurements; mynah-s2s uses STIT for pre-training data checks. Neither is a hard dependency of
  this runtime.
- A model moves from UPB research to this runtime only as a PUBLISHED release with its model card, an inference
  export and a reproducible inference example (UPB's release policy). The runtime never reads UPB's training tree.
  State today: the UPB research preview `v0.1.0` (phonetic encoders that drive the frozen Mixed23 phoneme backbone) is
  public and its minimal script uses this repository's phoneme serving code; no UPB-native model (backbone trained
  with the UPB encoder) is released, and this runtime has no loader for one.
- Responsibilities do not overlap: a reusable measurement belongs in STIT, a training or representation change in
  UPB, a serving or streaming change here. No project imports another's source from a sibling checkout; versions
  cross the boundary as pinned commits or published tags.

## Cross-repository development workflow
A change that touches more than one project is made as separate, independently reviewed commits, in this order:
1. **Measurement first.** A reusable evaluator, calibration or integrity check is added to STIT with fixtures, a
   calibration record and a case; STIT's own tests pass without the other two repositories.
2. **Research second.** UPB raises its recorded STIT commit, re-runs the affected readouts and appends the new
   verdicts beside the old ones (a metric change is a new version; old verdicts stand).
3. **Release third.** UPB publishes a versioned release (inference export, model card, inference example, input
   contract). Research checkpoints never cross the boundary.
4. **Runtime last.** mynah-s2s adds or updates a loader against the published release tag only.
Rules: no import from a sibling checkout; no copied implementation (a second copy is a defect: move it and pin
it); every cross-project reference is a commit or a tag, never "latest"; each repository's tests and documents
must make sense to an agent that has only that repository.
