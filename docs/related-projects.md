# Related projects

mynah-s2s is one of several independent projects. They are separate repositories and are developed separately.

| project | what it is | where |
|---|---|---|
| **mynah-s2s** (this repository) | composable speech-to-speech runtime: engines, serving, web UI | https://github.com/mynah-org/mynah-s2s |
| **UPB** — Universal Phonetic Backbone | research on a shared phonetic backbone for speech synthesis: acquiring, retaining, composing and reusing phonetic capabilities across languages and voices. Research code and records; no released model | https://github.com/mynah-org/upb |
| **STIT** — Speech Training Integrity Toolkit | data, training and evaluation integrity checks and calibration tooling, model-agnostic | https://github.com/mynah-org/mynah-stit |
| model and checkpoint releases | published weights with their model cards | Hugging Face, under the organisation's account |

How they relate:
- mynah-s2s does not contain UPB code and does not depend on it. The phoneme TTS path here (`labs/phoneme_tts`) uses
  its own G2P front end; where its documents mention the "UPB feature segmenter" they refer to the phonetic feature
  schema defined in the UPB repository, used there as a compatibility check for the G2P tables.
- Paths of the form `research/upb/...` in older documents of this repository refer to the UPB repository's root.
- UPB uses STIT for measurements; mynah-s2s uses STIT for pre-training data checks. Neither is a hard dependency of
  this runtime.
- A model moves from UPB research to this runtime only as a published checkpoint with its own gates; there is none yet.
