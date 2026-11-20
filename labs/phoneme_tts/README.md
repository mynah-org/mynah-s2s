# Phoneme-input Pocket TTS (research)

The question: can one small Pocket TTS that reads IPA phonemes speak many languages as well as our per-language
delta packages, the way AfricaTTS (AfriSpeech/africa-tts) does for about ninety African languages? AfricaTTS
fine-tunes Kyutai's English 24-layer Pocket TTS with a fresh IPA text table (Kyutai's new-language recipe) and
distills it to six layers. Its training code is MIT; its weights and voices are CC-BY-NC-4.0, so only the recipe is
reused here, with licence-clean data (Multilingual LibriSpeech CC-BY-4.0, Common Voice CC0) and espeak-ng for the
phonemes of our languages (called as an external library, not bundled).

The bar is measured: on the same FLEURS sentences, our delta packages are within +-0.02 WER of real speech in ten of
the fifteen languages (`frankenstein2/lab/africa_tts_intelligibility.py`, real recordings vs the talker, both
transcribed by Omni CTC v2 3B).

Smoke run (a few hours of Italian, a few hundred steps), with the africa-tts repository's trainer:

1. `prepare_mls.py`: MLS parquet shards -> audio + `{path, duration, transcript}` manifests.
2. the trainer's `training/scripts/align_data.py` with a character-level wav2vec2 CTC model of the language: word
   timestamps (the trainer cuts the voice prompt at a word boundary).
3. `ipa_words.py`: every word to IPA with espeak-ng (tie-bar affricates, no stress marks).
4. `smoke_config.py`: the trainer config (local English 24-layer weights, IPA tokenizer, small batch, few steps)
   and the sample sentences.
5. `python -m training.train smoke.yaml` in the africa-tts repository.
6. `eval_samples.py`: Omni transcribes the samples; WER per training step.
