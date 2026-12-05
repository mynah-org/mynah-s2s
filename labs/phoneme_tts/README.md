# One multilingual Pocket TTS that reads phonemes (research)

Status: the European model is the current release lineage. The African v1/v2 work below is historical/lab research:
the old African checkpoint and AfricaG2P/AfricaTTS references are provenance only, not current commercial release
inputs. The independently authored v2 tables are a candidate frontend and have no newly adapted checkpoint yet.

The question: can one small Pocket TTS that reads IPA phonemes speak many languages as well as our per-language
delta packages, the way AfricaTTS (AfriSpeech/africa-tts) does for about ninety African languages? AfricaTTS
fine-tunes Kyutai's English 24-layer Pocket TTS with a fresh IPA text table (Kyutai's new-language recipe). Its
training code is MIT; its weights and voices are CC-BY-NC-4.0, so only the recipe is reused here, with data that
allow commercial use (Multilingual LibriSpeech and FLEURS, CC-BY-4.0) and espeak-ng for the phonemes (called as an
external library, not bundled).

## Results so far

Two models, each grown by stages from the English base (a stage adds languages or data and resumes from the previous
stage's best checkpoint), both published:

| model | languages | stages | Hugging Face |
|---|---|---|---|
| `eu14-s9-15000` | it, es, fr, de, en, nl, pt, pl, cs, ru, tr, et, hi, ko | s1-s5 the eight MLS languages, s6 six more, s7 Common Voice for cs ru tr et, s8-s9 **word stress in the input** (15000 steps) | [gabrione/pocket-tts-phonemes-multilang](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang) |
| `africa-a6-11000` | sw, am, zu, yo, ha, lg, rw | from the European model: FLEURS for five languages, Common Voice for lg rw and more sw, a polish stage (11000 steps) | [gabrione/pocket-tts-phonemes-africa](https://huggingface.co/gabrione/pocket-tts-phonemes-africa) |

On 30 FLEURS test sentences per language (100 for the African model), transcribed by Omni CTC v2 3B
(`fleurs_eval.py`), the gap (synthetic WER minus the WER of the real recordings of the same sentences) of the
14-language model in a fixed voice per language is .049 on average (Korean .199 the largest; nine languages under
.04); the African model's gaps with cloned voices are .03 to .17. The per-language tables are on the model cards.

**Word stress.** espeak-ng writes the stress (ˈ ˌ); the first stages dropped it, and Italian words like *nemici* or
*predominano* came out with the stress on the wrong syllable. Stages s8-s9 keep the marks (they reach the model
through the tokenizer's byte fallback, no new vocabulary): the stressed words now sound right by ear, and FLEURS WER
got better, not worse. `stress_suite.py` has short sentences dense in stress pairs per language for listening;
`pron_eval.py` (phone error rate with a phone recogniser) and `stress_eval.py` (stressed vowel by energy) were tried
as automatic measures and do not separate the models yet (the real recordings score no better).

**African G2P.** espeak-ng reads only Swahili and Amharic of these languages; for the others our own spelling -> IPA
tables (`g2p/v1/`, MIT, `rule_g2p.py`) give the IPA the model was trained on word for word (agreement .998-.9999), so
the model needs no other G2P. Yoruba tones are tone letters. The tables are versioned (`g2p/README.md`): released
models are served with the frozen v1; the reviewed v2 is for the next models, selected by their manifest.

Lessons from the runs:

- **Varied readers.** 5 h from 6 readers (one with 64 % of the audio) never followed the text; 14 h from 65 readers
  (at most 15 min each, `prepare_mls.py --per-speaker-min`) reads it after 2000 steps.
- **Grow by stages.** Each added language keeps the earlier ones; the validation loss stays flat where a single
  language overfits after about 3000 steps. Keep the best checkpoint of each stage, not the last.
- **Evaluate in a native voice.** The trainer's own samples use the run's first training clip as the voice (often a
  reader of another language), which sounds foreign; `say_voice.py` and `fleurs_eval.py` take a chosen prompt.
- **No digits.** The model reads phonemes; numbers need a normaliser before the talker.

## Environment

The versions the recipes ran with are pinned in `labs/phoneme_tts/pyproject.toml` (a uv project):

```bash
sudo apt install espeak-ng            # libespeak-ng 1.51 (Ubuntu 24.04); NOT the old "espeak" 1.48
cd labs/phoneme_tts && uv sync --extra eval [--extra africa]
export PHONEMIZER_ESPEAK_LIBRARY=/usr/lib/$(uname -m)-linux-gnu/libespeak-ng.so.1
python -c "from phonemizer.backend import EspeakBackend as E; print(E.version())"   # (1, 51)
```

- **G2P = part of the model.** The IPA a model was trained on comes from espeak-ng 1.51 through phonemizer 3.6.0
  (affricates with tie bars, `ipa_words.py`; stress marks kept for the 14-language model, `--keep-stress`, dropped for
  the African one), and for zu, yo, ha, lg, rw from africa-g2p 0.3.5 at training time, which our tables in `g2p/v1/`
  reproduce at serving time (the `africa` extra is only needed to retrain on the old IPA). Serving must give the same IPA: another espeak-ng version can change it. If the old `espeak` is installed too,
  set `PHONEMIZER_ESPEAK_LIBRARY` or phonemizer may load the wrong library.
- **Trainer**: Kyutai's Pocket TTS training code as vendored in `AfriSpeech/africa-tts` (MIT), commit `b4508ae`; its
  IPA SentencePiece tokenizer `recipes/africa/tokenizer/ipa_sp4000.json`. Base model: `kyutai/pocket-tts`
  `languages/english_2026-09_24l` (CC-BY-4.0).
- **Hardware / CUDA**: torch 2.13.0 with CUDA 13.0 wheels, Python 3.12, bf16; one GPU.
- **Licences of the tools**: phonemizer and espeak-ng are GPL-3.0 (used as installed tools, nothing of them is in
  this repository); africa-g2p code Apache-2.0, its rule tables "for research and language-technology use"
  (`DATA_LICENSE.md` of africa-g2p); Epitran maps (if used for our own tables) MIT.

## The recipe

`recipe.py` runs a profile's stages; a profile (JSON) names the languages, their data, aligner and G2P, and the
stages. Two profiles:

- `profiles/eu.json`: Italian, Spanish, French, German (MLS), then English (FLEURS), Dutch, Portuguese, Polish (MLS);
  espeak-ng phonemes.
- `profiles/africa.json`: Swahili (and Amharic) from FLEURS with espeak-ng; stage `a1` resumes from the European
  model, `a1base` starts from the English base, to see whether a European phoneme model transfers. Other African
  languages need `--g2p africa-g2p` (Apache-2.0 code; its rule tables are for "research and language-technology
  use": check each language file's source before a release).

```bash
git clone https://github.com/AfriSpeech/africa-tts ../africa-tts          # the trainer (MIT)
python labs/phoneme_tts/recipe.py plan --profile labs/phoneme_tts/profiles/eu.json --work runs/eu
python labs/phoneme_tts/recipe.py run --profile labs/phoneme_tts/profiles/eu.json --work runs/eu --stage s1 \
    --trainer-repo ../africa-tts --base-weights .../pocket-tts/languages/english_2026-09_24l/model.safetensors
# then s2, s3, ...; --from <checkpoint> resumes a stage from another checkpoint (e.g. the hybrid-african profile from eu)
```

Each stage: for each new language `prepare_mls.py` / `prepare_fleurs.py` (audio + `{path, duration, transcript}`) ->
word timestamps: our `omni_align.py` (Omni CTC forced alignment, any language, `"aligner": "omni"`) or the trainer's `align_data.py` with a wav2vec2 CTC model of the language ->
`ipa_words.py` (every word to IPA: tie-bar affricates, no stress marks, French liaison hyphens dropped); then the
manifests of every language so far are mixed, `smoke_config.py` writes the trainer config and the sample sentences,
the resume checkpoint is copied into the run, and `python -m training.train` continues from it. Data steps are
skipped when their output exists, so a stage can be run again.

Evaluation: `say_voice.py` (a checkpoint speaks the sample sentences in a chosen voice), `eval_samples.py` (Omni
WER of a run's samples per step and language, also on the sentence's own length: a model that does not stop),
`fleurs_eval.py` (varied FLEURS text, native and cloned voices, the gap to real speech).

Needs a GPU machine with the trainer's environment (torch, pocket-tts, sphn, phonemizer with libespeak-ng, jiwer);
`recipe.py plan` and the unit tests are pure Python.
