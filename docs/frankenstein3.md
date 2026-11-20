# Frankenstein v3: the African profile (opt-in)

A second mode of the Frankenstein engine for African languages: Swahili (`sw`), Shona (`sn`), Luganda (`lg`), Zulu
(`zu`), Xhosa (`xh`), Hausa (`ha`), Igbo (`ig`), Yoruba (`yo`), Kinyarwanda (`rw`) and Amharic (`am`)
(`F2_AFRICA_LANGS` picks a subset). The standard profile
(the 15 languages of `docs/frankenstein2-languages.md`: Tyger ears, Qwen3.5 4B, Pocket TTS packages) is unchanged and
stays the default; the African profile is selected with `--talker africa`.

## How it differs from the standard profile

| Piece | Standard profile | African profile |
|---|---|---|
| turn-taking | Tyger ears (streaming ASR + GRU endpoint) | the same Tyger GRU, wrapped by an energy / hangover guard (`ears/guard.py`) |
| user text | Tyger's streaming transcript (second pass on uncertain turns) | **Omni CTC v2** (`omni/`): the whole turn transcribed when the ears end it |
| LLM | Qwen3.5 4B, tools by native tool calls | **AfriqueQwen3.5 4B 50Langs Instruct v1 + tool LoRA (v5)**, native tool calls |
| talker | Pocket TTS, one package per language | **AfricaTTS** (one 110M model, per-language G2P), its own process, true tensor batch |

The ears have a prompt only for Swahili (`sw-KE`); every other African language maps to `auto`
(`ears/server.py`, `LANG_ALIASES`): the ears only decide when the turn ends, and Omni gives the text. With Omni on, the pipeline waits for Omni's transcript before the endpoint goes to
the controller (`omni/bridge.py`), which replaces the standard profile's second ASR pass.

## Models

| Model | Source | Licence |
|---|---|---|
| Omni CTC v2 300M / 1B / 3B | `https://dl.fbaipublicfiles.com/mms/omniASR-CTC-{300M,1B,3B}-v2.pt` + `omniASR_tokenizer_written_v2.model` (official `.pt`, December 2025) | Apache-2.0 |
| AfriqueQwen3.5 4B 50Langs Instruct v1 | `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` (+ our tool LoRA: `gabrione/afriqueqwen3.5-4b-50langs-instruct-tools`) | CC-BY-4.0 |
| AfricaTTS | `AfriSpeech/africa-tts` | **CC-BY-NC-4.0** weights (MIT code): non-commercial unless licensed separately |

The Hugging Face repos `facebook/omniASR-CTC-300M` / `-1B` hold the older v1 checkpoints (9812-token tokenizer):
use the v2 files above (`gabrione/omniasr-ctc-v2-safetensors` holds them converted). The Omni checkpoint is mapped once to safetensors by `scripts/prepare_omni_safetensors.py` (PyTorch and SentencePiece;
no ONNX anywhere in the runtime or in the preparation) and optionally pre-quantised by
`scripts/quantize_omni_safetensors.py`. The model is our own Torch implementation (`omni/torch_model.py`), bf16 /
int8 / int4 weight-only linears, batched across sessions (`omni/torch_asr.py`).

The tool LoRA is trained by `scripts/train_africa_tools_lora.py` and merged into a full snapshot. The published one (v5)
starts from `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` with the data of `frankenstein2/lab/africa_sft_data.py`:
multi-turn store dialogues in sw / sn / lg over the five store tools, the store backend's own result formats,
catalogue queries in the catalogue's terms, the store prompt on half of the cases, and a held-out split with other
products and phrasings. No published AfriqueQwen checkpoint calls tools without it. Trained on three languages, it
calls tools in all ten measured ones and with tool schemas it never saw (below).

**Merged, not a separate adapter.** The script trains a rank-16 LoRA on every attention and MLP projection
(`q/k/v/o/gate/up/down_proj`), then calls `merge_and_unload()` and saves the whole model
(`scripts/train_africa_tools_lora.py`, end of `main`). So the published repo holds a full 4B snapshot in bf16
(about 8 GB), not a small adapter (which would be some tens of MB): our int8 engine loads a complete model and does
not apply adapters at run time, and a merged snapshot needs no `peft` to use. A separate adapter next to it is
planned.

## Setup and launch

```bash
make f3-plan          # what will be downloaded: about 17 GB with Omni 3B (F3_OMNI=1b: about 12 GB)
make f3-setup         # ears, Omni CTC v2, the AfriqueQwen tool model, AfricaTTS + a Python for the talker
make f3               # server + web UI on http://127.0.0.1:8787 (make f3-serve: the server alone, on :8773)
make test-f3-e2e      # the store dialogue in the served languages against a running f3-serve
```

`make f3-setup` (`frankenstein2/scripts/setup_f3.py`) downloads:

| part | repository |
|---|---|
| ears | [nineninesix/tyger](https://huggingface.co/nineninesix/tyger) (the same bundle as Frankenstein v2) |
| ASR | [gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors): Meta's v2 checkpoints as safetensors, one size |
| LLM | [gabrione/afriqueqwen3.5-4b-50langs-instruct-tools](https://huggingface.co/gabrione/afriqueqwen3.5-4b-50langs-instruct-tools): AfriqueQwen 4B 50Langs Instruct v1 with the tool LoRA merged (tag `v5`); without it the model never calls the store's tools |
| talker | [AfriSpeech/africa-tts](https://huggingface.co/AfriSpeech/africa-tts) |

AfricaTTS runs in its own Python, so that its `pocket_tts` never meets the standard profile's Pocket loader: setup
makes a venv that sees the engine's packages (torch) and adds `africa-tts`, `pocket-tts>=4.0.1` and `librosa` (the ears
need it too, in their own process). It writes the paths to `f3.env` (by hand: `frankenstein2/scripts/f3.env.example`).

Defaults with `--talker africa`: Omni 3B bf16 when `F2_OMNI_3B_SAFETENSORS` is set, else 1B int4; the LoRA when
`F2_AFRIQUE_QWEN_LORA` is set (an explicit `--qwen-model` wins); the guard on (`--no-africa-guard`); the catalogue
router off (`--africa-tool-router` turns it on, see below); AfricaTTS true tensor batch on
(`--no-africa-tensor-batch` falls back to `--africa-workers` model copies). The profile needs `--runtime procs`.

## Runtime guards specific to the profile

- **Guard**: drops an ears endpoint while speech is still active or the trailing silence is under 500 ms, and ends the
  turn itself after real silence.
- **Router** (`llm/africa.py`, opt-in): a catalogue request (sofa, price, kununua, okugula...) runs `search_catalog`
  before the LLM, which then answers from the tool result through a completion prompt. A fallback for a model with no
  tool training: with the LoRA it is worse than native tool calls (below). `CompletionFilter` (`llm/qwen.py`) keeps
  that path's streamed text clean.
- An empty `<tool_call>` (no function) becomes the fixed out-of-scope phrase of the session's language
  (`langs.py`, `out_of_scope`).
- A final that repeats the same sentence twice is cut after the first copy (`llm/qwen_own/batch.py`).
- The Qwen process releases a session's slot on close (`releases_slots`).

## Quality

All numbers below are small samples measured in this repository: read them as comparisons, not benchmark scores.

### ASR (Omni CTC v2)

WER, greedy CTC, punctuation and case ignored (`frankenstein2/lab/asr_bench.py`). FLEURS: the first 10 test
utterances per language (read speech); Waxal: three real recordings per language. The full table, with every size and
precision and the 15 languages of the standard profile, is on
[gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors).

| | sw | sn | lg | zu | xh | ha | ig | yo | am |
|---|---|---|---|---|---|---|---|---|---|
| FLEURS, 1B int4 | .140 | .104 | .406 | .346 | .311 | .224 | .432 | .487 | .519 |
| **FLEURS, 3B bf16 (default)** | **.116** | **.074** | **.444** | **.307** | **.295** | **.157** | **.333** | **.459** | **.363** |
| Waxal, 3B bf16 | .104 | .063 | .499 | | | | | | |

FLEURS has no Kinyarwanda. Omni's input is normalised per utterance (zero mean, unit variance) as in Meta's pipeline;
without it quiet audio was transcribed as noise (English FLEURS WER .72 instead of .10).

### LLM: tools

**Store tools, held out** (`labs/omni_duplex/africa_sft_eval.py`; v6 held-out split: other products, phrasings and
customers, in the ten languages, translated from an English master with back-translation checks, 230 cases; the
store's system prompt):

| | tool choice | exact args | no-tool turns | final F1 | final in the session's language |
|---|---|---|---|---|---|
| AfriqueQwen 4B 50Langs Instruct v1 (no LoRA) | 0 | 0 | 1.0 | | |
| **LoRA v5 (published)** | **1.0** | **.81** | .97 | .58 | .92 |

The Instruct checkpoints see the tools (their chat template is Qwen3.5's, byte for byte) but answer that they cannot
look prices up: their instruction tuning had no tool use. AfriqueQwen 4B Instruct v2 and the 50Langs base model call
no tool either.

**Tools the LoRA never saw** (`frankenstein2/lab/africa_unseen_tools.py`): weather, currency conversion, reminders and
table booking, with the store's `search_catalog` as a distractor and requests that need no tool; 12 English requests
translated into the ten languages, 129 cases; only arguments that are explicit in the request are checked (city,
amount and currency codes, time, number of people):

| | tool choice | exact args | no tool when none is needed |
|---|---|---|---|
| AfriqueQwen 4B 50Langs Instruct v1 (no LoRA) | 0 | 0 | 1.0 |
| Qwen3.5 4B | .92 | .91 | 1.0 |
| **LoRA v5 (published)** | **1.0** | **1.0** | .97 |

So the LoRA does not just memorise the store's five tools: it makes the model read tool schemas, in every language
measured. The requests are simple, single-turn and explicit; ambiguous requests, several tools in one dialogue and
nested arguments are not measured.

**Why a LoRA, not weight arithmetic** (`frankenstein2/lab/chat_vector.py`). AfriqueQwen 4B 50Langs is
Qwen3.5-4B-Base plus African continued pre-training, so Qwen's own post-training, Qwen3.5-4B minus the Base, could in
principle be added to it (a "chat vector"). The delta is spread over every module (about 5-7% of each weight tensor;
no single place holds the tool calls), while the African pre-training moved the weights about four times more, in a
nearly orthogonal direction (cosine about 0). Measured on the same two held-out sets:

| | unseen tools: tool choice | store tools: tool choice |
|---|---|---|
| 50Langs + 0.5 x delta | .48 (English 9 of 9; Luganda 0 of 9) | .23 |
| 50Langs + 1.0 x delta | .39 | .17 |
| Instruct v1 + 0.5 or 1.0 x delta | 0 (still refuses) | 0 |
| **LoRA v5** | **1.0** | **1.0** |

The LoRA is both cheaper (84 cases, 600 steps) and far better in every language.

### Served sessions

The store dialogue (`frankenstein2/tests/gpu/test_africa_dialogue_e2e.py`): the web UI's three caller lines (price,
delivery, goodbye) spoken by the server's AfricaTTS, heard by the ears and Omni v2 3B, answered by the LLM with
native tool calls; every line answered, the first line heard, the catalogue tool called and the price said. Four runs
of the ten languages with LoRA v5 (two server starts): **37 of 40 pass**; Shona failed twice (the first turn answered
without the tool) and Hausa once. The semantic
e2e (`test_africa_semantic_e2e.py`: a catalogue request per language, checked for the product kept by the ASR,
`search_catalog` with it, the price in a final in the session's language, no markup, audio): **3 of 3**.

**Scenarios with tools the LoRA never saw** (`test_africa_scenarios_e2e.py`, the web UI's demo scenarios with their
caller lines translated into the ten languages, two runs each):

| scenario | flow | pass (2 runs x 10 languages) |
|---|---|---|
| travel | convert an amount, then the weather at the destination (live APIs) | **14 of 20** |
| weather | the forecast in two cities, the second asked in two words ("And London?") | **11 of 20** |
| restaurant | availability, the caller's name, a confirmation, then the booking and its code | **0 of 20** |

Single requests that map to one tool work in every language: the tools are called with the right arguments and the
answers read the live results in the session's language. The failures there are the turn-taking (a two-word line is
not ended as a turn and merges with the next) and a few arguments ("five hundred dollars" sent as 5). The
restaurant's multi-step flow does not work: the model rarely checks availability, never books, and sometimes repeats
the caller's words. The store's return flow, which has the same shape, was in the training data; the restaurant was
not. A LoRA trained on such flows across domains is the next step.

A late ASR piece of the ears over silence used to cancel the reply as if the caller had gone on; the turn then
waited for the next caller line (8 of 23 sessions in one run). The engine now counts a piece as a continuation only
when the microphone had voice around it (`core.py`, `_voiced_near`).

### Later LoRAs, not published

- **v6** (the v5 dialogues translated into the ten languages, 508 cases, 1500 steps): better finals offline (F1 .71
  against .58) but worse served (13 of 20 with the same code). It reached loss 0 and became brittle on transcripts: on Omni's lower-case,
  unpunctuated text of a training sentence it greeted back, skipped the tool and invented a price in a local currency.
- **v7** (v6 + the caller's sentences as Omni transcribed AfricaTTS speaking them, `lab/africa_asr_augment.py`; 800
  steps): one run 10 of 10, the next 7 of 10, and the semantic e2e 0 of 3. With three training products and fixed
  English queries it learned to pick one of them ("leather sofa" became `wardrobe`) instead of translating the
  request. v5's data had more varied products. The next data need many products with held-out ones.

## Limits

- Luganda, Igbo, Yoruba and Amharic ASR are the weakest (FLEURS WER .33 to .46 with 3B); Yoruba loses many tone marks.
- Shona sometimes answers the first turn without the catalogue tool (two of four runs).
- Multi-step flows of a domain the LoRA did not see (the restaurant booking) fail; single tool requests work.
- Very short caller lines (two words) are sometimes not ended as a turn in the African languages.
- The LoRA's data are synthetic and small (84 training cases in sw / sn / lg); translations into the other languages
  were checked by back-translation, not by native speakers. Some finals are odd (a delivery answer that asks for a
  phone number).
- The fixed phrases of the seven translated languages (holding, reminder, apology, out of scope) are machine
  translations; the backchannel is "Mhm" ("Eh-hmm" in Hausa).
- Capacity under load was measured with the previous 1B / router setup only; the 3B + native tools setup is not.
- No real recordings of store calls; the real clips are read speech, and the dialogue's caller is AfricaTTS.
- No barge-in or backchannel validation on African conversational audio.

## Tests

```bash
python -m pytest -q frankenstein2/tests                    # includes the African unit tests (no models)
python -m pytest -q frankenstein2/tests/gpu/test_africa_real_asr.py --gpu        # F2_OMNI_*, F2_AFRICA_CLIPS
python -m pytest -q frankenstein2/tests/gpu/test_africa_semantic_e2e.py --gpu    # a running African server
make test-f3-e2e                                                                 # the store dialogue, served languages
```
