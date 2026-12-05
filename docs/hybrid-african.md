# The hybrid-african profile (historical/lab profile)

The current commercial release has no African adapted checkpoint. The independent v2 frontend uses repository-authored
tables or eSpeak-ng, but remains a validation candidate until matched acoustic adaptation is complete. The former
AfricaTTS/AfricaG2P path, checkpoints, voices and measurements are historical lab material only; they are not release
inputs or commercial runtime dependencies.

The second profile of the hybrid engine, for African languages (first called Frankenstein v3; `make f3` still works): Swahili (`sw`), Shona (`sn`), Luganda (`lg`), Zulu
(`zu`), Xhosa (`xh`), Hausa (`ha`), Igbo (`ig`), Yoruba (`yo`), Kinyarwanda (`rw`) and Amharic (`am`)
(`HYBRID_AFRICA_LANGS` picks a subset). The hybrid-multi profile
(the 15 languages of `docs/hybrid-multi-languages.md`: Tyger ears, Qwen3.5 4B, Pocket TTS packages) is unchanged and
stays the default; the hybrid-african profile is selected with `--profile hybrid-african` (`hybrid/profiles.py`: `--talker africa --talker-mode phonemes-africa --llm-preset afrique`, one process; `make hybrid-african` passes it).

## How it differs from the hybrid-multi profile

| Piece | Standard profile | hybrid-african profile |
|---|---|---|
| turn-taking | Tyger ears (streaming ASR + GRU endpoint) | the same Tyger GRU, wrapped by an energy / hangover guard (`ears/guard.py`) |
| user text | Tyger's streaming transcript (second pass on uncertain turns) | **Omni CTC v2** (`omni/`): the whole turn transcribed when the ears end it |
| LLM | Qwen3.5 4B, tools by native tool calls | **AfriqueQwen3.5 4B 50Langs Instruct v1 + tool LoRA (v8)**, native tool calls |
| talker | Pocket TTS, one package per language | **Our phoneme-input Pocket model** for sw, am, zu, yo, ha, lg, rw (the whole server in one process, [modes.md](modes.md#talker-modes-phoneme-input-pocket-tts)) |

The ears have a prompt only for Swahili (`sw-KE`); every other African language maps to `auto`
(`ears/server.py`, `LANG_ALIASES`): the ears only decide when the turn ends, and Omni gives the text. With Omni on, the pipeline waits for Omni's transcript before the endpoint goes to
the controller (`asr/omni/bridge.py`), which replaces the hybrid-multi profile's second ASR pass.

## Models

| Model | Source | Licence |
|---|---|---|
| Omni CTC v2 300M / 1B / 3B | `https://dl.fbaipublicfiles.com/mms/omniASR-CTC-{300M,1B,3B}-v2.pt` + `omniASR_tokenizer_written_v2.model` (official `.pt`, December 2025) | Apache-2.0 |
| AfriqueQwen3.5 4B 50Langs Instruct v1 | `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` (+ our tool LoRA: `gabrione/afriqueqwen3.5-4b-50langs-instruct-tools`) | CC-BY-4.0 |
| historical/lab talker | `gabrione/pocket-tts-phonemes-africa` | historical checkpoint lineage only; not a current commercial release |

The Hugging Face repos `facebook/omniASR-CTC-300M` / `-1B` hold the older v1 checkpoints (9812-token tokenizer):
use the v2 files above (`gabrione/omniasr-ctc-v2-safetensors` holds them converted). The Omni checkpoint is mapped once to safetensors by `scripts/prepare_omni_safetensors.py` (PyTorch and SentencePiece;
no ONNX anywhere in the runtime or in the preparation) and optionally pre-quantised by
`scripts/quantize_omni_safetensors.py`. The model is our own Torch implementation (`asr/omni/torch_model.py`), bf16 /
int8 / int4 weight-only linears, batched across sessions (`asr/omni/torch_asr.py`).

The tool LoRA is trained by `scripts/train_africa_tools_lora.py` and merged into a full snapshot. The published one (v8,
tag `v8`; the earlier v5 under tag `v5`) starts from `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` with
`--data v8`: the v5 store dialogues of `hybrid/lab/african/sft_data.py` (multi-turn, sw / sn / lg, the five store tools,
the store backend's own result formats, catalogue queries in the catalogue's terms, the store prompt on half of the
cases) plus 116 multi-step booking flows in five other domains (`hybrid/lab/african/flows.py`: check, ask the name,
confirm, book; the restaurant held out) in English and the ten languages; 700 steps. No published AfriqueQwen
checkpoint calls tools without it; it calls tools in all ten measured languages, with tool schemas it never saw, and
follows the held-out restaurant flow (below). The numbers in the tables below are v5's where not marked.

**Merged, not a separate adapter.** The script trains a rank-16 LoRA on every attention and MLP projection
(`q/k/v/o/gate/up/down_proj`), then calls `merge_and_unload()` and saves the whole model
(`scripts/train_africa_tools_lora.py`, end of `main`). So the published repo holds a full 4B snapshot in bf16
(about 8 GB), not a small adapter (which would be some tens of MB): our int8 engine loads a complete model and does
not apply adapters at run time, and a merged snapshot needs no `peft` to use. A separate adapter next to it is
planned.

## Setup and launch

```bash
make hybrid-african-plan          # what will be downloaded: about 12 GB with Omni 1B int4 (AFRICAN_OMNI=3b: about 17 GB)
make hybrid-african-setup         # ears, Omni CTC v2, AfriqueQwen tool model and our phoneme talker
make hybrid-african               # server + web UI on http://127.0.0.1:8787 (server alone: make hybrid-african-serve)
make test-hybrid-african-e2e      # the store dialogue in the served languages against a running f3-serve
```

The whole server runs in one process (ears, Omni, the LLM and the phoneme model under one scheduler; 23.5 GiB with
eight sessions) and speaks seven of the ten ASR languages: sw, am, zu, yo, ha, lg, rw. The remaining sn, xh and ig
are not part of the commercial phoneme checkpoint.

`make hybrid-african-setup` (`hybrid/scripts/setup_african.py`) downloads:

| part | repository |
|---|---|
| ears | [nineninesix/tyger](https://huggingface.co/nineninesix/tyger) (the same bundle as the hybrid-multi profile) |
| ASR | [gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors): Meta's v2 checkpoints as safetensors, one size |
| LLM | [gabrione/afriqueqwen3.5-4b-50langs-instruct-tools](https://huggingface.co/gabrione/afriqueqwen3.5-4b-50langs-instruct-tools): AfriqueQwen 4B 50Langs Instruct v1 with the tool LoRA merged (tag `v8`); without it the model never calls the store's tools |
| historical talker checkpoint | [gabrione/pocket-tts-phonemes-africa](https://huggingface.co/gabrione/pocket-tts-phonemes-africa) |

The setup installs the commercial `pocket-tts` phoneme path into the engine environment without replacing its torch,
and writes the model/ASR/LLM paths to `hybrid-african.env`. This is a historical/lab reproducibility path, not a
current commercial release path; it does not install AfricaTTS or AfricaG2P.

Defaults of the profile: Omni 1B int4 (3B bf16 only when it is the one set up, `AFRICAN_OMNI=3b`, or asked
for with `--omni-size 3b`); the LoRA when
`HYBRID_AFRIQUE_QWEN_LORA` is set (an explicit `--qwen-model` wins); the guard on (`--no-africa-guard`); the catalogue
router off (`--africa-tool-router` turns it on, see below); the commercial phoneme model on the continuous sampler (`--phoneme-batch-size` slots, `--phoneme-kv-capacity`;
1024 fits its
512-frame limit); with `--runtime procs` its own process with a true tensor batch (`--no-africa-tensor-batch` falls
back to `--africa-workers` model copies).

## Runtime guards specific to the profile

- **Guard**: drops an ears endpoint while speech is still active or the trailing silence is under 500 ms, and ends the
  turn itself after real silence.
- **Router** (`llm/africa.py`, opt-in): a catalogue request (sofa, price, kununua, okugula...) runs `search_catalog`
  before the LLM, which then answers from the tool result through a completion prompt. A fallback for a model with no
  tool training: with the LoRA it is worse than native tool calls (below). `CompletionFilter` (`llm/qwen.py`) keeps
  that path's streamed text clean.
- An empty `<tool_call>` (no function) becomes the fixed out-of-scope phrase of the session's language
  (`langs.py`, `out_of_scope`).
- A final that starts repeating its first sentence is held back and ended after the first copy, so the copy is
  never spoken (`llm/qwen_own/repeat.py`, `--repeat-guard`, on for this profile only).
- The Qwen process releases a session's slot on close (`releases_slots`).

## Quality

Each of the three models is measured on its own (ASR on real speech, LLM on text, talker against real speech), then
the whole chain in served sessions. All numbers are small samples measured in this repository: read them as
comparisons, not benchmark scores.

### ASR (Omni CTC v2)

WER, greedy CTC, punctuation and case ignored (`hybrid/lab/asr_bench.py`). FLEURS: the first 10 test
utterances per language (read speech); Waxal: three real recordings per language. The full table, with every size and
precision and the 15 languages of the hybrid-multi profile, is on
[gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors).

| | sw | sn | lg | zu | xh | ha | ig | yo | am |
|---|---|---|---|---|---|---|---|---|---|
| **FLEURS, 1B int4 (default)** | .140 | .104 | .406 | .346 | .311 | .224 | .432 | .487 | .519 |
| **FLEURS, 3B bf16** | **.116** | **.074** | **.444** | **.307** | **.295** | **.157** | **.333** | **.459** | **.363** |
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

**Tools the LoRA never saw** (`hybrid/lab/african/unseen_tools.py`): weather, currency conversion, reminders and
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

**Why a LoRA, not weight arithmetic** (`hybrid/lab/chat_vector.py`). AfriqueQwen 4B 50Langs is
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

### Historical non-commercial lab measurements (excluded)

How intelligible the talker is, per language (`hybrid/lab/african/tts_intelligibility.py`): the same 20 FLEURS
test sentences per language as real recordings and as AfricaTTS speech, all transcribed by Omni v2 3B. The real WER is
the ASR's own difficulty; the difference is what the talker loses.

| | sw | sn | lg | zu | xh | ha | ig | yo | rw | am |
|---|---|---|---|---|---|---|---|---|---|---|
| real speech | .131 | .132 | .476 | .247 | .294 | .187 | .339 | .503 | | .305 |
| AfricaTTS, the language's voice | .077 | .164 | .586 | .272 | .304 | .204 | .343 | .622 | .318 | .204 |
| AfricaTTS, the Kinyarwanda voice | .099 | .177 | .698 | .366 | .316 | .219 | .327 | .635 | .349 | .220 |

In its own voice the talker is about as intelligible as real speech in seven of nine languages (within +.03 WER;
Swahili and Amharic even lower, synthetic speech being cleaner). Luganda (+.11) and Yoruba (+.12; its CER .35 against
.19, the tones) are its weak languages. A voice of another language costs more (Luganda +.22, Zulu +.12 with the
Kinyarwanda voice), so the recorded e2e callers speak each language in its own voice. Kinyarwanda is not in FLEURS:
its row is translated store sentences, synthetic only.

### Served sessions

The runs below used Omni 3B bf16 (the default before 1B int4). Repeated with the default Omni 1B int4 (eight
sessions, the caller spoken by the server's talker / streamed from the recorded samples): store dialogue 8 / 7 of 10,
weather 7 / 8, travel 8 / 7, restaurant 0 / 2, return flow 0 of 10; about the same as 3B, the weather two languages
lower with the spoken caller.

The store dialogue (`hybrid/tests/gpu/test_africa_dialogue_e2e.py`): the web UI's three caller lines (price,
delivery, goodbye) spoken by the server's AfricaTTS, heard by the ears and Omni v2 3B, answered by the LLM with
native tool calls; every line answered, the first line heard, the catalogue tool called and the price said. Four runs
of the ten languages with LoRA v5 (two server starts): **37 of 40 pass**; Shona failed twice (the first turn answered
without the tool) and Hausa once. The semantic
e2e (`test_africa_semantic_e2e.py`: a catalogue request per language, checked for the product kept by the ASR,
`search_catalog` with it, the price in a final in the session's language, no markup, audio): **3 of 3**.

**Scenarios with tools the LoRA never saw** (`test_africa_scenarios_e2e.py`, the web UI's demo scenarios with their
caller lines translated into the ten languages; one run of the ten languages, the caller spoken by the server's
talker):

| scenario | flow | pass |
|---|---|---|
| weather | the forecast in two cities, the second asked in two words ("And London?") | **9 of 10** |
| travel | convert an amount, then the weather at the destination (live APIs) | **8 of 10** |
| restaurant | availability, the caller's name, a confirmation, then the booking and its code | **0 of 10** |

In the same run the store dialogue passed 8 of 10. Single requests that map to one tool work in every language: the
tools are called with the right arguments and the answers read the live results in the session's language. A few
arguments are wrong ("five hundred dollars" sent as 5). The restaurant's multi-step flow does not work: the model
rarely checks availability, never books, and sometimes repeats the caller's words. The store's return flow, which has
the same shape, was in the training data; the restaurant was not. A LoRA trained on such flows across domains is the
next step.

**The store's return flow** (`test_africa_return_e2e.py`: the caller asks for an order giving a name and a postcode
said digit by digit in English, asks to return the sofa, confirms): **0 of 10**. Omni hears the postcode short ("10
11" for "one zero one two one") and the name loosely ("mario rusi"), so `find_customer` finds nobody; the LLM then
does what the policy says (the return is denied, nothing is changed). In Igbo and Yoruba Omni writes the English name
line in other scripts. English names and digit strings inside an African sentence are an ASR limit, not a LoRA one.

**Where each failure comes from** (`lab/african/flow_diag.py`: the same caller lines replayed offline through the
LLM, as written, as Omni heard the recorded callers, in English, and for the weather with local cities instead of
New York and London):

| scenario | LoRA v5: clean / ASR / English | Qwen3.5-4B: clean / ASR / English | what fails |
|---|---|---|---|
| weather | 10/10 · 8/10 · 1/1 (local cities 10/10) | 9/10 · 6/10 · 1/1 (local 7/10) | ASR: "And London?" heard as "neloo ntoni", so one forecast |
| travel | 10/10 · 6/9 · 1/1 | 3/10 · 3/9 · 1/1 | ASR: "five hundred dollars" heard as "dola 5"; LoRA v5 is much better than the base model |
| restaurant | 0/10 · 0/7 · 1/1 | 0/10 · 0/7 · 0/1 | LLM: in African languages it books without checking, or asks again for what was said |
| restaurant, **LoRA v8** | **10/10 · 7/7** · 1/1 | | v8 learned booking flows of five other domains; the restaurant was held out |

With LoRA v8 the same diagnosis gives weather 10/10 · 8/10, travel 10/10 · 7/9, store held-out tool arguments .78
(v5 .67), unseen tools unchanged (1.0 / 1.0 / .97); in the served store call v5 and v8 are equal (29 and 28 of 40 with
Omni 1B int4). Foreign city names are not the problem on clean text (local and foreign cities score the same); the
same names lost by the ASR are: the next place to act is the ASR on numbers, names and foreign words (Omni).

The simulated caller used to take 1.4 s of silence as the end of a reply; AfricaTTS under load pauses longer between
sentences, so the caller cut into replies (52 barge-in cancels in 60 sessions) and earlier runs scored lower (weather
11 of 20, travel 14 of 20). It now waits for the engine's `CLOSE_TURN` (20 cancels in 80 sessions).

A late ASR piece of the ears over silence used to cancel the reply as if the caller had gone on; the turn then
waited for the next caller line (8 of 23 sessions in one run). The engine now counts a piece as a continuation only
when the microphone had voice around it (`core.py`, `_voiced_near`).

### Other LoRAs, not published

- **v6** (the v5 dialogues translated into the ten languages, 508 cases, 1500 steps): better finals offline (F1 .71
  against .58) but worse served (13 of 20 with the same code). It reached loss 0 and became brittle on transcripts: on Omni's lower-case,
  unpunctuated text of a training sentence it greeted back, skipped the tool and invented a price in a local currency.
- **v7** (v6 + the caller's sentences as Omni transcribed AfricaTTS speaking them, `lab/african/asr_augment.py`; 800
  steps): one run 10 of 10, the next 7 of 10, and the semantic e2e 0 of 3. With three training products and fixed
  English queries it learned to pick one of them ("leather sofa" became `wardrobe`) instead of translating the
  request. v5's data had more varied products. The next data need many products with held-out ones.
- **v9** (v8 + city flows whose places are spelled as the ASR writes them, and a retry after "no such place"; 800
  steps): slightly worse than v8 on every measure (store F1 .853 vs .887, flows as heard 6/7, 6/9, 8/10).

## Limits

- Luganda, Igbo, Yoruba and Amharic ASR are the weakest (FLEURS WER .33 to .46 with 3B); Yoruba loses many tone marks.
- Shona sometimes answers the first turn without the catalogue tool (two of four runs).
- Multi-step flows of a domain the LoRA did not see (the restaurant booking) fail in the African languages (the same
  flow works in English); single tool requests work.
- Names, digit strings and amounts said inside an African sentence are often heard wrong (the return flow's postcode,
  "five hundred" as 5); flows that depend on them fail.
- The talker is weakest in Luganda and Yoruba (WER +.11 / +.12 over real speech on the same sentences).
- The LoRA's data are synthetic and small (84 training cases in sw / sn / lg); translations into the other languages
  were checked by back-translation, not by native speakers. Some finals are odd (a delivery answer that asks for a
  phone number).
- The fixed phrases of the seven translated languages (holding, reminder, apology, out of scope) are machine
  translations; the backchannel is "Mhm" ("Eh-hmm" in Hausa).
- No real recordings of store calls; the real clips are read speech, and the dialogue's caller is AfricaTTS.
- No barge-in or backchannel validation on African conversational audio.

## Tests

```bash
python -m pytest -q hybrid/tests                    # includes the African unit tests (no models)
python -m pytest -q hybrid/tests/gpu/test_africa_real_asr.py --gpu        # HYBRID_OMNI_*, HYBRID_AFRICA_CLIPS
python -m pytest -q hybrid/tests/gpu/test_africa_semantic_e2e.py --gpu    # a running African server
make e2e-samples PART=v3                                                         # the recorded African caller lines (HF dataset)
make test-hybrid-african-e2e                                                                 # store dialogue + scenarios, served languages
```

`make test-hybrid-african-e2e` streams the recorded caller lines of
[gabrione/mynah-s2s-e2e-samples](https://huggingface.co/datasets/gabrione/mynah-s2s-e2e-samples) when they were
downloaded (each language in its own AfricaTTS voice, CC-BY-NC-4.0), else the server's talker speaks them.
