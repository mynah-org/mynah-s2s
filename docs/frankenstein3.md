# Frankenstein v3: the African profile (opt-in)

A second mode of the Frankenstein engine for Swahili (`sw`), Shona (`sn`) and Luganda (`lg`). The standard profile
(the 15 languages of `docs/frankenstein2-languages.md`: Tyger ears, Qwen3.5 4B, Pocket TTS packages) is unchanged and
stays the default; the African profile is selected with `--talker africa`.

## How it differs from the standard profile

| Piece | Standard profile | African profile |
|---|---|---|
| turn-taking | Tyger ears (streaming ASR + GRU endpoint) | the same Tyger GRU, wrapped by an energy / hangover guard (`ears/guard.py`) |
| user text | Tyger's streaming transcript (second pass on uncertain turns) | **Omni CTC v2** (`omni/`): the whole turn transcribed when the ears end it |
| LLM | Qwen3.5 4B, tools by native tool calls | **AfriqueQwen3.5 4B 50Langs Instruct v1 + tool LoRA (v5)**, native tool calls |
| talker | Pocket TTS, one package per language | **AfricaTTS** (one 110M model, per-language G2P), its own process, true tensor batch |

The ears have no Shona or Luganda prompt (`sw` maps to Tyger's `sw-KE`, `sn` / `lg` to `auto`): they only decide when
the turn ends; Omni gives the text. With Omni on, the pipeline waits for Omni's transcript before the endpoint goes to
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

The tool LoRA is trained by `scripts/train_africa_tools_lora.py` and merged into a full snapshot. The current one (v5)
starts from `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` with the data of `frankenstein2/lab/africa_sft_data.py`:
multi-turn store dialogues in sw / sn / lg over the five store tools, the store backend's own result formats,
catalogue queries in the catalogue's terms, the store prompt on half of the cases, and a held-out split with other
products and phrasings. No published AfriqueQwen checkpoint calls tools without it.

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
make test-f3-e2e      # the store dialogue in sw, sn, lg against a running f3-serve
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

ASR, real Waxal clips (three per language, `labs/omni_duplex/real_asr_eval.py`), WER:

| Omni CTC | sw | sn | lg |
|---|---|---|---|
| v1 300M int4 | .293 | .346 | .706 |
| v1 1B int4 (the previous default) | .213 | .103 | .722 |
| v2 300M int4 | .242 | .273 | .705 |
| v2 1B int4 | .173 | .114 | .682 |
| v2 3B int4 | .052 | .104 | .548 |
| **v2 3B bf16 (default)** | **.040** | **.067** | **.496** |

The 3B model runs well inside real time on the GPU, a little slower than 1B; int4 saves memory but not time.

LLM, held-out tool set (60 cases; `labs/omni_duplex/africa_sft_eval.py`), with the store's system prompt:

| Model | tool choice | exact args | no-tool turns | final F1 |
|---|---|---|---|---|
| AfriqueQwen 4B 50Langs (base) | 0 | 0 | .67 | .24 |
| **+ tool LoRA** | **1.0** | **1.0** | **.97** | **.88** |
| AfriqueQwen 4B 50Langs Instruct v1 | 0 | 0 | 1.0 | .39 |
| AfriqueQwen 4B Instruct v2 | 0 | 0 | 1.0 | .27 |
| Qwen3.5 4B instruct | .53 | .43 | .93 | .22 |

The Instruct checkpoints see the tools (their chat template is Qwen3.5's, byte for byte) but answer that they cannot
look prices up: their instruction tuning had no tool use. Their finals are in the right language far more often than
the base model's, which makes the Instruct v1 the better base for the next tool SFT. As the standard profile's LLM they
fail the store demo in all 15 languages (no tool calls).

LoRA v5 against v4 on the v5 held-out split (72 cases, multi-turn, store prompt):

| LoRA | tool choice | exact args | no-tool turns | final F1 | final in the session's language |
|---|---|---|---|---|---|
| v4 (base model, single-turn data) | 1.0 | .56 | .73 | .35 | .73 |
| **v5 (Instruct v1, dialogues)** | **1.0** | **.67** | **.98** | **.89** | **.98** |

The arguments that differ are catalogue queries worded differently from the reference; the catalogue still finds the
product.

Served sessions (Omni v2 3B, LoRA v5, native tool calls):

- the store dialogue (`frankenstein2/tests/gpu/test_africa_dialogue_e2e.py`: the web UI's three lines, price, delivery,
  goodbye, the caller spoken by the server's AfricaTTS; the 15 languages' assertions plus the price): **sw, sn, lg pass,
  twice**. LoRA v4 in the same setup passes one of three.
- the semantic e2e (`frankenstein2/tests/gpu/test_africa_semantic_e2e.py`: a catalogue request per language, checked for
  the product kept by the ASR, `search_catalog` with it, the price in a final in the session's language, no markup,
  audio): **3 of 3**. The router path fails it (echoes, "Question:" leaks, a repetition loop).

## Limits

- Luganda ASR stays the weakest (WER about .5 with v2 3B).
- The LoRA's data are synthetic and small (84 training cases); some finals are odd (a delivery answer that asks for a
  phone number). Real recordings of store calls in these languages would be the next data.
- The lab store backend accepts a return's "yes" only in English, Italian and French: a "Ndiyo" is refused at commit.
- The backchannel is still the English "Mm-hmm" (the fixed phrases of sw / sn / lg fall back to English).
- Capacity under load was measured with the previous 1B / router setup only; the 3B + native tools setup is not.
- No real recordings of catalogue requests yet; the real clips are read speech.
- The LoRA knows five synthetic tools: a new tool needs new SFT data and a held-out check.
- The fixed phrases (holding, reminder, apology) are still English for sw / sn / lg.
- No barge-in or backchannel validation on African conversational audio.

## Tests

```bash
python -m pytest -q frankenstein2/tests                    # includes the African unit tests (no models)
python -m pytest -q frankenstein2/tests/gpu/test_africa_real_asr.py --gpu        # F2_OMNI_*, F2_AFRICA_CLIPS
python -m pytest -q frankenstein2/tests/gpu/test_africa_semantic_e2e.py --gpu    # a running African server
make test-f3-e2e                                                                 # the store dialogue, sw / sn / lg
```
