# Frankenstein v3 — the African profile (opt-in)

A second mode of the Frankenstein engine for Swahili (`sw`), Shona (`sn`) and Luganda (`lg`). The standard profile
(the 15 languages of `docs/frankenstein2-languages.md`: Tyger ears, Qwen3.5 4B, Pocket TTS packages) is unchanged and
stays the default; the African profile is selected with `--talker africa`.

## How it differs from the standard profile

| Piece | Standard profile | African profile |
|---|---|---|
| turn-taking | Tyger ears (streaming ASR + GRU endpoint) | the same Tyger GRU, wrapped by an energy / hangover guard (`ears/guard.py`) |
| user text | Tyger's streaming transcript (second pass on uncertain turns) | **Omni CTC** (`omni/`): the whole turn transcribed when the ears end it |
| LLM | Qwen3.5 4B, tools by native tool calls | **AfriqueQwen3.5 4B** (+ tool LoRA), a deterministic catalogue router in front |
| talker | Pocket TTS, one package per language | **AfricaTTS** (one 110M model, per-language G2P), its own process, true tensor batch |

The ears have no Shona or Luganda prompt (`sw` maps to Tyger's `sw-KE`, `sn` / `lg` to `auto`): they only decide when
the turn ends; Omni gives the text. With Omni on, the pipeline waits for Omni's transcript before the endpoint goes to
the controller (`omni/bridge.py`), which replaces the standard profile's second ASR pass.

## Models

| Model | Source | Licence |
|---|---|---|
| Omni CTC 300M / 1B | `facebook/omniASR-CTC-300M`, `facebook/omniASR-CTC-1B` (official `.pt`) | Apache-2.0 |
| AfriqueQwen3.5 4B 50 languages | `McGill-NLP/AfriqueQwen3.5-4B-50Langs` | see the model card |
| AfricaTTS | `AfriSpeech/africa-tts` | **CC-BY-NC-4.0** weights (MIT code): non-commercial unless licensed separately |

The Omni checkpoint is mapped once to safetensors by `scripts/prepare_omni_safetensors.py` (PyTorch and SentencePiece;
no ONNX anywhere in the runtime or in the preparation) and optionally pre-quantised by
`scripts/quantize_omni_safetensors.py`. The model is our own Torch implementation (`omni/torch_model.py`), bf16 /
int8 / int4 weight-only linears, batched across sessions (`omni/torch_asr.py`).

The tool LoRA is trained by `scripts/train_africa_tools_lora.py` on the five store tools (synthetic sw / sn / lg
requests, a held-out split with disjoint surface forms) and merged into a full snapshot.

## Environment and launch

```bash
export F2_OMNI_1B_SAFETENSORS=/path/omni1b_int4.safetensors     # or F2_OMNI_300_SAFETENSORS for 300M
export F2_OMNI_TOKENS=/path/omni1b_tokens.txt
export F2_AFRIQUE_QWEN=/path/AfriqueQwen3.5-4B-50Langs          # the base model
export F2_AFRIQUE_QWEN_LORA=/path/afrique_tools_lora            # the merged tool LoRA (used when set)
export F2_AFRICA_PYTHON=/path/to/python-with-africa-tts          # africa-tts, africa-g2p, pocket-tts>=4.0.1

python frankenstein2/server/serve.py --runtime procs --llm-preset afrique --talker africa \
  --africa-device cuda --africa-langs sw,sn,lg --omni-device cuda \
  --ears-bundle "$F2_EARS_BUNDLE" --qwen-src "$PWD" --trace-dir /path/traces --port 8891
```

Defaults with `--talker africa`: Omni 1B int4 when no Omni model is given, the LoRA when `F2_AFRIQUE_QWEN_LORA` is set,
the guard on (`--no-africa-guard`), the tool router on (`--no-africa-tool-router`), AfricaTTS true tensor batch on
(`--no-africa-tensor-batch` falls back to `--africa-workers` model copies). AfricaTTS runs in its own interpreter so
its `pocket_tts` never meets the standard profile's Pocket loader; the profile needs `--runtime procs`.

## Runtime guards specific to the profile

- **Guard**: drops an ears endpoint while speech is still active or the trailing silence is under 500 ms, and ends the
  turn itself after real silence.
- **Router** (`llm/africa.py`): a catalogue request (sofa, price, kununua, okugula...) runs `search_catalog` before the
  LLM, which then answers from the tool result.
- An empty `<tool_call>` (no function) becomes the fixed out-of-scope phrase of the session's language
  (`langs.py`, `out_of_scope`).
- A final that repeats the same sentence twice is cut after the first copy (`llm/qwen_own/batch.py`).
- The Qwen process releases a session's slot on close (`releases_slots`).

## Quality

Real Waxal clips, three per language (`frankenstein2/tests/gpu/test_africa_real_asr.py`):

| Omni CTC | sw WER / CER | sn WER / CER | lg WER / CER |
|---|---|---|---|
| 300M int4 | .287 / .141 | .368 / .083 | .699 / .226 |
| 1B int4 (default) | .213 / .074 | .103 / .034 | .722 / .193 |

LLM on the held-out tool set: the base AfriqueQwen picks the right tool in 3 % of the cases; the LoRA gets tool choice
and exact arguments right on all of them, no-tool turns right in 90 %, final F1 0.81.

Semantic e2e (`frankenstein2/tests/gpu/test_africa_semantic_e2e.py`, checker `labs/omni_duplex/africa_semantic_check.py`):
one session per language, asserting the ASR kept the product, `search_catalog` with the product in the query, a final
in the session's language with the price, no markup or echo, LLM and TTS done, agent audio. Passes 3 of 3 with the
defaults.

## Limits

- Luganda ASR is weak (WER about .7 with 1B; the 3B CTC model reads it better but is too slow for live turns).
- 1B Omni costs capacity: with many concurrent sessions some finals miss the LLM deadline; 300M int4 holds more
  sessions. Keep the router on.
- With the router on, the LLM gets no tool schemas and only answers from the router's result: the LoRA's own tool
  calls are not what serves by default (open: see why the tool-call path fails under load and in chat format).
- No real recordings of catalogue requests yet; the real clips are read speech.
- The LoRA knows five synthetic tools: a new tool needs new SFT data and a held-out check.
- The fixed phrases (holding, reminder, apology) are still English for sw / sn / lg.
- No barge-in or backchannel validation on African conversational audio.

## Tests

```bash
python -m pytest -q frankenstein2/tests                    # includes the African unit tests (no models)
python -m pytest -q frankenstein2/tests/gpu/test_africa_real_asr.py --gpu        # F2_OMNI_*, F2_AFRICA_CLIPS
python -m pytest -q frankenstein2/tests/gpu/test_africa_semantic_e2e.py --gpu    # a running African server
```
