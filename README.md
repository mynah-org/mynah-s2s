# mynah-s2s

**Status: work in progress, experimental research code.** Not a production system.

One open-weight **full-duplex voice agent**: it listens while it speaks, takes turns on its own and calls tools in
the middle of a conversation. The repository runs it in **three modes**. They differ in architecture, in the models
they use and in the languages they cover:

| mode | what it is | start | languages | GPU memory |
|---|---|---|---|---|
| **VoiceChat** | one heavy speech-to-speech model (NVIDIA NemotronLabs VoiceChat 11B) does everything: hearing, turn-taking, tool calls, speaking | `make voicechat` | English only | 46 GB or more |
| **Frankenstein v2** (recommended) | a light streaming cascade: Tyger ears (Nemotron streaming ASR + GRU turn-taking) → Qwen3.5 4B with async tool calls → Pocket TTS | `make f2` | 15: it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et | 17.7 GiB peak with 8 sessions |
| **Frankenstein v3** (African profile, experimental) | the same engine with another model mix, for languages outside the 15: ears for turn-taking only → Omni CTC v2 1B int4 (or 3B) → AfriqueQwen3.5 4B + our tool LoRA → AfricaTTS | `make f3` | 10 by default: sw, sn, lg, zu, xh, ha, ig, yo, rw, am | 19.1 GiB peak with 8 sessions (24.4 with Omni 3B) |

- **VoiceChat** runs NVIDIA's model unchanged on our multi-session engine (CUDA graphs, int8 / int4 packs).
- **Frankenstein v2** is the one to start with: multilingual, light, several sessions in one GPU process.
- **Frankenstein v3** shares v2's engine and controller (async tools, tracing, web UI). In our tests the store dialogue
  passes 37 of 40 runs over the ten languages, and the tool LoRA calls tools it never saw in training (weather,
  currency, reminders, bookings) in all ten. The AfricaTTS weights are non-commercial (CC-BY-NC-4.0).

**One web UI for all three** (`webui/`, http://127.0.0.1:8787): talk live, play a demo dialogue (a simulated caller
talks to the agent), and read the traces. It adapts to the running server's languages and voices.

Side-by-side comparison and memory per component: [`docs/modes.md`](docs/modes.md).

## Architecture

```text
VoiceChat  mic ─► one 11B model every 80 ms: perception ─► Thinker (text + tool channel) ─► EarTTS ─► codec
v2         mic ─► ears: Nemotron streaming ASR + Tyger GRU (end of turn, barge-in, backchannel)
                  └─► Qwen3.5 4B (own int8 engine, batched; async tools) ─► Pocket TTS: English base + per-language delta
v3         mic ─► ears: Tyger GRU + energy guard ─► Omni CTC v2 (whole turn)
                  └─► AfriqueQwen 4B + tool LoRA (same engine) ─► AfricaTTS: one model, per-language phonemes
```

- **One process, many sessions** (v2): ears, LLM and talker share the GPU and batch across sessions, each session
  with its own language and voice.
- **Pocket delta swapper** (v2): every language is a small 4-bit delta on one English Pocket base, swapped in and out
  of VRAM (LRU) while sessions talk; adding a language is copying its folder.
- **Own LLM engine** (v2, v3): int8 inference with continuous batching and CUDA graphs; tool calls run asynchronously
  while the agent says a holding phrase, with timeouts and an apology.
- **Turn reliability** (v2): per-language end-of-turn thresholds, a hold when the sentence is unfinished, an offline
  second ASR pass on uncertain turns.
- **v3**: Omni CTC transcribes the whole turn when the ears end it (the ears' ASR has no prompt for most African
  languages); talker, ears and LLM run in separate processes.
- **Tool LoRA** (v3): no published AfriqueQwen calls tools (their instruction tuning had none). A small LoRA (84
  synthetic store dialogues in three languages, 600 steps) fixes that, and not only for the store: on tools it never
  saw (weather, currency, reminders, bookings) it picks the right tool and arguments in all ten African languages and
  in English, better than Qwen3.5 4B; in served calls single tool requests work, while a multi-step booking flow it
  never saw does not yet. Moving Qwen's own post-training onto AfriqueQwen by weight arithmetic instead
  did not work (tool calls in English only). Details: [`docs/frankenstein3.md`](docs/frankenstein3.md).
- **VoiceChat**: NVIDIA's reference step, unchanged, on our engine: batched perception, Thinker, EarTTS and codec
  across sessions, int8 / int4 kernels, a tool controller ([`docs/architecture.md`](docs/architecture.md)).

## Models

| part | upstream | ours |
|---|---|---|
| ears (v2, v3) | [nineninesix/tyger](https://huggingface.co/nineninesix/tyger) | |
| LLM (v2) | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | |
| talker (v2) | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) + community language models | [gabrione/pocket-tts-deltas](https://huggingface.co/gabrione/pocket-tts-deltas): the per-language deltas |
| ASR (v3) | Meta [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) CTC v2 | [gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors): 300M / 1B / 3B as safetensors |
| LLM (v3) | [McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1) | [gabrione/afriqueqwen3.5-4b-50langs-instruct-tools](https://huggingface.co/gabrione/afriqueqwen3.5-4b-50langs-instruct-tools): + tool LoRA |
| talker (v3) | [AfriSpeech/africa-tts](https://huggingface.co/AfriSpeech/africa-tts) (non-commercial) | |
| VoiceChat | [nvidia/NVIDIA-NemotronLabs-VoiceChat-11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) | |

`make f2-setup`, `make f3-setup` and `make setup` download what their mode needs. The end-to-end tests' recorded
caller lines are a dataset, [gabrione/mynah-s2s-e2e-samples](https://huggingface.co/datasets/gabrione/mynah-s2s-e2e-samples)
(15 languages for v2, ten African languages for v3, with a WER check per language): `make e2e-samples`, or
`E2E_SAMPLES=1` on a setup, then `make test-f2-e2e` / `make test-f3-e2e` use them.

## Quick start (Frankenstein v2)

```bash
pip install -r frankenstein2/requirements.txt     # torch with CUDA first
export HF_TOKEN=...                               # kyutai/pocket-tts is gated: accept its terms first
make f2-setup                                     # downloads it/en/fr (F2_LANGS=it,en,fr,de for more)
make f2                                           # server + web UI on http://127.0.0.1:8787 (talk / demo)
make test-f2                                      # unit tests, no GPU or weights
```

The other two modes:

```bash
make f3-setup && make f3                          # Frankenstein v3 (African profile), same web UI
make setup-all && make voicechat                  # VoiceChat 11B (English), same web UI; make demo for one call
```

## Documentation

| mode | pages |
|---|---|
| all three | [`docs/modes.md`](docs/modes.md): comparison, how a turn flows, GPU memory |
| Frankenstein v2 | [`docs/frankenstein2.md`](docs/frankenstein2.md) (setup, tools, tracing, tests, limits), [`docs/frankenstein2-languages.md`](docs/frankenstein2-languages.md) (languages, delta packages) |
| Frankenstein v3 | [`docs/frankenstein3.md`](docs/frankenstein3.md) (models, setup, measurements, limits) |
| VoiceChat | [`docs/voicechat.md`](docs/voicechat.md), [`docs/running.md`](docs/running.md), [`docs/architecture.md`](docs/architecture.md), [`docs/benchmarks.md`](docs/benchmarks.md), [`docs/q8-quantization.md`](docs/q8-quantization.md), [`docs/limitations.md`](docs/limitations.md) |
| web UI | [`webui/README.md`](webui/README.md) |

## Research

What we surveyed (Moshi-family models, PersonaPlex, MoshiRAG, VoiceChat, omni models) and learned about tool calls in
duplex models: [`docs/research-summary.md`](docs/research-summary.md).

## License

Original code: MIT (see `LICENSE`). A few portions are modified copies of Apache-2.0 code from NVIDIA NeMo Speech
and the NemotronH model code; they stay under Apache-2.0 (`LICENSES/Apache-2.0.txt`), marked with SPDX headers and
listed in `NOTICE.md`. Model weights and upstream components keep their own licenses (VoiceChat model card:
OpenMDW 1.1; NeMo Speech: Apache-2.0; AfricaTTS weights: CC-BY-NC-4.0); this repository does not redistribute them.
