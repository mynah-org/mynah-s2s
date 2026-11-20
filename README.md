# mynah-s2s

**Status: work in progress, experimental research code.** Not a production system.

Open-weight **full-duplex voice agents**: they listen while they speak, take turns on their own and call tools in
the middle of a conversation. The repository runs one in three modes:

| mode | start | languages | built from | GPU memory |
|---|---|---|---|---|
| **Frankenstein v2** (recommended) | `make f2` | 15 (it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et) | Tyger ears + Nemotron streaming ASR, Qwen3.5 4B, Pocket TTS | ~18 GB |
| **Frankenstein v3** (African profile, experimental) | `make f3` | 10 African (sw, sn, lg, zu, xh, ha, ig, yo, rw, am) | Tyger ears + Omni CTC v2, AfriqueQwen 4B + tool LoRA, AfricaTTS | ~26 GB (Omni 3B) |
| **VoiceChat** (NVIDIA 11B duplex model) | `make voicechat` | English | one model | 46 GB+ |

The two Frankenstein modes share one engine (`frankenstein2/`): the same controller, async tools, tracing and web
UI, with different ears, LLM and voice. How they differ, and memory per component: [`docs/modes.md`](docs/modes.md).

## Architecture

```text
v2   mic ─► ears: Nemotron streaming ASR + Tyger GRU (end of turn, barge-in, backchannel)
            └─► Qwen3.5 4B (own int8 engine, batched; async tools) ─► Pocket TTS: English base + per-language delta
v3   mic ─► ears: Tyger GRU + energy guard ─► Omni CTC v2 (whole turn)
            └─► AfriqueQwen 4B + tool LoRA (same engine) ─► AfricaTTS: one model, per-language phonemes
```

- **One process, many sessions** (v2): ears, LLM and talker share the GPU and batch across sessions, each session
  with its own language and voice.
- **Pocket delta swapper** (v2): every language is a small 4-bit delta on one English Pocket base, swapped in and out
  of VRAM (LRU) while sessions talk; adding a language is copying its folder.
- **Own LLM engine**: Qwen3.5 on our int8 inference engine with continuous batching and CUDA graphs; tool calls run
  asynchronously while the agent says a holding phrase, with timeouts and an apology.
- **Turn reliability** (v2): per-language end-of-turn thresholds, a hold when the sentence is unfinished, an offline
  second ASR pass on uncertain turns.
- **v3**: Omni CTC transcribes the whole turn when the ears end it (the ears' ASR has no prompt for most African
  languages); a LoRA teaches the African LLM the tools (no published AfriqueQwen calls them); talker, ears and LLM run
  in separate processes.

## Models

| part | upstream | ours |
|---|---|---|
| ears | [nineninesix/tyger](https://huggingface.co/nineninesix/tyger) | |
| LLM (v2) | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | |
| talker (v2) | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) + community language models | [gabrione/pocket-tts-deltas](https://huggingface.co/gabrione/pocket-tts-deltas): the per-language deltas |
| ASR (v3) | Meta [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) CTC v2 | [gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors): 300M / 1B / 3B as safetensors |
| LLM (v3) | [McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1) | [gabrione/afriqueqwen3.5-4b-50langs-instruct-tools](https://huggingface.co/gabrione/afriqueqwen3.5-4b-50langs-instruct-tools): + tool LoRA |
| talker (v3) | [AfriSpeech/africa-tts](https://huggingface.co/AfriSpeech/africa-tts) (non-commercial) | |
| VoiceChat | [nvidia/NVIDIA-NemotronLabs-VoiceChat-11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) | |

`make f2-setup` and `make f3-setup` download what their mode needs.

## Quick start (Frankenstein v2)

```bash
pip install -r frankenstein2/requirements.txt     # torch with CUDA first
export HF_TOKEN=...                               # kyutai/pocket-tts is gated: accept its terms first
make f2-setup                                     # downloads it/en/fr (F2_LANGS=it,en,fr,de for more)
make f2                                           # server + web UI on http://127.0.0.1:8787 (talk / demo)
make test-f2                                      # unit tests, no GPU or weights
```

In the web UI you can talk in any served language, or play a demo dialogue (a simulated caller talks to the agent).
Setup, tools, tracing, tests and limits: [`docs/frankenstein2.md`](docs/frankenstein2.md); languages:
[`docs/frankenstein2-languages.md`](docs/frankenstein2-languages.md).

## Frankenstein v3 (African profile)

`make f3` serves ten African languages with an African LLM and voice (`--talker africa`): in four runs of the store
dialogue 37 of 40 pass, and the tool LoRA calls tools it never saw (weather, currency, reminders, bookings) in all ten.
Models, setup, measurements and what is still open: [`docs/frankenstein3.md`](docs/frankenstein3.md). The AfricaTTS
weights are non-commercial (CC-BY-NC-4.0).

## VoiceChat

The runtime for [NVIDIA NemotronLabs VoiceChat 11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)
(English only, one 11B model): `make setup-all`, then `make voicechat` (server + web UI) or `make demo`. Everything
else: [`docs/voicechat.md`](docs/voicechat.md), [`docs/running.md`](docs/running.md),
[`docs/architecture.md`](docs/architecture.md), [`docs/benchmarks.md`](docs/benchmarks.md).

## Research

What we surveyed (Moshi-family models, PersonaPlex, MoshiRAG, VoiceChat, omni models) and learned about tool calls in
duplex models: [`docs/research-summary.md`](docs/research-summary.md), [`docs/limitations.md`](docs/limitations.md).

## License

Original code: MIT (see `LICENSE`). A few portions are modified copies of Apache-2.0 code from NVIDIA NeMo Speech
and the NemotronH model code; they stay under Apache-2.0 (`LICENSES/Apache-2.0.txt`), marked with SPDX headers and
listed in `NOTICE.md`. Model weights and upstream components keep their own licenses (VoiceChat model card:
OpenMDW 1.1; NeMo Speech: Apache-2.0); this repository does not redistribute them.
