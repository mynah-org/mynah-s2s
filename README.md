# mynah-s2s

**Status: work in progress, experimental research code.** Not a production system.

Open-weight **full-duplex voice agents**: they listen while they speak, take turns on their own and call tools in
the middle of a conversation. The repository runs one in three modes:

| mode | start | languages | built from | GPU memory |
|---|---|---|---|---|
| **Frankenstein v2** (recommended) | `make f2` | 15 (it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et) | Tyger ears + Nemotron streaming ASR, Qwen3.5 4B, Pocket TTS | ~16 GB |
| **Frankenstein v3** (African profile, experimental) | `make f3` | Swahili, Shona, Luganda | Tyger ears + Omni CTC v2, AfriqueQwen 4B + tool LoRA, AfricaTTS | ~14 to 20 GB |
| **VoiceChat** (NVIDIA 11B duplex model) | `make voicechat` | English | one model | 46 GB+ |

The two Frankenstein modes share one engine (`frankenstein2/`): the same controller, async tools, tracing and web
UI, with different ears, LLM and voice. How they differ, and memory per component: [`docs/modes.md`](docs/modes.md).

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

`make f3` serves Swahili, Shona and Luganda with an African LLM and voice (`--talker africa`). Its models and setup,
what is measured and what is still open: [`docs/frankenstein3.md`](docs/frankenstein3.md). The AfricaTTS weights are
non-commercial (CC-BY-NC-4.0).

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
