# mynah-s2s

**Status: work in progress, experimental research code.** Not a production system.

An open-weight **full-duplex voice agent**: it listens while it speaks, takes turns on its own and calls tools in
the middle of a conversation. It runs in three **profiles**: two are the **hybrid** engine, a light streaming cascade
of open models (ears, LLM with tools, talker), with a model mix for 15 languages or for 10 African ones; the third,
**voicechat**, is one heavy duplex model (NVIDIA VoiceChat 11B) that does everything, unchanged.

## Try it

| | languages | set up (once) | run | GPU memory (peak, all processes, 8 sessions) |
|---|---|---|---|---|
| **hybrid-multi** (recommended) | 15: it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et | `make hybrid-multi-setup` | `make hybrid-multi` | 21.6 GiB (phoneme model); legacy delta: 17.7 GiB with 3 languages in VRAM, 18.8 with all 15 |
| **hybrid-african** | ASR: 10; commercial phoneme talker: sw, am, zu, yo, ha, lg, rw | `make hybrid-african-setup` | `make hybrid-african` | 23.5 GiB with Omni 1B int4 and 8 phoneme sessions |
| **voicechat** (NVIDIA 11B) | English | `make setup-all` | `make voicechat` | 46 GB or more |

One command on a Linux machine with an NVIDIA GPU (a venv, torch for the driver's CUDA, the requirements, the
models; the HF token from `$HF_TOKEN` or `~/.hf_token`):

```bash
bash scripts/install.sh                          # hybrid-multi, 15 languages; then: make hybrid-multi HYBRID_PYTHON=.venv/bin/python
bash scripts/install.sh all --phonemes --e2e     # both profiles, both talkers, the recorded callers for the e2e tests
```

With uv, the locked environment (`pyproject.toml` + `uv.lock`; torch from the PyTorch CUDA 13.0 index on Linux;
`scripts/install.sh` picks the index for older drivers):

```bash
uv sync --extra phonemes --extra test          # hybrid-multi or the commercial African phoneme profile
```

Or step by step:

```bash
pip install -r hybrid/requirements.txt     # torch with CUDA first (https://pytorch.org/get-started/locally/)
export HF_TOKEN=...                               # a read token; kyutai/pocket-tts is gated: accept its terms first
make hybrid-multi-setup && make hybrid-multi      # downloads ~12 GB, then server + web UI on http://127.0.0.1:8787
```

Every profile opens the same **web UI** (`webui/`, http://127.0.0.1:8787): talk live, play a demo dialogue (a
simulated caller talks to the agent) and read the traces.

**One option changes the talker** (details [below](#talker-two-ways-to-speak-many-languages)):

```bash
make hybrid-multi-setup                    && make hybrid-multi                    # default: one model, 14 languages
make hybrid-multi-setup TALKER=delta       && make hybrid-multi TALKER=delta       # optional legacy delta loader
make hybrid-african-setup TALKER=phonemes && make hybrid-african TALKER=phonemes   # one model, 7 African languages
```

The memory per profile, talker and number of sessions, measured on one machine: [`docs/modes.md`](docs/modes.md#gpu-memory).
`make help` lists every target; `make hybrid-multi-plan` / `make hybrid-african-plan` show what a setup would
download, with sizes.

## The hybrid engine: one cascade, two profiles

```mermaid
flowchart LR
    mic([caller audio]) --> ears["ears<br/>Nemotron streaming ASR<br/>+ Tyger turn-taking GRU"]
    ears -- "end of turn, barge-in,<br/>backchannel" --> ctl{{controller}}
    ears -- "transcript<br/>(hybrid-multi)" --> ctl
    ears -. "turn audio<br/>(hybrid-african)" .-> omni["Omni CTC v2<br/>whole-turn ASR"] -.-> ctl
    ctl <--> llm["LLM<br/>Qwen3.5 4B<br/>or AfriqueQwen 4B + tool LoRA"]
    llm <-. "async tool calls<br/>(holding phrase meanwhile)" .-> tools[(tools)]
    ctl --> talker["talker<br/>Pocket TTS deltas / phoneme Pocket"] --> spk([agent audio])
```

Audio reaches the ears every 80 ms. They decide when the caller's turn ends, when the caller barges in and when a
backchannel fits. At the end of a turn the LLM gets the text and may call tools: the calls run asynchronously while
the agent says a holding phrase, with timeouts and an apology. The answer streams to the talker sentence by
sentence. Many sessions share the models and are batched together, each session with its own language and voice.

| | hybrid-multi profile (`make hybrid-multi`) | hybrid-african profile (`make hybrid-african`) |
|---|---|---|
| turn-taking | Tyger GRU on the Nemotron encoder | the same, plus an energy / hangover guard |
| user text | the ears' streaming transcript (an offline second pass on uncertain turns) | Omni CTC v2 1B int4 (or 3B) on the whole turn: the ears' ASR has no prompt for most African languages |
| LLM | Qwen3.5 4B, int8, on our own batched engine with CUDA graphs | AfriqueQwen3.5 4B 50Langs Instruct + our tool LoRA, same engine |
| talker (default) | one phoneme-input Pocket model, 14 languages | one commercial phoneme-input Pocket model, 7 languages |
| talker (optional) | Pocket TTS: an English base + a 4-bit delta per language | none; the old AfricaTTS path is historical lab-only |
| processes | one (`--runtime single`), also with the phoneme talker | one (`--runtime single`) with Omni, LLM and the phoneme model |
| tests | 15 languages end to end from recorded callers; tool suites and multi-session gates in it, en, fr | store dialogue 37 of 40 runs over the ten languages (Omni 3B); tools never seen in training work in all ten |

**Tool LoRA** (hybrid-african profile). No published AfriqueQwen calls tools: their instruction tuning had none. A small
LoRA (v8: synthetic store dialogues plus multi-step booking flows in five domains, 700 steps) fixes that, and not only
for the store: on tools it never saw (weather, currency, reminders, bookings) it picks the right tool and arguments in
all ten languages, better than Qwen3.5 4B, and it follows a booking flow of a domain held out of training (the
restaurant: 10 of 10 on written text, 7 of 7 on the callers as the ASR heard them; v5, store only: 0 of 10). Moving Qwen's own post-training onto AfriqueQwen by weight arithmetic did not work (tool calls in English
only).

### Talker: two ways to speak many languages

```mermaid
flowchart LR
    subgraph delta["delta packages (optional in hybrid-multi)"]
        t1[text] --> n1[normaliser] --> p1["Pocket TTS<br/>English base + the language's<br/>4-bit delta"] --> a1([audio])
        lru[("deltas in VRAM<br/>LRU, swapped while<br/>sessions talk")] -.-> p1
    end
    subgraph phon["phoneme model (default in hybrid-multi)"]
        t2[text] --> n2[normaliser] --> g2p["word tables<br/>(the training G2P's output,<br/>our rule tables for the rest)"] --> ipa[IPA] --> p2["one phoneme-input<br/>Pocket TTS model<br/>for every language"] --> a2([audio])
    end
```

| | delta packages | phoneme model |
|---|---|---|
| what loads | one English Pocket base; each language a small delta, swapped in and out of VRAM | one model for all its languages: no swapping, sessions of different languages in one batch |
| languages | the 15 with a Pocket model (Kyutai's seven, eight community models) | 14 European / Asian ([`pocket-tts-phonemes-multilang`](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang), word stress included); African v2 tables are a validation candidate with no current adapted release checkpoint |
| a new language | a language's Pocket model, turned into a delta | a G2P (espeak-ng or a rule table), a short training stage, its word table |
| extra dependencies | none | pocket-tts (MIT) in the engine's environment; no G2P program at serving time (the model repos ship word tables; espeak-ng only to build new ones) |
| voices | the agent's reference voice | a native voice per language (Kyutai's CC0 voice donations): the model takes the voice's accent |
| switch | `TALKER=delta`, on the setup and on the run | default; use no `TALKER` value |

Both stay: the deltas remain the legacy comparison path, while the phoneme model is one load for every language.
How each works, flags and measurements: [`docs/modes.md`](docs/modes.md#talker-modes-phoneme-input-pocket-tts).

## The voicechat profile

```text
mic ─► one 11B model every 80 ms: perception ─► Thinker (text + tool channel) ─► EarTTS ─► codec
```

NVIDIA's reference duplex step ([NemotronLabs VoiceChat 11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)),
unchanged, on our multi-session engine (batched perception, Thinker, EarTTS and codec; CUDA graphs; int8 / int4
packs), with a tool controller: the V2 engine (`v2/`). English only, 46 GB or more. `make setup-all && make voicechat`; details in
[`docs/voicechat.md`](docs/voicechat.md).

## Models

| part | upstream | ours |
|---|---|---|
| ears | [nineninesix/tyger](https://huggingface.co/nineninesix/tyger) | |
| LLM, hybrid-multi | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | |
| LLM, hybrid-african | [McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1) | [gabrione/afriqueqwen3.5-4b-50langs-instruct-tools](https://huggingface.co/gabrione/afriqueqwen3.5-4b-50langs-instruct-tools): + tool LoRA |
| ASR, hybrid-african | Meta [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) CTC v2 | [gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors): 300M / 1B / 3B as safetensors |
| talker, delta | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) + community language models | [gabrione/pocket-tts-deltas](https://huggingface.co/gabrione/pocket-tts-deltas): the per-language deltas |
| talker, phonemes | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) (the base we fine-tuned) | [gabrione/pocket-tts-phonemes-multilang](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang) (14 languages); the older African checkpoint is historical/lab-only, while the independent v2 tables remain a candidate frontend |
| VoiceChat | [nvidia/NVIDIA-NemotronLabs-VoiceChat-11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) | |

The setups download what their profile needs. The end-to-end tests' recorded caller lines are a dataset,
[gabrione/mynah-s2s-e2e-samples](https://huggingface.co/datasets/gabrione/mynah-s2s-e2e-samples) (15 languages for the
hybrid-multi profile, ten African languages, a WER check per language): `make e2e-samples` (or `E2E_SAMPLES=1` on a
setup), then `make test-hybrid-multi-e2e` / `make test-hybrid-african-e2e`.

## Tests

```bash
make test-engine              # hybrid engine unit tests: pure Python + numpy, no GPU or weights (what CI runs)
make test-hybrid-multi-e2e    # hybrid-multi end to end, per language, from the recorded callers (GPU)
make test-hybrid-african-e2e  # hybrid-african: store dialogue + scenarios against a running make hybrid-african-serve
make test-cpu                 # voicechat (V2 engine) unit tests
```

## Training

What this repository trains, and where:

| what | how | page |
|---|---|---|
| phoneme-input Pocket TTS | a staged recipe on Kyutai's trainer (MIT): data (FLEURS, MLS, Common Voice), IPA, stages per profile, FLEURS evaluation, freeze; a new language = a G2P and a stage | [`labs/phoneme_tts/README.md`](labs/phoneme_tts/README.md) |
| our African G2P tables | spelling -> IPA rules, checked word by word against the IPA the model was trained on | [`labs/phoneme_tts/g2p/README.md`](labs/phoneme_tts/g2p/README.md) |
| tool LoRA for AfriqueQwen | synthetic multi-turn tool dialogues, LoRA merged into a full snapshot | `scripts/train_africa_tools_lora.py`, [`docs/hybrid-african.md`](docs/hybrid-african.md) |
| Pocket delta packages | the language model minus the English base, 4-bit | `hybrid/scripts/build_packages.py`, [`docs/hybrid-multi-languages.md`](docs/hybrid-multi-languages.md) |

## Documentation

| | pages |
|---|---|
| all profiles | [`docs/modes.md`](docs/modes.md): comparison, how a turn flows, GPU memory, talker modes |
| hybrid-multi profile | [`docs/hybrid-multi.md`](docs/hybrid-multi.md) (setup, LLM choice, tools, tracing, tests, limits), [`docs/hybrid-multi-languages.md`](docs/hybrid-multi-languages.md) (languages, delta packages) |
| hybrid-african profile | [`docs/hybrid-african.md`](docs/hybrid-african.md) (models, setup, measurements, limits) |
| voicechat profile | [`docs/voicechat.md`](docs/voicechat.md), [`docs/running.md`](docs/running.md), [`docs/architecture.md`](docs/architecture.md), [`docs/benchmarks.md`](docs/benchmarks.md), [`docs/q8-quantization.md`](docs/q8-quantization.md), [`docs/limitations.md`](docs/limitations.md) |
| web UI | [`webui/README.md`](webui/README.md) |

**Code layout.** The hybrid engine (both profiles) is `hybrid/`, the voicechat engine `v2/`, the web UI
`webui/`, research and training `labs/`, a header-only model architecture inspector `tools/inspect/`
([`tools/inspect/README.md`](tools/inspect/README.md)). Older names, still in file names and env variables:
"Frankenstein v2" is the hybrid-multi profile's first version (`make f2*` still works), "Frankenstein v3" the
hybrid-african one (`make f3*`, `F3_*`). `frankenstein/` holds an earlier experimental design (VoiceChat's duplex loop
for timing, its Thinker in text mode, the Sophon Flash talker; [`frankenstein/README.md`](frankenstein/README.md)).

## Research

What we surveyed (Moshi-family models, PersonaPlex, MoshiRAG, VoiceChat, omni models) and learned about tool calls in
duplex models: [`docs/research-summary.md`](docs/research-summary.md).

## Related projects

This runtime is one of three independent projects: **UPB** (phonetic model research, training and releases,
https://github.com/mynah-org/upb) and **STIT** (reusable speech analysis, calibration and integrity tooling,
https://github.com/mynah-org/mynah-stit). Who owns what and how a model reaches this runtime:
[docs/related-projects.md](docs/related-projects.md).

## License

Original code: MIT (see `LICENSE`). A few portions are modified copies of Apache-2.0 code from NVIDIA NeMo Speech
and the NemotronH model code; they stay under Apache-2.0 (`LICENSES/Apache-2.0.txt`), marked with SPDX headers and
listed in `NOTICE.md`. Model weights and upstream components keep their own licenses (VoiceChat model card:
OpenMDW 1.1; NeMo Speech: Apache-2.0; our phoneme models: CC-BY-4.0); this repository does not redistribute them.
The historical AfricaTTS/AfricaG2P lab path and its non-commercial resources are excluded from the commercial setup
and release baseline. phonemizer and espeak-ng (GPL-3.0) are optional, installed by the setup into the phoneme
talker's own environment, never bundled.
