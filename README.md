# mynah-s2s

**Status: work in progress, experimental research code.** Not a production system.

An open-weight **full-duplex voice agent**: it listens while it speaks, takes turns on its own and calls tools in
the middle of a conversation. The recommended engine, **Frankenstein v3**, is a light streaming cascade of open
models with two language profiles; the repository also runs **VoiceChat**, one heavy duplex model, unchanged.

## Try it

| | languages | set up (once) | run | GPU memory, 8 sessions |
|---|---|---|---|---|
| **Frankenstein v3, multilingual** (recommended) | 15: it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et | `make f2-setup` | `make f2` | 17.7 GiB |
| **Frankenstein v3, African** | 10: sw, sn, lg, zu, xh, ha, ig, yo, rw, am | `make f3-setup` | `make f3` | 19.1 GiB |
| **VoiceChat** (NVIDIA 11B, the V2 engine) | English | `make setup-all` | `make voicechat` | 46 GB or more |

```bash
pip install -r frankenstein2/requirements.txt     # torch with CUDA first (https://pytorch.org/get-started/locally/)
export HF_TOKEN=...                               # a read token; kyutai/pocket-tts is gated: accept its terms first
make f2-setup && make f2                          # downloads ~12 GB, then server + web UI on http://127.0.0.1:8787
```

Every mode opens the same **web UI** (`webui/`, http://127.0.0.1:8787): talk live, play a demo dialogue (a simulated
caller talks to the agent) and read the traces. The `make` targets keep their historical names: `f2` is the
multilingual profile, `f3` the African one (both in `frankenstein2/`).

**One option changes the talker** (details [below](#talker-two-ways-to-speak-many-languages)):

```bash
make f2-setup F2_TALKER_MODE=phonemes-eu      && make f2 F2_TALKER_MODE=phonemes-eu       # one model, 14 languages
make f3-setup F3_TALKER_MODE=phonemes-africa  && make f3 F3_TALKER_MODE=phonemes-africa   # one model, 7 African
```

`make help` lists every target; `make f2-plan` / `make f3-plan` show what a setup would download, with sizes.

## Frankenstein v3: one engine, two profiles

```mermaid
flowchart LR
    mic([caller audio]) --> ears["ears<br/>Nemotron streaming ASR<br/>+ Tyger turn-taking GRU"]
    ears -- "end of turn, barge-in,<br/>backchannel" --> ctl{{controller}}
    ears -- "transcript<br/>(multilingual)" --> ctl
    ears -. "turn audio<br/>(African)" .-> omni["Omni CTC v2<br/>whole-turn ASR"] -.-> ctl
    ctl <--> llm["LLM<br/>Qwen3.5 4B<br/>or AfriqueQwen 4B + tool LoRA"]
    llm <-. "async tool calls<br/>(holding phrase meanwhile)" .-> tools[(tools)]
    ctl --> talker["talker<br/>Pocket TTS deltas / phoneme Pocket<br/>or AfricaTTS"] --> spk([agent audio])
```

Audio reaches the ears every 80 ms. They decide when the caller's turn ends, when the caller barges in and when a
backchannel fits. At the end of a turn the LLM gets the text and may call tools: the calls run asynchronously while
the agent says a holding phrase, with timeouts and an apology. The answer streams to the talker sentence by
sentence. Many sessions share the models and are batched together, each session with its own language and voice.

| | multilingual profile (`make f2`) | African profile (`make f3`) |
|---|---|---|
| turn-taking | Tyger GRU on the Nemotron encoder | the same, plus an energy / hangover guard |
| user text | the ears' streaming transcript (an offline second pass on uncertain turns) | Omni CTC v2 1B int4 (or 3B) on the whole turn: the ears' ASR has no prompt for most African languages |
| LLM | Qwen3.5 4B, int8, on our own batched engine with CUDA graphs | AfriqueQwen3.5 4B 50Langs Instruct + our tool LoRA, same engine |
| talker (default) | Pocket TTS: an English base + a 4-bit delta per language | AfricaTTS: one 110M model, phonemes per language (non-commercial weights) |
| talker (opt-in) | one phoneme-input Pocket model, 14 languages | one phoneme-input Pocket model, 7 languages |
| processes | one (`--runtime single`); separate processes with the phoneme talker | ears, LLM, ASR + controller, talker in their own processes |
| tests | 15 languages end to end from recorded callers; tool suites and multi-session gates in it, en, fr | store dialogue 37 of 40 runs over the ten languages (Omni 3B); tools never seen in training work in all ten |

**Tool LoRA** (African profile). No published AfriqueQwen calls tools: their instruction tuning had none. A small
LoRA (84 synthetic store dialogues in three languages, 600 steps) fixes that, and not only for the store: on tools
it never saw (weather, currency, reminders, bookings) it picks the right tool and arguments in all ten languages, and
does better than Qwen3.5 4B. Single tool requests work in served calls; a multi-step booking flow it never saw does
not yet. Moving Qwen's own post-training onto AfriqueQwen by weight arithmetic did not work (tool calls in English
only).

### Talker: two ways to speak many languages

```mermaid
flowchart LR
    subgraph delta["delta packages (default, multilingual)"]
        t1[text] --> n1[normaliser] --> p1["Pocket TTS<br/>English base + the language's<br/>4-bit delta"] --> a1([audio])
        lru[("deltas in VRAM<br/>LRU, swapped while<br/>sessions talk")] -.-> p1
    end
    subgraph phon["phoneme model (opt-in)"]
        t2[text] --> n2[normaliser] --> g2p["G2P<br/>espeak-ng 1.51, or our<br/>rule tables (African)"] --> ipa[IPA] --> p2["one phoneme-input<br/>Pocket TTS model<br/>for every language"] --> a2([audio])
    end
```

| | delta packages | phoneme model |
|---|---|---|
| what loads | one English Pocket base; each language a small delta, swapped in and out of VRAM | one model for all its languages: no swapping, sessions of different languages in one batch |
| languages | the 15 with a Pocket model (Kyutai's seven, eight community models) | 14 European / Asian ([`pocket-tts-phonemes-multilang`](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang), word stress included); 7 African ([`pocket-tts-phonemes-africa`](https://huggingface.co/gabrione/pocket-tts-phonemes-africa)) |
| a new language | a language's Pocket model, turned into a delta | a G2P (espeak-ng or a rule table) and a short training stage |
| extra dependencies | none | phonemizer + libespeak-ng 1.51 (GPL-3.0, installed by the setup into the talker's own environment, never bundled) |
| switch | default (`F2_TALKER_MODE` empty) | `F2_TALKER_MODE=phonemes-eu` / `F3_TALKER_MODE=phonemes-africa`, on the setup and on the run |

Both stay: the deltas are the official Pocket models' quality, the phoneme model is one load for every language.
How each works, flags and measurements: [`docs/modes.md`](docs/modes.md#talker-modes-opt-in-phoneme-input-pocket-tts).

## VoiceChat (V2 engine)

```text
mic ─► one 11B model every 80 ms: perception ─► Thinker (text + tool channel) ─► EarTTS ─► codec
```

NVIDIA's reference duplex step ([NemotronLabs VoiceChat 11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)),
unchanged, on our multi-session engine (batched perception, Thinker, EarTTS and codec; CUDA graphs; int8 / int4
packs), with a tool controller. English only, 46 GB or more. `make setup-all && make voicechat`; details in
[`docs/voicechat.md`](docs/voicechat.md).

## Models

| part | upstream | ours |
|---|---|---|
| ears | [nineninesix/tyger](https://huggingface.co/nineninesix/tyger) | |
| LLM, multilingual | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | |
| LLM, African | [McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1) | [gabrione/afriqueqwen3.5-4b-50langs-instruct-tools](https://huggingface.co/gabrione/afriqueqwen3.5-4b-50langs-instruct-tools): + tool LoRA |
| ASR, African | Meta [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) CTC v2 | [gabrione/omniasr-ctc-v2-safetensors](https://huggingface.co/gabrione/omniasr-ctc-v2-safetensors): 300M / 1B / 3B as safetensors |
| talker, delta | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) + community language models | [gabrione/pocket-tts-deltas](https://huggingface.co/gabrione/pocket-tts-deltas): the per-language deltas |
| talker, phonemes | [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) (the base we fine-tuned) | [gabrione/pocket-tts-phonemes-multilang](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang) (14 languages), [gabrione/pocket-tts-phonemes-africa](https://huggingface.co/gabrione/pocket-tts-phonemes-africa) (7, with our G2P tables) |
| talker, African | [AfriSpeech/africa-tts](https://huggingface.co/AfriSpeech/africa-tts) (non-commercial) | |
| VoiceChat | [nvidia/NVIDIA-NemotronLabs-VoiceChat-11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) | |

The setups download what their mode needs. The end-to-end tests' recorded caller lines are a dataset,
[gabrione/mynah-s2s-e2e-samples](https://huggingface.co/datasets/gabrione/mynah-s2s-e2e-samples) (15 languages for the
multilingual profile, ten African languages, a WER check per language): `make e2e-samples` (or `E2E_SAMPLES=1` on a
setup), then `make test-f2-e2e` / `make test-f3-e2e`.

## Tests

```bash
make test-f2           # unit tests of the engine: pure Python + numpy, no GPU or weights (what CI runs)
make test-f2-e2e       # multilingual profile end to end, per language, from the recorded callers (GPU)
make f3-serve & make test-f3-e2e    # African profile: store dialogue + scenarios against the running server
make test-cpu          # VoiceChat engine unit tests
```

## Training

What this repository trains, and where:

| what | how | page |
|---|---|---|
| phoneme-input Pocket TTS | a staged recipe on Kyutai's trainer (MIT): data (FLEURS, MLS, Common Voice), IPA, stages per profile, FLEURS evaluation, freeze; a new language = a G2P and a stage | [`labs/phoneme_tts/README.md`](labs/phoneme_tts/README.md) |
| our African G2P tables | spelling -> IPA rules, checked word by word against the IPA the model was trained on | [`labs/phoneme_tts/g2p/README.md`](labs/phoneme_tts/g2p/README.md) |
| tool LoRA for AfriqueQwen | synthetic multi-turn tool dialogues, LoRA merged into a full snapshot | `scripts/train_africa_tools_lora.py`, [`docs/frankenstein3.md`](docs/frankenstein3.md) |
| Pocket delta packages | the language model minus the English base, 4-bit | `frankenstein2/scripts/build_packages.py`, [`docs/frankenstein2-languages.md`](docs/frankenstein2-languages.md) |

## Documentation

| | pages |
|---|---|
| all modes | [`docs/modes.md`](docs/modes.md): comparison, how a turn flows, GPU memory, talker modes |
| multilingual profile | [`docs/frankenstein2.md`](docs/frankenstein2.md) (setup, LLM choice, tools, tracing, tests, limits), [`docs/frankenstein2-languages.md`](docs/frankenstein2-languages.md) (languages, delta packages) |
| African profile | [`docs/frankenstein3.md`](docs/frankenstein3.md) (models, setup, measurements, limits) |
| VoiceChat | [`docs/voicechat.md`](docs/voicechat.md), [`docs/running.md`](docs/running.md), [`docs/architecture.md`](docs/architecture.md), [`docs/benchmarks.md`](docs/benchmarks.md), [`docs/q8-quantization.md`](docs/q8-quantization.md), [`docs/limitations.md`](docs/limitations.md) |
| web UI | [`webui/README.md`](webui/README.md) |

Earlier designs stay in the tree: Frankenstein v1 (`frankenstein/`, experimental: VoiceChat's duplex loop for timing,
its Thinker in text mode, the Sophon Flash talker; `frankenstein/README.md`) and Frankenstein v2, the first version of
the multilingual profile (same code, same `make f2`).

## Research

What we surveyed (Moshi-family models, PersonaPlex, MoshiRAG, VoiceChat, omni models) and learned about tool calls in
duplex models: [`docs/research-summary.md`](docs/research-summary.md).

## License

Original code: MIT (see `LICENSE`). A few portions are modified copies of Apache-2.0 code from NVIDIA NeMo Speech
and the NemotronH model code; they stay under Apache-2.0 (`LICENSES/Apache-2.0.txt`), marked with SPDX headers and
listed in `NOTICE.md`. Model weights and upstream components keep their own licenses (VoiceChat model card:
OpenMDW 1.1; NeMo Speech: Apache-2.0; AfricaTTS weights: CC-BY-NC-4.0; our phoneme models: CC-BY-4.0); this
repository does not redistribute them. phonemizer and espeak-ng (GPL-3.0) are optional, installed by the setup into
the phoneme talker's own environment, never bundled.
