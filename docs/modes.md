# The three modes

This repository runs a full-duplex voice agent (it listens while it speaks, takes turns on its own and calls tools)
in three ways. Two are assembled from separate open models (the Frankenstein engine), one is a single duplex model.

| | **Frankenstein v2** | **Frankenstein v3** (African profile) | **VoiceChat** (V2 engine) |
|---|---|---|---|
| what it is | a light streaming cascade (recommended) | the same engine with another model mix, for languages outside the 15 | one heavy speech-to-speech model, English only |
| start | `make f2` | `make f3` | `make voicechat` |
| languages | 15: it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et | 10: sw, sn, lg, zu, xh, ha, ig, yo, rw, am | English |
| turn-taking | Tyger GRU | Tyger GRU + energy / hangover guard | the model itself |
| user text | Nemotron 3.5 ASR Streaming (+ an offline second pass on uncertain turns) | Omni CTC v2 1B int4 (or 3B) on the whole turn | the model itself |
| LLM (tools) | Qwen3.5 4B, int8, native tool calls | AfriqueQwen3.5 4B 50Langs Instruct + our tool LoRA | the model itself |
| talker | Pocket TTS, a 4-bit delta per language on one English base | AfricaTTS: one 110M model, per-language phonemes | the model itself (EarTTS) |
| processes | one (`--runtime single`) | ears, LLM, talker in their own processes (`--runtime procs`) | one |
| GPU memory (measured peak, all processes, 8 sessions) | 17.7 GiB | 19.1 GiB (24.4 with Omni 3B bf16) | 46 GB or more |
| licence of the weights | open (Kyutai voices CC-BY-4.0) | AfricaTTS weights CC-BY-NC-4.0: non-commercial | OpenMDW 1.1 |
| web UI | http://127.0.0.1:8787 | the same page | the same page |
| details | [frankenstein2.md](frankenstein2.md), [languages](frankenstein2-languages.md) | [frankenstein3.md](frankenstein3.md) | [voicechat.md](voicechat.md) |

## How a turn flows

**Frankenstein v2.** Microphone audio goes to the ears every 80 ms: a streaming ASR writes the user's words and the
Tyger GRU decides when the turn ends, when the user barges in and when a backchannel fits. At the end of the turn the
LLM gets the text, may call tools (they run asynchronously; the agent says a holding phrase meanwhile), and streams
its answer to the talker sentence by sentence. Everything shares one GPU process and is batched across sessions.

**Frankenstein v3.** The same control loop and controller. The difference is where the user's text comes from: the
ears only decide the turn (their ASR has no prompt for most African languages), and when the turn ends Omni CTC
transcribes the whole turn in one pass. The LLM is an African continued-pretraining model with instruction tuning,
plus a small LoRA that teaches it the store's tools; the talker is AfricaTTS, which reads phonemes, so one small
model speaks about ninety African languages.

**VoiceChat.** One 11B model does everything at the frame level (hearing, thinking, tool calls, speaking): NVIDIA's
reference step, on our multi-session engine with CUDA graphs and int8 / int4 kernels.

## GPU memory

Measured with `nvidia-smi` once the server is READY, after a from-scratch `make f2-setup` / `make f3-setup`.

Frankenstein v2: about 12 GB of downloads with three languages; the one process holds 15.7 GiB idle with 8 LLM slots
(it, en, fr; more languages in VRAM: `--talker-vram-langs`).

Frankenstein v3 (the default: Omni 1B int4, 8 LLM slots), one row per process, idle:

| process | memory |
|---|---|
| ears (Tyger bundle) | 5.1 GiB |
| LLM (int8 weights 4.5 GB, CUDA graphs and KV for 8 slots) | 12.8 GiB |
| server: Omni CTC v2 1B in int4 + controller | 0.7 GiB |
| AfricaTTS | 0.6 GiB |
| **total** | **19.1 GiB** |

Omni 3B in bf16 adds about 5.3 GiB (24.4 GiB); in int8 it is as accurate at half the weights (3.1 GB instead of
6.2 GB). Fewer LLM slots (`--qwen-slots`) shrink the LLM's share.

### Under load

The peak of every process together while C store dialogues run at once (`frankenstein2/lab/vram_load.py`, the server
started with `make f2-serve` / `make f3-serve` and `--max-sessions` = the LLM slots), in GiB as `nvidia-smi` reports;
every dialogue was answered unless noted:

| setup | idle | 1 session | 4 sessions | 8 sessions |
|---|---|---|---|---|
| v2, 8 LLM slots | 15.7 | 16.7 | 17.2 | **17.7** |
| v2, 4 LLM slots | 14.1 | 15.0 | **15.5** | |
| v3, Omni 1B int4, 8 LLM slots (default) | **19.1** | 19.6 | 16.4 | 16.8 |
| v3, Omni 1B int4, 4 LLM slots | **19.1** | 19.6 | 15.0 | |
| v3, Omni 3B bf16, 8 LLM slots | **24.4** | 24.8 | 21.9 | 22.3 (2 of 8 dialogues not fully answered) |

So both v2 and v3 (with its default Omni 1B int4) fit a 24 GB GPU with eight sessions; v3 with Omni 3B bf16 needs
more than 24 GB. In v3 the peak is at start: the LLM process holds about 4 GiB more after its warm-up than under load.

The server runs with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by `serve.py` for every process unless
already set). With PyTorch's default allocator the ears' process kept cached, fragmented blocks and grew about 1.3 GiB
per concurrent session: v3 with Omni 1B int4 reached 30.4 GiB with eight sessions instead of 16.8.
Measured on one machine with unified memory; check the numbers on your GPU with the same script.

VoiceChat: the 11B model in bf16 peaks at about 42 GB for one session; int4 / int8 packs lower it
([q8-quantization.md](q8-quantization.md)).

## Talker modes (opt-in): phoneme-input Pocket TTS

Next to today's talkers (the delta packages over Kyutai's Pocket models for v2, AfricaTTS for v3, both unchanged and
still the defaults) the server can run one **phoneme-input Pocket TTS** for a whole profile: a Pocket model fine-tuned
from the English 24-layer base on IPA (`labs/phoneme_tts`), one model for all its languages.

| `--talker-mode` | profile | model | G2P per language |
|---|---|---|---|
| `auto` (default) | any | today's talker: `delta` for v2, `africatts` with `--talker africa` | - |
| `phonemes-eu` | v2 | `eu14-s7-12000`: it, es, fr, de, en, nl, pt, pl, cs, ru, tr, et, hi, ko | espeak-ng |
| `phonemes-africa` | v3 (`--talker africa`) | `africa-a6-11000`: sw, am, zu, yo, ha, lg, rw | espeak-ng for sw, am; africa-g2p for the others |

```bash
make f2-serve F2_TALKER_MODE=phonemes-eu            # F2_PHONEME_PYTHON, F2_PHONEME_EU_MODEL in F2_ENV or the shell
make f3-serve F3_TALKER_MODE=phonemes-africa        # F2_PHONEME_PYTHON, F2_PHONEME_AFRICA_MODEL; plus F3_ARGS="--phoneme-voice sw=voice.wav ..."
# or directly: serve.py ... --runtime procs --talker-mode phonemes-eu --phoneme-python PY --phoneme-model DIR \
#   [--phoneme-langs it,es] [--phoneme-g2p yo=espeak] [--phoneme-voice LANG=wav | default=wav] [--phoneme-cfg 2]
```

The models are not published yet (planned repositories `pocket-tts-phonemes-multilang-eu` and
`pocket-tts-phonemes-africa`): `--phoneme-model` is a frozen model folder (`labs/phoneme_tts/freeze.py`:
`model.safetensors`, `model.yaml`, `manifest.json`, the run's `smoke.yaml`; the IPA tokenizer is found in the folder,
through `smoke.yaml` or with `--phoneme-tokenizer`).

How it works (`frankenstein2/tts/phoneme_frontend.py`, `phoneme_batch.py`, `phoneme_server.py`):

- **Text to IPA exactly as in training.** The engine's text normaliser runs first, as for every talker (numbers,
  prices, times in words for it / fr / en; other languages get the text as written). Then every word is phonemized
  on its own with the functions of `labs/phoneme_tts/ipa_words.py` (imported, not copied): espeak-ng with stress
  then stress marks removed, tie-bar affricates, punctuation dropped, words joined by single spaces. The string is
  tokenized as is: no capital, no final period, no space padding (the trainer's form). A G2P registry lets another
  backend (e.g. our own rule tables) be selected per language with `--phoneme-g2p LANG=NAME`.
- **espeak-ng version.** The models were trained on IPA from libespeak-ng 1.51. The talker honours
  `PHONEMIZER_ESPEAK_LIBRARY`, else looks for a libespeak-ng (never the older libespeak), logs a warning when the
  loaded version is not 1.51 (`--phoneme-espeak-require` refuses to start), and reports the library and version in
  its ready event and in the web UI's talker line.
- **Sampler.** The trainer's evaluation sampler on pocket-tts's inference modules: per row the prefix
  [voice-start token, the reference voice's Mimi latents, the IPA tokens], rows right-aligned in one batch with the
  padding masked, classifier-free guidance as extra rows of the same batch (`--phoneme-cfg`, default 2 as evaluated;
  1 turns it off), temperature 0.3, the EOS head with the trainer's threshold. Needs the pocket-tts that ships the
  trainer (per-row padding in the attention state).
- **Batching and streaming.** Segments of different sessions that arrive within `--phoneme-batch-wait-ms` run as one
  batch (up to `--phoneme-batch-size`); every row's audio is decoded by Mimi in one batched streaming state and sent
  every `--phoneme-emit-ms`; a barge-in stops the session's rows between two steps. A segment arriving while a batch
  runs waits for the next batch.
- **Voices.** A reference recording per language (`--phoneme-voice LANG=wav`) or one for all (`default=wav`; else the
  server's default `--voice`); a session whose voice is an audio file uses it. Kyutai's predefined `native:` voices are
  states of the released weights and are not used with these models. The first 5 s of the recording are encoded once
  and cached.
- **Processes and licences.** The talker is its own process (`--runtime procs`), in an environment the user prepares:
  torch, pocket-tts with its trainer, phonemizer and libespeak-ng, plus africa-g2p for the African model. phonemizer
  and espeak-ng are GPL-3.0: they are optional dependencies, installed by the user, imported only inside the phoneme
  talker's process and never bundled or copied here. africa-g2p's rule tables are for research and
  language-technology use: check each language file's source before a commercial release.

The GPU check `scripts/test_phoneme_batch.py` verifies the IPA against the training conversion, that a batch gives the
same latents as each row alone (at temperature 0), optionally the same as the trainer's sampler, writes WAVs (batch,
single and through the server process) and scores them with Omni CTC.
