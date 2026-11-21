# The three profiles

This repository runs a full-duplex voice agent (it listens while it speaks, takes turns on its own and calls tools)
in three profiles. Two are the hybrid engine, a cascade of separate open models (code in `hybrid/`), with two
model mixes; the third is a single duplex model.

| | **hybrid-multi** | **hybrid-african** | **voicechat** (V2 engine) |
|---|---|---|---|
| what it is | a light streaming cascade (recommended) | the same engine with another model mix, for languages outside the 15 | one heavy speech-to-speech model, English only |
| start | `make hybrid-multi` | `make hybrid-african` | `make voicechat` |
| languages | 15: it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et | 10: sw, sn, lg, zu, xh, ha, ig, yo, rw, am | English |
| turn-taking | Tyger GRU | Tyger GRU + energy / hangover guard | the model itself |
| user text | Nemotron 3.5 ASR Streaming (+ an offline second pass on uncertain turns) | Omni CTC v2 1B int4 (or 3B) on the whole turn | the model itself |
| LLM (tools) | Qwen3.5 4B, int8, native tool calls | AfriqueQwen3.5 4B 50Langs Instruct + our tool LoRA | the model itself |
| talker | Pocket TTS, a 4-bit delta per language on one English base; opt-in: one phoneme-input Pocket model (14 languages) | AfricaTTS: one 110M model, per-language phonemes; opt-in: one phoneme-input Pocket model (7 languages) | the model itself (EarTTS) |
| processes | one (`--runtime single`; `procs` with the phoneme talker) | ears, LLM, talker in their own processes (`--runtime procs`) | one |
| GPU memory (measured peak, all processes, 8 sessions) | 17.7 GiB (delta), 19.7 (phonemes) | 19.1 GiB (AfricaTTS), 20.5 (phonemes), 24.4 with Omni 3B bf16 | 46 GB or more |
| licence of the weights | open (Kyutai voices CC-BY-4.0; our phoneme model CC-BY-4.0) | AfricaTTS weights CC-BY-NC-4.0: non-commercial | OpenMDW 1.1 |
| web UI | http://127.0.0.1:8787 | the same page | the same page |
| details | [hybrid-multi.md](hybrid-multi.md), [languages](hybrid-multi-languages.md) | [hybrid-african.md](hybrid-african.md) | [voicechat.md](voicechat.md) |

## How a turn flows

**hybrid.** Microphone audio goes to the ears every 80 ms: a streaming ASR writes the user's words and the
Tyger GRU decides when the turn ends, when the user barges in and when a backchannel fits. At the end of the turn the
LLM gets the text, may call tools (they run asynchronously; the agent says a holding phrase meanwhile), and streams
its answer to the talker sentence by sentence. Everything shares one GPU process and is batched across sessions.

**african.** The same control loop and controller. The difference is where the user's text comes from: the
ears only decide the turn (their ASR has no prompt for most African languages), and when the turn ends Omni CTC
transcribes the whole turn in one pass. The LLM is an African continued-pretraining model with instruction tuning,
plus a small LoRA that teaches it the store's tools; the talker is AfricaTTS, which reads phonemes, so one small
model speaks about ninety African languages.

**VoiceChat.** One 11B model does everything at the frame level (hearing, thinking, tool calls, speaking): NVIDIA's
reference step, on our multi-session engine with CUDA graphs and int8 / int4 kernels.

## GPU memory

Measured with `nvidia-smi` once the server is READY, after a from-scratch `make hybrid-multi-setup` / `make hybrid-african-setup`.

Multilingual profile: about 12 GB of downloads with three languages; the one process holds 15.7 GiB idle with 8 LLM slots
(it, en, fr; more languages in VRAM: `--talker-vram-langs`).

hybrid-african profile (the default: Omni 1B int4, 8 LLM slots), one row per process, idle:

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

The peak of every process together while C store dialogues run at once (`hybrid/lab/vram_load.py`, the server
started with `make hybrid-multi-serve` / `make hybrid-african-serve` and `--max-sessions` = the LLM slots), in GiB as `nvidia-smi` reports;
every dialogue was answered unless noted:

| profile, talker | setup | idle | 1 session | 4 sessions | 8 sessions |
|---|---|---|---|---|---|
| hybrid-multi, delta (default) | it, en, fr in VRAM, 8 LLM slots | 15.7 | 16.7 | 17.2 | **17.7** |
| hybrid-multi, delta | it, en, fr, 4 LLM slots | 14.1 | 15.0 | **15.5** | |
| hybrid-multi, delta | all 15 languages in VRAM, 8 LLM slots | 16.3 | 17.2 | 18.0 | **18.8** |
| hybrid-multi, phonemes | 14 languages (one model), 8 LLM slots, 3 processes | **19.3** | 19.7 | 17.6 | 18.1 (4 of 8 answered: fixed batches, see below) |
| hybrid-african, AfricaTTS (default) | Omni 1B int4, 8 LLM slots | **19.1** | 19.6 | 16.4 | 16.8 |
| hybrid-african, AfricaTTS | Omni 1B int4, 4 LLM slots | **19.1** | 19.6 | 15.0 | |
| hybrid-african, AfricaTTS | Omni 3B bf16, 8 LLM slots | **24.4** | 24.8 | 21.9 | 22.3 (2 of 8 dialogues not fully answered) |
| hybrid-african, phonemes | Omni 1B int4, 8 LLM slots | **20.0** | 20.5 | 17.6 (3 of 4 answered) | 18.9 |

Per process, idle, with the phoneme talker: ears 5.1 GiB, LLM 12.8 GiB (it drops to about 9 GiB under load after its
warm-up), phoneme talker 1.5 GiB (3.9 GiB with 8 sessions), and for hybrid-african Omni + controller 0.7 GiB.
The phoneme rows were measured with the talker's earlier fixed batches, whose head-of-line wait put it behind real
time at 8 sessions; continuous batching (below) replaces them.

So both profiles (the African one with its default Omni 1B int4) fit a 24 GB GPU with eight sessions; Omni 3B bf16
needs more than 24 GB. In the hybrid-african profile the peak is at start: the LLM process holds about 4 GiB more after its warm-up than under load.

The server runs with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by `serve.py` for every process unless
already set). With PyTorch's default allocator the ears' process kept cached, fragmented blocks and grew about 1.3 GiB
per concurrent session: the hybrid-african profile with Omni 1B int4 reached 30.4 GiB with eight sessions instead of 16.8.
Measured on one machine with unified memory; check the numbers on your GPU with the same script.

VoiceChat: the 11B model in bf16 peaks at about 42 GB for one session; int4 / int8 packs lower it
([q8-quantization.md](q8-quantization.md)).

## Talker modes (opt-in): phoneme-input Pocket TTS

Next to today's talkers (the delta packages over Kyutai's Pocket models for the hybrid-multi profile, AfricaTTS for
the African one, both unchanged and still the defaults) the server can run one **phoneme-input Pocket TTS** for a whole
profile: a Pocket model fine-tuned from the English 24-layer base on IPA (`labs/phoneme_tts`), one model for all its
languages.

| `--talker-mode` | profile | model (Hugging Face) | G2P per language |
|---|---|---|---|
| `auto` (default) | any | today's talker: `delta` for the hybrid-multi profile, `africatts` with `--profile hybrid-african` | - |
| `phonemes-eu` | multilingual | [gabrione/pocket-tts-phonemes-multilang](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang) (`eu14-s9-15000`): it, es, fr, de, en, nl, pt, pl, cs, ru, tr, et, hi, ko; reads word stress | espeak-ng, stress marks kept |
| `phonemes-africa` | hybrid-african (`--profile hybrid-african`) | [gabrione/pocket-tts-phonemes-africa](https://huggingface.co/gabrione/pocket-tts-phonemes-africa) (`africa-a6-11000`): sw, am, zu, yo, ha, lg, rw | espeak-ng for sw, am; our rule tables (in the model repo, `g2p/`, MIT) for the others |

```bash
make hybrid-multi-setup TALKER=phonemes         # + the model and a Python for the talker (and the ears' process)
make hybrid-multi TALKER=phonemes               # or f2-serve; the server runs with --runtime procs
make hybrid-african-setup TALKER=phonemes     # + the model; the agent's voices come from AfricaTTS's voice folder
make hybrid-african TALKER=phonemes
# or directly: serve.py ... --runtime procs --talker-mode phonemes-eu --phoneme-python PY --phoneme-model DIR \
#   [--phoneme-langs it,es] [--phoneme-g2p yo=espeak] [--phoneme-voice LANG=wav | default=wav] [--phoneme-cfg 2]
```

The setup writes `HYBRID_PHONEME_PYTHON` and `HYBRID_PHONEME_EU_MODEL` / `HYBRID_PHONEME_AFRICA_MODEL` (and, for the
hybrid-multi profile, `HYBRID_EARS_PYTHON`) into the env file. A model folder holds `model.safetensors`, `model.yaml`,
`tokenizer.json` (the IPA tokenizer), `manifest.json` (languages, G2P, `keep_stress`) and, for the African model,
`g2p/`. Install libespeak-ng 1.51 on the system (`apt install espeak-ng`).

How it works (`hybrid/tts/phonemes/frontend.py`, `phoneme_batch.py`, `phoneme_server.py`):

- **Text to IPA exactly as in training.** The engine's text normaliser runs first, as for every talker (numbers,
  prices, times in words for it / fr / en; other languages get the text as written). Then every word is phonemized
  on its own with the functions of `labs/phoneme_tts/ipa_words.py` (imported, not copied): espeak-ng with stress,
  the stress marks kept for a model trained with them (its manifest's `keep_stress`, the 14-language model) and
  removed otherwise, tie-bar affricates, punctuation dropped, words joined by single spaces. The string is
  tokenized as is: no capital, no final period, no space padding (the trainer's form). A G2P registry selects the
  backend per language (`espeak`, `rules` = our tables; `--phoneme-g2p LANG=NAME`).
- **espeak-ng version.** The models were trained on IPA from libespeak-ng 1.51. The talker honours
  `PHONEMIZER_ESPEAK_LIBRARY`, else looks for a libespeak-ng (never the older libespeak), refuses to start when the
  loaded version is not 1.51 (`--phoneme-espeak-any` starts anyway, with a warning), and reports the library and
  version in its ready event and in the web UI's talker line.
- **Sampler.** The trainer's evaluation sampler on pocket-tts's inference modules: per row the prefix
  [voice-start token, the reference voice's Mimi latents, the IPA tokens], rows right-aligned in one batch with the
  padding masked, classifier-free guidance as extra rows of the same batch (`--phoneme-cfg`, default 2 as evaluated;
  1 turns it off), temperature 0.3, the EOS head with the trainer's threshold. Needs pocket-tts 4.0.1 or later (per-row padding in the
  attention state).
- **Batching and streaming.** Continuous batching: `--phoneme-batch-size` slots step together, and a segment of any
  session takes a free slot at the next chunk boundary (every `--phoneme-emit-ms`) while the others keep speaking; each
  slot keeps its own session, language, IPA and voice. The joining row is prefilled on its own at the batch's position
  and its keys are copied into its slot (the slot's padding masks the rest); RoPE is relative, so it computes what it
  would alone (checked at temperature 0 by `scripts/test_phoneme_batch.py`). One KV cache of fixed size
  (`--kv-capacity` in the talker) is rebased when full: shifted left, the keys rotated back by the same amount. Every
  row's audio is decoded by Mimi in one batched streaming state and sent every `--phoneme-emit-ms`; a barge-in stops
  the session's rows between two steps. `--phoneme-batching batch` keeps the earlier fixed batches.
- **CUDA graph.** The decode step has fixed shapes (attention over the whole cache, masked by each row's first
  position and the shared one; the new key written with `index_copy`; RoPE from a position tensor), so it is captured
  once and replayed every frame (`--phoneme-graphs off`: the same step, eager). Only Mimi's decode (every
  `--phoneme-emit-ms`) and a joining row's prefill run eagerly.
- **Precision.** `--phoneme-precision w4` (the default, as every other part of the server): the transformer's
  weights in int4 (group 128) on pocket_swap's fused kernel, the same as the delta talker, with bf16 activations and
  KV cache; `w8` is int8 the same way, `bf16` and `fp32` (as trained) are the references. Norms, the flow head and the
  EOS head stay fp32. The fixed batches of `--phoneme-batching batch` run in fp32.
- **Voices.** A reference recording per language (`--phoneme-voice LANG=wav`) or one for all (`default=wav`; else the
  server's default `--voice`); a session whose voice is an audio file uses it. Kyutai's predefined `native:` voices are
  states of the released weights and are not used with these models. The first 5 s of the recording are encoded once
  and cached.
- **Processes and licences.** The talker is its own process (`--runtime procs`), in the environment the setup makes:
  torch (the engine's), pocket-tts, phonemizer, and libespeak-ng from the system. phonemizer
  and espeak-ng are GPL-3.0: they are optional dependencies, installed by the user, imported only inside the phoneme
  talker's process and never bundled or copied here. The African languages espeak-ng does not read use our own
  rule tables (MIT), which give the IPA the model was trained on.

**Delta packages or phonemes?** The same 20 FLEURS test sentences per language, spoken by the running server's talker
(make hybrid-multi-serve, the demo caller's voice) and transcribed by Omni CTC v2 3B; the gap is the WER of the
synthetic speech minus the WER of the real recordings: mean over 14 languages **delta .037**, **phonemes .096** (the
phoneme model is better in tr, pl, es, its CER often lower; the deltas are better in the other eleven). So the deltas
stay the hybrid-multi default; the phoneme model is one load for 14 languages, opt-in (`TALKER=phonemes`).

The GPU check `scripts/test_phoneme_batch.py` verifies the IPA against the training conversion, that a batch gives the
same latents as each row alone (at temperature 0), optionally the same as the trainer's sampler, writes WAVs (batch,
single and through the server process) and scores them with Omni CTC.
