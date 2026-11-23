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
| talker | one phoneme-input Pocket model (14 languages); optional legacy mode: a 4-bit delta per language on one English base | AfricaTTS: one 110M model, per-language phonemes; opt-in: one phoneme-input Pocket model (7 languages) | the model itself (EarTTS) |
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
| hybrid-multi, delta (legacy) | it, en, fr in VRAM, 8 LLM slots | 15.7 | 16.7 | 17.2 | **17.7** |
| hybrid-multi, delta | it, en, fr, 4 LLM slots | 14.1 | 15.0 | **15.5** | |
| hybrid-multi, delta | all 15 languages in VRAM, 8 LLM slots | 16.3 | 17.2 | 18.0 | **18.8** |
| hybrid-multi, phonemes | 14 languages (one model, int4, 16 slots), 8 LLM slots, one process | **19.8** | 20.2 | 20.8 | **21.6** |
| hybrid-african, AfricaTTS (default) | Omni 1B int4, 8 LLM slots, one process (AfricaTTS on the continuous sampler, 16 slots, int4) | **18.9** | 22.6 | 22.6 (3 of 4 answered) | **23.4** |
| hybrid-african, AfricaTTS | Omni 1B int4, 8 LLM slots, separate processes (`--runtime procs`) | 19.1 | 19.6 | 16.4 | 16.8 |
| hybrid-african, AfricaTTS | Omni 1B int4, 4 LLM slots | **19.1** | 19.6 | 15.0 | |
| hybrid-african, AfricaTTS | Omni 3B bf16, 8 LLM slots | **24.4** | 24.8 | 21.9 | 22.3 (2 of 8 dialogues not fully answered) |
| hybrid-african, phonemes | 7 languages (one model, int4, 16 slots), Omni 1B int4, 8 LLM slots, one process | **20.1** | 22.7 | 22.8 | **23.5** (idle 22.7 after the e2e run) |

In one process AfricaTTS's model runs on the same continuous sampler as the phoneme models (its own text prompt,
EOS and decoding settings): `make test-hybrid-african-e2e` passed 34 of 40 in 8.9 min (separate processes: 31 and 25
of 40, 10.5 min). The one-process rows after the e2e run hold about 3.7 GiB more than at READY (allocator caches).
The phoneme rows run everything in one process (the single runtime: ears, LLM and the phoneme model under one
scheduler, Omni in the same process for hybrid-african); every dialogue was answered at 8 sessions, with the ears
2 to 3 steps (160 to 240 ms) behind real time at the median. The first version ran the phoneme talker and the ears as
separate processes: they could not share the GPU's scheduler, the ears fell up to 24 s behind at 8 sessions and most
dialogues were lost.

So both profiles (the African one with its default Omni 1B int4) fit a 24 GB GPU with eight sessions; Omni 3B bf16
needs more than 24 GB. In the hybrid-african profile the peak is at start: the LLM process holds about 4 GiB more after its warm-up than under load.

The server runs with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by `serve.py` for every process unless
already set). With PyTorch's default allocator the ears' process kept cached, fragmented blocks and grew about 1.3 GiB
per concurrent session: the hybrid-african profile with Omni 1B int4 reached 30.4 GiB with eight sessions instead of 16.8.
Measured on one machine with unified memory; check the numbers on your GPU with the same script.

### Memory limits and overload (defaults are safe; change them for your machine)

A server that runs the GPU or the host out of memory takes every session down, so the server keeps margins and
refuses one session rather than lose all of them:

| option | default | what it does |
|---|---|---|
| `--max-sessions` | 4 | concurrent sessions; one more is refused as `busy` |
| `--min-free-vram-gb` | 2 | a new session is refused as `overloaded` when less GPU memory is free (`cudaMemGetInfo`, every process) |
| `--min-free-ram-gb` | 1 | the same for the host's available memory (`MemAvailable`) |
| `--talker-vram-langs` | 4 | delta talker: languages resident on the GPU, least recently used first out |
| `--talker-vram-cap` | `hard` | `hard`: never more than `--talker-vram-langs` on the GPU; a new language takes the slot of one that is not speaking, or waits for one; `soft`: a language in use is never evicted, so many concurrent languages go over the number for a while |
| `--talker-host-langs` | 8 | language packages kept in host RAM (the next tier; the disk after it) |

A talker language load also waits while the margins are not met (after freeing a resident language that is not
speaking), instead of running out of memory. A refused session gets
`{"type": "error", "error": "busy" | "overloaded", "reason": ..., "retry_after_s": 5}` and the WebSocket close code
1013 (Try Again Later, the WebSocket counterpart of HTTP 503). `GET /health` on the server's port answers 200 when a
new session would be admitted and 503 with `Retry-After` when not, with the sessions, free memory and refusals as
JSON: point a load balancer's health check at it.

Sizing for a smaller machine (for example one L40S with 16 GB of host memory): keep the talker languages your
tenants use resident (`--pocket-preload it,en,fr --talker-vram-langs 3`), fewer host packages
(`--talker-host-langs 4`), `--max-sessions` at what the load test below holds, and the margins. Check the peak with
`hybrid/lab/vram_load.py` and the server's peak RSS (`VmHWM` in `/proc/<pid>/status`).

VoiceChat: the 11B model in bf16 peaks at about 42 GB for one session; int4 / int8 packs lower it
([q8-quantization.md](q8-quantization.md)).

## Talker modes: phoneme-input Pocket TTS

The hybrid-multi profile runs one **phoneme-input Pocket TTS** by default: a Pocket model fine-tuned from the English
24-layer base on IPA (`labs/phoneme_tts`), one model for all its languages. The legacy delta packages remain available
with `TALKER=delta`; AfricaTTS remains the African profile's default.

| `--talker-mode` | profile | model (Hugging Face) | G2P per language |
|---|---|---|---|
| `auto` (default) | any | `phonemes-eu` for hybrid-multi, `africatts` with `--profile hybrid-african` | - |
| `phonemes-eu` | multilingual | [gabrione/pocket-tts-phonemes-multilang](https://huggingface.co/gabrione/pocket-tts-phonemes-multilang) (`eu14-s9-15000`): it, es, fr, de, en, nl, pt, pl, cs, ru, tr, et, hi, ko; reads word stress | espeak-ng, stress marks kept |
| `phonemes-africa` | hybrid-african (`--profile hybrid-african`) | [gabrione/pocket-tts-phonemes-africa](https://huggingface.co/gabrione/pocket-tts-phonemes-africa) (`africa-a6-11000`): sw, am, zu, yo, ha, lg, rw | espeak-ng for sw, am; our rule tables (in the model repo, `g2p/`, MIT) for the others |

```bash
make hybrid-multi-setup                        # + the default EU phoneme model, word tables and voices
make hybrid-multi                              # one process: ears, LLM and the phoneme model on the GPU
make hybrid-multi-setup TALKER=delta            # optional legacy delta setup
make hybrid-multi TALKER=delta                  # optional legacy delta server
make hybrid-african-setup TALKER=phonemes     # + the model; the agent's voices come from AfricaTTS's voice folder
make hybrid-african TALKER=phonemes
# or directly: serve.py ... --talker-mode phonemes-eu --phoneme-model DIR [--phoneme-lexicon DIR] \
#   [--phoneme-langs it,es] [--phoneme-voice LANG=wav | default=wav] [--phoneme-cfg 2] [--phoneme-precision w4]
```

The setup writes `HYBRID_PHONEME_EU_MODEL` / `HYBRID_PHONEME_AFRICA_MODEL` and, for hybrid-multi,
`HYBRID_PHONEME_VOICES` into the env file, and installs pocket-tts (MIT) into the engine's environment (without its
dependencies, so the engine's torch stays). A model folder holds `model.safetensors`, `model.yaml`, `tokenizer.json`
(the IPA tokenizer), `manifest.json` (languages, G2P, `keep_stress`), `lexicon/` (the word tables) and, for the
African model, `g2p/`. No G2P program is needed to serve.

How it works (`hybrid/tts/phonemes/frontend.py`, `batch.py`, `inproc.py`):

- **Text to IPA exactly as in training, from tables.** The engine's text normaliser runs first, as for every talker
  (numbers, dates, times, prices, units and codes in words, in every language: `hybrid/text/normalize.py` over
  Unicode CLDR number rules). Training phonemized
  every word on its own (`labs/phoneme_tts/ipa_words.py`), so a table of words made once with the same conversion
  gives the same IPA: `labs/phoneme_tts/build_lexicon.py` runs the training G2P (espeak-ng 1.51 with stress, or our
  rule tables) offline over the training transcripts, FLEURS, the agent's replies, wordfreq's most frequent words
  (EU), the numbers 0 to 10,000 and the letters A to Z; the model repos ship the tables (`lexicon/<lang>.tsv`, about
  310,000 words for the large EU languages). The talker looks each word up (case-insensitive); a word missing from
  the table is read from its parts when hyphenated or split by punctuation, a compound from the table words it is
  made of (number words such as "cinquecentoventiseimila"), a code or an acronym is spelled from the letters with
  its numbers read, and the rest goes to our rule tables where the language has one (MIT: zu, ha, rw, lg, yo, and
  sw / am written to espeak-ng's conventions, 0.98 / 0.99 word agreement with it) or else to letter-to-sound rules
  learned from the language's own table (`rules/<lang>.json`, `hybrid/tts/phonemes/context_g2p.py`; on held-out
  words 0.58 to 0.94 of the EU words come out exactly, 0.88 to 1.0 of the African ones), then to the English table
  (a word in another script) and last to its letters. A text whose words none can read is an error, never silence. The stress marks are
  kept for a model trained with them (its manifest's `keep_stress`) and removed otherwise. With 8 hybrid-multi
  dialogues the tables held 694 of the agent's 697 words; the rest were words the ASR had mis-heard and the LLM
  repeated.
- **New tables.** espeak-ng and phonemizer (GPL-3.0, not bundled) are needed only to build tables; the models were
  trained on libespeak-ng 1.51's IPA, so build them with that version.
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
- **Voices.** The model speaks with the accent of its reference voice: one English voice for every language gave
  German an Omni WER of .35, a German voice .07 (Italian .34 / .18, Spanish .31 / .15, Czech 1.03 / .26). The
  hybrid-multi setup therefore downloads a native voice per language from Kyutai's voice donations (CC0; the best of
  each language's donations by the WER of the demo lines, `scripts/pick_phoneme_voices.py`; ten of the fourteen
  languages have one) and writes them as `HYBRID_PHONEME_VOICES`; `--phoneme-voice LANG=wav` overrides one,
  `default=wav` sets the rest (else the server's default `--voice`), and a session whose voice is an audio file uses
  it. Kyutai's predefined `native:` voices are states of the released weights and are not used with these models. The
  first 5 s of a recording are encoded once and cached.
- **One process.** The model runs in the engine's process, in the single runtime with the ears and the LLM: the
  scheduler gives the talker a turn every loop, and a step is skipped while every row already has `--phoneme-ahead-s`
  (1.5 s) of audio ahead of real time. `--runtime procs` still runs it as its own process (`hybrid/tts/phonemes/server.py`).
- **Under load.** `scripts/phoneme_load_repro.py` checks that the continuous batch does not change what a row says:
  the demo lines alone and in a dense batch (16 slots, a join per step, KV 640) give the same latents at temperature 0
  and the same Omni WER sampled (fp32 .237 alone, .240 dense fp32, .240 dense w4), including a forced right move of
  the cache.

**Delta packages or phonemes?** The same 20 FLEURS test sentences per language, spoken by the running server's talker
(make hybrid-multi-serve, the demo caller's voice) and transcribed by Omni CTC v2 3B; the gap is the WER of the
synthetic speech minus the WER of the real recordings: mean over 14 languages **delta .037**, **phonemes .096** (the
phoneme model is better in tr, pl, es, its CER often lower; the deltas are better in the other eleven). So the deltas
remain available with `TALKER=delta`; the phoneme model is one load for 14 languages and is the hybrid-multi default.
This A/B used one English reference voice for the phoneme model in every language; with the native voices above its gap
is lower and the comparison is to be measured again.

The GPU check `scripts/test_phoneme_batch.py` verifies the IPA against the training conversion, that a batch gives the
same latents as each row alone (at temperature 0), optionally the same as the trainer's sampler, writes WAVs (batch,
single and through the server process) and scores them with Omni CTC.
