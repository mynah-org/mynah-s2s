# The three modes

This repository runs a full-duplex voice agent (it listens while it speaks, takes turns on its own and calls tools)
in three ways. Two are assembled from separate open models (the Frankenstein engine), one is a single duplex model.

| | **Frankenstein v2** | **Frankenstein v3** (African profile) | **VoiceChat** (V2 engine) |
|---|---|---|---|
| what it is | a light streaming cascade (recommended) | the same engine with another model mix, for languages outside the 15 | one heavy speech-to-speech model, English only |
| start | `make f2` | `make f3` | `make voicechat` |
| languages | 15: it, en, fr, de, es, pt, nl, ko, tr, ja, cs, hi, pl, ru, et | 10: sw, sn, lg, zu, xh, ha, ig, yo, rw, am | English |
| turn-taking | Tyger GRU | Tyger GRU + energy / hangover guard | the model itself |
| user text | Nemotron 3.5 ASR Streaming (+ an offline second pass on uncertain turns) | Omni CTC v2 3B (or 1B) on the whole turn | the model itself |
| LLM (tools) | Qwen3.5 4B, int8, native tool calls | AfriqueQwen3.5 4B 50Langs Instruct + our tool LoRA | the model itself |
| talker | Pocket TTS, a 4-bit delta per language on one English base | AfricaTTS: one 110M model, per-language phonemes | the model itself (EarTTS) |
| processes | one (`--runtime single`) | ears, LLM, talker in their own processes (`--runtime procs`) | one |
| GPU memory (measured, all processes) | 17.5 GB | 25.5 GB with Omni 3B bf16 | 46 GB or more |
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

Frankenstein v2: about 12 GB of downloads with three languages; the one process holds 17.5 GB (it, en, fr; more
languages in VRAM: `--talker-vram-langs`).

Frankenstein v3 (Omni 3B bf16, 8 LLM slots), one row per process:

| process | memory |
|---|---|
| ears (Tyger bundle) | 5.2 GB |
| LLM (int8 weights 4.5 GB, CUDA graphs and KV for 8 slots) | 13.2 GB |
| server: Omni CTC v2 3B in bf16 + controller | 6.5 GB |
| AfricaTTS | 0.6 GB |
| **total** | **25.5 GB** |

Omni 3B in int8 is as accurate at half the weights (3.1 GB instead of 6.2 GB); 1B in int4 takes 0.55 GB. Fewer LLM
slots (`--qwen-slots`) shrink the LLM's share.

### Under load

The peak of every process together while C store dialogues run at once (`frankenstein2/lab/vram_load.py`, the server
started with `make f2-serve` / `make f3-serve` and `--max-sessions` = the LLM slots), in GiB as `nvidia-smi` reports:

| setup | idle | 1 session | 4 sessions | 8 sessions |
|---|---|---|---|---|
| v2, 8 LLM slots | 17.5 | 17.9 | 18.2 | **18.5** |
| v2, 4 LLM slots | 14.4 | 15.0 | **17.1** | |
| v3, Omni 3B bf16, 8 LLM slots | 24.9 | 26.3 | 30.0 | **34.1** |
| v3, Omni 1B int4, 8 LLM slots | 19.3 | 20.4 | 24.5 | **28.7** |
| v3, Omni 1B int4, 4 LLM slots | 19.3 | 20.4 | **21.3** | |

So v2 fits a 24 GB GPU with eight sessions; v3 with Omni 3B needs a 48 GB class GPU, and with Omni 1B int4 and four
slots it fits 24 GB for up to four sessions. Most of v3's growth is the ears process (5.1 GiB idle, 13.6 GiB with
eight sessions), where v2's whole process grows by 1 GiB: memory held by the ears' own process, to be reduced.
Measured on one machine with unified memory; check the numbers on your GPU with the same script.

VoiceChat: the 11B model in bf16 peaks at about 42 GB for one session; int4 / int8 packs lower it
([q8-quantization.md](q8-quantization.md)).
