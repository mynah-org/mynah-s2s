# African profile lab (Frankenstein v3)

Tools used to build and check the African profile (`--talker africa`, see `docs/frankenstein2-african.md`): Omni CTC
ASR, AfriqueQwen with its tool LoRA, AfricaTTS. They run on a GPU machine with the models in place; nothing here is
imported by the engine, except `africa_semantic_check.py`, which the semantic tests reuse.

| Script | What it checks |
|---|---|
| `africa_semantic_check.py` | one African session's trace: ASR kept the entity, the right tool and arguments, a final in the session's language with the price, no markup or echo, agent audio |
| `real_asr_eval.py` | Omni 300M / 1B on the real Waxal clips (`real_clips/clips.json`): WER / CER per language |
| `fetch_real_clips.py` | downloads those clips (Waxal test split, three per language) into a folder of your choice |
| `asr_precision_e2e.py` | the same clips through Omni 300M / 1B at int8 and int4 |
| `afrique_qwen_probe.py` | AfriqueQwen on Omni transcripts, with European controls |
| `africa_sft_eval.py` | the tool LoRA on the held-out split: tool choice, exact arguments, no-tool turns, final F1 |
| `tts_batch_quality.py` | AfricaTTS one row at a time vs the true per-row batch, by round-trip ASR CER |
| `gen_african_samples.py` | African caller WAVs from AfricaTTS for the session and load tools |
| `e2e_african_sessions.py`, `ws_client_language.py` | WebSocket sessions against a running server |
| `load_benchmark.py`, `load_continuous.py` | concurrent sessions, and Poisson arrivals with a concurrency cap |
| `qwen_batch_smoke.py` | two concurrent requests to the Qwen process: continuous batching and request routing |

The LoRA itself is trained by `scripts/train_africa_tools_lora.py`; the Omni weights are prepared by
`scripts/prepare_omni_safetensors.py` and `scripts/quantize_omni_safetensors.py`.

## Quality so far

See `docs/frankenstein2-african.md` (ASR v1 / v2 / 3B, LLM held-out A/B, served e2e).

## Open

- Luganda ASR stays the weakest.
- Multi-turn dialogue needs a tool SFT with multi-turn cases (on the Instruct v1 checkpoint).
- No real recordings of catalogue requests yet (the real clips are read speech).
- The LoRA knows five synthetic tools: a new tool needs new SFT data and a held-out check.
