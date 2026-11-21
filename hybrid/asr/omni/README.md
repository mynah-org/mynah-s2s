# Omni CTC: the African profile's user text

Off unless an Omni model is given (`--omni-size 300m|1b`, or `--omni-safetensors` + `--omni-tokens`); `--talker africa`
turns it on (3B bf16 when configured, else 1B int4). See `docs/hybrid-african.md`.

```text
ears (Tyger GRU) ── ENDPOINT ──► OmniBridge ── Omni CTC text of the whole turn ──► ENDPOINT intent
```

- `torch_model.py`: our Torch implementation of the official checkpoint (safetensors), bf16 / int8 / int4 weight-only
  linears. No ONNX.
- `torch_asr.py`: `OmniTorchASR`, one model shared by every session; concurrent endpoints are batched
  (`--omni-batch-size`, `--omni-batch-wait-ms`).
- `bridge.py`: `OmniBridge`, one per session: buffers the user's audio, transcribes the turn on a worker when the ears
  end it, and hands the text to the pipeline (`core.py`), which posts the endpoint then. The Tyger streaming text is
  still used for barge-in and the continuation check.
- `chunking.py`: `--omni-chunk-s` chunks with `--omni-overlap-s` overlap and word dedup for long turns; 0 = the whole
  turn at once.

GPU Omni needs `--runtime procs` (the single runtime owns the CUDA-graph capture).
