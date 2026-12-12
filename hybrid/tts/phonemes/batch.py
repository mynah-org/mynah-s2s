"""Tensor-batched, streaming inference of a phoneme-input Pocket TTS (labs/phoneme_tts frozen models).

A frozen model folder (labs/phoneme_tts/freeze.py) holds ``model.safetensors`` (pocket-tts format: flow_lm.* +
mimi.*), ``model.yaml`` (the English 24-layer config the run started from), ``manifest.json`` (languages, step) and the
run's ``smoke.yaml`` (where the IPA tokenizer and its size are named). ``model_config`` turns them into a pocket-tts
config that points at the frozen weights and the IPA tokenizer, so ``pocket_tts.TTSModel.load_model`` builds the
modules; generation does not use pocket-tts's text preparation or its sampler loop.

Generation mirrors the trainer's evaluation sampler (``training.modules.model.TrainableTTS.generate``, what the
models were chosen on), on the pocket-tts inference modules:

  * text: the IPA string tokenized as is (the trainer's form: no capital, no terminal period, no space padding);
  * prefix per row = [bos_before_voice, speaker_proj(voice latents), text embeddings]; rows of unequal length are
    right-aligned in ONE batch and the leading slots masked through the attention state's per-row ``pad``;
  * classifier-free guidance (``cfg`` != 1): B extra rows with the unconditional prefix [bos_before_voice] in the same
    batch, z = z_uncond + cfg * (z_cond - z_uncond);
  * per step: noise N(0, temp) -> the flow head (LSD, 1 step) -> next latent; EOS head > ``eos_threshold`` starts a
    countdown of ``eos_countdown`` frames; a row's frame is kept while its countdown has not expired;
  * streaming: every ``emit_frames`` steps the new latents of all rows are decoded by Mimi in one batched streaming
    state and each live row's audio is yielded; a row can be stopped between two steps (barge-in).

Needs a pocket-tts with per-row ``pad`` in the attention state (the version that ships the trainer); an older one
raises at load. The pure helpers at the top (config patching, prefix layout, the EOS bookkeeping) are unit-tested.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {"temp": 0.3, "cfg": 2.0, "eos_threshold": -1.0, "eos_countdown": 1, "n_steps": 1, "max_frames": 375,
            "voice_sec": 5.0}      # = the evaluation defaults (labs/phoneme_tts/fleurs_eval.py, TrainableTTS.generate)


# ----------------------------------------------------------------------------------------------- pure helpers

def find_tokenizer(folder: Path, smoke: dict | None, explicit: str = "") -> str:
    """The IPA tokenizer: ``explicit``, else a tokenizer file in the folder, else the run's smoke.yaml override
    (pure but for file existence)."""
    if explicit:
        return explicit
    for name in ("tokenizer.json", "ipa_sp4000.json", "tokenizer.model"):
        if (folder / name).exists():
            return str(folder / name)
    ov = (smoke or {}).get("model_overrides") or {}
    p = ov.get("flow_lm.lookup_table.tokenizer_path", "")
    if p:
        return p
    raise FileNotFoundError(f"no IPA tokenizer in {folder} and none named by its smoke.yaml: pass --tokenizer")


def model_config(base: dict, weights: str, tokenizer: str, n_bins: int) -> dict:
    """The run's model.yaml (a pocket-tts config dict) -> the serving config: the frozen weights, the IPA tokenizer
    (format from its suffix), no separate no-cloning weights (pure; the input is not modified)."""
    import copy
    m = copy.deepcopy(base)
    m["weights_path"] = weights
    m.pop("weights_path_without_voice_cloning", None)
    for part in ("flow_lm", "mimi"):                    # one bundle: no per-part weights from the base run
        if isinstance(m.get(part), dict):
            m[part].pop("weights_path", None)
    lt = m.setdefault("flow_lm", {}).setdefault("lookup_table", {})
    lt["tokenizer_path"] = tokenizer
    lt["n_bins"] = int(n_bins)
    lt["tokenizer"] = "sentencepiece" if str(tokenizer).endswith(".model") else "tokenizers"
    m["capitalize_first_letter"] = False
    return m


def n_bins_of(smoke: dict | None, explicit: int = 0) -> int:
    if explicit:
        return int(explicit)
    ov = (smoke or {}).get("model_overrides") or {}
    return int(ov.get("flow_lm.lookup_table.n_bins", 4000))


def manifest_languages_declared(folder: Path):
    """The language list a model folder DECLARES, or None when it declares none (no manifest, or a manifest without
    the key: folders from before the list existed). A manifest that is there but cannot be read, is not an object,
    or whose list is not a list is an error — never an empty list, which used to mean "no restriction"."""
    p = Path(folder) / "manifest.json"
    if not p.exists() and not p.is_symlink():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))            # unreadable or not JSON: the error is the caller's start error
    if not isinstance(data, dict):
        raise ValueError(f"{p} is not a JSON object")
    if "languages" not in data:
        return None
    if not isinstance(data["languages"], list) or not all(isinstance(x, str) for x in data["languages"]):
        raise ValueError(f"{p}: languages must be a list of language codes")
    return list(data["languages"])


def manifest_languages(folder: Path) -> list:
    """The declared languages as a list ([] when none is declared): what the ready message has always carried."""
    return manifest_languages_declared(folder) or []


def right_align(widths: list) -> tuple:
    """Row prefix widths -> (batch width, left padding per row): rows are right-aligned so their first audio frame
    lands on the same step (pure)."""
    w = max(widths)
    return w, [w - x for x in widths]


class RowEnds:
    """The sampler's per-row stop bookkeeping (pure; mirrors TrainableTTS.generate).

    ``step(t, fired)`` with ``fired[b]`` = EOS head above threshold at step t -> the rows whose frame t is kept. A row
    that fires starts a countdown of ``countdown`` steps; when it reaches 0 the row ends at t (frame t dropped). With
    countdown 1 a row ends on the step its EOS fires. ``stop(b)`` ends a row now (cancel)."""

    def __init__(self, n: int, countdown: int = 1, max_frames: int = 375):
        self.n, self.cd0, self.max_frames = n, int(countdown), int(max_frames)
        self.countdown = [-1] * n
        self.end = [None] * n                          # frames kept (None = running)
        self.stopped = [False] * n

    def step(self, t: int, fired: list) -> list:
        keep = []
        for b in range(self.n):
            if self.end[b] is not None:
                continue
            if fired[b] and self.countdown[b] < 0:
                self.countdown[b] = self.cd0
            if self.countdown[b] > 0:
                self.countdown[b] -= 1
            if self.countdown[b] == 0:
                self.end[b] = t
                continue
            if t + 1 >= self.max_frames:
                self.end[b] = t + 1
            keep.append(b)
        return keep

    def stop(self, b: int, t: int) -> None:
        if self.end[b] is None:
            self.end[b], self.stopped[b] = t, True

    def done(self) -> bool:
        return all(e is not None for e in self.end)


def collect_batch(first, get, batch_size: int, wait_s: float, clock, control_ops=("quit", "voice", "mem",
                                                                                     "cancel", "close")):
    """Server batching: ``first`` plus more ``say`` jobs from ``get(timeout)`` until ``batch_size`` or ``wait_s``
    passed. A control op ends the collection and is returned as ``pushback`` (handled next, in order). ``get`` raises
    queue.Empty on timeout (pure with the given clock / get)."""
    import queue
    batch, pushback = [first], None
    deadline = clock() + wait_s
    while len(batch) < batch_size:
        rem = deadline - clock()
        if rem <= 0:
            break
        try:
            nxt = get(rem)
        except queue.Empty:
            break
        if nxt.get("op") in control_ops:
            pushback = nxt
            break
        batch.append(nxt)
    return batch, pushback


# ----------------------------------------------------------------------------------------------- the model

class PhonemeBatchTTS:  # pragma: no cover - torch / weights
    """One phoneme Pocket model, B rows per forward.

        tts = PhonemeBatchTTS.load(folder, device="cuda")
        lat = tts.voice_latents("voice.wav")
        for ev in tts.stream([(ipa, lat), ...], stop=lambda b: False):   # ("audio", b, pcm) | ("end", b, info)
    """

    def __init__(self, model, temp=DEFAULTS["temp"], cfg=DEFAULTS["cfg"], eos_threshold=DEFAULTS["eos_threshold"],
                 eos_countdown=DEFAULTS["eos_countdown"], n_steps=DEFAULTS["n_steps"],
                 max_frames=DEFAULTS["max_frames"], voice_sec=DEFAULTS["voice_sec"], emit_frames: int = 2,
                 fade_in_ms: float = 5.0):
        import threading
        self.model, self.flow, self.mimi = model, model.flow_lm, model.mimi
        self.temp, self.cfg, self.eos_threshold, self.eos_countdown = temp, cfg, eos_threshold, eos_countdown
        self.n_steps, self.max_frames, self.voice_sec = n_steps, max_frames, voice_sec
        self.emit_frames, self.fade_in_ms = max(1, int(emit_frames)), fade_in_ms
        self.sr = int(model.config.mimi.sample_rate) if hasattr(model, "config") else 24000
        self.samples_per_frame = int(round(self.sr / self.mimi.frame_rate))
        self.ratio = int(round(self.mimi.encoder_frame_rate / self.mimi.frame_rate))
        self._voices: dict = {}
        self._vlock = threading.Lock()
        if not getattr(self.flow, "insert_bos_before_voice", False):
            raise ValueError("the phoneme sampler needs a FlowLM with insert_bos_before_voice (24-layer configs)")
        from pocket_tts.modules.stateful_module import init_states
        st = init_states(self.flow, 1, 4)
        if not any(isinstance(s, dict) and "pad" in s for s in st.values()):
            raise RuntimeError("this pocket-tts has no per-row 'pad' in the attention state: install the pocket-tts "
                               "that ships the trainer (batched generation with right-aligned rows)")
        from pocket_tts.models import flow_lm as F
        self._decode = {"lsd": F.lsd_decode, "flow_matching": F.ot_decode,
                        "drifting": F.drifting_decode, "pointwise": F.pointwise_decode}[self.flow.flow_type]

    @classmethod
    def load(cls, folder, device: str = "cuda", tokenizer: str = "", n_bins: int = 0, **kw):
        import tempfile
        import torch
        import yaml
        from pocket_tts import TTSModel
        folder = Path(folder)
        base = yaml.safe_load((folder / "model.yaml").read_text())
        smoke = yaml.safe_load((folder / "smoke.yaml").read_text()) if (folder / "smoke.yaml").exists() else None
        tok = find_tokenizer(folder, smoke, tokenizer)
        cfg = model_config(base, str(folder / "model.safetensors"), tok, n_bins_of(smoke, n_bins))
        tmp = Path(tempfile.mkdtemp(prefix="phoneme_tts_")) / "model.yaml"
        tmp.write_text(yaml.safe_dump(cfg, sort_keys=False))
        model = TTSModel.load_model(config=str(tmp))
        model.to(torch.device(device)).eval()
        self = cls(model, **kw)
        declared = manifest_languages_declared(folder)          # read once
        self.info = {"model": folder.name, "tokenizer": Path(tok).name, "n_bins": n_bins_of(smoke, n_bins),
                     "languages": declared or [], "languages_declared": declared is not None}
        return self

    @property
    def device(self):
        return self.flow.bos_emb.device

    def voice_latents(self, path: str):
        """Mimi latents [Tv, C] of the first ``voice_sec`` seconds of a reference recording (cached per file)."""
        import os
        import torch
        from pocket_tts.data.audio import audio_read
        from pocket_tts.data.audio_utils import convert_audio
        st = os.stat(path)
        key = (str(path), st.st_mtime_ns, st.st_size)
        with self._vlock:
            if key in self._voices:
                return self._voices[key]
        try:
            wav, sr = audio_read(path)
        except Exception:                      # pocket-tts reads WAV with the wave module: 16-bit PCM only
            import soundfile as sf
            x, sr = sf.read(str(path), dtype="float32", always_2d=True)
            wav = torch.from_numpy(x.T.copy())
        wav = wav.mean(0, keepdim=True) if wav.dim() == 2 else wav[None]
        wav = convert_audio(wav, sr, self.sr, 1)[..., : int(self.voice_sec * self.sr)]
        with torch.no_grad():
            lat = self.mimi.encode_to_latent(wav[None].to(self.device).float())[0]
        with self._vlock:
            self._voices[key] = lat
        return lat

    def tokens(self, ipa: str):
        import torch
        return torch.tensor(self.flow.conditioner.tokenizer.encode(ipa), dtype=torch.long)

    def stream(self, items: list, stop=None, seed: int | None = None, capture: list | None = None,
               decode: bool = True):
        """items: [(ipa, voice latents [Tv, C])] -> events ("audio", b, float32 pcm) and ("end", b, info) per row.
        ``stop(b)`` is checked before every step: True ends row b at once (its "end" says stopped). ``capture``: a
        list of B lists that receives each row's kept (normalised) latents; ``decode=False`` skips Mimi."""
        import numpy as np
        import torch
        import torch.nn.functional as Fn
        from functools import partial
        from pocket_tts.modules.stateful_module import increment_steps, init_states
        fl, dev = self.flow, self.device
        B = len(items)
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            rows = []
            for ipa, voice in items:
                t_emb = fl.conditioner(self.tokens(ipa)[None].to(dev))[0]
                v_emb = Fn.linear(voice[None].to(dev, fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)[0]
                rows.append(torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0))
            cfg = self.cfg != 1.0
            widths = [r.shape[0] for r in rows] + ([1] * B if cfg else [])
            width, pads = right_align(widths)
            R = len(widths)
            prefix = torch.zeros(R, width, rows[0].shape[-1], device=dev, dtype=rows[0].dtype)
            for b, r in enumerate(rows):
                prefix[b, width - r.shape[0]:] = r
            if cfg:
                prefix[B:, -1:] = fl.bos_before_voice[0]
            state = init_states(fl, R, width + self.max_frames + 2)
            pad_t = torch.tensor(pads, device=dev, dtype=torch.long)
            for s in state.values():
                if isinstance(s, dict) and "pad" in s:
                    s["pad"].copy_(pad_t)
            mimi_state = init_states(self.mimi, B, (self.max_frames + 2) * self.ratio)
            ends = RowEnds(B, self.eos_countdown, self.max_frames)
            x_lat = fl.bos_emb.view(1, 1, -1).expand(R, 1, -1)
            first = True
            pending = [[] for _ in range(B)]               # this chunk's kept latents per row
            chunk = []                                     # [B, C] latents of this chunk's steps
            started = [False] * B
            fade = None
            if self.fade_in_ms:
                fade = np.linspace(0, 1, int(self.sr * self.fade_in_ms / 1000), dtype=np.float32)

            def flush():
                if not chunk:
                    return []
                if not decode:
                    for b in range(B):
                        pending[b] = []
                    chunk.clear()
                    return []
                x = torch.stack(chunk, dim=1) * fl.emb_std + fl.emb_mean          # [B, K, C]
                audio = self.mimi.decode_from_latent(x.to(fl.bos_emb.dtype), mimi_state)
                increment_steps(self.mimi, mimi_state, increment=self.ratio * x.shape[1])
                audio = audio.float().cpu().numpy()
                out = []
                for b in range(B):
                    n = min(len(pending[b]) * self.samples_per_frame, audio.shape[-1])
                    if n:
                        pcm = np.asarray(audio[b, 0, :n], np.float32).copy()
                        if not started[b] and fade is not None:
                            k = min(len(fade), len(pcm))
                            pcm[:k] *= fade[:k]
                        started[b] = True
                        out.append(("audio", b, pcm))
                    pending[b] = []
                chunk.clear()
                return out

            reported = [False] * B
            for t in range(self.max_frames):
                if stop is not None:
                    for b in range(B):
                        if ends.end[b] is None and stop(b):
                            ends.stop(b, t)
                inp = fl.input_linear(x_lat)
                if first:
                    inp = torch.cat([prefix, inp], dim=1)
                    first = False
                out = fl.out_norm(fl.transformer(inp, state))
                if fl.z_proj is not None:
                    out = fl.z_proj(out)
                increment_steps(fl, state, increment=inp.shape[1])
                z_all = out[:, -1].float()
                z = z_all[B:] + self.cfg * (z_all[:B] - z_all[B:]) if cfg else z_all
                noise = self.temp ** 0.5 * torch.randn(B, fl.ldim, device=dev, dtype=z.dtype)
                latent = self._decode(partial(fl.flow_net, z), noise, self.n_steps)
                fired = (fl.out_eos(z).squeeze(-1) > self.eos_threshold).tolist()
                keep = ends.step(t, fired) if not ends.done() else []
                for b in keep:
                    pending[b].append(latent[b])
                    if capture is not None:
                        capture[b].append(latent[b])
                chunk.append(latent)
                nxt = latent[:, None, :].to(fl.bos_emb.dtype)
                x_lat = torch.cat([nxt, nxt], dim=0) if cfg else nxt
                if len(chunk) >= self.emit_frames or ends.done():
                    yield from flush()
                for b in range(B):
                    if ends.end[b] is not None and not reported[b] and not pending[b]:
                        reported[b] = True
                        yield ("end", b, {"frames": ends.end[b], "stopped": ends.stopped[b]})
                if ends.done():
                    break
            yield from flush()
            for b in range(B):
                if not reported[b]:
                    yield ("end", b, {"frames": ends.end[b] if ends.end[b] is not None else self.max_frames,
                                      "stopped": ends.stopped[b], "max_frames": ends.end[b] is None})

    def latents(self, items: list, seed: int | None = None):
        """The kept latents per row, no Mimi decode (for the parity check against TrainableTTS.generate)."""
        frames = [[] for _ in items]
        for _ in self.stream(items, seed=seed, capture=frames, decode=False):
            pass
        return frames

    def generate(self, items: list, seed: int | None = None) -> list:
        """Whole utterances: [(ipa, voice latents)] -> float32 pcm per row."""
        import numpy as np
        out = [[] for _ in items]
        for ev, b, x in self.stream(items, seed=seed):
            if ev == "audio":
                out[b].append(x)
        return [np.concatenate(x) if x else np.zeros(0, np.float32) for x in out]


# ------------------------------------------------------------------------------- continuous batching (pure parts)

class SlotEnds:
    """Per-slot stop bookkeeping of the continuous sampler (pure; the same rule as ``RowEnds``, with each slot's own
    start step). ``start(b, t)`` occupies slot b from step t; ``step(t, fired)`` -> the slots whose frame t is kept;
    a slot ends when its EOS countdown expires or after ``max_frames`` frames; ``stop(b, t)`` ends it now."""

    def __init__(self, n: int, countdown: int = 1, max_frames: int = 375):
        self.n, self.cd0, self.max_frames = n, int(countdown), int(max_frames)
        self.limit = [self.max_frames] * n              # each row's own frame limit (<= max_frames)
        self.min_eos = [0] * n                         # frames before an EOS may count
        self.t0 = [None] * n                           # start step; None = free
        self.countdown = [-1] * n
        self.end = [None] * n                          # frames kept once ended
        self.stopped = [False] * n

    def start(self, b: int, t: int, limit: int | None = None, min_eos: int = 0) -> None:
        self.t0[b], self.countdown[b], self.end[b], self.stopped[b] = t, -1, None, False
        self.limit[b] = min(self.max_frames, int(limit)) if limit else self.max_frames
        self.min_eos[b] = int(min_eos)

    def running(self, b: int) -> bool:
        return self.t0[b] is not None and self.end[b] is None

    def free(self) -> list:
        return [b for b in range(self.n) if self.t0[b] is None]

    def release(self, b: int) -> None:
        self.t0[b] = None

    def step(self, t: int, fired: list) -> list:
        keep = []
        for b in range(self.n):
            if not self.running(b):
                continue
            rel = t - self.t0[b]
            if fired[b] and self.countdown[b] < 0 and rel >= self.min_eos[b]:
                self.countdown[b] = self.cd0
            if self.countdown[b] > 0:
                self.countdown[b] -= 1
            if self.countdown[b] == 0:
                self.end[b] = rel
                continue
            if rel + 1 >= self.limit[b]:
                self.end[b] = rel + 1
            keep.append(b)
        return keep

    def stop(self, b: int, t: int) -> None:
        if self.running(b):
            self.end[b], self.stopped[b] = t - self.t0[b], True


def rebase_amount(offset: int, live_pads: list, context: int | None = None) -> int:
    """How far a shared KV cache can be shifted left (pure): never past the oldest live row's first position
    (``live_pads``); with a finite attention ``context``, keys older than the window are dropped too."""
    s = min(live_pads) if live_pads else offset
    if context is not None:
        s = max(s, offset - int(context) - 1) if live_pads else offset
    return max(0, min(s, offset))


def frame_limit(n_tokens: int, max_frames: int, frame_rate: float = 12.5) -> int:
    """A row's frame limit from its text length (pure): the delta talker's rule (tts/pocket/own.py max_gen_len,
    3 tokens a second + 2 s), never above ``max_frames``: a row that misses its EOS stops near its text's length
    instead of babbling for max_frames."""
    import math
    return max(1, min(int(max_frames), math.ceil((max(0, n_tokens) / 3.0 + 2.0) * frame_rate)))


def admit_plan(offset: int, w: int, max_frames: int, capacity: int, live_pads: list) -> tuple:
    """Where a joining row with a ``w``-token prefix goes (pure) -> (left shift, right shift) of the shared cache.

    Each row spans at most its prefix + ``max_frames`` positions (from its pad to the shared position), so once a
    row of that size fits the capacity on its own, the step's rebase (down to the oldest live pad) always finds
    room: there is no need to reserve the joiner's whole future at admission. Near the end of the cache it is
    rebased now, but never below ``w`` (the prefix ends at the shared position). If the shared position is still
    short of ``w`` and rows are live, the cache moves right by the difference (exact, like the rebase) instead of
    jumping forward, which would leave unwritten, unmasked positions in the live rows."""
    if w + max_frames + 2 > capacity:
        raise ValueError(f"phoneme talker: a prefix of {w} tokens (+ {max_frames} frames) does not fit "
                         f"the KV capacity {capacity}")
    s = 0
    if offset + max_frames + 2 > capacity:
        s = min(rebase_amount(offset, live_pads), max(0, offset - w))
    return s, max(0, w - (offset - s))


# ------------------------------------------------------------------------------- continuous batching (model)

PRECISIONS = ("w4", "w8", "bf16", "fp32")             # the continuous talker's transformer; w4 is the default
WEIGHT_BITS = {"w4": "int4", "w8": "int8"}            # weight-only codes (group 128) for pocket_swap's fused kernel


class ContinuousPhonemeTTS:  # pragma: no cover - torch / weights
    """``slots`` rows that sessions join and leave between two steps (no waiting for a batch to finish).

        ct = ContinuousPhonemeTTS(tts, slots=8)
        if ct.can_admit(): ct.admit(key, ipa, voice_latents)    # at a chunk boundary
        for key, ev, x in ct.step(): ...                         # ("audio", pcm) / ("end", info) per slot

    One FlowLM KV cache of fixed ``capacity`` (rows = slots, + slots unconditional rows with CFG) and one Mimi
    streaming state. A joining row is prefilled on its own at the shared position (its prefix ends where the batch
    is), its keys are copied into its slot and the slot's pad masks everything before it; its Mimi row is reset the
    same way. RoPE is relative, so each row computes exactly what it would alone. When the shared position nears
    ``capacity`` the cache is rebased: shifted left and the kept keys rotated back by the same amount (exact).

    The decode step has fixed shapes (attention over the whole cache with a mask from each row's pad and the shared
    position, the new key written with index_copy, RoPE from a position tensor), so on CUDA it is captured once as a
    CUDA graph and replayed every frame (``graphs=False``: the same step, eager). ``precision``: the transformer's
    linears and KV cache in w4 = int4 weights (the default: group 128, pocket_swap's fused kernel, as the delta talker),
    w8 = int8 weights the same way, bf16, or fp32 (as trained); the quantised ones run bf16 activations and KV; norms,
    the flow head and the EOS head stay fp32. Each slot keeps
    its own session, language, IPA and voice; ``stop(key)`` ends one row."""

    def __init__(self, tts, slots: int = 8, capacity: int = 768, reserve: int = 256, graphs: bool = True,
                 precision: str = "w4"):
        import numpy as np
        import torch
        from pocket_tts.modules.stateful_module import init_states
        self.tts, self.fl, self.mimi = tts, tts.flow, tts.mimi
        self.S, self.cap, self.reserve = int(slots), int(capacity), int(reserve)
        self.cfg = tts.cfg != 1.0
        self.R = self.S * (2 if self.cfg else 1)
        self.dev = dev = tts.device
        self.state = init_states(self.fl, self.R, self.cap)
        self.scratch = init_states(self.fl, 2 if self.cfg else 1, self.cap)
        self.mcap = (self.cap + 2) * tts.ratio
        self.mstate = init_states(self.mimi, self.S, self.mcap)
        self.mfresh = init_states(self.mimi, 1, 1)
        for st in (self.state, self.scratch, self.mstate):
            for s in st.values():
                if "cache" in s:
                    s["cache"].zero_()                 # masked slots must be finite (0 x NaN = NaN in attention)
        self.mctx = self._mimi_context()
        if precision not in PRECISIONS:
            raise ValueError(f"precision {precision!r}: {' | '.join(PRECISIONS)}")
        self.precision = precision
        self.adt = torch.float32 if precision == "fp32" else torch.bfloat16      # activations into linears, KV
        self.layers = []
        for ly in self.fl.transformer.layers:
            c = self.state[ly.self_attn._module_absolute_name]["cache"]
            if self.adt != c.dtype:                    # our own cache in the activation dtype (pocket's stays unused)
                c = torch.zeros(c.shape, device=c.device, dtype=self.adt)
                self.state[ly.self_attn._module_absolute_name]["cache"] = c
            self.layers.append((ly, c))
        self.lin = {}                                  # module -> prepared weight
        if precision != "fp32":
            fused, quant = self._pocket_swap()
            for ly, _ in self.layers:
                for m in (ly.self_attn.in_proj, ly.self_attn.out_proj, ly.linear1, ly.linear2):
                    w = m.weight.detach()
                    qp = WEIGHT_BITS.get(precision)
                    if qp and fused.available(w, (qp,)):
                        q, sc = quant.quantize_any(w.float(), qp, 128)
                        self.lin[m] = (qp, q, sc, w.shape[0])
                    else:
                        self.lin[m] = ("bf16", w.to(torch.bfloat16), None, w.shape[0])
            self.fused = fused
        self.off_t = torch.full((), self.reserve, dtype=torch.long, device=dev)   # the shared FlowLM position
        self.pad_t = torch.zeros(self.R, dtype=torch.long, device=dev)            # each row's first position
        self.pos = torch.arange(self.cap, device=dev, dtype=torch.long)
        self.P = self.reserve                          # = off_t, on the host
        self.moves = {"rebase": 0, "right": 0}         # how often the cache was shifted (checks report it)
        self.x_buf = self.fl.bos_emb.view(1, 1, -1).expand(self.R, 1, -1).clone()
        self.ends = SlotEnds(self.S, tts.eos_countdown, tts.max_frames)
        self.keys = [None] * self.S
        self.pending = [[] for _ in range(self.S)]
        self.started = [False] * self.S
        self.chunk: list = []
        self.t = 0
        self.fade = (np.linspace(0, 1, int(tts.sr * tts.fade_in_ms / 1000), dtype=np.float32)
                     if tts.fade_in_ms else None)
        self.capture = None                            # {key: [latents]} when a parity check asks for it
        self.graph, self.g_out = None, None
        if graphs and str(dev).startswith("cuda"):
            self._capture()

    @staticmethod
    def _pocket_swap():
        from hybrid.tts.pocket.own import _pocket_swap
        return _pocket_swap()

    def _linear(self, m, x):
        """A transformer linear in the chosen precision (fp32: the module itself)."""
        import torch.nn.functional as Fn
        t = self.lin.get(m)
        if t is None:
            return m(x)
        prec, q, sc, n_out = t
        xb = x.to(self.adt)
        if prec == "bf16":
            return Fn.linear(xb, q)
        lead = xb.shape[:-1]
        x2 = xb.reshape(-1, xb.shape[-1])
        outs = [self.fused.fused_linear2(x2[i:i + 16], n_out, (prec, q, sc), None, 128)   # the kernel takes <= 16 rows
                for i in range(0, x2.shape[0], 16)]
        import torch
        return torch.cat(outs, 0).reshape(*lead, n_out)

    def _ff(self, ly, x):
        """The layer's feed-forward block (pocket-tts _ff_block) with our linears."""
        import torch.nn.functional as Fn
        u = self._linear(ly.linear2, Fn.gelu(self._linear(ly.linear1, ly.norm2(x)), approximate="tanh"))
        return x + ly.layer_scale_2(u.float())

    # -- the fixed-shape decode step
    def _fixed_step(self):
        import torch
        import torch.nn.functional as Fn
        from functools import partial
        fl, tts = self.fl, self.tts
        x = fl.input_linear(self.x_buf)
        valid = (self.pos[None, :] >= self.pad_t[:, None]) & (self.pos[None, :] <= self.off_t)
        mask = valid[:, None, None, :]
        idx = self.off_t.view(1)
        for ly, cache in self.layers:
            at = ly.self_attn
            h = ly.norm1(x)
            pr = self._linear(at.in_proj, h)
            b, t, _ = pr.shape
            d = at.dim_per_head
            q = pr[..., :at.attn_dim].view(b, t, at.num_heads, d)
            k, v = torch.unbind(pr[..., at.attn_dim:].view(b, t, 2, at.num_kv_heads, d), dim=2)
            q, k = at.rope(q, k, offset=self.off_t)
            cache[0].index_copy_(1, idx, k)
            cache[1].index_copy_(1, idx, v)
            ka, va = cache[0].permute(0, 2, 1, 3), cache[1].permute(0, 2, 1, 3)
            if at.num_kv_heads != at.num_heads:
                ka = ka.repeat_interleave(at.num_heads // at.num_kv_heads, dim=1)
                va = va.repeat_interleave(at.num_heads // at.num_kv_heads, dim=1)
            o = Fn.scaled_dot_product_attention(q.transpose(1, 2), ka, va, mask, dropout_p=0.0)
            o = self._linear(at.out_proj, o.transpose(1, 2).reshape(b, t, -1))
            x = x + ly.layer_scale_1(o.float())
            x = self._ff(ly, x)
        o = fl.out_norm(x)
        if fl.z_proj is not None:
            o = fl.z_proj(o)
        z_all = o[:, -1].float()
        z = z_all[self.S:] + tts.cfg * (z_all[:self.S] - z_all[self.S:]) if self.cfg else z_all
        noise = tts.temp ** 0.5 * torch.randn(self.S, fl.ldim, device=self.dev, dtype=z.dtype)
        clamp = getattr(tts, "noise_clamp", None)      # optional pocket-tts sampler setting
        if clamp:
            noise = noise.clamp(-float(clamp), float(clamp))
        latent = tts._decode(partial(fl.flow_net, z), noise, tts.n_steps)
        eos = fl.out_eos(z).squeeze(-1)
        self.off_t += 1
        return latent, eos

    def _capture(self):
        import torch
        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):                      # warm-up on the empty state (allocator, kernels)
                    self._fixed_step()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.g_out = self._fixed_step()
            self.graph = g
            self.off_t.fill_(self.reserve)              # undo the warm-up
            for _, cache in self.layers:
                cache.zero_()

    # -- state plumbing
    def _mimi_context(self):
        ctx = [int(m.context) for m in self.mimi.modules()
               if getattr(m, "context", None) is not None and hasattr(m, "_cache_backend")]
        return max(ctx) if ctx else None

    @staticmethod
    def _offset(state) -> int:
        for s in state.values():
            if "offset" in s:
                return int(s["offset"].view(-1)[0])
        return 0

    def _reset_mimi_row(self, b: int) -> None:
        off = self._offset(self.mstate)
        for name, s in self.mstate.items():
            f = self.mfresh.get(name, {})
            for k, v in s.items():
                if k == "cache":
                    v[:, b].zero_()
                elif k == "pad":
                    v[b] = off
                elif k != "offset" and k in f:
                    v[b] = f[k][0]

    @staticmethod
    def _shift(caches, off: int, s: int) -> None:
        """Move the cache positions s .. off-1 to 0 .. off-s-1, the keys rotated back by s (RoPE is linear)."""
        from pocket_tts.modules.rope import apply_rope
        for c in caches:                               # [2, B, T, H, D]
            keep = c[:, :, s:off].clone()
            k = keep[0]
            B, T, H, D = k.shape
            if T:
                kk = k.reshape(B * T, 1, H, D)
                _, kr = apply_rope(kk, kk, offset=-s)
                keep[0] = kr.view(B, T, H, D)
            c[:, :, :T] = keep
            c[:, :, T:off].zero_()

    @staticmethod
    def _shift_right(caches, off: int, d: int) -> None:
        """Move the cache positions 0 .. off-1 to d .. off+d-1, the keys rotated on by d."""
        from pocket_tts.modules.rope import apply_rope
        for c in caches:                               # [2, B, T, H, D]
            keep = c[:, :, :off].clone()
            k = keep[0]
            B, T, H, D = k.shape
            if T:
                kk = k.reshape(B * T, 1, H, D)
                _, kr = apply_rope(kk, kk, offset=d)
                keep[0] = kr.view(B, T, H, D)
            c[:, :, d:d + off] = keep
            c[:, :, :d].zero_()

    def _live_rows(self) -> list:
        live = [b for b in range(self.S) if self.ends.running(b)]
        return live + ([self.S + b for b in live] if self.cfg else [])

    def _rebase_flow(self, s: int | None = None) -> None:
        rows = self._live_rows()
        if s is None:
            s = rebase_amount(self.P, [int(self.pad_t[r]) for r in rows])
        if s > 0:
            self.moves["rebase"] += 1
            self._shift([c for _, c in self.layers], self.P, s)
            self.P -= s
            self.off_t.fill_(self.P)
            self.pad_t.sub_(s).clamp_(min=0)

    def _rebase_mimi(self) -> None:
        live = [b for b in range(self.S) if self.ends.running(b)]
        off = self._offset(self.mstate)
        pads = []
        for st in self.mstate.values():
            if "pad" in st:
                pads = [int(st["pad"][b]) for b in live]
                break
        s = rebase_amount(off, pads, self.mctx)
        if s > 0:
            self._shift([st["cache"] for st in self.mstate.values() if "cache" in st], off, s)
            for st in self.mstate.values():
                if "cache" in st:
                    st["offset"].fill_(off - s)
                    st["pad"].sub_(s).clamp_(min=0)

    # -- API
    def busy(self) -> bool:
        return any(self.ends.t0[b] is not None for b in range(self.S))

    def can_admit(self) -> bool:
        return not self.chunk and bool(self.ends.free())

    def admit(self, key, ipa: str, voice) -> bool:
        """Put a row into a free slot now (call at a chunk boundary: ``can_admit``)."""
        import torch
        import torch.nn.functional as Fn
        fl = self.fl
        if not self.can_admit():
            return False
        b = self.ends.free()[0]
        with torch.no_grad():
            t_emb = fl.conditioner(self.tts.tokens(ipa)[None].to(self.dev))[0]
            v_emb = Fn.linear(voice[None].to(self.dev, fl.speaker_proj_weight.dtype), fl.speaker_proj_weight)[0]
            row = torch.cat([fl.bos_before_voice[0], v_emb, t_emb], dim=0)
            w = row.shape[0]
            rows_live = self._live_rows()
            ls, rs = admit_plan(self.P, w, self.tts.max_frames, self.cap, [int(self.pad_t[r]) for r in rows_live])
            if ls:
                self._rebase_flow(ls)
            if rs:                                     # the prefix would start before 0: move the live rows on
                if rows_live:
                    self.moves["right"] += 1
                    self._shift_right([c for _, c in self.layers], self.P, rs)
                    self.pad_t.add_(rs)
                self.P += rs
                self.off_t.fill_(self.P)
            P, start = self.P, self.P - w
            n = 2 if self.cfg else 1
            pre = torch.zeros(n, w, row.shape[-1], device=self.dev, dtype=row.dtype)
            pre[0] = row
            if self.cfg:
                pre[1, -1] = fl.bos_before_voice[0][0]
            lows = [start] + ([P - 1] if self.cfg else [])
            pads = torch.tensor(lows, device=self.dev, dtype=torch.long)
            for s in self.scratch.values():
                if "cache" in s:
                    s["offset"].fill_(start)
                    s["pad"].copy_(pads)
            fl.transformer(pre, self.scratch)          # the prefix's keys at positions start .. P-1
            rows = [b] + ([self.S + b] if self.cfg else [])
            for ly, cache in self.layers:
                sc = self.scratch[ly.self_attn._module_absolute_name]["cache"]
                for j, r in enumerate(rows):
                    lo = lows[j]                       # only the row's own positions: the masked ones stay 0
                    cache[:, r].zero_()
                    cache[:, r, lo:P] = sc[:, j, lo:P]
            for j, r in enumerate(rows):
                self.pad_t[r] = lows[j]
                self.x_buf[r] = fl.bos_emb.view(1, -1)
            self._reset_mimi_row(b)
        n_tok = int(row.shape[0]) - int(voice.shape[0]) - 1   # the text's tokens (row = [voice start, voice, text])
        self.ends.start(b, self.t, limit=frame_limit(n_tok, self.tts.max_frames),
                        min_eos=int(getattr(self.tts, "min_frames_before_eos", 0) or 0))
        self.keys[b] = key
        self.pending[b], self.started[b] = [], False
        return True

    def stop(self, key) -> None:
        for b in range(self.S):
            if self.keys[b] == key:
                self.ends.stop(b, self.t)

    def step(self) -> list:
        """One frame for every row; returns [(key, "audio", pcm) | (key, "end", info)]."""
        import torch
        fl, tts, out = self.fl, self.tts, []
        if not self.busy():
            return out
        with torch.no_grad():
            if self.P + 2 >= self.cap:
                self._rebase_flow()
                if self.P + 2 >= self.cap:
                    raise RuntimeError("phoneme talker: KV capacity too small for the live rows")
            if self._offset(self.mstate) + 2 * tts.ratio * tts.emit_frames >= self.mcap:
                self._rebase_mimi()
            if self.graph is not None:
                self.graph.replay()
                latent, eos = self.g_out
            else:
                latent, eos = self._fixed_step()
            self.P += 1
            fired = (eos > tts.eos_threshold).tolist()
            keep = self.ends.step(self.t, fired)
            for b in keep:
                self.pending[b].append(latent[b].clone())
                if self.capture is not None:
                    self.capture.setdefault(self.keys[b], []).append(latent[b].clone())
            self.chunk.append(latent.clone())
            nxt = latent[:, None, :].to(fl.bos_emb.dtype)
            idle = [b for b in range(self.S) if not self.ends.running(b)]
            self.x_buf[:self.S] = nxt                  # in place: the graph reads this buffer
            if self.cfg:
                self.x_buf[self.S:] = nxt
            for b in idle:                             # free / ended slots idle on the BOS input
                self.x_buf[b] = fl.bos_emb.view(1, -1)
                if self.cfg:
                    self.x_buf[self.S + b] = fl.bos_emb.view(1, -1)
            self.t += 1
            ended = [b for b in range(self.S) if self.ends.t0[b] is not None and self.ends.end[b] is not None]
            if len(self.chunk) >= tts.emit_frames or ended:
                out += self._flush()
            for b in ended:
                if not self.pending[b]:
                    out.append((self.keys[b], "end", {"frames": self.ends.end[b], "stopped": self.ends.stopped[b],
                                                      **({"max_frames": True}
                                                         if self.ends.end[b] >= tts.max_frames else {})}))
                    self.ends.release(b)
                    self.keys[b] = None
        return out

    def _flush(self) -> list:
        import numpy as np
        import torch
        from pocket_tts.modules.stateful_module import increment_steps
        fl, tts = self.fl, self.tts
        if not self.chunk:
            return []
        x = torch.stack(self.chunk, dim=1) * fl.emb_std + fl.emb_mean          # [S, K, C]
        audio = self.mimi.decode_from_latent(x.to(fl.bos_emb.dtype), self.mstate)
        increment_steps(self.mimi, self.mstate, increment=tts.ratio * x.shape[1])
        audio = audio.float().cpu().numpy()
        out = []
        for b in range(self.S):
            if self.ends.t0[b] is None:
                continue
            n = min(len(self.pending[b]) * tts.samples_per_frame, audio.shape[-1])
            if n:
                pcm = np.asarray(audio[b, 0, :n], np.float32).copy()
                if not self.started[b] and self.fade is not None:
                    k = min(len(self.fade), len(pcm))
                    pcm[:k] *= self.fade[:k]
                self.started[b] = True
                out.append((self.keys[b], "audio", pcm))
            self.pending[b] = []
        self.chunk = []
        return out
