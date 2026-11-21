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


def manifest_languages(folder: Path) -> list:
    p = Path(folder) / "manifest.json"
    if not p.exists():
        return []
    return list(json.loads(p.read_text()).get("languages") or [])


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
        self.info = {"model": folder.name, "tokenizer": Path(tok).name, "n_bins": n_bins_of(smoke, n_bins),
                     "languages": manifest_languages(folder)}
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
