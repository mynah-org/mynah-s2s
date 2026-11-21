"""True tensor-batched AfricaTTS inference (fork of the relevant pocket-tts sampler path).

One 110M model, B independent (text, voice) rows in one FlowLM forward.  This is a
small fork of `pocket_tts.TTSModel._run_flow_lm.../_autoregressive_generation`; the
upstream package hardcodes batch=1 and streams one row at a time.

Not used by default until validated by scripts/test_africa_batch.py.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import numpy as np
import torch


class AfricaBatchTTS:
    def __init__(self, tts, max_new_frames: int = 512):
        # pocket-tts RoPE currently assumes one scalar offset.  For true per-row
        # padding we need per-row offsets; patch the two small seams once.
        try:
            from pocket_tts.modules import rope as _rope
            from pocket_tts.modules.attention import _LinearKVCacheBackend as _BK
            if not getattr(_rope.apply_rope, "_africa_batch_patch", False):
                _orig_rope = _rope.apply_rope
                def _batch_rope(q, k, offset=0, max_period=10000):
                    if not (torch.is_tensor(offset) and offset.numel() > 1):
                        return _orig_rope(q, k, offset, max_period)
                    B, T, H, D = q.shape
                    ds = torch.arange(D // 2, device=q.device, dtype=torch.float32)
                    freqs = torch.exp(ds * (-math.log(max_period) * 2 / D))
                    ts = torch.arange(T, device=q.device, dtype=torch.float32).view(1, T, 1, 1)
                    ts = ts + offset.view(B, 1, 1, 1).float()
                    q = q.view(B, T, H, D // 2, 2); k = k.view(B, T, H, D // 2, 2)
                    qr, qi = q[..., 0].float(), q[..., 1].float(); kr, ki = k[..., 0].float(), k[..., 1].float()
                    rotr, roti = torch.cos(freqs * ts), torch.sin(freqs * ts)
                    qo = torch.stack([qr * rotr - qi * roti, qr * roti + qi * rotr], -1)
                    ko = torch.stack([kr * rotr - ki * roti, kr * roti + ki * rotr], -1)
                    return qo.to(q.dtype).view(B, T, H, D), ko.to(k.dtype).view(B, T, k.shape[2], D)
                _batch_rope._africa_batch_patch = True
                _rope.apply_rope = _batch_rope
            if not getattr(_BK.rope_offset, "_africa_batch_patch", False):
                _orig_off = _BK.rope_offset
                def _batch_rope_offset(self, state, batch_size, device):
                    if state is not None and state.get("pad") is not None:
                        return state["offset"] - state["pad"]
                    return _orig_off(self, state, batch_size, device)
                _batch_rope_offset._africa_batch_patch = True
                _BK.rope_offset = _batch_rope_offset
            if not getattr(_BK.append_and_get, "_africa_key_mask_patch", False):
                _orig_append = _BK.append_and_get
                def _masked_append(self, k, v, state):
                    k_a, v_a, pos_k, off = _orig_append(self, k, v, state)
                    km = None if state is None else state.get("_key_mask")
                    if km is not None:
                        L = pos_k.shape[1]
                        valid = km[:, :L].to(device=pos_k.device)
                        pos_k = torch.where(valid, pos_k,
                                            torch.full_like(pos_k, -1))
                    return k_a, v_a, pos_k, off
                _masked_append._africa_key_mask_patch = True
                _BK.append_and_get = _masked_append
        except Exception:
            pass
        self.tts = tts
        self.model = tts.engine.model
        self.flow = self.model.flow_lm
        self.max_new_frames = max_new_frames

    def _batch_state(self, states: list[dict]) -> dict:
        out = {}
        first = states[0]
        cache_len = max(int(s[module]["cache"].shape[2]) for s in states for module in s)
        for module, module_state in first.items():
            out[module] = {}
            for key in module_state:
                vals = [copy.deepcopy(s[module][key]) for s in states]
                if key == "cache":
                    padded = []
                    for x in vals:
                        d = cache_len - x.shape[2]
                        if d:
                            z = torch.zeros((x.shape[0], x.shape[1], d, x.shape[3], x.shape[4]),
                                           device=x.device, dtype=x.dtype)
                            x = torch.cat([z, x], dim=2)
                        padded.append(x)
                    out[module][key] = torch.cat(padded, dim=1)
                elif key == "offset":
                    out[module][key] = torch.full((len(states),), cache_len,
                                                  dtype=vals[0].dtype, device=vals[0].device)
                elif key == "pad":
                    out[module][key] = torch.tensor([cache_len - int(s[module]["cache"].shape[2]) for s in states],
                                                    dtype=vals[0].dtype, device=vals[0].device)
                else:
                    out[module][key] = torch.cat(vals, dim=0)
        return out

    def _decode(self, latents: list[list[torch.Tensor]], lengths: list[int]):
        # latents: B lists of [1,1,ldim]
        B = len(latents)
        maxn = max(lengths)
        if maxn == 0:
            return [np.zeros(0, np.float32) for _ in range(B)]
        x = torch.zeros((B, maxn, self.flow.ldim), dtype=self.flow.dtype, device=self.flow.device)
        for i, xs in enumerate(latents):
            if xs:
                x[i, :len(xs)] = torch.cat(xs, dim=1)[0]
        x = x * self.flow.emb_std + self.flow.emb_mean
        from pocket_tts.modules.stateful_module import init_states
        mimi_steps = int(self.model.mimi.encoder_frame_rate / self.model.mimi.frame_rate)
        state = init_states(self.model.mimi, batch_size=B, sequence_length=maxn * mimi_steps)
        with torch.no_grad():
            audio = self.model.mimi.decode_from_latent(x, state)
        if os.environ.get("AFRICA_BATCH_DEBUG"):
            print("DECODE", x.shape, audio.shape, flush=True)
        audio = audio.detach().float().cpu().numpy()
        out = []
        for i in range(B):
            # Mimi returns samples proportional to the latent frames in the padded batch;
            # trim each row to its own generated frame count.
            n = int(audio.shape[-1] * (lengths[i] / maxn))
            out.append(np.asarray(audio[i, 0, :n], np.float32))
        return out

    @torch.no_grad()
    def generate(self, items: list[tuple[str, str, str]]) -> list[np.ndarray]:
        """items: [(IPA text, language code, voice path)] -> list of float32 audio.

        Different voices have different prompt-cache lengths; the FlowLM cache contract
        requires equal offsets.  Group rows by cache length and run one true batch per
        group (the common case of multiple requests in the same language batches all).
        """
        from pocket_tts.models.text_chunking import prepare_text_prompt
        prepared = []
        states = []
        for text, lang, voice in items:
            p, _ = prepare_text_prompt(
                text, self.model.pad_with_spaces_for_short_inputs, self.model.remove_semicolons,
                self.model.append_terminal_punctuation, self.model.capitalize_first_letter,
                self.model.replace_characters)
            prepared.append(self.flow.conditioner.prepare(p))
            states.append(copy.deepcopy(self.tts.engine._state(voice or str(self.tts.default_voice(lang)))))
        # Different voices/text lengths are right-aligned in the voice cache and the
        # text prompt is padded; the key mask below removes both kinds of padding.
        return self._generate_prepared(prepared, states)

    @torch.no_grad()
    def _generate_prepared(self, prepared: list, states: list) -> list[np.ndarray]:
        B = len(prepared)
        T = max(x.shape[1] for x in prepared)
        pad_id = int(self.flow.conditioner.embed.weight.shape[0] - 1)
        tokens = torch.full((B, T), pad_id, dtype=torch.long, device=self.flow.device)
        for i, x in enumerate(prepared):
            tokens[i, :x.shape[1]] = x[0]
        state = self._batch_state(states)
        current_end = int(self.model._flow_lm_current_end(state))
        self.model._expand_kv_cache(state, sequence_length=current_end + T + self.max_new_frames)
        # Per-module key validity mask. Positions of padded text tokens are false;
        # the patched append_and_get maps them to pos_k=-1, so the causal mask drops
        # them for the prompt and for every later generation step.
        capacity = int(next(iter(state.values()))["cache"].shape[2])
        key_mask = torch.ones((B, capacity), dtype=torch.bool, device=self.flow.device)
        for i, x in enumerate(prepared):
            key_mask[i, current_end + x.shape[1]:current_end + T] = False
        for ms in state.values():
            ms["_key_mask"] = key_mask
        empty_audio = torch.empty((B, 0, self.flow.dim), dtype=self.flow.dtype, device=self.flow.device)
        self.model._run_flow_lm_and_increment_step(
            model_state=state, text_tokens=tokens,
            backbone_input_latents=torch.empty((B, 0, self.flow.ldim), dtype=self.flow.dtype, device=self.flow.device),
            audio_conditioning=empty_audio)
        latents: list[list[torch.Tensor]] = [[] for _ in range(B)]
        eos_step = [None] * B
        finished = [False] * B
        backbone = torch.full((B, 1, self.flow.ldim), float("nan"), dtype=self.flow.dtype,
                              device=self.flow.device)
        frames_after = 2
        for step in range(self.max_new_frames):
            nxt, is_eos = self.model._run_flow_lm_and_increment_step(
                model_state=state, backbone_input_latents=backbone,
                text_tokens=torch.zeros((B, 0), dtype=torch.long, device=self.flow.device),
                audio_conditioning=torch.empty((B, 0, self.flow.dim), dtype=self.flow.dtype, device=self.flow.device))
            if os.environ.get("AFRICA_BATCH_DEBUG") and step < 5:
                print("STEP", step, [bool(x[0]) for x in is_eos], [len(x) for x in latents], flush=True)
            for i in range(B):
                if finished[i]:
                    continue
                if bool(is_eos[i, 0]) and eos_step[i] is None and step >= self.model._MIN_FRAMES_BEFORE_EOS:
                    eos_step[i] = step
                if eos_step[i] is not None and step >= eos_step[i] + frames_after:
                    finished[i] = True
                latents[i].append(nxt[i:i+1])
            backbone = nxt
            if all(finished):
                break
        return self._decode(latents, [len(x) for x in latents])
