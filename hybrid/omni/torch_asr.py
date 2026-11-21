"""OmniASR CTC inference through our PyTorch model + safetensors (no onnx/onnxruntime).

A small background batcher collects endpoint segments from several sessions and runs
one padded forward with a key-attention mask.  Results are returned per call; session
isolation lives in the callers' own ids.
"""
from __future__ import annotations

import queue
import re
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np


def normalize(a: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Zero mean, unit variance over the whole utterance: what Meta's inference pipeline does before the model
    (omnilingual_asr apply_audio_normalization = layer_norm over the waveform). Without it a quiet microphone
    (-60 dBFS) gives empty or garbled text."""
    a = np.asarray(a, np.float32)
    return ((a - a.mean()) / np.sqrt(a.var() + eps)).astype(np.float32)


class OmniTorchASR:
    def __init__(self, weights: str, tokens: str, device: str = "cuda", precision: str = "bf16",
                 max_seconds: float = 40.0, batch_size: int = 8, batch_wait_ms: float = 8.0):
        import torch
        from .torch_model import load_model
        self.torch = torch
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.precision = precision
        self.model = load_model(weights, precision=precision).to(self.device)
        self.model.move_quant(self.device)
        self.model.eval()
        self.max_samples = int(max_seconds * 16000)
        tok = {}
        for line in Path(tokens).read_text(encoding="utf-8").splitlines():
            if line.strip():
                t, i = line.rsplit(" ", 1)
                tok[int(i)] = t
        self.tok = tok
        vocab = int(self.model.cfg.get("vocab", 0) or 0)
        if vocab and len(tok) != vocab:          # v1 (9812) and v2 (10288) token tables are not interchangeable
            raise ValueError(f"Omni token table {tokens} has {len(tok)} entries, the model {weights} expects {vocab}: "
                             "use the tokenizer of the same release (v1 / v2)")
        self.blank = 0
        self.weights = str(weights)
        self.providers = [f"torch:{self.device.type}:{precision}"]
        self.batch_size = max(1, int(batch_size))
        self.batch_wait = max(0.0, float(batch_wait_ms)) / 1000.0
        self._q: queue.Queue = queue.Queue()
        self._closed = False
        self._t = threading.Thread(target=self._worker, name="omni-batch", daemon=True)
        self._t.start()

    def _decode(self, logits: np.ndarray) -> str:
        ids = logits.argmax(1)
        out, prev = [], -1
        for k in ids:
            k = int(k)
            if k != prev and k != self.blank:
                out.append(self.tok.get(k, ""))
            prev = k
        return re.sub(r"\s+", " ", "".join(out)).strip()

    def _batch(self, items: list) -> None:
        audios, lengths, futures = [], [], []
        for audio, fut in items:
            a = np.asarray(audio, np.float32).reshape(-1)[: self.max_samples]
            if a.size == 0:
                fut.set_result("")
                continue
            a = normalize(a)
            audios.append(a); lengths.append(len(a)); futures.append(fut)
        if not audios:
            return
        maxn = max(lengths)
        padded = np.zeros((len(audios), maxn), np.float32)
        for i, a in enumerate(audios):
            padded[i, :len(a)] = a
        try:
            with self.torch.inference_mode():
                x = self.torch.from_numpy(padded).to(self.device)
                logits = self.model(x, lengths=lengths).float().cpu().numpy()
            for i, fut in enumerate(futures):
                # derive the valid frame count from the same convolution strides
                L = lengths[i]
                for k, st in zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)):
                    L = (L - k) // st + 1
                fut.set_result(self._decode(logits[i, :L]))
        except Exception as e:  # noqa: BLE001
            for fut in futures:
                if not fut.done():
                    fut.set_exception(e)

    def _worker(self) -> None:
        while True:
            try:
                first = self._q.get(timeout=0.2)
            except queue.Empty:
                if self._closed:
                    return
                continue
            if first is None:
                return
            items = [first]
            deadline = time.monotonic() + self.batch_wait
            while len(items) < self.batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = self._q.get(timeout=rem)
                except queue.Empty:
                    break
                if nxt is None:
                    self._batch(items)
                    return
                items.append(nxt)
            self._batch(items)

    def __call__(self, audio: np.ndarray) -> str:
        if self._closed:
            raise RuntimeError("OmniTorchASR is closed")
        fut: Future = Future()
        self._q.put((audio, fut))
        return fut.result()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._t.join(timeout=10)             # the worker owns CUDA work: let it finish before the process exits
