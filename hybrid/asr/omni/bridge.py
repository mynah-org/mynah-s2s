"""Asynchronous bridge: v2 Ears endpoint -> Omni final transcript -> ENDPOINT intent.

The fast GRU/ears path still controls the conversation. This object only delays
the ENDPOINT until the non-streaming CTC has finalized the turn text.
"""
from __future__ import annotations
import os
import queue
import threading
from collections import deque
import numpy as np
from .chunking import transcribe_turn


class OmniBridge:
    def __init__(self, asr, max_chunk_s=8.0, overlap_s=1.0, sample_rate=16000):
        self.asr, self.max_chunk_s, self.overlap_s, self.sr = asr, max_chunk_s, overlap_s, sample_rate
        self.buf: list = []                     # (step or None, pcm) since the last endpoint
        self.jobs: queue.Queue = queue.Queue()
        self.out = deque()
        self.lock = threading.Lock()
        self.closed = False
        self.gen = 0                            # bumped by reset(): a job of an older generation is stale
        self.thread = threading.Thread(target=self._run, name="omni-asr", daemon=True)
        self.thread.start()

    def push(self, pcm: np.ndarray, step: int | None = None) -> None:
        if not self.closed and pcm.size:
            self.buf.append((step, np.asarray(pcm, np.float32).copy()))

    def endpoint(self, frame: int, step: int) -> None:
        """Ears endpoint: freeze the current user turn and transcribe it off-thread."""
        if self.closed or not self.buf:
            return
        audio = np.concatenate([x for _, x in self.buf]); self.buf = []
        if os.environ.get("HYBRID_OMNI_DEBUG"):
            print(f"OMNI endpoint frame={frame} samples={audio.size} sec={audio.size/self.sr:.2f}", flush=True)
        self.jobs.put((audio, int(frame), int(step), self.gen))

    def reset(self, keep_from: int | None = None) -> None:
        """Forget the buffered audio; ``keep_from``: keep what was pushed at that step or later (a barge-in: the
        user's words from its onset on are the next turn's start). A transcript still running for an earlier
        endpoint is dropped when it lands: the turn it belonged to was cancelled or reset."""
        with self.lock:
            self.gen += 1
            self.out = deque(o for o in self.out if o.get("gen") == self.gen)
        if keep_from is None:
            self.buf = []
        else:
            self.buf = [(k, x) for k, x in self.buf if k is not None and k >= keep_from]

    def poll(self):
        with self.lock:
            out = [o for o in self.out if o.get("gen") == self.gen]; self.out.clear()
        return out

    def _run(self):
        while True:
            try:
                audio, frame, step, gen = self.jobs.get(timeout=0.2)
            except queue.Empty:
                if self.closed: return
                continue
            if frame < 0:                       # close()'s wake-up, not a turn
                self.jobs.task_done()
                return
            try:
                text = transcribe_turn(self.asr, audio, self.max_chunk_s, self.overlap_s, self.sr)
                if os.environ.get("HYBRID_OMNI_DEBUG"):
                    print(f"OMNI text frame={frame} chars={len(text)} {text[:80]!r}", flush=True)
                with self.lock: self.out.append({"text": text, "frame": frame, "step": step, "gen": gen})
            except Exception as e:  # keep the session alive; endpoint opens with empty text -> HOLD
                with self.lock: self.out.append({"text": "", "frame": frame, "step": step, "gen": gen,
                                                 "error": type(e).__name__})
            finally:
                self.jobs.task_done()

    def close(self):
        self.closed = True
        try: self.jobs.put_nowait((np.zeros(0, np.float32), -1, -1, -1))
        except Exception: pass
