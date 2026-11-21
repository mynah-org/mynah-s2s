"""Energy/hangover guard around EarsLink for untrusted new-language controllers.

The African profile keeps the streaming controller for its candidate events, but it
must not cut on a first spike.  This wrapper:

* measures the user channel's 80 ms energy;
* drops an ENDPOINT from the underlying controller while speech is still active or
  the trailing-silence window is shorter than ``hangover_ms``;
* emits one synthetic ENDPOINT after ``hangover_ms`` of real silence and at least
  ``min_speech_ms`` of speech.

It is deliberately small and language-agnostic.  Only enable it for a profile whose
backend controller is known to be off-distribution.
"""

from __future__ import annotations

import math

import numpy as np


class GuardedEarsLink:
    def __init__(self, inner, hangover_ms: int = 500, min_speech_ms: int = 350, noise_db: float = -50.0):
        self.inner = inner
        self.hangover_steps = max(1, int(round(hangover_ms / 80.0)))
        self.min_speech_steps = max(1, int(round(min_speech_ms / 80.0)))
        self.noise_db = float(noise_db)
        self.steps = 0
        self.speech_run = 0
        self.silence_run = 0
        self.in_turn = False
        self.emitted_at = None

    def open(self):
        return self.inner.open()

    def close(self):
        return self.inner.close()

    def request_reset(self, keep_turn: bool = False):
        self.speech_run = self.silence_run = 0
        self.in_turn = False
        self.emitted_at = None
        return self.inner.request_reset(keep_turn=keep_turn)

    @staticmethod
    def _db(x) -> float:
        a = np.asarray(x, np.float32).reshape(-1)
        if a.size == 0:
            return -100.0
        return float(20.0 * math.log10(math.sqrt(float((a * a).mean())) + 1e-9) + 1e-9)

    def push(self, user_step, agent_step, mode: str) -> None:
        db = self._db(user_step)
        if db > self.noise_db:
            self.speech_run += 1
            self.silence_run = 0
            self.in_turn = True
        elif self.in_turn:
            self.silence_run += 1
        self.steps += 1
        self.inner.push(user_step, agent_step, mode)

    def _safe(self) -> bool:
        return (self.in_turn and self.speech_run >= self.min_speech_steps
                and self.silence_run >= self.hangover_steps)

    def _accept(self) -> bool:
        return self._safe() and self.emitted_at != self.steps

    def poll(self) -> list:
        out = self.inner.poll()
        kept = []
        accepted = False
        for r in out:
            events = list(r.get("events") or [])
            filtered = []
            for e in events:
                if e.get("kind") == "ENDPOINT" and not self._accept():
                    continue
                if e.get("kind") == "ENDPOINT":
                    accepted = True
                filtered.append(e)
            if filtered or r.get("pieces"):
                rr = dict(r)
                rr["events"] = filtered
                kept.append(rr)
        if accepted:
            self.in_turn = False
            self.speech_run = self.silence_run = 0
            self.emitted_at = self.steps
        if not accepted and self._accept():
            # The controller may be silent on a new language: close the turn ourselves
            # only after real trailing silence.
            frame = max(0, self.steps - 1)
            kept.append({"events": [{"kind": "ENDPOINT", "k": frame}], "pieces": []})
            self.emitted_at = self.steps
            self.in_turn = False
            self.speech_run = self.silence_run = 0
        return kept
