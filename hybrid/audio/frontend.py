"""Optional, measurable audio front-end experiments.

The hybrid engine does not enable this module by default. Browser AEC/NS/AGC remains the primary path; this file
provides a tiny energy/VAD baseline and dependency discovery so a local recording can be compared with WebRTC APM,
RNNoise or Silero without silently changing the production microphone path.
"""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass

import numpy as np


def rms_dbfs(frame) -> float:
    x = np.asarray(frame, dtype=np.float32)
    if not x.size:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * math.log10(max(rms, 1e-6))


@dataclass
class EnergyVAD:
    """A deliberately conservative baseline, useful only for A/B measurements."""

    threshold_dbfs: float = -45.0
    speech_margin_db: float = 10.0
    noise_update: float = 0.05
    hangover_frames: int = 3
    noise_dbfs: float = -60.0
    active: bool = False
    hangover: int = 0

    def step(self, frame) -> dict:
        level = rms_dbfs(frame)
        threshold = max(self.threshold_dbfs, self.noise_dbfs + self.speech_margin_db)
        if level >= threshold:
            self.active, self.hangover = True, self.hangover_frames
        elif self.active and self.hangover:
            self.hangover -= 1
        else:
            self.active = False
            self.noise_dbfs += self.noise_update * (min(level, self.threshold_dbfs) - self.noise_dbfs)
        return {"voiced": self.active, "dbfs": round(level, 2), "noise_dbfs": round(self.noise_dbfs, 2),
                "threshold_dbfs": round(threshold, 2)}


def score_vad(predicted: list[bool], expected: list[bool]) -> dict:
    """Return deterministic frame-level metrics for a labelled recording."""
    if len(predicted) != len(expected):
        raise ValueError("predicted and expected frame counts differ")
    tp = sum(p and e for p, e in zip(predicted, expected))
    tn = sum(not p and not e for p, e in zip(predicted, expected))
    fp = sum(p and not e for p, e in zip(predicted, expected))
    fn = sum(not p and e for p, e in zip(predicted, expected))
    return {"frames": len(expected), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0}


def optional_backend_status() -> dict:
    """Report optional local front-end packages without importing or enabling them."""
    names = {
        "webrtc_apm": ("webrtc_audio_processing", "webrtcvad"),
        "rnnoise": ("rnnoise",),
        "silero_vad": ("silero_vad",),
    }
    return {name: {"available": any(importlib.util.find_spec(mod) is not None for mod in mods),
                   "modules": list(mods)} for name, mods in names.items()}
