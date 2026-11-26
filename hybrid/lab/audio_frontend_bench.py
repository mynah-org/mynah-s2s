"""Benchmark the opt-in local VAD baseline on labelled NumPy frames.

Example:
  python -m hybrid.lab.audio_frontend_bench --frames frames.npz --out report.json

The NPZ must contain ``frames`` (N x samples) and may contain ``speech`` (N booleans). This deliberately does not
modify the live pipeline or install an AEC/noise model; it is a measurement harness for choosing one later.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hybrid.audio.frontend import EnergyVAD, optional_backend_status, score_vad


def run(path: str) -> dict:
    data = np.load(path)
    frames = np.asarray(data["frames"])
    vad = EnergyVAD()
    decisions = [vad.step(frame)["voiced"] for frame in frames]
    out = {"backend": "energy", "frames": len(frames), "optional": optional_backend_status()}
    if "speech" in data:
        out["score"] = score_vad(decisions, [bool(x) for x in data["speech"]])
    return out


def main() -> None:  # pragma: no cover - CLI wrapper
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="NPZ with frames and optional speech labels")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    result = run(a.frames)
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
