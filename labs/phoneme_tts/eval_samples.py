#!/usr/bin/env python3
"""How intelligible a phoneme-input Pocket TTS run is: every sample wav the trainer wrote (run_dir/samples) is
transcribed by Omni CTC and scored against the sentence it reads (samples.json from smoke_config.py: the sentences in
the language, given to the model as IPA). A sample is matched to its sentence by the lowest WER, so the sample file
naming does not matter.

    python labs/phoneme_tts/eval_samples.py --run RUN_DIR --samples samples.json --omni W --omni-tokens T

Prints one line per sample (step, WER, CER, transcript) and the mean per training step.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def head(ref: str, hyp: str) -> str:
    """The first len(ref) words of a transcript: the sentence itself, without what a model that does not stop says
    after it (pure)."""
    return " ".join(hyp.split()[:len(ref.split())])


def step_of(path: str) -> int:
    """The training step in a sample's path (the largest number in it; pure)."""
    nums = [int(x) for x in re.findall(r"\d+", Path(path).as_posix().split("samples")[-1])]
    return max(nums) if nums else -1


def main() -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from frankenstein2.lab.asr_bench import cer, wer
    from frankenstein2.omni.torch_asr import OmniTorchASR
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--omni", required=True); ap.add_argument("--omni-tokens", required=True)
    a = ap.parse_args()
    meta = json.loads(Path(a.samples).read_text())
    refs = meta["text"]
    lang_of = dict(zip(refs, meta.get("langs") or [meta.get("lang", "")] * len(refs)))
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision="bf16")
    per: dict = {}
    for f in sorted(glob.glob(f"{a.run}/samples/**/*.wav", recursive=True)):
        x, sr = sf.read(f, dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        g = gcd(16000, sr)
        h = asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()
        best = min(refs, key=lambda r: wer(r, h))
        w, c, wh = wer(best, h), cer(best, h), wer(best, head(best, h))
        per.setdefault((step_of(f), lang_of[best]), []).append((w, c, wh))
        print("SAMPLE", step_of(f), lang_of[best], round(w, 3), round(c, 3), "head", round(wh, 3), "|", h[:100],
              flush=True)
    asr.close()
    for (s, lg), v in sorted(per.items()):
        print("STEP", s, lg, "WER", round(sum(x[0] for x in v) / len(v), 3), "CER", round(sum(x[1] for x in v) / len(v), 3),
              "head_WER", round(sum(x[2] for x in v) / len(v), 3), "n", len(v), flush=True)


if __name__ == "__main__":
    main()
