#!/usr/bin/env python3
"""Word timestamps for a training manifest with Omni CTC v2 (Apache-2.0, 1600+ languages, our own Torch model), by
CTC forced alignment: the transcript's tokens are placed on the frames of Omni's output (20 ms per frame) with the
Viterbi path of the CTC topology. No per-language aligner, no romanisation: one model for every language.

    python labs/phoneme_tts/omni_align.py IN.jsonl OUT.jsonl --omni omni1b_v2.safetensors \
        --tokenizer omniASR_tokenizer_written_v2.model [--precision bf16]

IN lines: {"path", "duration", "transcript"}; OUT adds "words": [{"word", "start", "end"}] (seconds), the format the
trainer's loader reads (it cuts the voice prompt at a word boundary). An entry that cannot be aligned (more tokens
than frames, empty transcript) is dropped. GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
FRAME_S = 0.02                     # Omni CTC: 320 samples per frame at 16 kHz


def ctc_align(logp: np.ndarray, targets: list, blank: int = 0):
    """Viterbi CTC forced alignment (pure numpy). logp [T, V] log-probabilities, targets the label ids. Returns the
    frame of every target label's first emission and its last frame [(start, end)], or None when the labels do not
    fit in T frames."""
    T, L = logp.shape[0], len(targets)
    if L == 0:
        return None
    ext = [blank]
    for t in targets:
        ext += [t, blank]
    S = len(ext)
    ext = np.asarray(ext)
    neg = -1e30
    score = np.full(S, neg)
    score[0] = logp[0, blank]
    score[1] = logp[0, ext[1]]
    back = np.zeros((T, S), np.int8)                 # 0: stay, 1: from s-1, 2: from s-2
    skip_ok = np.zeros(S, bool)
    skip_ok[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    for t in range(1, T):
        stay = score
        one = np.concatenate([[neg], score[:-1]])
        two = np.concatenate([[neg, neg], score[:-2]])
        two = np.where(skip_ok, two, neg)
        best = np.maximum(stay, np.maximum(one, two))
        back[t] = np.where(best == stay, 0, np.where(best == one, 1, 2))
        score = best + logp[t, ext]
    end = S - 1 if score[S - 1] >= score[S - 2] else S - 2
    if score[end] <= neg / 2:
        return None
    path = np.zeros(T, int)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    if s != 0 and path[0] not in (0, 1):
        return None
    spans: list = [None] * L
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = s // 2
            spans[k] = (t, t) if spans[k] is None else (spans[k][0], t)
    return None if any(x is None for x in spans) else spans


def word_times(words: list, token_counts: list, spans: list, frame_s: float = FRAME_S) -> list:
    """[{"word", "start", "end"}] from each word's token count and the token spans (pure)."""
    out, k = [], 0
    for w, n in zip(words, token_counts):
        if n == 0:
            continue
        a, b = spans[k][0], spans[k + n - 1][1]
        out.append({"word": w, "start": round(a * frame_s, 3), "end": round((b + 1) * frame_s, 3)})
        k += n
    return out


def main() -> None:  # pragma: no cover - model run
    import sentencepiece as spm
    import soundfile as sf
    import torch
    from math import gcd
    from scipy.signal import resample_poly
    from frankenstein2.omni.torch_asr import normalize
    from frankenstein2.omni.torch_model import load_model
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--omni", required=True); ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--precision", default="bf16")
    a = ap.parse_args()
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    dev = torch.device("cuda")
    model = load_model(a.omni, precision=a.precision).to(dev)
    model.move_quant(dev)
    model.eval()
    kept = dropped = 0
    with open(a.inp) as fi, open(a.out, "w") as fo:
        for line in fi:
            e = json.loads(line)
            words = e.get("transcript", "").split()
            ids = [sp.encode(w) for w in words]
            flat = [i for x in ids for i in x]
            x, sr = sf.read(e["path"], dtype="float32")
            x = x if x.ndim == 1 else x.mean(1)
            g = gcd(16000, sr)
            x = normalize(resample_poly(x, 16000 // g, sr // g).astype(np.float32))
            with torch.inference_mode():
                logits = model(torch.from_numpy(x)[None].to(dev), lengths=[len(x)]).float()[0]
                logp = torch.log_softmax(logits, -1).cpu().numpy()
            spans = ctc_align(logp, flat) if flat else None
            if spans is None:
                dropped += 1
                continue
            e["words"] = word_times(words, [len(i) for i in ids], spans)
            fo.write(json.dumps(e, ensure_ascii=False) + "\n")
            kept += 1
    print("OMNI_ALIGN kept", kept, "dropped", dropped, flush=True)


if __name__ == "__main__":
    main()
