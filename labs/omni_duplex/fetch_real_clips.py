#!/usr/bin/env python3
"""Save a few real Waxal clips + references for the African ASR regression test."""
from __future__ import annotations
import argparse, io, json
from pathlib import Path
import numpy as np
import soundfile as sf

LANGS = {
    "sw": ("google/WaxalNLP", "swa_tts", "text"),
    "sn": ("google/WaxalNLP", "sna_asr", "transcription"),
    "lg": ("google/WaxalNLP", "lug_asr", "transcription"),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--per-lang", type=int, default=3)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = []
    from datasets import Audio, load_dataset
    import torch, torchaudio.functional as AF
    for lang, (repo, cfg, field) in LANGS.items():
        ds = load_dataset(repo, cfg, split="test", streaming=True).cast_column("audio", Audio(decode=False))
        got = 0
        for row in ds:
            au = row.get("audio") or {}; ref = row.get(field) or row.get("transcription") or row.get("text") or ""
            if not ref: continue
            if au.get("bytes") is not None:
                w, sr = sf.read(io.BytesIO(au["bytes"]), dtype="float32")
            elif au.get("path"):
                w, sr = sf.read(au["path"], dtype="float32")
            else: continue
            w = np.asarray(w, np.float32).reshape(-1)
            if sr != 16000:
                w = AF.resample(torch.from_numpy(w)[None], sr, 16000)[0].numpy()
            w = w[:30 * 16000]
            if len(w) < 16000: continue
            name = f"{lang}_{got:02d}.wav"; sf.write(out / name, w, 16000)
            rows.append({"lang": lang, "wav": name, "ref": ref, "seconds": round(len(w)/16000, 2),
                         "id": row.get("id")})
            got += 1
            if got >= a.per_lang: break
        print(lang, got, flush=True)
    (out / "clips.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1)); print("wrote", len(rows))


if __name__ == "__main__": main()
