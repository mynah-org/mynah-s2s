#!/usr/bin/env python3
"""Multilingual LibriSpeech (CC-BY-4.0) parquet shards -> audio files + a training manifest for the Pocket TTS trainer.

    python labs/phoneme_tts/prepare_mls.py --parquet DIR_OR_FILES --out DIR --hours 5 [--valid 100]

Writes <out>/audio/<id>.flac (the original 16 kHz audio, re-encoded) and <out>/train.jsonl, <out>/valid.jsonl with
{"path", "duration", "transcript"} per line, the input of the trainer's aligner (training/scripts/align_data.py,
which adds word timestamps). Clips longer than --max-sec are skipped. Pure data handling, no model.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
from pathlib import Path


def rows_from_parquet(files):  # pragma: no cover - data files
    import pyarrow.parquet as pq
    for f in files:
        t = pq.read_table(f)
        cols = t.column_names
        text_col = "transcript" if "transcript" in cols else "text"
        id_col = "id" if "id" in cols else ("original_path" if "original_path" in cols else None)
        for i, row in enumerate(t.to_pylist()):
            a = row["audio"]
            yield (str(row[id_col]) if id_col else f"{Path(f).stem}_{i}"), a["bytes"], row[text_col]


def main() -> None:  # pragma: no cover - data files
    import soundfile as sf
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--valid", type=int, default=100)
    ap.add_argument("--max-sec", type=float, default=25.0)
    a = ap.parse_args()
    files = [g for p in a.parquet for g in (sorted(glob.glob(f"{p}/*.parquet")) if Path(p).is_dir() else [p])]
    out = Path(a.out); (out / "audio").mkdir(parents=True, exist_ok=True)
    train, valid, total = [], [], 0.0
    for uid, b, text in rows_from_parquet(files):
        x, sr = sf.read(io.BytesIO(b), dtype="float32")
        dur = len(x) / sr
        if dur > a.max_sec or not text.strip():
            continue
        p = out / "audio" / f"{uid.replace('/', '_')}.flac"
        sf.write(p, x, sr)
        row = {"path": str(p), "duration": round(dur, 3), "transcript": text.strip()}
        if len(valid) < a.valid:
            valid.append(row)
        else:
            train.append(row); total += dur
        if total >= a.hours * 3600:
            break
    for name, rows in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("MLS_PREPARED train", len(train), f"{total / 3600:.2f} h", "valid", len(valid), flush=True)


if __name__ == "__main__":
    main()
