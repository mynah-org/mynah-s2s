#!/usr/bin/env python3
"""FLEURS (google/fleurs on Hugging Face, CC-BY-4.0) train / dev split -> audio files + training manifests for the
Pocket TTS trainer, as prepare_mls.py does for MLS. FLEURS has about 10 h of read speech per language from many
speakers, for 102 languages (most African languages of the v3 profile among them).

    python labs/phoneme_tts/prepare_fleurs.py --lang sw --out DIR [--hours 10] [--valid 100] [--cache DIR]

--lang is our language code (frankenstein2/lab/asr_bench.py FLEURS map: sw -> sw_ke, ...). Sentences with digits
are skipped (the model reads digits only after a number normaliser). Writes <out>/audio/<file>.wav and
<out>/train.jsonl, <out>/valid.jsonl with {"path", "duration", "transcript"} per line. Network (HF downloads).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

DIGITS = re.compile(r"\d")


def rows_of(tsv_text: str) -> list:
    """[(file name, raw transcription)] from a FLEURS split .tsv, without sentences that have digits (pure)."""
    out = []
    for r in csv.reader(tsv_text.splitlines(), delimiter="\t"):
        if len(r) > 2 and r[1].endswith(".wav") and not DIGITS.search(r[2]):
            out.append((r[1], r[2].strip()))
    return out


def take(lang: str, split: str, out: Path, cache, budget_s: float, max_clips: int, max_sec: float):  # pragma: no cover
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    from frankenstein2.lab.asr_bench import FLEURS
    code = FLEURS[lang]
    tsv = hf_hub_download("google/fleurs", f"data/{code}/{split}.tsv", repo_type="dataset", cache_dir=cache)
    want = dict(rows_of(Path(tsv).read_text(encoding="utf-8")))
    tar = hf_hub_download("google/fleurs", f"data/{code}/audio/{split}.tar.gz", repo_type="dataset", cache_dir=cache)
    rows, total = [], 0.0
    with tarfile.open(tar) as t:
        for m in t:
            name = Path(m.name).name
            if name not in want:
                continue
            p = out / "audio" / name
            p.write_bytes(t.extractfile(m).read())
            dur = sf.info(p).duration
            if dur > max_sec:
                p.unlink()
                continue
            rows.append({"path": str(p), "duration": round(dur, 3), "transcript": want[name]})
            total += dur
            if total >= budget_s or len(rows) >= max_clips:
                break
    return rows, total


def main() -> None:  # pragma: no cover - network
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=10.0); ap.add_argument("--valid", type=int, default=100)
    ap.add_argument("--max-sec", type=float, default=25.0); ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    out = Path(a.out); (out / "audio").mkdir(parents=True, exist_ok=True)
    train, th = take(a.lang, "train", out, a.cache, a.hours * 3600, 10 ** 9, a.max_sec)
    valid, _ = take(a.lang, "dev", out, a.cache, 10 ** 9, a.valid, a.max_sec)
    for name, rows in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("FLEURS_PREPARED", a.lang, "train", len(train), f"{th / 3600:.2f} h", "valid", len(valid), flush=True)


if __name__ == "__main__":
    main()
