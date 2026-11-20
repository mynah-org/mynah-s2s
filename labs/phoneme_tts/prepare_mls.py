#!/usr/bin/env python3
"""Multilingual LibriSpeech (facebook/multilingual_librispeech on Hugging Face, CC-BY-4.0) -> audio files + training
manifests for the Pocket TTS trainer.

    python labs/phoneme_tts/prepare_mls.py --lang italian --out DIR --hours 5 [--valid 100] [--cache DIR]

The dataset stores each split as per-speaker/book archives (data/mls_<lang>/<split>/audio/<speaker>_<book>_000.tar.gz,
FLAC inside) and one transcripts.txt (`<utterance id>\\t<text>`). Archives are taken spread over the speaker list
(several voices rather than a few long readers) until --hours of train audio; the dev split gives --valid clips.
Writes <out>/audio/<id>.flac and <out>/train.jsonl, <out>/valid.jsonl with {"path", "duration", "transcript"} per
line: the input of the trainer's aligner (training/scripts/align_data.py). Network (HF downloads); no model.
"""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

REPO = "facebook/multilingual_librispeech"


def spread(items: list, n: int) -> list:
    """n items taken evenly over the list (pure)."""
    if n >= len(items):
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def transcripts(text: str) -> dict:
    """{utterance id: text} from an MLS transcripts.txt (pure)."""
    out = {}
    for line in text.splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            out[k.strip()] = v.strip()
    return out


def take(lang, split, out, cache, budget_s, max_clips, max_sec):  # pragma: no cover - network
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    base = f"data/mls_{lang}/{split}"
    tx = transcripts(Path(hf_hub_download(REPO, f"{base}/transcripts.txt", repo_type="dataset",
                                          cache_dir=cache)).read_text(encoding="utf-8"))
    tars = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.startswith(f"{base}/audio/"))
    rows, total = [], 0.0
    for t in spread(tars, max(1, len(tars) // 2)):
        with tarfile.open(hf_hub_download(REPO, t, repo_type="dataset", cache_dir=cache)) as tf:
            for m in tf.getmembers():
                if not m.name.endswith(".flac"):
                    continue
                uid = Path(m.name).stem
                if uid not in tx:
                    continue
                p = out / "audio" / f"{uid}.flac"
                with open(p, "wb") as fo:
                    fo.write(tf.extractfile(m).read())
                info = sf.info(p)
                if info.duration > max_sec:
                    p.unlink()
                    continue
                rows.append({"path": str(p), "duration": round(info.duration, 3), "transcript": tx[uid]})
                total += info.duration
                if total >= budget_s or len(rows) >= max_clips:
                    return rows, total
    return rows, total


def main() -> None:  # pragma: no cover - network
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="italian", help="MLS language name: italian, spanish, german, ...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=5.0)
    ap.add_argument("--valid", type=int, default=100)
    ap.add_argument("--max-sec", type=float, default=25.0)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    out = Path(a.out); (out / "audio").mkdir(parents=True, exist_ok=True)
    train, th = take(a.lang, "train", out, a.cache, a.hours * 3600, 10 ** 9, a.max_sec)
    valid, _ = take(a.lang, "dev", out, a.cache, 10 ** 9, a.valid, a.max_sec)
    for name, rows in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("MLS_PREPARED", a.lang, "train", len(train), f"{th / 3600:.2f} h", "valid", len(valid), flush=True)


if __name__ == "__main__":
    main()
