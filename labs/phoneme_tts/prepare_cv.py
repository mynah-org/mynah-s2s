#!/usr/bin/env python3
"""Common Voice 17 (CC0-1.0; the Hugging Face mirror fsicoli/common_voice_17_0, the official repo is emptied) train /
dev split -> audio files + training manifests for the Pocket TTS trainer, as prepare_fleurs.py does for FLEURS. Common
Voice has many more hours and voices than FLEURS for some African languages (Kinyarwanda, Luganda, Swahili), recorded
on the speakers' own microphones.

    python labs/phoneme_tts/prepare_cv.py --lang sw --out DIR [--hours 20] [--per-speaker-min 15] [--valid 100]

Clips are chosen from the transcripts before any audio is read: no digit (no number normaliser), up votes above down
votes, at most --max-sec long, at most --per-speaker-min per speaker (client_id), taken round robin over speakers so a
budget fills with many voices. Then only the chosen clips are decoded (mp3 -> wav at the source rate) from the shards.
Writes <out>/audio/<clip>.wav and <out>/train.jsonl, <out>/valid.jsonl with {"path", "duration", "transcript"}.
Network (HF downloads).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import tarfile
from pathlib import Path

DIGITS = re.compile(r"\d")
REPO = "fsicoli/common_voice_17_0"
csv.field_size_limit(sys.maxsize)


def durations(tsv_text: str) -> dict:
    """{clip file name: seconds} from a Common Voice clip_durations.tsv (milliseconds) (pure)."""
    out = {}
    for r in csv.reader(tsv_text.splitlines()[1:], delimiter="\t"):
        if len(r) >= 2 and r[1].strip().isdigit():
            out[r[0]] = int(r[1]) / 1000.0
    return out


def rows_of(tsv_text: str, dur: dict, max_sec: float) -> list:
    """[{"clip", "speaker", "text", "duration"}] from a Common Voice split .tsv: no digit, more up than down votes,
    a known duration of at most max_sec (pure)."""
    lines = tsv_text.splitlines()
    if not lines:
        return []
    head = lines[0].split("\t")
    ix = {k: head.index(k) for k in ("client_id", "path", "sentence", "up_votes", "down_votes")}
    out = []
    for r in csv.reader(lines[1:], delimiter="\t", quoting=csv.QUOTE_NONE):
        if len(r) < len(head):
            continue
        text, clip = r[ix["sentence"]].strip(), r[ix["path"]]
        up, down = int(r[ix["up_votes"]] or 0), int(r[ix["down_votes"]] or 0)
        d = dur.get(clip)
        if not text or DIGITS.search(text) or up <= down or d is None or d > max_sec or d < 1.0:
            continue
        out.append({"clip": clip, "speaker": r[ix["client_id"]], "text": text, "duration": d})
    return out


def choose(rows: list, budget_s: float, per_speaker_s: float, max_clips: int = 10 ** 9) -> list:
    """Clips round robin over speakers (each speaker's first clip before anyone's second), at most per_speaker_s per
    speaker (0 = no cap), until budget_s or max_clips (pure)."""
    by: dict = {}
    for r in rows:
        by.setdefault(r["speaker"], []).append(r)
    used = {s: 0.0 for s in by}
    out, total, i = [], 0.0, 0
    while any(i < len(v) for v in by.values()):
        for s, v in by.items():
            if i >= len(v) or (per_speaker_s and used[s] + v[i]["duration"] > per_speaker_s):
                continue
            out.append(v[i]); used[s] += v[i]["duration"]; total += v[i]["duration"]
            if total >= budget_s or len(out) >= max_clips:
                return out
        i += 1
    return out


def take(lang: str, split: str, out: Path, cache, budget_s: float, per_speaker_s: float, max_clips: int,
         max_sec: float):  # pragma: no cover - network, audio
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    get = lambda f: Path(hf_hub_download(REPO, f, repo_type="dataset", cache_dir=cache))  # noqa: E731
    dur = durations(get(f"transcript/{lang}/clip_durations.tsv").read_text(encoding="utf-8"))
    rows = rows_of(get(f"transcript/{lang}/{split}.tsv").read_text(encoding="utf-8"), dur, max_sec)
    pick = {r["clip"]: r for r in choose(rows, budget_s, per_speaker_s, max_clips)}
    shards = sorted(f.path for f in HfApi().list_repo_tree(REPO, f"audio/{lang}/{split}", repo_type="dataset"))
    got, total = [], 0.0
    for shard in shards:
        if len(got) == len(pick):
            break
        with tarfile.open(get(shard)) as t:
            for m in t:
                r = pick.get(Path(m.name).name)
                if r is None:
                    continue
                x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
                x = x if x.ndim == 1 else x.mean(1)
                p = out / "audio" / (Path(r["clip"]).stem + ".wav")
                sf.write(str(p), x, sr)
                d = round(len(x) / sr, 3)
                got.append({"path": str(p), "duration": d, "transcript": r["text"]})
                total += d
    return got, total, len(rows), len({r["speaker"] for r in pick.values()})


def test_clips(lang: str, n: int, cache: Path, per_speaker_s: float = 20.0,
               max_sec: float = 15.0) -> list:  # pragma: no cover - network, audio
    """Up to n Common Voice test clips of many speakers as asr_bench clips [{"lang", "source", "path", "ref"}], for
    a language FLEURS lacks (Kinyarwanda); the audio is decoded once into <cache>/cv/<lang>/."""
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    get = lambda f: Path(hf_hub_download(REPO, f, repo_type="dataset", cache_dir=str(cache)))  # noqa: E731
    dur = durations(get(f"transcript/{lang}/clip_durations.tsv").read_text(encoding="utf-8"))
    rows = choose(rows_of(get(f"transcript/{lang}/test.tsv").read_text(encoding="utf-8"), dur, max_sec), 10 ** 9,
                  per_speaker_s, n)
    d = Path(cache) / "cv" / lang
    d.mkdir(parents=True, exist_ok=True)
    wav = {r["clip"]: d / (Path(r["clip"]).stem + ".wav") for r in rows}
    if not all(p.exists() for p in wav.values()):
        for shard in sorted(f.path for f in HfApi().list_repo_tree(REPO, f"audio/{lang}/test", repo_type="dataset")):
            with tarfile.open(get(shard)) as t:
                for m in t:
                    p = wav.get(Path(m.name).name)
                    if p is not None and not p.exists():
                        x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")
                        sf.write(str(p), x if x.ndim == 1 else x.mean(1), sr)
    return [{"lang": lang, "source": "cv", "path": str(wav[r["clip"]]), "ref": r["text"]} for r in rows
            if wav[r["clip"]].exists()]


def main() -> None:  # pragma: no cover - network
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, help="Common Voice locale (sw, lg, rw, ...)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=20.0); ap.add_argument("--valid", type=int, default=100)
    ap.add_argument("--per-speaker-min", type=float, default=15.0); ap.add_argument("--max-sec", type=float, default=15.0)
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    out = Path(a.out); (out / "audio").mkdir(parents=True, exist_ok=True)
    train, th, n, spk = take(a.lang, "train", out, a.cache, a.hours * 3600, a.per_speaker_min * 60, 10 ** 9, a.max_sec)
    valid, _, _, _ = take(a.lang, "dev", out, a.cache, 10 ** 9, a.per_speaker_min * 60, a.valid, a.max_sec)
    for name, rows in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("CV_PREPARED", a.lang, "train", len(train), f"{th / 3600:.2f} h", "speakers", spk, "eligible", n,
          "valid", len(valid), flush=True)


if __name__ == "__main__":
    main()
