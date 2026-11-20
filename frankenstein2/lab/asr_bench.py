"""ASR bench over every language we serve: Omni CTC models (any size / precision) on clips with a known text.

Sources (each optional):
  fleurs   Google FLEURS test split, the first N utterances per language (CC-BY-4.0; read speech by native speakers;
           downloaded into --cache, used for measurement only, never redistributed)
  samples  the web UI's recorded caller lines (webui/f2/samples manifest: text -> clip)
  waxal    labs/omni_duplex/real_clips/clips.json (+ the clips fetched by fetch_real_clips.py)

    python frankenstein2/lab/asr_bench.py --model 3b_bf16=W.safetensors:TOKENS:bf16 [--model ...] \
        --fleurs 10 --samples webui/f2/samples --waxal DIR --cache DIR --out DIR

Prints ASR lines per (model, source, language) and writes bench.json + bench.md (WER / CER table; Japanese,
Korean and Chinese are compared on characters).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

FLEURS = {"it": "it_it", "en": "en_us", "fr": "fr_fr", "de": "de_de", "es": "es_419", "pt": "pt_br", "nl": "nl_nl",
          "ko": "ko_kr", "tr": "tr_tr", "ja": "ja_jp", "cs": "cs_cz", "hi": "hi_in", "pl": "pl_pl", "ru": "ru_ru",
          "et": "et_ee", "sw": "sw_ke", "sn": "sn_zw", "lg": "lg_ug", "zu": "zu_za", "xh": "xh_za", "ha": "ha_ng",
          "ig": "ig_ng", "yo": "yo_ng", "am": "am_et"}
CHAR_LANGS = {"ja", "ko", "zh"}


def norm(s: str) -> str:
    """Lower case, NFKC, punctuation and symbols removed, spaces collapsed (any script)."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return " ".join(s.split())


def lev(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (ca != cb)))
        d = nd
    return d[-1]


def wer(ref: str, hyp: str) -> float:
    r, h = norm(ref).split(), norm(hyp).split()
    return lev(r, h) / max(1, len(r))


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref).replace(" ", ""), norm(hyp).replace(" ", "")
    return lev(r, h) / max(1, len(r))


def summarize(rows: list) -> dict:
    """{model: {source: {lang: {n, wer, cer}}}}: means over the clips."""
    out: dict = {}
    for r in rows:
        d = out.setdefault(r["model"], {}).setdefault(r["source"], {}).setdefault(r["lang"], {"n": 0, "w": 0.0, "c": 0.0})
        d["n"] += 1
        d["w"] += r["wer"]
        d["c"] += r["cer"]
    for m in out.values():
        for s in m.values():
            for lang, d in list(s.items()):
                s[lang] = {"n": d["n"], "wer": round(d["w"] / d["n"], 3), "cer": round(d["c"] / d["n"], 3)}
    return out


def table(summary: dict, source: str, langs: list) -> str:
    """A markdown table, languages as rows and models as columns: WER (CER for character languages)."""
    models = list(summary)
    head = "| language | n | " + " | ".join(models) + " |\n|---|---|" + "---|" * len(models) + "\n"
    lines = []
    for lang in langs:
        cells, n = [], ""
        for m in models:
            d = summary[m].get(source, {}).get(lang)
            if d is None:
                cells.append("")
                continue
            n = str(d["n"])
            cells.append(f"{d['cer']:.3f} (CER)" if lang in CHAR_LANGS else f"{d['wer']:.3f}")
        if any(cells):
            lines.append(f"| {lang} | {n} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def fleurs_clips(lang: str, n: int, cache: Path) -> list:  # pragma: no cover - download
    import csv
    import tarfile
    from huggingface_hub import hf_hub_download
    code = FLEURS[lang]
    tsv = hf_hub_download("google/fleurs", f"data/{code}/test.tsv", repo_type="dataset", cache_dir=str(cache))
    rows = list(csv.reader(open(tsv, encoding="utf-8"), delimiter="\t"))[:n]
    want = {r[1]: r[2] for r in rows}                    # file name -> raw transcription
    out_dir = cache / "fleurs" / code
    out_dir.mkdir(parents=True, exist_ok=True)
    if not all((out_dir / f).exists() for f in want):
        tar = hf_hub_download("google/fleurs", f"data/{code}/audio/test.tar.gz", repo_type="dataset",
                              cache_dir=str(cache))
        with tarfile.open(tar) as t:
            for m in t:
                name = Path(m.name).name
                if name in want and not (out_dir / name).exists():
                    (out_dir / name).write_bytes(t.extractfile(m).read())
    return [{"lang": lang, "source": "fleurs", "path": str(out_dir / f), "ref": ref} for f, ref in want.items()]


def sample_clips(samples: Path) -> list:
    man = json.loads((samples / "manifest.json").read_text())
    return [{"lang": f.split("/")[1], "source": "samples", "path": str(samples / f), "ref": text}
            for text, f in man["lines"].items()]


def waxal_clips(clips_json: Path, audio: Path) -> list:
    return [{"lang": c["lang"], "source": "waxal", "path": str(audio / Path(c["wav"]).name), "ref": c["ref"]}
            for c in json.loads(clips_json.read_text())]


def main():  # pragma: no cover - model run
    import numpy as np
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    from frankenstein2.omni.torch_asr import OmniTorchASR
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="TAG=weights.safetensors:tokens.txt:precision")
    ap.add_argument("--fleurs", type=int, default=0, help="FLEURS test utterances per language (0 = none)")
    ap.add_argument("--fleurs-langs", default=",".join(FLEURS))
    ap.add_argument("--samples", default="", help="the web UI samples folder (manifest.json)")
    ap.add_argument("--waxal", default="", help="folder with the Waxal clips of real_clips/clips.json")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    clips = []
    for lang in [x for x in a.fleurs_langs.split(",") if x] if a.fleurs else []:
        try:
            clips += fleurs_clips(lang, a.fleurs, Path(a.cache))
        except Exception as e:  # noqa: BLE001 - a language FLEURS lacks: say so, go on
            print("FLEURS_SKIP", lang, type(e).__name__, str(e)[:120], flush=True)
    if a.samples:
        clips += sample_clips(Path(a.samples))
    if a.waxal:
        root = Path(__file__).resolve().parents[2]
        clips += waxal_clips(root / "labs" / "omni_duplex" / "real_clips" / "clips.json", Path(a.waxal))
    print("CLIPS", len(clips), json.dumps({s: len([c for c in clips if c["source"] == s])
                                            for s in ("fleurs", "samples", "waxal")}), flush=True)
    audio = {}
    for c in clips:
        x, sr = sf.read(c["path"], dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        if sr != 16000:
            g = gcd(16000, sr)
            x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        audio[c["path"]] = x
    rows = []
    for spec in a.model:
        tag, _, rest = spec.partition("=")
        w, t, prec = rest.split(":")
        asr = OmniTorchASR(w, t, device="cuda", precision=prec, batch_size=8)
        asr(np.zeros(16000, np.float32))
        tot_s = tot_a = 0.0
        for c in clips:
            x = audio[c["path"]]
            t0 = time.perf_counter()
            hyp = asr(x)
            tot_s += time.perf_counter() - t0
            tot_a += len(x) / 16000
            rows.append({"model": tag, **{k: c[k] for k in ("lang", "source", "ref")}, "hyp": hyp,
                         "wer": round(wer(c["ref"], hyp), 3), "cer": round(cer(c["ref"], hyp), 3)})
        asr.close()
        print("MODEL", tag, "rtf", round(tot_s / max(tot_a, 1e-9), 4), flush=True)
    summ = summarize(rows)
    langs = list(dict.fromkeys(c["lang"] for c in clips))
    md = "".join(f"### {src}\n\n" + table(summ, src, langs) + "\n" for src in ("fleurs", "samples", "waxal")
                 if any(src in m for m in summ.values()))
    (out / "bench.json").write_text(json.dumps({"rows": rows, "summary": summ}, ensure_ascii=False, indent=1))
    (out / "bench.md").write_text(md)
    print(md, flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
