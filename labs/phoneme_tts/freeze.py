#!/usr/bin/env python3
"""Freeze a phoneme-input Pocket TTS checkpoint as a release candidate: the pocket-tts weights exported from the chosen
training checkpoint (loadable by pocket-tts inference), the model config, the IPA tokenizer, the sample sentences, the
FLEURS report it was chosen on, and a manifest (languages, step, source runs, licences, checksums).

    PYTHONPATH=AFRICA_TTS_REPO python labs/phoneme_tts/freeze.py --run RUN_DIR --checkpoint RUN_DIR/checkpoint_00008000.pt \
        --out DIR --name eu8-s5-8000 --langs it,es,fr,de,en,nl,pt,pl [--report fleurs_report.json] [--note "..."]

The training checkpoint itself is copied too, so the frozen version can be the "from" of later stages. CPU is enough.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def manifest(name: str, langs: list, step: int, files: dict, note: str, sources: dict) -> dict:
    """The frozen version's description (pure)."""
    return {"name": name, "languages": langs, "step": step, "files": files, "note": note, "sources": sources,
            "licences": {"code": "this repository's licence", "trainer": "Kyutai Pocket TTS training code (MIT)",
                         "base model": "kyutai/pocket-tts English 24-layer (CC-BY-4.0)",
                         "data": "MLS and FLEURS (CC-BY-4.0); espeak-ng IPA"}}


def main() -> None:  # pragma: no cover - files, torch
    import torch
    from training.checkpointing import export_pocket_safetensors
    from training.eval.librispeech import load_run
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--langs", required=True); ap.add_argument("--report", default="")
    ap.add_argument("--note", default=""); ap.add_argument("--device", default="cpu")
    ap.add_argument("--keep-stress", action="store_true", help="the model reads IPA with word stress (manifest)")
    ap.add_argument("--g2p-tables", default="", choices=["", "v1", "v2"],
                    help="the rule-table version the model was trained on (manifest \"g2p_tables\"; serving reads it, "
                         "absent = v1)")
    ap.add_argument("--tokenizer", default="", help="the IPA tokenizer json, copied as tokenizer.json (serving needs it)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: a frozen version is never overwritten")
    out.mkdir(parents=True)
    run, ck = Path(a.run), Path(a.checkpoint)
    model, mimi, step = load_run(run, torch.device(a.device), checkpoint=ck)
    export_pocket_safetensors(out / "model.safetensors", model.flow_lm, mimi)
    shutil.copy2(ck, out / ck.name)
    for extra in ("args.yaml",):
        if (run / extra).exists():
            shutil.copy2(run / extra, out / extra)
    stage = run.parent
    for extra in ("model.yaml", "smoke.yaml", "samples.json"):
        if (stage / extra).exists():
            shutil.copy2(stage / extra, out / extra)
    if a.tokenizer:
        shutil.copy2(a.tokenizer, out / "tokenizer.json")
    if a.report:
        shutil.copy2(a.report, out / "fleurs_report.json")
    files = {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    m = manifest(a.name, a.langs.split(","), step, files, a.note, {"run": str(run), "checkpoint": ck.name})
    m["keep_stress"] = a.keep_stress
    if a.g2p_tables:
        m["g2p_tables"] = a.g2p_tables
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    print("FROZEN", a.name, "step", step, "files", len(files), flush=True)


if __name__ == "__main__":
    main()
