"""Learn each language's letter-to-sound rules from its word table, measure them on held-out words, write them.

    python labs/phoneme_tts/train_context_g2p.py --lexicon DIR --out DIR [--langs it,de,...] [--held 0.02] [--jobs 8]

DIR/<lang>.tsv are the model's word tables (labs/phoneme_tts/build_lexicon.py). For each language: rules trained on
the table minus ``--held`` of its words, read on the held-out words (word accuracy with / without stress, phone error
rate) -> <out>/eval.json; then rules trained on the whole table -> <out>/rules/<lang>.json, the file the engine reads
for the words a table lacks (hybrid/tts/phonemes/context_g2p.py). Pure Python, CPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def one(job):
    lang, lex, out, held, limit = job
    from hybrid.tts.phonemes.context_g2p import evaluate, fit, usable
    from hybrid.tts.phonemes.frontend import read_lexicon
    t0 = time.time()
    table = read_lexicon(Path(lex) / f"{lang}.tsv")
    ev = evaluate(table, held=held, limit=limit)
    pairs = [(w, p) for w, p in table.items() if usable(w, p)]
    model = fit(pairs[:limit] if limit else pairs)
    model.update({"lang": lang, "trained_on": len(pairs), "eval": ev})
    p = Path(out) / "rules" / f"{lang}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    ev.update(lang=lang, seconds=round(time.time() - t0, 1), size_kb=round(p.stat().st_size / 1024))
    print("G2P", json.dumps(ev), flush=True)
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="")
    ap.add_argument("--held", type=float, default=0.02)
    ap.add_argument("--limit", type=int, default=0, help="at most this many words per language (0 = all)")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    langs = [x for x in a.langs.split(",") if x] or sorted(p.stem for p in Path(a.lexicon).glob("*.tsv"))
    with Pool(min(a.jobs, len(langs))) as pool:
        res = pool.map(one, [(lang, a.lexicon, a.out, a.held, a.limit) for lang in langs])
    (Path(a.out) / "eval.json").write_text(json.dumps(res, indent=1))
    for r in sorted(res, key=lambda r: -r["word_acc_no_stress"]):
        print(f"| {r['lang']} | {r['word_acc']:.3f} | {r['word_acc_no_stress']:.3f} | {r['per']:.3f} | {r['test']} | "
              f"{r['contexts']} | {r['size_kb']} KB |", flush=True)


if __name__ == "__main__":
    main()
