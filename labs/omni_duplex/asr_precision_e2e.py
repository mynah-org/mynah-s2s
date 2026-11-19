#!/usr/bin/env python3
"""Same three African e2e clips: Omni 300M/1B, int8 vs int4, WER/CER and entity retention."""
from __future__ import annotations
import argparse, json, string, time
from pathlib import Path
import numpy as np
import soundfile as sf

ENT = {"sw": ["sofa", "ngozi", "bei"], "sn": ["sofa", "matehwe", "mutengo"],
       "lg": ["sofaa", "eddiba", "omuwendo"]}


def norm(s):
    return " ".join(s.lower().translate(str.maketrans("", "", string.punctuation)).split())


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nd = [i]
        for j, cb in enumerate(b, 1):
            nd.append(min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (ca != cb)))
        d = nd
    return d[-1]


def wer(r, h): return lev(norm(r).split(), norm(h).split()) / max(1, len(norm(r).split()))
def cer(r, h): return lev(norm(r).replace(" ", ""), norm(h).replace(" ", "")) / max(1, len(norm(r).replace(" ", "")))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--samples", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--omni300", required=True); ap.add_argument("--omni1b", required=True)
    ap.add_argument("--tokens300", required=True); ap.add_argument("--tokens1b", required=True)
    a = ap.parse_args()
    import torch
    from frankenstein2.omni.torch_asr import OmniTorchASR
    samples = json.loads(Path(a.samples).read_text())
    configs = [
        ("300m_int4", a.omni300, a.tokens300, "int4"),
        ("300m_int8", a.omni300.replace("_int4", "_official"), a.tokens300, "int8"),
        ("1b_int4", a.omni1b, a.tokens1b, "int4"),
        ("1b_int8", a.omni1b.replace("_int4", "_official"), a.tokens1b, "int8"),
    ]
    # 300M official path is not necessarily derived by the replace; caller can pass exact paths
    configs[1] = ("300m_int8", a.omni300.replace("omni300_int4", "omni300_official"), a.tokens300, "int8")
    configs[3] = ("1b_int8", a.omni1b.replace("omni1b_int4", "omni1b_official"), a.tokens1b, "int8")
    rows = {}
    for tag, w, tok, prec in configs:
        print("LOAD", tag, w, flush=True)
        asr = OmniTorchASR(w, tok, device="cuda", precision=prec, batch_size=4)
        for lang, d in samples.items():
            wav, sr = sf.read(d["path"], dtype="float32")
            if sr != 16000:
                import torchaudio.functional as AF
                wav = AF.resample(torch.from_numpy(wav)[None], sr, 16000)[0].numpy()
            t0 = time.perf_counter(); hyp = asr(wav); dt = time.perf_counter() - t0
            ref = d["text"]
            ent = ENT.get(lang, [])
            hits = [e for e in ent if e in norm(hyp)]
            rows.setdefault(lang, {})[tag] = {"ref": ref, "hyp": hyp, "wer": round(wer(ref, hyp), 3),
                                               "cer": round(cer(ref, hyp), 3), "s": round(dt, 3),
                                               "entity_hits": hits, "entity_n": len(ent)}
            print(lang, tag, rows[lang][tag], flush=True)
        asr.close(); del asr; torch.cuda.empty_cache()
    summary = {}
    for lang, d in rows.items():
        summary[lang] = {}
        for tag, r in d.items():
            summary[lang][tag] = {"wer": r["wer"], "cer": r["cer"], "s": r["s"],
                                  "entity": round(len(r["entity_hits"]) / max(1, r["entity_n"]), 3)}
    out = {"samples": samples, "rows": rows, "summary": summary}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1)); print("WROTE", a.out)


if __name__ == "__main__": main()
