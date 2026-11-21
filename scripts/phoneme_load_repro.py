#!/usr/bin/env python3
"""Does the phoneme talker's continuous batching change what a row says under load? (GPU, lab)

    python scripts/phoneme_load_repro.py --model DIR --lexicon DIR --voice caller.wav --omni M --omni-tokens T --out OUT

The demo dialogue lines (webui/server.py DEMO_SCRIPT, it en fr de es) with the word tables as G2P, as served:
  1. temperature 0, each row alone vs the same rows in a dense continuous batch (16 slots, a join at every step,
     KV 640, the rows repeated so slots are reused): per row the first frame where the latents part (> 1e-2);
  2. the same with the cache moved right on purpose (a short prefix first, then a long one, reserve 0);
  3. sampled (temperature 0.3), REPS times: alone (fp32) vs dense continuous fp32 vs dense continuous w4, each
     transcribed by Omni: WER per mode and language, and the worst lines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "webui"))


def diverge_at(a: list, b: list, tol: float = 1e-2):
    import torch
    n = min(len(a), len(b))
    for i in range(n):
        if float((a[i] - b[i]).abs().max()) > tol:
            return i
    return None if len(a) == len(b) else n


def main() -> None:  # pragma: no cover - GPU
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--lexicon", required=True)
    ap.add_argument("--voice", required=True); ap.add_argument("--omni", required=True)
    ap.add_argument("--omni-tokens", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="it,en,fr,de,es"); ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=2.0)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    import numpy as np
    import torch
    from server import DEMO_SCRIPT
    from hybrid.tts.phonemes import frontend as PF
    from hybrid.tts.phonemes.batch import ContinuousPhonemeTTS, PhonemeBatchTTS
    from hybrid.tts.phonemes.server import manifest_keep_stress
    langs = [x for x in a.langs.split(",") if x]
    front = PF.PhonemeFrontend({c: "lexicon" for c in langs}, backends={"lexicon": PF.lexicon_factory(a.lexicon)},
                               keep_stress=manifest_keep_stress(a.model))
    tts = PhonemeBatchTTS.load(a.model, device="cuda", temp=0.0, cfg=a.cfg)
    lat = tts.voice_latents(a.voice)
    rows = [(lang, i, t, front.ipa(t, lang)) for lang in langs for i, t in enumerate(DEMO_SCRIPT[lang])]
    items = [(r[3], lat) for r in rows]
    rep: dict = {"rows": [{"lang": r[0], "i": r[1], "text": r[2], "ipa": r[3]} for r in rows]}

    def dense(keys, capacity=640, slots=16, every=1, precision="fp32", reserve=256, order=None, capture=True):
        ct = ContinuousPhonemeTTS(tts, slots=slots, capacity=capacity, graphs=True, precision=precision, reserve=reserve)
        ct.capture = {} if capture else None
        pcm = {k: [] for k in keys}
        todo, t = list(order or keys), 0
        while todo or ct.busy():
            if todo and ct.can_admit() and t % every == 0:
                k = todo.pop(0)
                ct.admit(k, *items[k[0]])
            for k, ev, x in ct.step():
                if ev == "audio":
                    pcm[k].append(x)
            t += 1
        audio = {k: (np.concatenate(v) if v else np.zeros(0, np.float32)) for k, v in pcm.items()}
        return audio, (ct.capture or {}), dict(ct.moves)

    # 1. temperature 0: alone vs dense
    alone = [tts.latents([it])[0] for it in items]
    keys = [(i, r) for r in range(3) for i in range(len(items))]
    _, cap, moves = dense(keys)
    div = [{"row": k[0], "rep": k[1], "lang": rows[k[0]][0], "line": rows[k[0]][1], "frames": [len(cap.get(k, [])), len(alone[k[0]])],
            "diverge_at": diverge_at(cap.get(k, []), alone[k[0]])} for k in keys]
    early = [d for d in div if d["diverge_at"] is not None and d["diverge_at"] < 10]
    rep["parity_dense"] = {"moves": moves, "rows": div}
    print("CHECK parity_dense", "OK" if not early else "FAIL", json.dumps({"moves": moves, "early_divergence": early[:10],
          "n_rows": len(div), "diverge_frames": sorted(d["diverge_at"] for d in div if d["diverge_at"] is not None)[:40]}),
          flush=True)

    # 2. the cache moved right on purpose: the shortest prefix first, then the longest (reserve 0)
    n_ipa = [len(tts.tokens(it[0])) for it in items]
    s_i, l_i = min(range(len(items)), key=n_ipa.__getitem__), max(range(len(items)), key=n_ipa.__getitem__)
    ct = ContinuousPhonemeTTS(tts, slots=4, capacity=640, graphs=True, precision="fp32", reserve=0)
    ct.capture = {}
    ct.admit("s", *items[s_i])
    for _ in range(3):
        ct.step()
    while not ct.can_admit():
        ct.step()
    ct.admit("l", *items[l_i])
    while ct.busy():
        ct.step()
    d_s, d_l = diverge_at(ct.capture.get("s", []), alone[s_i]), diverge_at(ct.capture.get("l", []), alone[l_i])
    ok = ct.moves["right"] > 0 and (d_s is None or d_s >= 10) and (d_l is None or d_l >= 10)
    print("CHECK parity_shift_right", "OK" if ok else "FAIL", json.dumps({"moves": ct.moves, "short": [s_i, n_ipa[s_i], d_s],
          "long": [l_i, n_ipa[l_i], d_l]}), flush=True)

    # 3. sampled: alone vs dense fp32 vs dense w4, ASR
    tts.temp = 0.3
    from math import gcd
    from scipy.signal import resample_poly
    from hybrid.asr.omni.torch_asr import OmniTorchASR
    from hybrid.lab.asr_bench import wer
    keys = [(i, r) for r in range(a.reps) for i in range(len(items))]
    audio = {"alone": {k: tts.generate([items[k[0]]], seed=1000 * k[1] + k[0])[0] for k in keys}}
    audio["dense_fp32"] = dense(keys, capture=False)[0]
    audio["dense_w4"] = dense(keys, precision="w4", capture=False)[0]
    del tts
    torch.cuda.empty_cache()
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision="bf16")
    g = gcd(16000, 24000)
    res = []
    for mode, d in audio.items():
        for k, x in d.items():
            lang, line, text, _ = rows[k[0]]
            h = asr(resample_poly(x, 16000 // g, 24000 // g).astype(np.float32)).strip() if len(x) else ""
            res.append({"mode": mode, "lang": lang, "line": line, "rep": k[1], "wer": wer(text, h), "ref": text, "hyp": h,
                        "s": round(len(x) / 24000, 2)})
    rep["asr"] = res
    for mode in audio:
        r = [x for x in res if x["mode"] == mode]
        per = {lang: round(sum(x["wer"] for x in r if x["lang"] == lang) / max(1, sum(1 for x in r if x["lang"] == lang)), 3)
               for lang in langs}
        bad = sum(1 for x in r if x["wer"] >= 0.5)
        print("RESULT", mode, "WER", round(sum(x["wer"] for x in r) / len(r), 3), "bad_lines", bad, "of", len(r),
              json.dumps(per), flush=True)
    for x in sorted(res, key=lambda x: -x["wer"])[:12]:
        print("WORST", x["mode"], x["lang"], x["line"], x["rep"], round(x["wer"], 2), x["s"], "|", x["hyp"][:100], flush=True)
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
