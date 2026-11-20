"""How intelligible AfricaTTS is per language: the same sentences as real speech and as AfricaTTS speech, both
transcribed by Omni CTC. The WER on the real recordings is the ASR's own difficulty; the gap between the synthetic
and the real WER is what the talker loses (a voice that is hard to understand, a G2P that misreads the spelling).

    texts (engine Python)     : FLEURS test sentences per language (first N, cached by asr_bench.py's --cache) with
                                their real audio; Kinyarwanda, which FLEURS lacks, takes the translated sentences of
                                frankenstein2/lab/data/africa_texts_v6.json (no real audio) -> <out>/texts.json
    tts   (AfricaTTS's Python): every sentence in the language's default voice and in a fixed second voice (the e2e
                                caller's) -> <out>/wav/<lang>/<i>.<voice>.wav
    asr   (engine Python)     : Omni on the real and the synthetic audio -> <out>/report.json, <out>/report.md

Read the numbers as a comparison between languages and between real and synthetic speech of the same sentences: small
samples, greedy CTC, punctuation and case ignored (asr_bench.norm). The audio is AfricaTTS output (lab only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
LANGS = "sw,sn,lg,zu,xh,ha,ig,yo,rw,am"


def gap_rows(rows: list) -> dict:
    """{lang: {source: {"wer", "cer", "n"}}} from rows {lang, source, wer, cer} (pure Python; source = real or a voice)."""
    out: dict = {}
    for r in rows:
        g = out.setdefault(r["lang"], {}).setdefault(r["source"], {"wer": 0.0, "cer": 0.0, "n": 0})
        g["wer"] += r["wer"]; g["cer"] += r["cer"]; g["n"] += 1
    for lang in out.values():
        for g in lang.values():
            g["wer"], g["cer"] = round(g["wer"] / g["n"], 3), round(g["cer"] / g["n"], 3)
    return out


def table(summary: dict, voices: list) -> str:
    """A markdown table: per language, WER / CER on real speech and per voice (pure Python)."""
    cols = ["real"] + voices
    head = "| lang | " + " | ".join(f"{c} WER | {c} CER" for c in cols) + " |\n"
    head += "|---|" + "---|---|" * len(cols) + "\n"
    body = ""
    for lang, s in summary.items():
        cells = []
        for c in cols:
            g = s.get(c)
            cells += [f"{g['wer']:.3f}", f"{g['cer']:.3f}"] if g else ["", ""]
        body += f"| {lang} | " + " | ".join(cells) + " |\n"
    return head + body


def texts_main(a) -> None:  # pragma: no cover - data files
    from frankenstein2.lab.asr_bench import FLEURS, fleurs_clips
    from frankenstein2.lab.africa_sft_data import load_texts_v6
    out = []
    for lang in a.langs.split(","):
        if lang in FLEURS:
            for i, c in enumerate(fleurs_clips(lang, a.n, Path(a.cache))):
                out.append({"lang": lang, "i": i, "text": c["ref"], "real": c["path"]})
        else:
            t = load_texts_v6().get(lang, {})
            keys = [k for k in t if k.startswith(("catalog.q.", "delivery.", "price.a.", "order.a.", "esc.", "out."))]
            for i, k in enumerate(keys[:a.n]):
                out.append({"lang": lang, "i": i, "text": t[k], "real": ""})
        print("TEXTS", lang, sum(1 for x in out if x["lang"] == lang), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "texts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


def tts_main(a) -> None:  # pragma: no cover - model run
    import threading
    import numpy as np
    import soundfile as sf
    from africa_tts import AfricaTTS
    from africa_tts.frontend import to_ipa
    from frankenstein2.tts.africa_langs import lang3
    out = Path(a.out)
    rows = json.loads((out / "texts.json").read_text())
    tts = AfricaTTS.load(name=a.model, device="cuda", download=False)
    sr = int(tts.sample_rate)
    states = {}
    for r in rows:
        code = lang3(r["lang"])
        for vname in ("default", Path(a.voice).stem):
            key = (code, vname)
            if key not in states:
                states[key] = tts.engine._state(str(tts.default_voice(code)) if vname == "default" else a.voice)
            pcm = np.concatenate([x.detach().float().cpu().numpy().reshape(-1) for x in
                                  tts.engine.model.generate_audio_stream(states[key], to_ipa(r["text"], code,
                                                                                            codeswitch=True),
                                                                         stop=threading.Event())])
            f = out / "wav" / r["lang"] / f"{r['i']}.{vname}.wav"
            f.parent.mkdir(parents=True, exist_ok=True)
            sf.write(f, pcm.astype(np.float32), sr)
    print("TTS_DONE", len(rows), flush=True)


def asr_main(a) -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from frankenstein2.lab.asr_bench import cer, wer
    from frankenstein2.omni.torch_asr import OmniTorchASR
    out = Path(a.out)
    rows = json.loads((out / "texts.json").read_text())
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision=a.omni_precision)
    voice = Path(a.voice).stem

    def hear(path):
        x, sr = sf.read(path, dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        g = gcd(16000, sr)
        return asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()

    res = []
    for r in rows:
        srcs = ([("real", r["real"])] if r["real"] else []) + \
               [(v, out / "wav" / r["lang"] / f"{r['i']}.{v}.wav") for v in ("default", voice)]
        for src, path in srcs:
            if not Path(path).exists():
                continue
            h = hear(path)
            res.append({"lang": r["lang"], "i": r["i"], "source": src, "ref": r["text"], "hyp": h,
                        "wer": wer(r["text"], h), "cer": cer(r["text"], h)})
    asr.close()
    summ = gap_rows(res)
    (out / "report.json").write_text(json.dumps({"summary": summ, "rows": res}, ensure_ascii=False, indent=1))
    md = table(summ, ["default", voice])
    (out / "report.md").write_text(md)
    print(md, flush=True)
    for lang, s in summ.items():
        if "real" in s:
            print("GAP", lang, "default", round(s["default"]["wer"] - s["real"]["wer"], 3),
                  voice, round(s[voice]["wer"] - s["real"]["wer"], 3), flush=True)


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["texts", "tts", "asr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=LANGS)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cache", default="", help="asr_bench.py's --cache (FLEURS)")
    ap.add_argument("--model", default="AfriSpeech/africa-tts")
    ap.add_argument("--voice", default="", help="the second voice (the e2e caller's voices/kin.wav)")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--omni-precision", default="bf16")
    a = ap.parse_args()
    {"texts": texts_main, "tts": tts_main, "asr": asr_main}[a.step](a)


if __name__ == "__main__":
    main()
