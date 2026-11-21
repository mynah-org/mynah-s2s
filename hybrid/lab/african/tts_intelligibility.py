"""How intelligible AfricaTTS is per language: the same sentences as real speech and as AfricaTTS speech, both
transcribed by Omni CTC. The WER on the real recordings is the ASR's own difficulty; the gap between the synthetic
and the real WER is what the talker loses (a voice that is hard to understand, a G2P that misreads the spelling).

    texts (engine Python)     : FLEURS test sentences per language (first N, cached by asr_bench.py's --cache) with
                                their real audio; Kinyarwanda, which FLEURS lacks, takes the translated sentences of
                                hybrid/lab/african/data/africa_texts_v6.json (no real audio) -> <out>/texts.json
    tts   (AfricaTTS's Python): every sentence in the language's default voice and in a fixed second voice (the e2e
                                caller's) -> <out>/wav/<lang>/<i>.<voice>.wav
    say   (engine Python)     : the same, but spoken by a running Frankenstein server's own talker (demo.say: the
                                session's caller voice), so any engine is measured the same way, e.g. Pocket TTS with
                                its per-language delta packages on v2 -> <out>/wav/<lang>/<i>.server.wav
    asr   (engine Python)     : Omni on the real and the synthetic audio -> <out>/report.json, <out>/report.md

Read the numbers as a comparison between languages and between real and synthetic speech of the same sentences: small
samples, greedy CTC, punctuation and case ignored (asr_bench.norm). The audio is AfricaTTS output (lab only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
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
    from hybrid.lab.asr_bench import FLEURS, fleurs_clips
    from hybrid.lab.african.sft_data import load_texts_v6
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
    from hybrid.tts.africatts.langs import lang3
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


def say_main(a) -> None:  # pragma: no cover - needs a running server
    import asyncio
    import base64
    import numpy as np
    import soundfile as sf
    import websockets
    out = Path(a.out)
    rows = json.loads((out / "texts.json").read_text())
    by_lang: dict = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)

    async def one(lang, items):
        async with websockets.connect(a.url, max_size=2 ** 24) as ws:
            start = {"type": "session.start", "language": lang, "input_rate": 16000}
            if a.caller_voice:                    # e.g. "lang-default": the talker's own voice for the language
                start["caller_voice"] = a.caller_voice
            await ws.send(json.dumps(start))
            got: dict = {}
            done: set = set()

            async def reader():
                async for m in ws:
                    if isinstance(m, bytes):
                        continue
                    d = json.loads(m)
                    if d.get("type") == "demo.audio":
                        got.setdefault(d["id"], []).append(np.frombuffer(base64.b64decode(d["pcm"]), "<i2"))
                    elif d.get("type") == "demo.done":
                        done.add(d["id"])
                    elif d.get("type") in ("error", "session.closed"):
                        print("SAY_EVENT", lang, d.get("type"), str(d.get("error", ""))[:120], flush=True)

            async def pump():                     # the engine steps on input audio: send silence meanwhile
                z = bytes(2560)
                while True:
                    await ws.send(z)
                    await asyncio.sleep(0.08)

            rd, pm = asyncio.create_task(reader()), asyncio.create_task(pump())
            await asyncio.sleep(1.0)
            for r in items:
                await ws.send(json.dumps({"type": "demo.say", "id": r["i"], "text": r["text"]}))
                t_end = asyncio.get_event_loop().time() + 60
                while r["i"] not in done and asyncio.get_event_loop().time() < t_end:
                    await asyncio.sleep(0.05)
                pcm = np.concatenate(got.get(r["i"]) or [np.zeros(1, "<i2")]).astype(np.float32) / 32768
                f = out / "wav" / lang / f"{r['i']}.server.wav"
                f.parent.mkdir(parents=True, exist_ok=True)
                sf.write(f, pcm, 24000)
            await ws.send(json.dumps({"type": "session.end"}))
            pm.cancel()
            try:
                await asyncio.wait_for(rd, 10)
            except asyncio.TimeoutError:
                rd.cancel()
        print("SAID", lang, len(items), flush=True)

    for lang, items in by_lang.items():
        asyncio.run(one(lang, items))


def asr_main(a) -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from hybrid.lab.asr_bench import cer, wer
    from hybrid.asr.omni.torch_asr import OmniTorchASR
    out = Path(a.out)
    rows = json.loads((out / "texts.json").read_text())
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision=a.omni_precision)
    voice = Path(a.voice).stem if a.voice else "kin"

    def hear(path):
        x, sr = sf.read(path, dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        g = gcd(16000, sr)
        return asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()

    res = []
    for r in rows:
        srcs = ([("real", r["real"])] if r["real"] else []) + \
               [(v, out / "wav" / r["lang"] / f"{r['i']}.{v}.wav") for v in ("default", voice, "server")]
        for src, path in srcs:
            if not Path(path).exists():
                continue
            h = hear(path)
            res.append({"lang": r["lang"], "i": r["i"], "source": src, "ref": r["text"], "hyp": h,
                        "wer": wer(r["text"], h), "cer": cer(r["text"], h)})
    asr.close()
    summ = gap_rows(res)
    (out / "report.json").write_text(json.dumps({"summary": summ, "rows": res}, ensure_ascii=False, indent=1))
    md = table(summ, [v for v in ("default", voice, "server") if any(v in x for x in summ.values())])
    (out / "report.md").write_text(md)
    print(md, flush=True)
    for lang, s in summ.items():
        if "real" in s:
            print("GAP", lang, *[f"{v} {round(s[v]['wer'] - s['real']['wer'], 3)}" for v in s if v != "real"], flush=True)


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["texts", "tts", "say", "asr"])
    ap.add_argument("--url", default="", help="say: a running server's session URL (ws://HOST:PORT/v1/session)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=LANGS)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--cache", default="", help="asr_bench.py's --cache (FLEURS)")
    ap.add_argument("--model", default="AfriSpeech/africa-tts")
    ap.add_argument("--voice", default="", help="the second voice (the e2e caller's voices/kin.wav)")
    ap.add_argument("--caller-voice", default="", help="say: the session's caller voice (default: the server's; a name "
                                                       "that is no file, e.g. lang-default, = the talker's voice for the language)")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--omni-precision", default="bf16")
    a = ap.parse_args()
    {"texts": texts_main, "tts": tts_main, "say": say_main, "asr": asr_main}[a.step](a)


if __name__ == "__main__":
    main()
