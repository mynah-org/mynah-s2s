"""How TTS engines read numbers, dates, times, prices and codes, per language: the same sentences as written (digits,
as an LLM writes them) and as the engine's normaliser speaks them, transcribed by the same ASR.

    texts (engine Python) : per language a natural sentence and ten short items in the locale's own formats (date,
                            time, grouped number, decimal with a unit, local price, percentage, phone, year, code, a
                            large number) -> <out>/texts.json  {i, lang, kind, raw, ours}; ``ours`` =
                            hybrid.text.normalize (the reference of what should be heard)
    omni  (OmniVoice env) : k2-fsa OmniVoice (zero-shot, 600+ languages; weights CC-BY-NC, lab only) on ``raw``
                            (as is), on ``raw`` with its own normalize_text, and on ``ours``
                            -> <out>/wav/<lang>/<i>.omni_{raw,tn,ours}.wav
    say   (engine Python) : a running server's talker (demo.say, no normaliser on that path) on ``raw`` and on
                            ``ours`` -> <out>/wav/<lang>/<i>.<tag>_{raw,ours}.wav
    asr   (engine Python) : Omni CTC on every wav; the hypothesis is normalised too (digits an ASR writes become
                            words), then WER / CER against ``ours`` -> <out>/report.json, <out>/report.md

Read the numbers as a comparison between systems on the same sentences: small samples, one voice per system, greedy
CTC. A system that reads the raw text as well as ``ours`` handles the format itself; ``raw`` far worse than ``ours``
means the engine needs the normaliser in front of it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NATURAL = {
    "it": "Il suo ordine AB-1234 costa 49,90 € e arriva il 22/11/2026 alle 10:30.",
    "en": "Your order AB-1234 costs $49.90 and arrives on 11/22/2026 at 10:30 am.",
    "de": "Ihre Bestellung AB-1234 kostet 49,90 € und kommt am 22. November um 14:30 Uhr.",
    "ru": "Заказ стоит 1 500 ₽, доставка 2,5 км, 22 ноября в 19:00.",
    "sw": "Agizo lako ni KSh 1,500 na litafika tarehe 22/11/2026 saa 10:30.",
    "ha": "Odar ku ta ₦2,500 za ta iso ranar 22/11/2026 da 14:00.",
    "yo": "Ọjà rẹ jẹ́ ₦3,000, yóò dé ní 22/11 ní 10:00.",
    "zu": "I-oda yakho ingu-R150 futhi izofika ngo-16:45.",
    "am": "ትዕዛዝዎ 250 ብር ነው፤ በ22/11/2026 በ10:30 ይደርሳል።",
    "rw": "Ibyo watumije ni RWF 5,000 bizagera 22/11/2026 saa 15:00.",
    "fr": "Votre commande AB-1234 coûte 49,90 € et arrive le 22/11/2026 à 10h30.",
    "es": "Su pedido AB-1234 cuesta 49,90 € y llega el 22/11/2026 a las 10:30.",
    "lg": "Oda yo ya USh 50,000 era ejja kutuuka ku 22/11 ku ssaawa 10:00.",
    "xh": "I-odolo yakho yi-R250, iya kufika nge-11:30.",
    "ig": "Ihe ị zụrụ bụ ₦4,500, ọ ga-abịa na 22/11 n'elekere 9:00.",
    "sn": "Odha yako ndeye $20, ichasvika 22/11 na 12:30.",
    "pt": "A sua encomenda AB-1234 custa 49,90 € e chega a 22/11/2026 às 10:30.",
    "nl": "Uw bestelling AB-1234 kost € 49,90 en komt op 22/11/2026 om 10:30.",
    "ko": "주문하신 AB-1234는 49,900원이고 2026년 11월 22일 10:30에 도착합니다.",
    "tr": "AB-1234 numaralı siparişiniz 49,90 TL ve 22.11.2026 saat 10:30'da gelecek.",
    "ja": "ご注文AB-1234は4,990円で、2026年11月22日10:30に届きます。",
    "cs": "Vaše objednávka AB-1234 stojí 499 Kč a dorazí 22. 11. 2026 v 10:30.",
    "hi": "आपका ऑर्डर AB-1234 ₹499 का है और 22/11/2026 को 10:30 बजे पहुँचेगा।",
    "pl": "Twoje zamówienie AB-1234 kosztuje 49,90 zł i dotrze 22.11.2026 o 10:30.",
    "et": "Teie tellimus AB-1234 maksab 49,90 € ja saabub 22.11.2026 kell 10:30.",
}
PRICE = {"it": "49,90 €", "fr": "49,90 €", "es": "49,90 €", "de": "49,90 €", "en": "$49.90", "ru": "1 500 ₽",
         "sw": "KSh 1,500", "lg": "USh 50,000", "ha": "₦2,500", "yo": "₦2,500", "ig": "₦2,500", "zu": "R150",
         "xh": "R150", "am": "250 ብር", "rw": "RWF 5,000", "sn": "$20", "pt": "49,90 €", "nl": "€ 49,90",
         "ko": "49,900원", "tr": "49,90 TL", "ja": "4,990円", "cs": "499 Kč", "hi": "₹499", "pl": "49,90 zł",
         "et": "49,90 €"}
COMMA_DECIMAL = {"it", "fr", "es", "de", "ru", "rw", "pt", "nl", "pl", "cs", "tr", "et"}


def items(lang: str) -> list:
    """(kind, raw text) in the locale's formats (pure)."""
    g, d = (".", ",") if lang in COMMA_DECIMAL else (",", ".")
    if lang in ("ru", "fr", "pl", "cs", "et"):
        g = " "
    date = "11/22/2026" if lang == "en" else "22/11/2026"
    return [("natural", NATURAL[lang]), ("date", date), ("time", "10:30"),
            ("grouped", f"1{g}526{g}122"), ("decimal", f"3{d}5 kg"), ("price", PRICE[lang]), ("percent", "15%"),
            ("phone", "+254 712 345 678"), ("year", "1999"), ("code", "AB-1234"), ("large", f"2{g}500{g}000")]


def texts_main(a) -> None:
    from hybrid.text.normalize import normalize
    rows = []
    for lang in a.langs.split(","):
        for k, (kind, raw) in enumerate(items(lang)):
            rows.append({"i": f"{lang}{k:02d}", "lang": lang, "kind": kind, "raw": raw, "ours": normalize(raw, lang)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "texts.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print("TEXTS", len(rows), flush=True)


def omni_main(a) -> None:  # pragma: no cover - model run (OmniVoice's own env)
    import inspect
    import time
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    out = Path(a.out)
    rows = json.loads((out / "texts.json").read_text())
    model = OmniVoice.from_pretrained(a.omnivoice, device_map="cuda:0", dtype=torch.float16)
    sig = inspect.signature(model.generate)
    print("OMNIVOICE_GENERATE", sig, flush=True)
    kw_lang = "language" if "language" in sig.parameters else ("lang" if "lang" in sig.parameters else None)
    t0, n = time.time(), 0
    for r in rows:
        for variant in a.variants.split(","):
            text = r["ours"] if variant == "ours" else r["raw"]
            kw = {"text": text}
            if kw_lang:
                kw[kw_lang] = r["lang"]
            if variant == "tn":
                if "normalize_text" not in sig.parameters:
                    continue
                kw["normalize_text"] = True
            f = out / "wav" / r["lang"] / f"{r['i']}.omni_{variant}.wav"
            f.parent.mkdir(parents=True, exist_ok=True)
            try:
                audio = model.generate(**kw)
                x = audio[0]
                x = x.detach().float().cpu().numpy() if hasattr(x, "detach") else x
                sf.write(f, x.reshape(-1), 24000)
                n += 1
            except Exception as e:  # noqa: BLE001
                print("OMNI_ERROR", r["i"], variant, f"{type(e).__name__}: {str(e)[:200]}", flush=True)
    print("OMNI_DONE", n, "wavs", round(time.time() - t0, 1), "s", flush=True)


def say_main(a) -> None:  # pragma: no cover - needs a running server
    import asyncio
    import base64
    import numpy as np
    import soundfile as sf
    import websockets
    out = Path(a.out)
    rows = [r for r in json.loads((out / "texts.json").read_text()) if r["lang"] in a.langs.split(",")]
    by_lang: dict = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)

    async def one(lang, items_):
        async with websockets.connect(a.url, max_size=2 ** 24) as ws:
            start = {"type": "session.start", "language": lang, "input_rate": 16000}
            if a.caller_voice:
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
                        print("SAY_EVENT", lang, d.get("type"), str(d.get("error", ""))[:160], flush=True)

            async def pump():
                z = bytes(2560)
                while True:
                    await ws.send(z)
                    await asyncio.sleep(0.08)

            rd, pm = asyncio.create_task(reader()), asyncio.create_task(pump())
            await asyncio.sleep(1.0)
            for r in items_:
                for variant in ("raw", "ours"):
                    key = f"{r['i']}.{variant}"
                    await ws.send(json.dumps({"type": "demo.say", "id": key, "text": r[variant]}))
                    t_end = asyncio.get_event_loop().time() + 60
                    while key not in done and asyncio.get_event_loop().time() < t_end:
                        await asyncio.sleep(0.05)
                    pcm = np.concatenate(got.get(key) or [np.zeros(1, "<i2")]).astype(np.float32) / 32768
                    f = out / "wav" / lang / f"{r['i']}.{a.tag}_{variant}.wav"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(f, pcm, 24000)
            await ws.send(json.dumps({"type": "session.end"}))
            pm.cancel()
            try:
                await asyncio.wait_for(rd, 10)
            except asyncio.TimeoutError:
                rd.cancel()
        print("SAID", a.tag, lang, len(items_), flush=True)

    for lang, items_ in by_lang.items():
        asyncio.run(one(lang, items_))


def summary(rows: list) -> dict:
    """{lang: {system: {wer, cer, n, exact}}} (pure; exact = items with CER <= 0.1)."""
    out: dict = {}
    for r in rows:
        g = out.setdefault(r["lang"], {}).setdefault(r["system"], {"wer": 0.0, "cer": 0.0, "n": 0, "exact": 0})
        g["wer"] += r["wer"]; g["cer"] += r["cer"]; g["n"] += 1; g["exact"] += int(r["cer"] <= 0.1)
    for lang in out.values():
        for g in lang.values():
            g["wer"], g["cer"] = round(g["wer"] / g["n"], 3), round(g["cer"] / g["n"], 3)
    return out


def table(summ: dict) -> str:
    systems = sorted({s for v in summ.values() for s in v})
    lines = ["| lang | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    for lang, v in summ.items():
        cells = [f"{v[s]['wer']:.2f} ({v[s]['exact']}/{v[s]['n']})" if s in v else "-" for s in systems]
        lines.append(f"| {lang} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\nWER against the spoken reference (items with CER <= 0.1 / items).\n"


def asr_main(a) -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from hybrid.asr.omni.torch_asr import OmniTorchASR
    from hybrid.lab.asr_bench import cer, wer
    from hybrid.text.normalize import LANGS, normalize
    out = Path(a.out)
    rows = {r["i"]: r for r in json.loads((out / "texts.json").read_text())}
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision=a.omni_precision)

    def hear(path):
        x, sr = sf.read(path, dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        if len(x) < sr // 10:
            return ""
        g = gcd(16000, sr)
        return asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()

    res = []
    for f in sorted((out / "wav").glob("*/*.wav")):
        i, system = f.stem.split(".", 1)
        r = rows.get(i)
        if r is None:
            continue
        h = hear(f)
        hn = normalize(h, r["lang"]) if r["lang"] in LANGS else h
        res.append({"lang": r["lang"], "i": i, "kind": r["kind"], "system": system, "ref": r["ours"], "raw": r["raw"],
                    "hyp": h, "wer": wer(r["ours"], hn), "cer": cer(r["ours"], hn)})
    asr.close()
    summ = summary(res)
    (out / "report.json").write_text(json.dumps({"summary": summ, "rows": res}, ensure_ascii=False, indent=1))
    md = table(summ)
    (out / "report.md").write_text(md)
    print(md, flush=True)
    kinds: dict = {}
    for r in res:
        k = kinds.setdefault((r["system"], r["kind"]), [0, 0])
        k[0] += int(r["cer"] <= 0.1); k[1] += 1
    for (s, kind), (ok, n) in sorted(kinds.items()):
        print("KIND", s, kind, f"{ok}/{n}", flush=True)


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["texts", "omni", "say", "asr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="it,en,de,ru,sw,ha,yo,zu,am,rw")
    ap.add_argument("--url", default="")
    ap.add_argument("--tag", default="server")
    ap.add_argument("--caller-voice", default="")
    ap.add_argument("--omnivoice", default="k2-fsa/OmniVoice")
    ap.add_argument("--variants", default="raw,tn,ours")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--omni-precision", default="bf16")
    a = ap.parse_args()
    {"texts": texts_main, "omni": omni_main, "say": say_main, "asr": asr_main}[a.step](a)


if __name__ == "__main__":
    main()
