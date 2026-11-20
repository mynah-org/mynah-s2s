"""The caller's sentences as the served LLM really reads them: spoken by AfricaTTS, transcribed by Omni CTC.

The tool LoRA was trained on clean translated text (capitals, punctuation), but in a session the LLM gets Omni's
transcript of the caller: lower case, no punctuation, some words misheard. A LoRA that only saw clean text answered
the greeting and skipped the tool on "muraho mufite ..." although "Muraho, mufite ...?" was a training sentence.
This makes ASR variants of every user-side master key (africa_text_master.py) for africa_sft_data.cases_v7():

    tts  (AfricaTTS's Python)  : texts.json -> <out>/wav/<lang>/<key>.<voice>.wav + <out>/tts.json
    asr  (the engine's Python) : <out>/tts.json -> <out>/asr.json  {lang: {key: [hypothesis per voice]}}

Only keys without protected tokens (names, postcodes, product names, numbers) get variants: a misheard name with
the true name as the tool argument would teach the model to invent arguments. GPU (model runs), lab only: the audio
is AfricaTTS output (CC-BY-NC-4.0 weights) and is never published.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

USER_PREFIXES = ("catalog.q.", "delivery.q.", "bye.q.", "hello.q.", "esc.q.", "out.q.", "yes.q.", "order.q.",
                 "return.q.")


def user_keys(texts_lang: dict) -> list:
    """The user-side keys of one language whose master has no protected token (pure Python)."""
    from frankenstein2.lab import africa_text_master as M
    return [k for k in texts_lang if k.startswith(USER_PREFIXES) and k in M.MASTER and not M.protected(M.MASTER[k])]


def tts_main(a) -> None:  # pragma: no cover - model run
    import threading
    import numpy as np
    import soundfile as sf
    from africa_tts import AfricaTTS
    from africa_tts.frontend import to_ipa
    from frankenstein2.lab.africa_sft_data import load_texts_v6
    from frankenstein2.tts.africa_langs import lang3
    texts = load_texts_v6(a.texts or None)
    tts = AfricaTTS.load(name=a.model, device="cuda", download=False)
    sr = int(tts.sample_rate)
    voices = [v for v in a.voices.split(",") if v]
    out = Path(a.out); man = {}
    for lang in [x for x in a.langs.split(",") if x]:
        code = lang3(lang); man[lang] = {}
        for vi, vname in enumerate(voices):
            v = str(tts.default_voice(code)) if vname == "default" else str(Path(a.voice_dir) / f"{vname}.wav")
            state = tts.engine._state(v)
            for key in user_keys(texts[lang]):
                ipa = to_ipa(texts[lang][key], code, codeswitch=True)
                pcm = np.concatenate([x.detach().float().cpu().numpy().reshape(-1)
                                      for x in tts.engine.model.generate_audio_stream(state, ipa, stop=threading.Event())])
                f = out / "wav" / lang / f"{key}.{vi}.wav"
                f.parent.mkdir(parents=True, exist_ok=True)
                sf.write(f, np.clip(pcm, -1, 1), sr)
                man[lang].setdefault(key, []).append(str(f.relative_to(out)))
        print("TTS", lang, len(man[lang]), flush=True)
    (out / "tts.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))


def asr_main(a) -> None:  # pragma: no cover - model run
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from frankenstein2.omni.torch_asr import OmniTorchASR
    out = Path(a.out)
    man = json.loads((out / "tts.json").read_text())
    asr = OmniTorchASR(a.omni, a.omni_tokens, device="cuda", precision=a.omni_precision)
    res = {}
    for lang, keys in man.items():
        res[lang] = {}
        for key, files in keys.items():
            hyps = []
            for f in files:
                x, sr = sf.read(out / f, dtype="float32")
                x = x if x.ndim == 1 else x[:, 0]
                g = gcd(16000, sr)
                hyps.append(asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip())
            res[lang][key] = hyps
        print("ASR", lang, len(res[lang]), "e.g.", next(iter(res[lang].values()), [""])[0][:80], flush=True)
    asr.close()
    (out / "asr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["tts", "asr"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--texts", default="", help="default: frankenstein2/lab/data/africa_texts_v6.json")
    ap.add_argument("--langs", default="sw,sn,lg,zu,xh,ha,ig,yo,rw,am")
    ap.add_argument("--model", default="AfriSpeech/africa-tts")
    ap.add_argument("--voices", default="default,kin", help="'default' (the language's own) and/or voice file stems")
    ap.add_argument("--voice-dir", default="")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--omni-precision", default="bf16")
    a = ap.parse_args()
    (tts_main if a.step == "tts" else asr_main)(a)


if __name__ == "__main__":
    main()
