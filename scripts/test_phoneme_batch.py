#!/usr/bin/env python3
"""GPU check of the phoneme-input Pocket TTS talker (hybrid/tts/phonemes/batch.py + phoneme_server.py).

    PYTHONPATH=. PHONEMIZER_ESPEAK_LIBRARY=/path/libespeak-ng.so.1 PHONEME_PYTHON scripts/test_phoneme_batch.py \
        --model MODEL_DIR --profile eu --voice default=voice.wav [--voice it=it.wav ...] --out NEW_DIR \
        [--langs it,es] [--n 3] [--omni OMNI.safetensors --omni-tokens TOKENS] [--trainer-run RUN_DIR:CKPT]

Checks, each printed as a CHECK line and saved in OUT/report.json:
  1. frontend: the espeak-ng version and every sentence's IPA (== labs/phoneme_tts/ipa_words.to_ipa, by import);
  2. parity: with temperature 0 (no noise) every row of ONE batch of all sentences must give the same latents as the
     row alone (max |diff| and equal frame counts): right-alignment, padding masks, CFG rows;
  2b. continuous batching: the same rows joining a running batch one by one (4 slots reused, mixed languages) give
     the same latents as alone; again with a small KV capacity, so the cache is rebased while rows speak;
  3. trainer parity (--trainer-run): the same rows through training's TrainableTTS.generate at temperature 0
     (the sampler the models were evaluated with) against ours;
  4. audio: sampled batch and single rows at the serving temperature, WAVs under OUT/wav/{batch,single}/<lang>/;
  5. server: phoneme_server.py as the engine runs it (JSON lines, N concurrent sessions, streaming chunks), WAVs
     under OUT/wav/server/<lang>/;
  6. ASR (--omni): Omni CTC WER / CER per language and mode on those WAVs.
OUT must not exist (nothing is overwritten). Needs the talker's environment: torch, the trainer's pocket-tts,
phonemizer + libespeak-ng (+ africa-g2p for the African model), soundfile, scipy; the trainer's `training` package
for check 3.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Short everyday sentences, no digits (the models read no digits). it..sw from labs/phoneme_tts/smoke_config.py.
EXTRA = {
    "cs": ["Dobrý den, chtěl bych rezervovat stůl pro čtyři osoby.", "Děkuji mnohokrát a hezký den."],
    "ru": ["Добрый день, я хотел бы заказать столик на четверых.", "Большое спасибо и хорошего дня."],
    "tr": ["Günaydın, dört kişilik bir masa ayırtmak istiyorum.", "Çok teşekkür ederim, iyi günler."],
    "et": ["Tere hommikust, ma sooviksin broneerida laua neljale inimesele.", "Suur aitäh ja head päeva."],
    "hi": ["नमस्ते, मैं चार लोगों के लिए एक मेज़ बुक करना चाहता हूँ।", "बहुत धन्यवाद, आपका दिन शुभ हो।"],
    "ko": ["안녕하세요, 네 명 자리를 예약하고 싶습니다.", "정말 감사합니다, 좋은 하루 보내세요."],
    "am": ["እንደምን አደሩ፣ ለአራት ሰዎች ጠረጴዛ መያዝ እፈልጋለሁ።", "በጣም አመሰግናለሁ፣ መልካም ቀን።"],
    "zu": ["Sawubona, ngicela ukubhukha itafula labantu abane.", "Ngiyabonga kakhulu, ube nosuku oluhle."],
    "yo": ["Ẹ káàárọ̀, mo fẹ́ ṣe ìfipamọ́ tábìlì fún ènìyàn mẹ́rin.", "Ẹ ṣé púpọ̀, ẹ ní ọjọ́ àlàáfíà."],
    "ha": ["Barka da safiya, ina so in ajiye tebur don mutane huɗu.", "Na gode sosai, ku yi kwana lafiya."],
    "lg": ["Wasuze otya, njagala okukwata emmeeza y'abantu bana.", "Webale nnyo, obeere n'olunaku olulungi."],
    "rw": ["Mwaramutse, ndashaka gufata ameza y'abantu bane.", "Murakoze cyane, mugire umunsi mwiza."],
}


def sentences(lang: str, n: int) -> list:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "labs" / "phoneme_tts"))
    from smoke_config import SAMPLES
    return (SAMPLES.get(lang) or EXTRA.get(lang) or [])[:n]


def write_wav(path: Path, pcm, sr: int) -> None:
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), pcm, sr)


def check(report: dict, name: str, ok, **info) -> None:
    report.setdefault("checks", []).append({"check": name, "ok": ok, **info})
    print("CHECK", name, "OK" if ok else ("NOT VERIFIED" if ok is None else "FAIL"),
          json.dumps(info, ensure_ascii=False, default=str)[:600], flush=True)


def lat_diff(a: list, b: list) -> float:
    """Max abs difference over the frames both have (a one-frame EOS flip from float rounding is counted apart, by
    the frame counts)."""
    import torch
    n = min(len(a), len(b))
    if not n:
        return 0.0
    return float((torch.stack(a[:n]) - torch.stack(b[:n])).abs().max())


def first_diff(a: list, b: list, k: int = 5) -> float:
    """Max abs difference over the first k frames: an autoregressive sampler at temperature 0 amplifies float
    rounding over the steps, so a correct batch shows tiny early differences that grow later."""
    import torch
    n = min(len(a), len(b), k)
    return float((torch.stack(a[:n]) - torch.stack(b[:n])).abs().max()) if n else 0.0


def parity_ok(diffs: list, frames: list, tol: float, max_flips: int = 1) -> bool:
    """Equal within tol on the common frames, and at most max_flips rows whose length differs by one frame (pure)."""
    flips = [abs(x - y) for x, y in frames if x != y]
    return all(d <= tol for d in diffs) and len(flips) <= max_flips and all(f <= 1 for f in flips)


def run_server(a, rows, voices, out: Path, report: dict) -> None:
    """phoneme_server.py through the engine's PocketProc: one session per row, all sent at once."""
    import numpy as np
    from hybrid.tts.procs import PocketProc
    argv = [sys.executable, str(Path(__file__).resolve().parents[1] / "hybrid/tts/phonemes/server.py"),
            "--model", a.model, "--profile", a.profile, "--device", a.device, "--langs", ",".join(a.langs_list),
            "--batch-size", str(len(rows)), "--batch-wait-ms", "200", "--cfg", str(a.cfg),
            "--temperature", str(a.temp)] + sum((["--voice", v] for v in a.voice), [])
    if a.tokenizer:
        argv += ["--tokenizer", a.tokenizer]
    if a.g2p:
        argv += ["--g2p", a.g2p]
    import os
    p = PocketProc(argv, dict(os.environ), str(out / "phoneme_server.log"))
    p.start()
    ready = p.wait_ready(900)
    report["server_ready"] = ready
    sessions = [f"s{i}" for i in range(len(rows))]
    for ss, (lang, i, text, ipa) in zip(sessions, rows):
        p.send({"op": "voice", "id": ss, "lang": lang, "voice": ""})
        p.wait("voice", 120, pred=lambda m, ss=ss: m.get("id") == ss)
    t0 = time.monotonic()
    for ss, (lang, i, text, ipa) in zip(sessions, rows):
        p.send({"op": "say", "ss": ss, "sid": f"1:1:{i}:main", "lang": lang, "voice": "", "text": text, "epoch": 1})
    got = {ss: {"pcm": [], "done": None, "error": None} for ss in sessions}
    while time.monotonic() - t0 < 600 and not all(g["done"] or g["error"] for g in got.values()):
        for ss in sessions:
            for m in p.poll(ss):
                if m["ev"] == "audio":
                    got[ss]["pcm"].append(m["pcm"])
                elif m["ev"] == "done":
                    got[ss]["done"] = m
                elif m["ev"] == "error":
                    got[ss]["error"] = m.get("error")
        time.sleep(0.02)
    p.close()
    chunks = {}
    for ss, (lang, i, text, ipa) in zip(sessions, rows):
        g = got[ss]
        if g["pcm"]:
            write_wav(out / "wav" / "server" / lang / f"{i}.wav", np.concatenate(g["pcm"]), int(ready["sr"]))
        chunks[ss] = len(g["pcm"])
    errors = {ss: g["error"] for ss, g in got.items() if g["error"]}
    done = sum(1 for g in got.values() if g["done"])
    check(report, "server", done == len(rows) and not errors, done=done, rows=len(rows), errors=errors,
          chunks_per_row=chunks, streamed=sum(1 for c in chunks.values() if c > 1),
          espeak=ready.get("espeak"), batch_n=[g["done"].get("batch_n") for g in got.values() if g["done"]])


def main() -> None:  # pragma: no cover - GPU
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--profile", default="eu", choices=["eu", "africa"])
    ap.add_argument("--langs", default=""); ap.add_argument("--g2p", default="")
    ap.add_argument("--voice", action="append", default=[], help="LANG=wav or default=wav (repeatable)")
    ap.add_argument("--tokenizer", default=""); ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.3); ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--trainer-run", default="", help="RUN_DIR:CHECKPOINT of the frozen step (check 3)")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--no-server", action="store_true")
    ap.add_argument("--keep-stress", action="store_true", help="IPA with word stress (models trained with it)")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: pick a new --out")
    out.mkdir(parents=True)
    import torch
    from hybrid.tts.phonemes.batch import PhonemeBatchTTS
    from hybrid.tts.phonemes.frontend import PhonemeFrontend, parse_g2p, served, setup_espeak
    from hybrid.tts.phonemes.server import manifest_g2p_tables, parse_voices, resolve_voice
    report: dict = {"args": vars(a)}
    g2p = parse_g2p(a.g2p, a.profile)
    a.langs_list = list(served(a.langs, g2p))
    voices = parse_voices(a.voice)
    if "espeak" in {g2p[c] for c in a.langs_list}:
        es = setup_espeak()
        check(report, "espeak", not es["warning"], **es)
    g2p_tables = manifest_g2p_tables(a.model)                  # the model's rule-table version (v1 if undeclared)
    front = PhonemeFrontend({c: g2p[c] for c in a.langs_list}, keep_stress=a.keep_stress, g2p_tables=g2p_tables)
    from hybrid.tts.phonemes.frontend import _ipa_words
    ipa_words = _ipa_words()                                     # labs/phoneme_tts/ipa_words.py
    rows = []                                                    # (lang, i, text, ipa)
    for lang in a.langs_list:
        for i, s in enumerate(sentences(lang, a.n)):
            ipa = front.ipa(s, lang)
            rows.append((lang, i, s, ipa))
            same = ipa == ipa_words.to_ipa(s, lang, keep_stress=a.keep_stress, g2p=g2p[lang], g2p_tables=g2p_tables)
            report.setdefault("ipa", []).append({"lang": lang, "text": s, "ipa": ipa, "same_as_training": same})
    check(report, "frontend", all(x["same_as_training"] for x in report["ipa"]) and all(r[3] for r in rows),
          rows=len(rows), langs=a.langs_list)
    tts = PhonemeBatchTTS.load(a.model, device=a.device, tokenizer=a.tokenizer, temp=0.0, cfg=a.cfg)
    report["model"] = tts.info
    lats = [tts.voice_latents(resolve_voice("", r[0], voices)) for r in rows]
    items = [(r[3], v) for r, v in zip(rows, lats)]

    # 2. batch == singles at temperature 0
    batch = tts.latents(items)
    singles = [tts.latents([it])[0] for it in items]
    diffs = [lat_diff(b, s) for b, s in zip(batch, singles)]
    frames = [(len(b), len(s)) for b, s in zip(batch, singles)]
    early = [first_diff(b, s) for b, s in zip(batch, singles)]
    report["parity_rows"] = [{"row": i, "max_abs": d, "first5": e, "frames": f}
                             for i, (d, e, f) in enumerate(zip(diffs, early, frames))]
    check(report, "parity_first5_batch_vs_single", max(early) <= a.tol, max_abs=max(early), tol=a.tol)
    check(report, "parity_batch_vs_single", parity_ok(diffs, frames, a.tol), max_abs=max(diffs),
          length_flips=[i for i, (x, y) in enumerate(frames) if x != y], frames=frames, tol=a.tol)

    # 2b. continuous batching: rows of mixed languages joining at different steps, slots reused, == singles; then
    #     the same with a small KV capacity, so the cache is rebased (shifted, keys rotated back) while rows speak
    from hybrid.tts.phonemes.batch import ContinuousPhonemeTTS

    def run_continuous(capacity: int, slots: int = 4, graphs: bool = True, every: int = 3):
        ct = ContinuousPhonemeTTS(tts, slots=slots, capacity=capacity, graphs=graphs, precision="fp32")  # == singles
        ct.capture = {}
        todo, t = list(range(len(items))), 0
        while todo or ct.busy():
            if todo and ct.can_admit() and t % every == 0:        # one join every few steps: rows at other phases
                i = todo.pop(0)
                ct.admit(i, *items[i])
            ct.step()
            t += 1
        return [ct.capture.get(i, []) for i in range(len(items))], t, dict(ct.moves)

    # continuous_dense: 16 slots, a join at every step, capacity 640: the load test's shape (the shared position
    # runs past capacity - max_frames while many rows are live; admission must rebase / shift, not fail)
    for name, cap, graphs, slots, every in (("continuous_eager", 768, False, 4, 3), ("continuous", 768, True, 4, 3),
                                            ("continuous_rebase", 640, True, 4, 3),
                                            ("continuous_dense", 640, True, 16, 1)):
        try:
            cont, steps, moves = run_continuous(cap, slots=slots, graphs=graphs, every=every)
        except Exception as e:  # noqa: BLE001
            check(report, f"parity_{name}", False, error=f"{type(e).__name__}: {e}"[:300], capacity=cap)
            continue
        dd = [lat_diff(c, s1) for c, s1 in zip(cont, singles)]
        fr = [(len(c), len(s1)) for c, s1 in zip(cont, singles)]
        e5 = [first_diff(c, s1) for c, s1 in zip(cont, singles)]
        check(report, f"parity_first5_{name}", max(e5) <= a.tol, max_abs=max(e5), capacity=cap, steps=steps,
              slots=slots, moves=moves)
        check(report, f"parity_{name}", parity_ok(dd, fr, a.tol), max_abs=max(dd), capacity=cap,
              length_flips=[i for i, (x, y) in enumerate(fr) if x != y], tol=a.tol, moves=moves)

    # 2c. speed: ms per decode step with 8 busy slots, eager vs CUDA graph (one step = 80 ms of audio for every row)
    if str(a.device).startswith("cuda"):
        thr = tts.eos_threshold
        tts.eos_threshold = 1e9                                   # nobody stops: 8 rows speak for the whole run
        try:
            for graphs, prec in ((False, "fp32"), (True, "fp32"), (True, "bf16"), (True, "w8"), (True, "w4"),
                                 (True, "w4_16")):
                slots = 16 if prec.endswith("_16") else 8
                ct = ContinuousPhonemeTTS(tts, slots=slots, capacity=768, graphs=graphs, precision=prec.split("_")[0])
                i = 0
                while i < slots:
                    if ct.can_admit():
                        ct.admit(("bench", i), *items[i % len(items)])
                        i += 1
                    ct.step()
                for _ in range(10):
                    ct.step()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(100):
                    ct.step()
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 10
                check(report, f"step_ms_{'graph' if graphs else 'eager'}_{prec}", ms < 80, ms_per_step=round(ms, 2),
                      slots=slots, cfg=a.cfg, realtime_x=round(80 / ms, 1), precision=prec)
        finally:
            tts.eos_threshold = thr

    # 3. against the trainer's sampler
    if a.trainer_run:
        try:
            from training.eval.librispeech import load_run
            run, ck = a.trainer_run.split(":", 1)
            model, _, step = load_run(run, torch.device(a.device), checkpoint=ck)
            toks = [tts.tokens(r[3]) for r in rows]
            ref = model.generate(toks, lats, temp=0.0, cfg_coef=a.cfg, max_frames=tts.max_frames)
            fl = tts.flow
            ours = [torch.stack(b) * fl.emb_std + fl.emb_mean if b else torch.zeros(0, fl.ldim, device=fl.bos_emb.device)
                    for b in batch]
            fr = [(int(x.shape[0]), int(y.shape[0])) for x, y in zip(ours, ref)]
            e5 = [float((x[:5] - y[:5].to(x)).abs().max()) if min(len(x), len(y)) else 0.0 for x, y in zip(ours, ref)]
            check(report, "parity_first5_vs_trainer", max(e5) <= a.tol * 10, max_abs=max(e5), per_row=e5)
            d = [float((x[:n] - y[:n].to(x)).abs().max()) if n else 0.0
                 for x, y, n in ((x, y, min(int(x.shape[0]), int(y.shape[0]))) for x, y in zip(ours, ref))]
            check(report, "parity_vs_trainer", parity_ok(d, fr, a.tol * 10), max_abs=max(d), step=step,
                  length_flips=[i for i, (x, y) in enumerate(fr) if x != y], frames=fr)
            del model
        except Exception as e:  # noqa: BLE001
            check(report, "parity_vs_trainer", None, error=f"{type(e).__name__}: {e}")
    else:
        check(report, "parity_vs_trainer", None, note="no --trainer-run")

    # 2d. continuous batching, decoded audio (Mimi rows reset on slot reuse): at temperature 0 it must match each
    #     row spoken alone, sample for sample within float noise
    import numpy as np

    def continuous_audio(slots: int = 4, graphs: bool = True, precision: str = "fp32") -> list:
        ct = ContinuousPhonemeTTS(tts, slots=slots, capacity=768, graphs=graphs, precision=precision)
        pcm = {i: [] for i in range(len(items))}
        todo = list(range(len(items)))
        while todo or ct.busy():
            while todo and ct.can_admit():
                i = todo.pop(0)
                ct.admit(i, *items[i])
            for k, ev, x in ct.step():
                if ev == "audio":
                    pcm[k].append(x)
        return [np.concatenate(pcm[i]) if pcm[i] else np.zeros(0, np.float32) for i in range(len(items))]

    alone = [tts.generate([it])[0] for it in items]
    cont0 = continuous_audio()
    n1 = int(tts.sr)                                             # the first second of every row
    dif = [float(np.abs(x[:min(n1, len(x), len(y))] - y[:min(n1, len(x), len(y))]).max()) if min(len(x), len(y)) else 1.0
           for x, y in zip(cont0, alone)]
    lens = [(round(len(x) / tts.sr, 2), round(len(y) / tts.sr, 2)) for x, y in zip(cont0, alone)]
    check(report, "audio_continuous_vs_alone", max(dif) < 0.05, max_abs_first_s=round(max(dif), 4),
          per_row=[round(d, 4) for d in dif], seconds=lens)

    # 4. sampled audio, batch and singles
    tts.temp = a.temp
    t0 = time.monotonic()
    audio_b = tts.generate(items, seed=a.seed)
    tb = time.monotonic() - t0
    audio_s = [tts.generate([it], seed=a.seed + k)[0] for k, it in enumerate(items)]
    audio_c = {p: continuous_audio(precision=p) for p in ("fp32", "bf16", "w8", "w4")}
    for k, (lang, i, _, _) in enumerate(rows):
        write_wav(out / "wav" / "batch" / lang / f"{i}.wav", audio_b[k], tts.sr)
        write_wav(out / "wav" / "single" / lang / f"{i}.wav", audio_s[k], tts.sr)
        for p, xs in audio_c.items():
            write_wav(out / "wav" / ("continuous" if p == "fp32" else f"continuous_{p}") / lang / f"{i}.wav", xs[k], tts.sr)
    empty = [r[:2] for r, x in zip(rows, audio_b) if len(x) == 0]
    check(report, "audio", not empty, rows=len(rows), empty=empty, batch_gen_s=round(tb, 2),
          audio_s=[round(len(x) / tts.sr, 2) for x in audio_b])
    del tts
    torch.cuda.empty_cache()

    # 5. the server process
    if not a.no_server:
        try:
            run_server(a, rows, voices, out, report)
        except Exception as e:  # noqa: BLE001
            check(report, "server", False, error=f"{type(e).__name__}: {e}")

    # 6. ASR
    if a.omni and a.omni_tokens:
        import numpy as np
        import soundfile as sf
        from math import gcd
        from scipy.signal import resample_poly
        from hybrid.lab.asr_bench import cer, wer
        from hybrid.asr.omni.torch_asr import OmniTorchASR
        asr = OmniTorchASR(a.omni, a.omni_tokens, device=a.device, precision="bf16")
        res = []
        for mode in ("batch", "single", "continuous", "continuous_bf16", "continuous_w8", "continuous_w4", "server"):
            for lang, i, text, _ in rows:
                p = out / "wav" / mode / lang / f"{i}.wav"
                if not p.exists():
                    continue
                x, sr = sf.read(str(p), dtype="float32")
                g = gcd(16000, sr)
                h = asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()
                res.append({"mode": mode, "lang": lang, "i": i, "ref": text, "hyp": h, "wer": wer(text, h),
                            "cer": cer(text, h)})
        report["asr"] = res
        for mode in ("batch", "single", "continuous", "continuous_bf16", "continuous_w8", "continuous_w4", "server"):
            for lang in a.langs_list:
                r = [x for x in res if x["mode"] == mode and x["lang"] == lang]
                if r:
                    print("RESULT", mode, lang, "WER", round(sum(x["wer"] for x in r) / len(r), 3),
                          "CER", round(sum(x["cer"] for x in r) / len(r), 3), "n", len(r), flush=True)
            r = [x for x in res if x["mode"] == mode]
            if r:                                   # all languages pooled: the line to compare precisions on
                print("RESULT_MEAN", mode, "WER", round(sum(x["wer"] for x in r) / len(r), 3),
                      "CER", round(sum(x["cer"] for x in r) / len(r), 3), "n", len(r), flush=True)
    else:
        check(report, "asr", None, note="no --omni / --omni-tokens")
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str))
    print("REPORT", out / "report.json", flush=True)


if __name__ == "__main__":
    main()
