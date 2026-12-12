#!/usr/bin/env python3
"""A phoneme-input Pocket TTS (labs/phoneme_tts frozen model) as a JSON-lines talker process, tensor-batched across
sessions and streaming.

Same wire protocol as pocket_server.py / africa_batch_server.py (procs.PocketProc + PhonemeTalker):

stdin   voice {id, lang, voice} / say {ss, sid, lang, voice, text, epoch} / cancel {ss, epoch} / mem / close / quit
stdout  ready / voice / audio {ss, sid, sr, pcm16} / done / cancelled / error / mem / bye

Continuous batching (default, ``--batching continuous``): ``--batch-size`` slots step together; a ``say`` job takes a
free slot at the next chunk boundary (every ``--emit-ms``) while the others keep speaking, so nobody waits for a batch
to finish (batch.ContinuousPhonemeTTS). Each slot keeps its session, language, IPA and voice; a ``cancel`` stops that
session's rows between two steps. ``--batching batch``: the earlier fixed batches (jobs arriving during a batch wait).

Text -> IPA: phoneme_frontend.PhonemeFrontend (= labs/phoneme_tts/ipa_words.py, the training conversion), G2P per
language from the profile (eu: espeak-ng; africa: espeak-ng for sw/am, our rule tables, labs/phoneme_tts/g2p, for the others) or --g2p.
Needs phonemizer + libespeak-ng (GPL-3.0, installed by the user in this process's environment, never bundled).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parents[3]))   # run by path in its own Python: find the repo
from hybrid.tts.phonemes.batch import DEFAULTS, collect_batch                    # noqa: E402
from hybrid.tts.phonemes.frontend import PhonemeFrontend, parse_g2p, served      # noqa: E402

AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")


def parse_voices(items: list) -> dict:
    """["it=/v/it.wav", "default=/v/x.wav"] -> {lang: path} (pure)."""
    out = {}
    for x in items or []:
        k, sep, v = x.partition("=")
        if not sep or not k or not v:
            raise ValueError(f"bad --voice {x!r}: expected LANG=reference.wav (or default=...)")
        out[k.strip()] = v.strip()
    return out


def resolve_voice(voice: str, lang: str, voices: dict, exists=os.path.exists) -> str:
    """The reference recording for a session: its own voice if it is an audio file, else the language's default
    (--voice LANG=...), else --voice default=... . Kyutai predefined voices (native:...) are states of the released
    weights and do not fit these models: they fall back to the defaults too (pure with the given ``exists``)."""
    v = (voice or "").strip()
    if v and not v.startswith("native:") and v.lower().endswith(AUDIO_EXT) and exists(v):
        return v
    for key in (lang, "default"):
        if voices.get(key):
            return voices[key]
    raise ValueError(f"no voice for {lang!r}: the session gave {voice!r}; pass --voice {lang}=reference.wav or "
                     f"--voice default=reference.wav")


def rss_gb(key="VmRSS"):
    try:
        for line in open("/proc/self/status"):
            if line.startswith(key + ":"):
                return round(int(line.split()[1]) / 2 ** 20, 3)
    except OSError:
        pass
    return -1.0


def declared_languages(info: dict):
    """What check_manifest is given: the model's language list when it declares one, None when it declares none.
    A talker whose info says the list is not declared (a folder without it) carries [] in the ready message: that
    [] must not reach the check, where an empty DECLARED list is an error (pure)."""
    info = info or {}
    if info.get("languages_declared") is False:
        return None
    return info.get("languages")


def check_manifest(langs, trained) -> None:
    """A served language the model was not trained on is a start error, never a warning (it would be read as noise).
    ``trained`` is the manifest's language list. None = the model declares none (a folder from before manifests
    listed languages): nothing can be checked and nothing is refused, as before. A list that is PRESENT but empty
    is a broken manifest, not a licence to serve every language (it used to be read as one)."""
    if trained is None:
        return
    if isinstance(trained, (str, bytes)) or not isinstance(trained, (list, tuple, set, frozenset)) or not trained:
        raise ValueError(f"the phoneme model's manifest lists no usable languages ({trained!r}): it cannot be served")
    trained = set(trained)
    extra = sorted(set(langs) - trained)
    if extra:
        raise ValueError(f"languages {extra} are not in the phoneme model's manifest {sorted(trained)}: "
                         "drop them from --phoneme-langs")


def read_manifest(model_dir: str) -> dict:
    """A frozen model's manifest.json. An ABSENT file is {} (folders from before manifests: the released defaults
    apply). A file that is there but unreadable, not JSON or not an object is an ERROR: it used to be read as
    "v1 tables, no stress" (or to crash with an AttributeError on a JSON list), which serves a v2 or stressed model
    with the wrong front end without a word."""
    m = _P(model_dir) / "manifest.json"
    if not m.exists() and not m.is_symlink():          # a link that points nowhere is a broken manifest, not an absent one
        return {}
    try:
        data = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{m} cannot be read as JSON ({type(exc).__name__}): the model's front end is unknown") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{m} is not a JSON object: the model's front end is unknown")
    return data


def manifest_keep_stress(model_dir: str) -> bool:
    """Whether a frozen model was trained on IPA with word stress (its manifest.json "keep_stress", default no)."""
    v = read_manifest(model_dir).get("keep_stress", False)
    if not isinstance(v, bool):
        raise ValueError(f"manifest.json: keep_stress must be true or false, not {v!r}")
    return v


def manifest_g2p_tables(model_dir: str) -> str:
    """The rule-table version a frozen model was trained on (its manifest.json "g2p_tables"; v1 when the key or the
    whole file is absent, as for every released model). A manifest that cannot be read, or a version this engine
    does not know, is an error (a model is never served with other tables than its own)."""
    from hybrid.tts.phonemes.frontend import g2p_tables_of
    return g2p_tables_of(read_manifest(model_dir))


def main():  # pragma: no cover - model process
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="frozen model folder (model.safetensors, model.yaml, manifest.json)")
    ap.add_argument("--profile", default="eu", choices=["eu", "africa"])
    ap.add_argument("--tokenizer", default="", help="IPA tokenizer (default: in the folder or named by smoke.yaml)")
    ap.add_argument("--n-bins", type=int, default=0)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--langs", default="", help="served codes (default: every language of the profile)")
    ap.add_argument("--g2p", default="", help="LANG=espeak|rules|<registered> overrides, comma-separated")
    ap.add_argument("--voice", action="append", default=[], help="LANG=reference.wav or default=reference.wav")
    ap.add_argument("--temperature", type=float, default=DEFAULTS["temp"])
    ap.add_argument("--cfg", type=float, default=DEFAULTS["cfg"], help="classifier-free guidance (1 = off)")
    ap.add_argument("--eos-threshold", type=float, default=DEFAULTS["eos_threshold"])
    ap.add_argument("--eos-countdown", type=int, default=DEFAULTS["eos_countdown"])
    ap.add_argument("--max-frames", type=int, default=DEFAULTS["max_frames"])
    ap.add_argument("--voice-sec", type=float, default=DEFAULTS["voice_sec"])
    ap.add_argument("--batch-size", type=int, default=8, help="slots (rows that speak at once)")
    ap.add_argument("--batching", default="continuous", choices=["continuous", "batch"])
    ap.add_argument("--kv-capacity", type=int, default=768, help="continuous: FlowLM positions held (rebased when full)")
    ap.add_argument("--graphs", default="on", choices=["on", "off"], help="continuous: the decode step as a CUDA graph")
    ap.add_argument("--precision", default="w4", choices=["w4", "w8", "bf16", "fp32"],
                    help="continuous: transformer weights int4 (w4, default) / int8 (w8) with bf16 activations and KV, "
                         "or bf16, or fp32 as trained")
    ap.add_argument("--batch-wait-ms", type=float, default=12.0)
    ap.add_argument("--emit-ms", type=float, default=160.0)
    ap.add_argument("--lead-s", type=float, default=2.0,
                    help="continuous: pause stepping while every live row has this much audio ahead of real time "
                         "(the GPU is shared with the ears and the LLM; 0 = always step)")
    ap.add_argument("--espeak-require", action="store_true", help=argparse.SUPPRESS)   # the default now; kept for old command lines
    ap.add_argument("--espeak-any", action="store_true",
                    help="start with another espeak-ng than the training one (1.51): its IPA may differ (warns)")
    ap.add_argument("--keep-stress", action="store_true",
                    help="IPA with word stress (ˈ ˌ); default: the model folder's manifest.json \"keep_stress\"")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    lock = threading.Lock()

    def emit(o):
        with lock:
            out.write(json.dumps(o, ensure_ascii=False) + "\n")
            out.flush()

    try:
        g2p = parse_g2p(a.g2p, a.profile)
        langs = served(a.langs, g2p)
        g2p = {c: g2p[c] for c in langs}
        voices = parse_voices(a.voice)
        espeak = {}
        if "espeak" in g2p.values():
            from hybrid.tts.phonemes.frontend import setup_espeak
            espeak = setup_espeak(require=not a.espeak_any)
        manifest_stress = manifest_keep_stress(a.model)       # read FIRST: a broken manifest is an error also when the flag is given
        keep_stress = a.keep_stress or manifest_stress
        g2p_tables = manifest_g2p_tables(a.model)
        front = PhonemeFrontend(g2p, keep_stress=keep_stress, g2p_tables=g2p_tables)
        for c in langs:                                   # load every G2P now: a missing package fails at start
            front.backend(c)
        import numpy as np
        import torch
        from hybrid.tts.phonemes.batch import PhonemeBatchTTS
        if a.threads:
            torch.set_num_threads(a.threads)
        dev = a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu"
        sr_probe = 24000
        emit_frames = max(1, int(round(a.emit_ms / 1000 * 12.5)))
        tts = PhonemeBatchTTS.load(a.model, device=dev, tokenizer=a.tokenizer, n_bins=a.n_bins,
                                   temp=a.temperature, cfg=a.cfg, eos_threshold=a.eos_threshold,
                                   eos_countdown=a.eos_countdown, max_frames=a.max_frames, voice_sec=a.voice_sec,
                                   emit_frames=emit_frames)
        sr = tts.sr or sr_probe
        check_manifest(langs, declared_languages(tts.info))
    except Exception as e:  # noqa: BLE001 - a clean startup error, never a hung wait_ready
        emit({"ev": "error", "op": "load", "error": f"{type(e).__name__}: {str(e)[:400]}"})
        return

    def mem():
        d = {"rss_gb": rss_gb(), "rss_peak_gb": rss_gb("VmHWM"), "tensor_batch": True, "batch_size": a.batch_size}
        if dev != "cpu":
            d.update(cuda_allocated_gb=round(torch.cuda.memory_allocated() / 2 ** 30, 3),
                     cuda_reserved_gb=round(torch.cuda.memory_reserved() / 2 ** 30, 3),
                     cuda_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3))
        return d

    emit({"ev": "ready", "backend": "phoneme-pocket", "profile": a.profile, "device": dev, "sr": sr,
          "languages": list(langs), "g2p": g2p, "g2p_tables": g2p_tables, "espeak": espeak, **tts.info,
          "sampler": {"temp": a.temperature, "cfg": a.cfg, "eos_threshold": a.eos_threshold,
                      "eos_countdown": a.eos_countdown, "max_frames": a.max_frames, "voice_sec": a.voice_sec},
          "batch_size": a.batch_size, **mem()})
    jobs: queue.Queue = queue.Queue()
    floor: dict = {}

    def reader():
        for line in sys.stdin:
            try:
                c = json.loads(line)
            except ValueError:
                continue
            op = c.get("op")
            if op == "cancel":                            # applied at once, also to a running batch
                ss = c["ss"]
                floor[ss] = max(floor.get(ss, 0), int(c["epoch"]))
                emit({"ev": "cancelled", "ss": ss, "epoch": c["epoch"]})
                continue
            if op == "close":
                continue
            if op == "quit":
                jobs.put({"op": "quit"})
                return
            jobs.put(c)
        jobs.put({"op": "quit"})                          # stdin closed (the server is gone): exit

    threading.Thread(target=reader, daemon=True).start()
    if a.batching == "continuous":
        return serve_continuous(a, tts, front, g2p, langs, voices, sr, jobs, floor, emit, mem)
    pushback = None
    while True:
        c, pushback = (pushback, None) if pushback is not None else (jobs.get(), None)
        op = c.get("op")
        if op == "quit":
            break
        if op == "mem":
            emit({"ev": "mem", "id": c.get("id"), **mem()})
            continue
        if op == "voice":
            try:
                if c["lang"] not in g2p:
                    raise ValueError(f"language {c['lang']!r} not served (served: {list(langs)})")
                t0 = time.monotonic()
                tts.voice_latents(resolve_voice(c.get("voice", ""), c["lang"], voices))
                emit({"ev": "voice", "id": c.get("id"), "lang": c["lang"], "sr": sr,
                      "load_s": round(time.monotonic() - t0, 3), **mem()})
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "voice", "id": c.get("id"), "error": f"{type(e).__name__}: {e}"})
            continue
        if op != "say":
            emit({"ev": "error", "op": op, "error": f"unknown op {op!r}"})
            continue
        batch, pushback = collect_batch(c, lambda t: jobs.get(timeout=t), a.batch_size, a.batch_wait_ms / 1000.0,
                                        time.monotonic)
        items, meta = [], []
        for x in batch:
            ss = x["ss"]
            if int(x["epoch"]) < floor.get(ss, 0):
                emit({"ev": "cancelled", "ss": ss, "sid": x["sid"]})
                continue
            try:
                if x["lang"] not in g2p:
                    raise ValueError(f"language {x['lang']!r} not served (served: {list(langs)})")
                ipa = front.ipa(x.get("text", ""), x["lang"])
                if not ipa:                               # punctuation / symbols only: nothing to say
                    emit({"ev": "done", "ss": ss, "sid": x["sid"], "audio_s": 0.0, "gen_s": 0.0, "batch_n": 0})
                    continue
                lat = tts.voice_latents(resolve_voice(x.get("voice", ""), x["lang"], voices))
                items.append((ipa, lat))
                meta.append(x)
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "say", "ss": ss, "sid": x.get("sid"),
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
        if not items:
            continue
        t0 = time.monotonic()
        first = [None] * len(items)
        n = [0] * len(items)
        emit_n = max(1, int(sr * a.emit_ms / 1000))
        acc = [[] for _ in items]

        def flush(b):
            if not acc[b]:
                return
            pcm = np.concatenate(acc[b])
            acc[b] = []
            emit({"ev": "audio", "ss": meta[b]["ss"], "sid": meta[b]["sid"], "sr": sr,
                  "pcm16": base64.b64encode((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()).decode()})

        def stop(b):
            return int(meta[b]["epoch"]) < floor.get(meta[b]["ss"], 0)
        try:
            for ev, b, x in tts.stream(items, stop=stop):
                if ev == "audio":
                    if stop(b):
                        continue
                    if first[b] is None:
                        first[b] = time.monotonic() - t0
                    acc[b].append(x)
                    n[b] += len(x)
                    if sum(len(y) for y in acc[b]) >= emit_n:
                        flush(b)
                elif ev == "end":
                    m = meta[b]
                    if x.get("stopped") or stop(b):
                        acc[b] = []
                        emit({"ev": "cancelled", "ss": m["ss"], "sid": m["sid"]})
                        continue
                    flush(b)
                    emit({"ev": "done", "ss": m["ss"], "sid": m["sid"],
                          "first_audio_ms": round(first[b] * 1e3, 1) if first[b] is not None else None,
                          "audio_s": round(n[b] / sr, 3), "gen_s": round(time.monotonic() - t0, 3),
                          "batch_n": len(items), "frames": x.get("frames"),
                          **({"max_frames": True} if x.get("max_frames") else {})})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            for m in meta:
                emit({"ev": "error", "op": "say", "ss": m.get("ss"), "sid": m.get("sid"),
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
    try:
        emit({"ev": "bye", **mem()})
    except BrokenPipeError:
        pass


def serve_continuous(a, tts, front, g2p, langs, voices, sr, jobs, floor, emit, mem):  # pragma: no cover - model
    """The talker loop with continuous batching: commands are taken between steps, jobs join free slots."""
    import collections
    import numpy as np
    from hybrid.tts.phonemes.batch import ContinuousPhonemeTTS
    ct = ContinuousPhonemeTTS(tts, slots=a.batch_size, capacity=a.kv_capacity, graphs=a.graphs == "on",
                              precision=a.precision)
    waiting: collections.deque = collections.deque()      # (meta, ipa, voice latents), first come first served
    live: dict = {}                                       # (ss, sid) -> {"m", "t0", "first", "n", "acc"}
    emit_n = max(1, int(sr * a.emit_ms / 1000))

    def cancelled(m) -> bool:
        return int(m["epoch"]) < floor.get(m["ss"], 0)

    def take(c) -> bool:                                  # False on quit
        op = c.get("op")
        if op == "quit":
            return False
        if op == "mem":
            emit({"ev": "mem", "id": c.get("id"), "slots_busy": sum(1 for k in ct.keys if k is not None),
                  "waiting": len(waiting), **mem()})
        elif op == "voice":
            try:
                if c["lang"] not in g2p:
                    raise ValueError(f"language {c['lang']!r} not served (served: {list(langs)})")
                t0 = time.monotonic()
                tts.voice_latents(resolve_voice(c.get("voice", ""), c["lang"], voices))
                emit({"ev": "voice", "id": c.get("id"), "lang": c["lang"], "sr": sr,
                      "load_s": round(time.monotonic() - t0, 3), **mem()})
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "voice", "id": c.get("id"), "error": f"{type(e).__name__}: {e}"})
        elif op == "say":
            ss = c["ss"]
            try:
                if cancelled(c):
                    emit({"ev": "cancelled", "ss": ss, "sid": c["sid"]})
                    return True
                if c["lang"] not in g2p:
                    raise ValueError(f"language {c['lang']!r} not served (served: {list(langs)})")
                ipa = front.ipa(c.get("text", ""), c["lang"])
                if not ipa:                               # punctuation / symbols only: nothing to say
                    emit({"ev": "done", "ss": ss, "sid": c["sid"], "audio_s": 0.0, "gen_s": 0.0, "batch_n": 0})
                    return True
                lat = tts.voice_latents(resolve_voice(c.get("voice", ""), c["lang"], voices))
                waiting.append((dict(c, t_arr=time.monotonic()), ipa, lat))
            except Exception as e:  # noqa: BLE001
                emit({"ev": "error", "op": "say", "ss": ss, "sid": c.get("sid"),
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
        else:
            emit({"ev": "error", "op": op, "error": f"unknown op {op!r}"})
        return True

    def flush(k):
        r = live[k]
        if r["acc"]:
            pcm = np.concatenate(r["acc"])
            r["acc"] = []
            emit({"ev": "audio", "ss": r["m"]["ss"], "sid": r["m"]["sid"], "sr": sr,
                  "pcm16": base64.b64encode((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()).decode()})

    while True:
        idle = not ct.busy() and not waiting
        try:
            c = jobs.get() if idle else jobs.get_nowait()
            while True:
                if not take(c):
                    emit({"ev": "bye", **mem()})
                    return
                c = jobs.get_nowait()
        except queue.Empty:
            pass
        while waiting and cancelled(waiting[0][0]):       # cancelled before it started
            m = waiting.popleft()[0]
            emit({"ev": "cancelled", "ss": m["ss"], "sid": m["sid"]})
        try:
            while waiting and ct.can_admit():
                m, ipa, lat = waiting.popleft()
                k = (m["ss"], m["sid"])
                live[k] = {"m": m, "first": None, "n": 0, "acc": []}   # in live first: a crash below fails it too
                try:
                    ct.admit(k, ipa, lat)
                except ValueError as e:                   # this request alone cannot fit: fail it, keep the rest
                    live.pop(k)
                    emit({"ev": "error", "op": "say", "ss": m["ss"], "sid": m["sid"], "error": str(e)[:300]})
            stopping = False
            for k, r in live.items():
                if cancelled(r["m"]):
                    ct.stop(k)
                    stopping = True
            if a.lead_s > 0 and live and not stopping and not (waiting and ct.can_admit()):
                now = time.monotonic()               # audio ahead of playback, the least served row first
                ahead = min((r["n"] / sr - (now - r["t0a"])) if r.get("t0a") else 0.0 for r in live.values())
                if ahead > a.lead_s:
                    time.sleep(min(0.02, ahead - a.lead_s))
                    continue
            for k, ev, x in ct.step():
                r = live.get(k)
                if r is None:
                    continue
                m = r["m"]
                if ev == "audio":
                    if cancelled(m):
                        continue
                    if r["first"] is None:
                        r["first"] = time.monotonic() - m["t_arr"]
                        r["t0a"] = time.monotonic()
                    r["acc"].append(x)
                    r["n"] += len(x)
                    if sum(len(y) for y in r["acc"]) >= emit_n:
                        flush(k)
                else:
                    live.pop(k)
                    if x.get("stopped") or cancelled(m):
                        emit({"ev": "cancelled", "ss": m["ss"], "sid": m["sid"]})
                        continue
                    if r["acc"]:
                        flush_done(r, emit, sr)
                    emit({"ev": "done", "ss": m["ss"], "sid": m["sid"],
                          "first_audio_ms": round(r["first"] * 1e3, 1) if r["first"] is not None else None,
                          "audio_s": round(r["n"] / sr, 3), "gen_s": round(time.monotonic() - m["t_arr"], 3),
                          "batch_n": len(live) + 1, "frames": x.get("frames"),
                          **({"max_frames": True} if x.get("max_frames") else {})})
        except Exception as e:  # noqa: BLE001 - fail the rows in flight, keep serving
            import traceback
            traceback.print_exc()
            for k, r in list(live.items()):
                emit({"ev": "error", "op": "say", "ss": r["m"]["ss"], "sid": r["m"]["sid"],
                      "error": f"{type(e).__name__}: {str(e)[:300]}"})
            live.clear()
            ct = ContinuousPhonemeTTS(tts, slots=a.batch_size, capacity=a.kv_capacity, graphs=a.graphs == "on",
                              precision=a.precision)


def flush_done(r, emit, sr):  # pragma: no cover - model
    """The rest of a finished row's audio."""
    import numpy as np
    pcm = np.concatenate(r["acc"])
    r["acc"] = []
    emit({"ev": "audio", "ss": r["m"]["ss"], "sid": r["m"]["sid"], "sr": sr,
          "pcm16": base64.b64encode((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()).decode()})


if __name__ == "__main__":
    main()
