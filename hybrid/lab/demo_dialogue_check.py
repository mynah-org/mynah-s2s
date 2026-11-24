"""The web UI's demo dialogue, end to end against a running engine (what webui/hybrid/hybrid.js does, in Python):

    python hybrid/lab/demo_dialogue_check.py --url ws://127.0.0.1:8772/v1/session --langs it,en,fr --out DIR

For each language: open a session, ask the engine to speak each caller line (demo.say), stream the returned audio
back as the session's input at real-time pace (silence in between), wait for the agent's answer, next line. Judges:
the ASR heard each line (character match), the agent answered every line with audio, and the first line (a
catalogue question) led to a tool call. Prints one DEMO line per language; WAVs of both sides in DIR.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import difflib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "webui"))


def save_samples(out, tag, sent, agent, lines):  # pragma: no cover - needs a run
    """Small Opus files for the web UI: each caller line (24 kHz mono) and the whole dialogue as heard (caller left,
    agent right, 16 kHz), both streams real-time from the session start."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    for i, x in enumerate(lines):
        if len(x):
            sf.write(out / f"{tag}_line{i}.ogg", x.astype(np.float32), 24000, format="OGG", subtype="OPUS")
    if sent and agent:
        u = np.concatenate(sent).astype(np.float32)
        a = resample_poly(np.concatenate(agent).astype(np.float32) / 32768, 320, 441).astype(np.float32)
        n = max(len(u), len(a))
        st = np.zeros((n, 2), np.float32)
        st[:len(u), 0], st[:len(a), 1] = u, a
        sf.write(out / f"{tag}_dialogue.ogg", st, 16000, format="OGG", subtype="OPUS")


def recorded_files(manifest: dict) -> dict:
    """{lang: {line text: file}} from a samples manifest ({"lines": {text: "lines/<lang>/<scenario>_<i>.ogg"}}; pure)."""
    out: dict = {}
    for text, f in (manifest.get("lines") or {}).items():
        parts = Path(f).parts
        if len(parts) >= 3 and parts[0] == "lines":
            out.setdefault(parts[1], {})[text] = f
    return out


def load_recorded(samples_dir) -> dict:  # pragma: no cover - audio files
    """{lang: {line text: 24 kHz float32 audio}} for run_many(recorded=...): the e2e samples (webui/hybrid/samples, or
    the African part of the e2e samples dataset) streamed instead of asking the engine to speak the caller."""
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    d = Path(samples_dir)
    out: dict = {}
    for lang, lines in recorded_files(json.loads((d / "manifest.json").read_text())).items():
        for text, f in lines.items():
            x, sr = sf.read(d / f, dtype="float32")
            x = x if x.ndim == 1 else x.mean(1)
            g = gcd(24000, sr)
            out.setdefault(lang, {})[text] = resample_poly(x, 24000 // g, sr // g).astype(np.float32)
    return out


def _base(s: str) -> str:
    """Lower case, diacritics off (the ASR may write Yoruba tones the reference text leaves out), letters only."""
    import unicodedata
    s = "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")
    return "".join(re.findall(r"\w", s))


def ratio(a: str, b: str) -> float:
    a, b = _base(a), _base(b)
    return round(difflib.SequenceMatcher(None, a, b).ratio(), 3)


async def run_lang(url, lang, lines, out, scenario=None, recorded=None, transport=None, ssl_context=None):
    """``recorded``: {line text: 24 kHz float32 audio} to stream instead of asking the engine to speak the line."""  # pragma: no cover - needs a running engine
    import numpy as np
    import soundfile as sf
    import websockets
    from scipy.signal import resample_poly
    r = {"lang": lang, "lines": [], "tools": [], "errors": []}
    agent = []
    caller_wav = []
    sent: list = []                     # the session's input as streamed (silence + caller lines), 16 kHz
    connect = {"max_size": 2 ** 24}
    if ssl_context is not None:
        connect["ssl"] = ssl_context
    async with websockets.connect(url, **connect) as ws:
        start = {"type": "session.start", "language": lang, "input_rate": 16000,
                 **({"scenario": scenario} if scenario else {})}
        if transport:
            start["transport"] = transport
        await ws.send(json.dumps(start))
        state = {"asr": [], "done": 0, "loud": 0.0, "lines": {}, "pending_tools": 0, "t_tool_done": 0.0}
        queue: list = []

        async def reader():
            async for m in ws:
                if isinstance(m, bytes):
                    pcm = np.frombuffer(m, "<i2")
                    agent.append(pcm)
                    if len(pcm) and np.abs(pcm).max() > 300:
                        state["loud"] = time.monotonic()
                    continue
                d = json.loads(m)
                t = d.get("type")
                if t == "demo.audio":
                    state["lines"].setdefault(d["id"], []).append(np.frombuffer(base64.b64decode(d["pcm"]), "<i2"))
                elif t == "demo.done":
                    state["lines"].setdefault(d["id"], [])
                    state[f"done{d['id']}"] = True
                elif t == "error":
                    r["errors"].append(d.get("error"))
                elif t == "session.closed":
                    return
                elif t == "event":
                    ev = d.get("ev")
                    if ev == "asr.turn":
                        if d.get("reason") == "endpoint_merged" and state["asr"]:
                            state["asr"].pop()      # the engine cancelled that turn and re-heard it whole
                        state["asr"].append((time.monotonic(), d.get("text", "")))
                    elif ev == "llm.done":
                        state["done"] = len(state["asr"])
                    elif ev == "tool.started":
                        state["pending_tools"] += 1
                        r["tools"].append(d.get("name"))
                    elif ev == "tool.completed":
                        state["pending_tools"] = max(0, state["pending_tools"] - 1)
                        state["t_tool_done"] = time.monotonic()
                        r.setdefault("results", []).append({"name": d.get("name"), "status": d.get("status"),
                                                            "ms": d.get("ms"),
                                                            "result": str(d.get("result"))[:200]})
                    elif ev == "asr.second_pass":
                        r.setdefault("second_pass", []).append({"reason": d.get("reason"), "used": d.get("used"),
                                                                "streaming": d.get("streaming"),
                                                                "offline": d.get("offline"),
                                                                "wait_ms": d.get("wait_ms")})
                    elif ev == "ctl.action" and d.get("kind") == "CLOSE_TURN":
                        state["t_close"] = time.monotonic()      # the agent's reply was played out
                    elif ev == "tts.segment" and not d.get("holding"):
                        r.setdefault("said", []).append(d.get("text"))
                        if d.get("lane", "agent") == "agent":
                            state.setdefault("t_seg", time.monotonic())  # first reply segment, not a holding phrase

        async def pump():
            t0 = time.monotonic()
            n = 0
            state["t0"] = t0
            while True:
                chunk = np.zeros(1280, np.float32)
                off = 0
                while off < 1280 and queue:
                    head = queue[0]
                    k = min(1280 - off, len(head))
                    chunk[off:off + k] = head[:k]
                    off += k
                    queue[0] = head[k:]
                    if not len(queue[0]):
                        queue.pop(0)
                sent.append(chunk)
                await ws.send((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes())
                n += 1
                await asyncio.sleep(max(0.0, t0 + n * 0.08 - time.monotonic()))

        rd = asyncio.create_task(reader())
        pm = asyncio.create_task(pump())
        await asyncio.sleep(1.0)
        for i, text in enumerate(lines):
            before = len(state["asr"])
            if recorded and text in recorded:
                pcm24 = np.asarray(recorded[text], np.float32)
            else:
                await ws.send(json.dumps({"type": "demo.say", "id": i, "text": text}))
                t_end = time.monotonic() + 30
                while not state.get(f"done{i}") and time.monotonic() < t_end:
                    await asyncio.sleep(0.05)
                pcm24 = np.concatenate(state["lines"].get(i) or [np.zeros(0, "<i2")]).astype(np.float32) / 32768
            if len(pcm24) and np.abs(pcm24).max() > 0:    # a steady caller level (the talker's varies a lot)
                pcm24 = (pcm24 / np.abs(pcm24).max() * 0.7).astype(np.float32)
            caller_wav.append(pcm24)
            if not len(pcm24):
                r["lines"].append({"text": text, "error": "no caller audio"})
                continue
            x16 = resample_poly(pcm24, 2, 3).astype(np.float32)
            queue.append(x16)
            state.pop("t_seg", None)
            await asyncio.sleep(len(x16) / 16000 + 0.3)
            t_input_end = time.monotonic()
            t_start = t_input_end - len(x16) / 16000
            t_end = time.monotonic() + 30
            answered = False
            while time.monotonic() < t_end:
                await asyncio.sleep(0.2)
                heard = len(state["asr"]) > before
                # the reply's own audio: a backchannel said while the LLM thinks is loud too, and 4 s of quiet
                # after it would let the caller start in the middle of the late reply (a barge-in)
                spoke = state["loud"] > max(t_start, state["t_tool_done"]) and state.get("t_seg", 0.0) > t_start
                quiet = time.monotonic() - state["loud"]
                closed = state.get("t_close", 0.0) > max(t_start, state["t_tool_done"])
                # the reply is over when the engine closed the turn (played out); a talker that pauses between
                # sentences (AfricaTTS under load) would otherwise let the caller start in the middle of the reply
                if heard and state["done"] >= len(state["asr"]) and state["pending_tools"] == 0 and spoke \
                        and ((closed and quiet > 0.6) or quiet > 4.0):
                    answered = True
                    break
            got = " ".join(t for _, t in state["asr"][before:])
            r["lines"].append({"text": text, "heard": got, "ratio": ratio(got, text), "answered": answered,
                "answer_s": round(max(0.0, state["t_seg"] - t_input_end), 1)
                if answered and state.get("t_seg") else None})
        await ws.send(json.dumps({"type": "session.end"}))
        try:
            await asyncio.wait_for(rd, 30)
        except asyncio.TimeoutError:
            rd.cancel()
        pm.cancel()
    tag = f"{scenario}_{lang}" if scenario else lang
    save_samples(out, tag, sent, agent, caller_wav)
    sf.write(out / f"{tag}_agent_22k.wav", np.concatenate(agent or [np.zeros(1, "<i2")]).astype(np.float32) / 32768,
             22050, subtype="PCM_16")
    sf.write(out / f"{tag}_caller_24k.wav", np.concatenate(caller_wav or [np.zeros(1, np.float32)]), 24000,
             subtype="PCM_16")
    hard = 0.6 if lang in ("ja", "ko", "hi") else 0.7
    r["pass"] = (not r["errors"] and all(x.get("answered") and x.get("ratio", 0) >= hard for x in r["lines"])
                 and bool(r["tools"]))
    return r


async def probe_languages(url):  # pragma: no cover - needs a server
    """The language codes a running server serves (its health probe's server.ready), None when it does not say."""
    import websockets
    sep = "&" if "?" in url else "?"
    async with websockets.connect(url + sep + "probe=1", max_size=2 ** 24) as ws:
        msg = json.loads(await asyncio.wait_for(ws.recv(), 30))
    langs = msg.get("languages")
    return None if langs is None else [x["code"] if isinstance(x, dict) else x for x in langs]


def split_served(langs, served) -> tuple:
    """(the asked languages the server serves, those it does not), order kept; served None = all of them (pure)."""
    if served is None:
        return list(langs), []
    s = set(served)
    return [x for x in langs if x in s], [x for x in langs if x not in s]


def served_or_skip(url, langs) -> tuple:  # pragma: no cover - needs a server
    """split_served against the server at url: what a test should run, and what it should skip (not served)."""
    return split_served(langs, asyncio.run(probe_languages(url)))


def job_keys(jobs) -> list:
    """One result key per job: "<scenario|store>:<lang>", with "#2", "#3"... for repeats of the same pair (pure)."""
    seen, keys = {}, []
    for lang, _, sc in jobs:
        base = f"{sc or 'store'}:{lang}"
        seen[base] = seen.get(base, 0) + 1
        keys.append(base if seen[base] == 1 else f"{base}#{seen[base]}")
    return keys


async def run_many(url, jobs, out, parallel=1, recorded=None, on_result=None, transport=None, ssl_context=None):
    """jobs: [(lang, lines, scenario)] -> {"<scenario|store>:<lang>": result}. Up to ``parallel`` sessions at once
    (the engine batches them: cross-language talker steps, one LLM batch); a session starts as soon as a slot frees.
    recorded: {lang: {line text: 24 kHz audio}} to stream instead of asking the engine to speak."""  # pragma: no cover
    sem = asyncio.Semaphore(max(1, int(parallel)))
    res = {}

    async def one(key, lang, lines, sc):
        async with sem:
            t0 = time.monotonic()
            try:
                r = await run_lang(url, lang, lines, out, sc, (recorded or {}).get(lang), transport, ssl_context)
            except Exception as e:  # noqa: BLE001 - one language's failure must not stop the others
                r = {"lang": lang, "lines": [], "tools": [], "errors": [f"{type(e).__name__}: {e}"[:300]],
                     "pass": False}
            r["scenario"] = sc or "store"
            r["wall_s"] = round(time.monotonic() - t0, 1)
            res[key] = r
            if on_result:
                on_result(r)
    keys = job_keys(jobs)
    await asyncio.gather(*(one(k, *j) for k, j in zip(keys, jobs)))
    return {k: res[k] for k in keys}


def main():  # pragma: no cover - needs a running engine
    from server import DEMO_SCRIPT
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8772/v1/session")
    ap.add_argument("--langs", default="it,en,fr")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", default="", help="scenario ids (hybrid/scenarios.py); none = the store")
    ap.add_argument("--parallel", type=int, default=1, help="sessions at once (<= the server's --max-sessions)")
    ap.add_argument("--transport", choices=["direct", "gpu"], default="direct",
                    help="direct engine protocol, or gpu through the WebUI bridge")
    ap.add_argument("--insecure-tls", action="store_true", help="allow the Caddy local CA for a wss WebUI URL")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hybrid import scenarios as SC
    jobs = []
    for sc in [x for x in a.scenarios.split(",") if x] or [None]:
        for lang in [x for x in a.langs.split(",") if x]:
            lines = SC.SCENARIOS[sc].demo.get(lang) if sc else DEMO_SCRIPT[lang]
            if lines:
                jobs.append((lang, lines, sc))
    t0 = time.monotonic()
    ssl_context = None
    if a.insecure_tls:
        import ssl
        ssl_context = ssl._create_unverified_context()
    res = asyncio.run(run_many(a.url, jobs, out, a.parallel,
                               transport=None if a.transport == "direct" else a.transport,
                               ssl_context=ssl_context,
                               on_result=lambda r: print("DEMO", json.dumps(r, ensure_ascii=False), flush=True)))
    (out / "demo_dialogue.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print("DEMO_SUITE", " ".join(f"{k}={'PASS' if v['pass'] else 'FAIL'}" for k, v in res.items()),
          f"wall_s={round(time.monotonic() - t0)} parallel={a.parallel}", flush=True)


if __name__ == "__main__":
    main()
