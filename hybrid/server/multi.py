"""Multi-session WebSocket server for the hybrid engine: the V2 wire format, several concurrent sessions, each with its
own language, on one set of shared resources (ears process, LLM model, talker process).

Wire (as mynah_v2.transport.ws_server, optional fields added):
  client -> server   {"type": "session.start", "language": "it"|"en"|"fr", "voice"?, "system_prompt"?,
                      "input_rate"?: 16000, "caller_voice"?, "scenario"? (hybrid/scenarios.py)}  then binary PCM16 mono; {"type": "session.end"} |
                     {"type": "session.cancel"} | {"type": "demo.say", "id", "text"} (demo dialogue: the engine
                     speaks ``text`` with a caller voice and returns it, see below; the client plays it and streams it
                     back as the session's input, like a microphone)
                     URL ?probe=1: {"type": "server.ready", "sessions", "max_sessions"} and close (health probe)
  server -> client   {"type": "session.created", "session_id", "language", "voice", "input_rate", "output_rate": 22050,
                      "backend_profile"} | binary PCM16 22.05 kHz | {"type": "event", "ev", ...} (ears.frame and
                      audio.release only with ?verbose=1) | {"type": "session.closed", ...} | {"type": "error", ...}
                     | {"type": "demo.audio", "id", "sr": 24000, "pcm": base64 PCM16} ... {"type": "demo.done", "id"}
One thread per session steps its Pipeline as its 80 ms input chunks arrive (the client streams in real time). Shared
process links are thread-safe; the LLM serialises requests across sessions; nothing session-specific is global.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
import uuid
from urllib.parse import parse_qs, urlparse

import numpy as np

QUIET = {"ears.frame", "audio.release", "ctl.intent", "asr.piece", "llm.text"}
STEP = 1280
OUT_SR = 22050


class SessionRunner(threading.Thread):
    def __init__(self, pipeline, send, out_rs, in_rs):
        super().__init__(daemon=True, name=f"f2-{pipeline.sid}")
        self.p, self.send, self.out_rs, self.in_rs = pipeline, send, out_rs, in_rs
        self.q: queue.Queue = queue.Queue()
        self.buf = np.zeros(0, np.float32)
        self.stop_kind = None
        self.steps = 0
        self.step_ms: list = []
        self.error = None

    def push(self, pcm16: bytes) -> None:
        self.q.put(pcm16)

    def end(self, kind: str) -> None:
        self.stop_kind = kind
        self.q.put(None)

    def run(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                x = np.frombuffer(item, "<i2").astype(np.float32) / 32768.0
                self.buf = np.concatenate([self.buf, self.in_rs(x)])
                while len(self.buf) >= STEP:
                    ch, self.buf = self.buf[:STEP], self.buf[STEP:]
                    t0 = time.monotonic()
                    r = self.p.step(ch)
                    self.step_ms.append((time.monotonic() - t0) * 1e3)
                    self.steps += 1
                    if r["audio"].any():
                        y = self.out_rs(r["audio"])
                        self.send((np.clip(y, -1, 1) * 32767).astype("<i2").tobytes())
                    elif len(r["audio"]):
                        y = self.out_rs(r["audio"])
                        self.send(np.zeros(len(y), "<i2").tobytes())
        except Exception as e:  # noqa: BLE001 - a model process died or a step failed: say so, do not go silent
            self.error = f"{type(e).__name__}: {e}"
            try:
                self.send(json.dumps({"type": "error", "error": self.error[:300]}))
            except Exception:  # noqa: BLE001
                pass
        finally:
            self.p.close()


class CallerVoice(threading.Thread):
    """Demo dialogue: speaks the caller's lines with the engine's own talker (another voice than the agent's) and
    sends them to the client as ``demo.audio`` events. One line at a time, in order."""

    def __init__(self, talker, send, timeout_s: float = 30.0):
        super().__init__(daemon=True, name="f2-caller")
        self.t, self.send, self.timeout_s = talker, send, timeout_s
        self.q: queue.Queue = queue.Queue()

    def say(self, line_id, text):
        self.q.put((line_id, text))

    def stop(self):
        self.q.put(None)

    def run(self):
        import base64
        n = 0
        try:
            while True:
                item = self.q.get()
                if item is None:
                    return
                line_id, text = item
                n += 1
                key = f"demo{n}"
                self.t.say(key, text, n)
                t_end, done, samples = time.monotonic() + self.timeout_s, False, 0
                while not done and time.monotonic() < t_end:
                    evs = self.t.poll()
                    for e in evs:
                        if e.get("sid") not in (None, key):
                            continue
                        if e.get("ev") == "audio":
                            pcm = np.clip(np.asarray(e["pcm"], np.float32), -1, 1)
                            samples += len(pcm)
                            self.send(json.dumps({"type": "demo.audio", "id": line_id, "sr": self.t.sr,
                                                  "pcm": base64.b64encode((pcm * 32767).astype("<i2").tobytes())
                                                  .decode()}))
                        elif e.get("ev") in ("done", "error"):
                            done = True
                    if not evs:
                        time.sleep(0.02)
                self.send(json.dumps({"type": "demo.done", "id": line_id, "audio_s": round(samples / self.t.sr, 2),
                                      "complete": done}))
        finally:
            try:
                self.t.close()
            except Exception:  # noqa: BLE001
                pass


class MultiServer:
    def __init__(self, make_pipeline, max_sessions: int = 4, idle_timeout_s: float = 60.0, profile: str = "f2",
                 languages=None, voices=None, make_caller=None, scenarios=None, stack=None):
        """languages: callable -> [{"code", "name", "tested"}], the languages a session may ask for (sent with the
        health probe's server.ready, so the web UI lists them). voices: callable -> voice names (also in
        server.ready). make_caller(sid, lang, voice) -> a talker client for the demo dialogue's caller (None: no
        demo dialogue)."""
        self.make_pipeline, self.max_sessions, self.idle = make_pipeline, max_sessions, idle_timeout_s
        self.languages, self.voices, self.make_caller = languages, voices, make_caller
        self.scenarios = scenarios           # callable -> scenarios.public() (the web UI's scenario picker)
        self.stack = stack                   # dict: what the server runs (mode, ASR, LLM, talker), for the UI header
        self.profile = profile
        self.active: dict = {}
        self.lock = threading.Lock()

    async def handler(self, ws):
        path = getattr(getattr(ws, "request", None), "path", None) or getattr(ws, "path", "/")
        qs = parse_qs(urlparse(path).query)
        if qs.get("probe", ["0"])[0] == "1":
            msg = {"type": "server.ready", "sessions": len(self.active), "max_sessions": self.max_sessions}
            for k, f in (("languages", self.languages), ("voices", self.voices), ("scenarios", self.scenarios)):
                if f is not None:
                    try:
                        msg[k] = list(f())
                    except Exception:  # noqa: BLE001 - the probe must answer anyway
                        pass
            msg["demo_dialogue"] = self.make_caller is not None
            if self.stack:
                msg["stack"] = dict(self.stack)
            await ws.send(json.dumps(msg, ensure_ascii=False))
            await ws.close(code=1000, reason="health probe")
            return
        verbose = qs.get("verbose", ["0"])[0] == "1"
        with self.lock:
            if len(self.active) >= self.max_sessions:
                busy = True
            else:
                busy = False
                sid = "f2-" + uuid.uuid4().hex[:10]
                self.active[sid] = None
        if busy:
            await ws.send(json.dumps({"type": "error", "error": "busy", "max_sessions": self.max_sessions}))
            await ws.close(code=1013, reason="busy")
            return
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()

        def send_threadsafe(m):
            loop.call_soon_threadsafe(out_q.put_nowait, m)

        async def sender():
            while True:
                m = await out_q.get()
                if m is None:
                    return
                try:
                    await ws.send(m)
                except Exception:  # noqa: BLE001 - client gone: drop
                    pass
        send_task = asyncio.create_task(sender())
        runner, kind, caller = None, "cancel", None
        try:
            first = await asyncio.wait_for(ws.recv(), self.idle)
            start = json.loads(first) if isinstance(first, str) else {}
            lang = start.get("language") or qs.get("language", ["it"])[0]
            voice = start.get("voice") or qs.get("voice", [""])[0]
            in_rate = int(start.get("input_rate", 16000))

            from hybrid.obs import LineFormatter
            fmt = LineFormatter()

            def sink(name, d):
                line = fmt(name, d)                    # the short debug line (the web UI's debug switch shows it)
                if verbose or name not in QUIET:
                    send_threadsafe(json.dumps({"type": "event", **d, **({"log": line} if line else {})},
                                               default=str))
            sc = start.get("scenario")
            p = await loop.run_in_executor(None, lambda: self.make_pipeline(
                sid, lang, voice, start.get("system_prompt"), sink, **({"scenario": sc} if sc else {})))
            from hybrid.audio.playout import Resampler
            runner = SessionRunner(p, send_threadsafe, Resampler(p.talker.sr, OUT_SR), Resampler(in_rate, 16000))
            send_threadsafe(json.dumps({"type": "session.created", "session_id": sid, "language": lang, "voice": voice,
                                        "mode": "hybrid", "input_rate": in_rate, "output_rate": OUT_SR,
                                        "backend_profile": self.profile}))
            runner.start()
            if isinstance(first, bytes):
                runner.push(first)
            while True:
                try:
                    msg = await asyncio.wait_for(ws.recv(), self.idle)
                except asyncio.TimeoutError:
                    send_threadsafe(json.dumps({"type": "error", "error": "idle_timeout"}))
                    break
                except Exception:  # noqa: BLE001 - disconnected
                    break
                if isinstance(msg, bytes):
                    runner.push(msg)
                else:
                    d = json.loads(msg)
                    t = d.get("type")
                    if t in ("session.end", "session.cancel"):
                        kind = "normal" if t == "session.end" else "cancel"
                        break
                    if t == "demo.say":
                        if self.make_caller is None:
                            send_threadsafe(json.dumps({"type": "error", "error": "demo dialogue not available"}))
                            continue
                        if caller is None:
                            cv = start.get("caller_voice") or self._caller_voice(voice)
                            talker = await loop.run_in_executor(None, self.make_caller, f"caller-{sid}", lang, cv)
                            caller = CallerVoice(talker, send_threadsafe)
                            caller.start()
                        caller.say(d.get("id"), str(d.get("text", ""))[:400])
        except Exception as e:  # noqa: BLE001
            send_threadsafe(json.dumps({"type": "error", "error": f"{type(e).__name__}: {e}"}))
        finally:
            if caller is not None:
                caller.stop()
            if runner is not None:
                runner.end(kind)
                await loop.run_in_executor(None, runner.join, 60)
                xs = sorted(runner.step_ms)
                send_threadsafe(json.dumps({"type": "session.closed", "session_id": sid, "kind": kind,
                                            "steps": runner.steps,
                                            "step_ms_p50": round(xs[len(xs) // 2], 2) if xs else None,
                                            "step_ms_p95": round(xs[int(.95 * (len(xs) - 1))], 2) if xs else None}))
            send_threadsafe(None)
            try:
                await asyncio.wait_for(send_task, 10)
            except Exception:  # noqa: BLE001
                send_task.cancel()
            with self.lock:
                self.active.pop(sid, None)

    def _caller_voice(self, agent_voice: str) -> str:
        """The demo caller speaks with another voice than the agent's when the server has one."""
        try:
            names = list(self.voices()) if self.voices is not None else []
        except Exception:  # noqa: BLE001
            names = []
        agent = agent_voice or (names[0] if names else "")
        if "caller" in names and agent != "caller":          # setup's dedicated caller voice
            return "caller"
        others = [v for v in names if v != agent]
        return others[0] if others else agent

    async def serve(self, host: str, port: int, ready=None):
        import websockets
        async with websockets.serve(self.handler, host, port, max_size=2 ** 24):
            if ready:
                ready()
            await asyncio.Future()
