"""Multi-session WebSocket server for the hybrid engine: the V2 wire format, several concurrent sessions, each with its
own language, on one set of shared resources (ears process, LLM model, talker process).

Wire (as mynah_v2.transport.ws_server, optional fields added):
  client -> server   {"type": "session.start", "language": "it"|"en"|"fr", "voice"?, "system_prompt"?,
                      "input_rate"?: 16000, "turn_profile"?: "quick"|"balanced"|"patient", "caller_voice"?, "scenario"?} then binary PCM16 mono; {"type": "session.end"} |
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
import inspect
import json
import queue
import struct
import threading
import time
import uuid
from collections import deque
from urllib.parse import parse_qs, urlparse

import numpy as np

QUIET = {"ears.frame", "audio.release", "ctl.intent", "asr.piece", "llm.text"}
STEP = 1280
OUT_SR = 22050
OUT_QUEUE_MAX = 32                 # about 2.5 s at 80 ms chunks; a slow browser cannot accumulate stale audio


INPUT_REPORT_S = 5.0
INPUT_QUEUE_MAX = 128                 # roughly 2.5 s at the WebUI's 20 ms chunks
AUDIO_FRAME_HEADER = 8                # uint32 sequence + uint32 PCM sample count
MAX_INPUT_GAP_FRAMES = 250            # never synthesize more than five seconds for a corrupt/drop burst


def real_time_ratio(input_s: float, wall_s: float) -> float:
    """How much microphone time arrived per wall-clock second (1.0 is real time)."""
    return round(input_s / wall_s, 3) if wall_s > 0 else 0.0


def pack_input_frame(seq: int, pcm16: bytes) -> bytes:
    """Frame a PCM16 chunk without changing the legacy raw-PCM wire format."""
    if len(pcm16) % 2:
        raise ValueError("PCM16 payload must contain complete samples")
    return struct.pack("<II", int(seq) & 0xffffffff, len(pcm16) // 2) + pcm16


def unpack_input_frame(frame: bytes) -> tuple[int, int, bytes]:
    """Decode the optional sequence header: ``(sequence, sample_count, PCM16)``."""
    if len(frame) < AUDIO_FRAME_HEADER:
        raise ValueError("short framed audio packet")
    seq, samples = struct.unpack_from("<II", frame)
    pcm = frame[AUDIO_FRAME_HEADER:]
    if samples * 2 != len(pcm):
        raise ValueError("framed audio sample count does not match payload")
    return seq, samples, pcm


def offer_output(q: asyncio.Queue, message) -> tuple[bool, bool]:
    """Offer one outbound message without blocking the engine thread.

    Audio is disposable when a browser is already behind; JSON diagnostics are retained unless the queue is
    entirely made of JSON. Returns (enqueued, dropped). The queue's maxsize is the latency bound.
    """
    try:
        q.put_nowait(message)
        return True, False
    except asyncio.QueueFull:
        pass
    if not isinstance(message, (bytes, bytearray, memoryview)):
        return False, True
    try:
        old = q.get_nowait()
    except asyncio.QueueEmpty:
        return False, True
    if isinstance(old, (bytes, bytearray, memoryview)):
        q.put_nowait(message)
        return True, True
    q.put_nowait(old)
    return False, True


def input_level(x) -> dict:
    """Peak and RMS (dBFS) of a stretch of 16 kHz float input (pure): what the engine really receives from a
    microphone (a silent or very quiet device shows here, the ears' events never start)."""
    if not len(x):
        return {"peak": 0.0, "rms_dbfs": None}
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return {"peak": round(float(np.abs(x).max()), 4), "rms_dbfs": round(20 * np.log10(rms), 1) if rms > 0 else None}


class SessionRunner(threading.Thread):
    def __init__(self, pipeline, send, out_rs, in_rs, input_rate: int = 16000, framed: bool = False):
        super().__init__(daemon=True, name=f"f2-{pipeline.sid}")
        self.p, self.send, self.out_rs, self.in_rs = pipeline, send, out_rs, in_rs
        self.input_rate = max(1, input_rate)
        self.framed = bool(framed)
        self.expected_seq = None
        self.input_gap_frames = 0
        self.input_gap_s = 0.0
        self.input_reordered = 0
        self.q: queue.Queue = queue.Queue(maxsize=INPUT_QUEUE_MAX)
        self.buf = np.zeros(0, np.float32)
        self.stop_kind = None
        self.steps = 0
        self.step_ms: list = []
        self.error = None
        self.inp: list = []                 # the input since the last audio.input report (16 kHz)
        self.in_s = 0.0
        self.received_s = 0.0
        self.dropped_s = 0.0
        self.overruns = 0
        self.started_wall = time.monotonic()

    def push(self, pcm16: bytes) -> None:
        try:
            self.q.put_nowait(pcm16)
            return
        except queue.Full:
            pass
        try:
            old = self.q.get_nowait()
        except queue.Empty:
            old = None
        if old is not None:
            self.dropped_s += len(old) / 2 / self.input_rate
        self.overruns += 1
        try:
            self.q.put_nowait(pcm16)           # keep the newest audio close to real time
        except queue.Full:                     # another producer won the race; report it, then continue
            self.dropped_s += len(pcm16) / 2 / self.input_rate
        tr = getattr(self.p, "tr", None)
        if tr is not None and (self.overruns == 1 or self.overruns % 16 == 0):
            tr.emit("audio.input_overrun", self.steps, dropped_s=round(self.dropped_s, 3),
                    overruns=self.overruns, queue_chunks=self.q.qsize())

    def end(self, kind: str) -> None:
        self.stop_kind = kind
        while True:
            try:
                self.q.put_nowait(None)
                break
            except queue.Full:
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass

    def run(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                if self.framed:
                    try:
                        seq, samples, payload = unpack_input_frame(item)
                    except ValueError as e:
                        self._trace_input_error(str(e))
                        continue
                    if self.expected_seq is None:
                        self.expected_seq = seq
                    if seq < self.expected_seq:
                        self.input_reordered += 1
                        continue
                    if seq > self.expected_seq:
                        missing = seq - self.expected_seq
                        gap_frames = min(missing, MAX_INPUT_GAP_FRAMES)
                        gap_samples = gap_frames * max(1, samples)
                        gap = self.in_rs(np.zeros(gap_samples, np.float32))
                        self.input_gap_frames += gap_frames
                        self.input_gap_s += gap_samples / self.input_rate
                        self.buf = np.concatenate([self.buf, gap])
                        self._report_input(gap)
                    self.expected_seq = seq + 1
                else:
                    payload = item
                x = np.frombuffer(payload, "<i2").astype(np.float32) / 32768.0
                x16 = self.in_rs(x)
                self.received_s += len(x16) / 16000
                self.buf = np.concatenate([self.buf, x16])
                self._report_input(x16)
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
            self._report_input(force=True)
            self.p.close()


    def _trace_input_error(self, error: str) -> None:
        tr = getattr(self.p, "tr", None)
        if tr is not None:
            tr.emit("audio.input_frame_error", self.steps, error=error[:160])

    def _report_input(self, x16=None, force: bool = False) -> None:
        if x16 is not None and len(x16):
            self.inp.append(x16)
        if self.inp and (force or sum(len(a) for a in self.inp) >= INPUT_REPORT_S * 16000):
            x = np.concatenate(self.inp)
            self.inp, self.in_s = [], self.in_s + len(x) / 16000
            tr = getattr(self.p, "tr", None)
            if tr is not None:
                wall_s = time.monotonic() - self.started_wall
                tr.emit("audio.input", self.steps, seconds=round(self.in_s, 1), wall_s=round(wall_s, 1),
                        real_time_ratio=real_time_ratio(self.received_s, wall_s), queue_chunks=self.q.qsize(),
                        dropped_s=round(self.dropped_s, 3), gap_s=round(self.input_gap_s, 3),
                        gap_frames=self.input_gap_frames, reordered=self.input_reordered, final=force,
                        **input_level(x))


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


def overload_reason(sessions: int, max_sessions: int, free_vram_gb=None, free_ram_gb=None,
                    min_vram_gb: float = 0.0, min_ram_gb: float = 0.0):
    """Why a new session must be refused (None: admit it), pure. Free memory below the margins means the next session
    (its KV cache, a language package, activations) could run the GPU or the host out of memory, which would take
    every session down: refusing one is the safe answer."""
    if sessions >= max_sessions:
        return f"busy: all {max_sessions} sessions in use"
    if free_vram_gb is not None and min_vram_gb and free_vram_gb < min_vram_gb:
        return f"overloaded: {free_vram_gb:.1f} GB GPU memory free < {min_vram_gb} GB"
    if free_ram_gb is not None and min_ram_gb and free_ram_gb < min_ram_gb:
        return f"overloaded: {free_ram_gb:.1f} GB host memory available < {min_ram_gb} GB"
    return None


def host_ram_available_gb():
    """MemAvailable of /proc/meminfo in GB (None where there is none)."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    except OSError:
        return None
    return None


class MultiServer:
    def __init__(self, make_pipeline, max_sessions: int = 4, idle_timeout_s: float = 60.0, profile: str = "f2",
                 languages=None, voices=None, make_caller=None, scenarios=None, stack=None,
                 resources=None, min_vram_gb: float = 0.0, min_ram_gb: float = 0.0, talker_stats=None,
                 trace_stats=None):
        """languages: callable -> [{"code", "name", "tested"}], the languages a session may ask for (sent with the
        health probe's server.ready, so the web UI lists them). voices: callable -> voice names (also in
        server.ready). make_caller(sid, lang, voice) -> a talker client for the demo dialogue's caller (None: no
        demo dialogue)."""
        self.make_pipeline, self.max_sessions, self.idle = make_pipeline, max_sessions, idle_timeout_s
        self.languages, self.voices, self.make_caller = languages, voices, make_caller
        self.scenarios = scenarios           # callable -> scenarios.public() (the web UI's scenario picker)
        self.stack = stack                   # dict: what the server runs (mode, ASR, LLM, talker), for the UI header
        self.profile = profile
        self.resources = resources           # callable -> (free GPU GB, available host GB): the admission check
        self.min_vram_gb, self.min_ram_gb = min_vram_gb, min_ram_gb
        self.refused = 0
        self.talker_stats = talker_stats     # callable -> the talker language cache's stats (GET /health)
        self.trace_stats = trace_stats       # callable -> dropped/queued trace events (health probe)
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
            if self.trace_stats is not None:
                try:
                    msg["trace"] = dict(self.trace_stats())
                except Exception:  # noqa: BLE001 - diagnostics never block health
                    pass
            await ws.send(json.dumps(msg, ensure_ascii=False))
            await ws.close(code=1000, reason="health probe")
            return
        verbose = qs.get("verbose", ["0"])[0] == "1"
        vram, ram = self._free()
        with self.lock:
            why = overload_reason(len(self.active), self.max_sessions, vram, ram, self.min_vram_gb, self.min_ram_gb)
            if why is None:
                sid = "f2-" + uuid.uuid4().hex[:10]
                self.active[sid] = None
        if why is not None:                       # 1013 = Try Again Later (WebSocket's 503)
            self.refused += 1
            await ws.send(json.dumps({"type": "error", "error": why.split(":")[0], "reason": why,
                                      "max_sessions": self.max_sessions, "retry_after_s": 5}))
            await ws.close(code=1013, reason=why[:120])
            return
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue(maxsize=OUT_QUEUE_MAX)
        pending_out = deque()
        pending_lock = threading.Lock()
        pending_wakeup = False
        output_drops = 0
        last_output_trace = 0

        def send_threadsafe(m):
            nonlocal pending_wakeup, output_drops
            with pending_lock:
                if m is None:
                    # The sentinel must always get through during teardown.
                    if len(pending_out) >= OUT_QUEUE_MAX:
                        pending_out.popleft()
                        output_drops += 1
                    pending_out.append(None)
                elif len(pending_out) >= OUT_QUEUE_MAX:
                    # Keep the newest audio, but retain JSON while there is any disposable audio to evict.
                    if isinstance(m, (bytes, bytearray, memoryview)):
                        for i, old in enumerate(pending_out):
                            if isinstance(old, (bytes, bytearray, memoryview)):
                                del pending_out[i]
                                pending_out.append(m)
                                output_drops += 1
                                break
                        else:
                            output_drops += 1
                    else:
                        output_drops += 1
                else:
                    pending_out.append(m)
                if not pending_wakeup:
                    pending_wakeup = True
                    loop.call_soon_threadsafe(drain_pending)

        def drain_pending():
            nonlocal pending_wakeup, output_drops, last_output_trace
            for _ in range(OUT_QUEUE_MAX):
                with pending_lock:
                    if not pending_out:
                        pending_wakeup = False
                        break
                    m = pending_out.popleft()
                if m is None:
                    try:
                        out_q.put_nowait(None)
                    except asyncio.QueueFull:
                        out_q.get_nowait()
                        out_q.put_nowait(None)
                    continue
                _, dropped = offer_output(out_q, m)
                if dropped:
                    output_drops += 1
            else:
                with pending_lock:
                    if pending_out:
                        loop.call_soon(drain_pending)
                    else:
                        pending_wakeup = False
            if runner is not None and output_drops and (output_drops == 1 or output_drops - last_output_trace >= 16):
                last_output_trace = output_drops
                tr = getattr(runner.p, "tr", None)
                if tr is not None:
                    tr.emit("audio.output_overrun", runner.steps, dropped=output_drops,
                            queue_chunks=out_q.qsize())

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
            turn_profile = str(start.get("turn_profile") or "balanced")
            from hybrid.control.profiles import profile_names
            if turn_profile not in profile_names():
                raise ValueError(f"unknown turn profile {turn_profile!r}; choose one of {list(profile_names())}")
            kwargs = {"turn_profile": turn_profile}
            if sc:
                kwargs["scenario"] = sc
            try:
                params = inspect.signature(self.make_pipeline).parameters.values()
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
                accepts = accepts_kwargs or any(k in inspect.signature(self.make_pipeline).parameters for k in kwargs)
            except (TypeError, ValueError):
                accepts = True
            if not accepts:
                kwargs = {}
            p = await loop.run_in_executor(None, lambda: self.make_pipeline(
                sid, lang, voice, start.get("system_prompt"), sink, **kwargs))
            from hybrid.audio.playout import Resampler
            framed = start.get("audio_framing") == "seq-v1"
            runner = SessionRunner(p, send_threadsafe, Resampler(p.talker.sr, OUT_SR), Resampler(in_rate, 16000),
                                   in_rate, framed=framed)
            send_threadsafe(json.dumps({"type": "session.created", "session_id": sid, "language": lang, "voice": voice,
                                        "mode": "hybrid", "input_rate": in_rate, "output_rate": OUT_SR,
                                        "turn_profile": turn_profile,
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
                    elif t == "client.metrics" and runner is not None:
                        # Browser diagnostics are bounded and informational only; they never affect audio pacing.
                        tr = getattr(runner.p, "tr", None)
                        if tr is not None:
                            out = d.get("output") if isinstance(d.get("output"), dict) else {}
                            cap = d.get("capture") if isinstance(d.get("capture"), dict) else {}
                            rtc = cap.get("rtc") if isinstance(cap.get("rtc"), dict) else {}
                            tr.emit("audio.client", runner.steps,
                                    output={k: out[k] for k in ("baseLatencyMs", "outputLatencyMs", "underruns",
                                                                "underrunMs", "avgLatencyMs", "maxLatencyMs",
                                                                "prebufferMs") if k in out},
                                    capture={k: cap[k] for k in ("sentSeconds", "droppedChunks", "workletDroppedChunks",
                                                                  "wsDrops", "micPeak", "inputRatio", "captureAgeMs",
                                                                  "captureToSendMs", "captureIntervalMs", "lastSeq") if k in cap},
                                    rtc={k: rtc[k] for k in ("jitterMs", "packetsLost", "concealedSamples",
                                                             "concealmentRate", "jitterBufferMs", "rttMs") if k in rtc})
                    elif t == "tool.confirm" and runner is not None:
                        ok = runner.p.confirm_tool(str(d.get("confirmation_id", "")))
                        send_threadsafe(json.dumps({"type": "tool.confirmed", "ok": ok,
                                                    "confirmation_id": d.get("confirmation_id")}))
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

    def _free(self):
        if self.resources is None:
            return None, None
        try:
            return self.resources()
        except Exception:  # noqa: BLE001 - a failed measurement never refuses a session
            return None, None

    def health(self) -> tuple:
        """(HTTP status, JSON body) of GET /health: 200 when a new session would be admitted, 503 when not."""
        vram, ram = self._free()
        why = overload_reason(len(self.active), self.max_sessions, vram, ram, self.min_vram_gb, self.min_ram_gb)
        body = {"status": "ok" if why is None else why.split(":")[0], "reason": why, "sessions": len(self.active),
                "max_sessions": self.max_sessions, "refused": self.refused,
                "free_vram_gb": None if vram is None else round(vram, 2),
                "free_ram_gb": None if ram is None else round(ram, 2)}
        if self.talker_stats is not None:
            try:
                st = dict(self.talker_stats())
                body["talker"] = {k: st.get(k) for k in ("cap", "vram_langs", "resident", "loading", "queued", "host",
                                                         "loads", "evictions", "queue_wait_ms_max", "wait_ms_max")}
            except Exception:  # noqa: BLE001 - the health answer never fails on the stats
                pass
        return (200 if why is None else 503), body

    def _http(self, connection, request):
        """Plain HTTP on the WebSocket port: GET /health (a load balancer's check); everything else goes on to the
        WebSocket handshake."""
        if urlparse(request.path).path.rstrip("/") != "/health":
            return None
        from http import HTTPStatus
        code, body = self.health()
        r = connection.respond(HTTPStatus(code), json.dumps(body) + "\n")
        r.headers["Content-Type"] = "application/json"
        if code != 200:
            r.headers["Retry-After"] = "5"
        return r

    async def serve(self, host: str, port: int, ready=None):
        import websockets
        async with websockets.serve(self.handler, host, port, max_size=2 ** 24, process_request=self._http):
            if ready:
                ready()
            await asyncio.Future()
