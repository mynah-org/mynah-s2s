"""Optional self-hosted WebRTC transport for the hybrid pipeline.

The normal transport remains :mod:`hybrid.server.multi` over WebSocket. This
adapter is intentionally isolated and imports ``aiohttp``/``aiortc`` only when
the optional server is started. It carries the same session fields and data
events, while WebRTC owns timestamps, jitter and browser audio capture.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from fractions import Fraction

import numpy as np

from .multi import OUT_SR, SessionRunner


def validate_offer(payload: dict) -> tuple[str, str]:
    if not isinstance(payload, dict) or payload.get("type") != "offer" or not payload.get("sdp"):
        raise ValueError("a WebRTC offer with type=offer and sdp is required")
    return str(payload["type"]), str(payload["sdp"])


class WebRtcAudioTrack:
    """Created lazily so importing this module does not require aiortc."""

    def __init__(self, MediaStreamTrack, AudioFrame, MediaStreamError, loop):
        self._base = MediaStreamTrack
        self._frame = AudioFrame
        self._error = MediaStreamError
        self._loop = loop
        self._q = asyncio.Queue(maxsize=32)
        self._pts = 0

    def as_track(self):
        owner = self

        class Track(self._base):
            kind = "audio"

            async def recv(inner):
                payload = await owner._q.get()
                if payload is None:
                    raise owner._error
                frame = owner._frame(format="s16", layout="mono", samples=len(payload) // 2)
                frame.planes[0].update(payload)
                frame.sample_rate = OUT_SR
                frame.pts = owner._pts
                frame.time_base = Fraction(1, OUT_SR)
                owner._pts += len(payload) // 2
                return frame

        return Track()

    def push(self, payload: bytes) -> None:
        def put():
            if self._q.full():
                try:
                    self._q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._q.put_nowait(payload)
            except asyncio.QueueFull:
                pass
        self._loop.call_soon_threadsafe(put)

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._put_end)

    def _put_end(self) -> None:
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except asyncio.QueueEmpty:
                break
        try:
            self._q.put_nowait(None)
        except asyncio.QueueFull:
            pass


class WebRtcServer:
    """aiohttp offer endpoint plus one pipeline per peer connection."""

    def __init__(self, pipeline_factory, host: str = "127.0.0.1", port: int = 0):
        self.pipeline_factory = pipeline_factory
        self.host, self.port = host, int(port)
        self.peers: dict = {}
        try:
            from aiohttp import web
            from aiortc import RTCPeerConnection, RTCSessionDescription, MediaStreamTrack
            from aiortc.mediastreams import MediaStreamError
            from av import AudioFrame
        except ImportError as exc:  # pragma: no cover - optional operator path
            raise RuntimeError("WebRTC transport needs optional dependencies: pip install 'mynah-s2s[webrtc]'") from exc
        self.web, self.RTCPeerConnection, self.RTCSessionDescription = web, RTCPeerConnection, RTCSessionDescription
        self.MediaStreamTrack, self.MediaStreamError, self.AudioFrame = MediaStreamTrack, MediaStreamError, AudioFrame

    async def offer(self, request):
        sid = None
        try:
            body = await request.json()
            typ, sdp = validate_offer(body)
            pc = self.RTCPeerConnection()
            sid = f"rtc-{uuid.uuid4().hex[:12]}"
            session = body.get("session") if isinstance(body.get("session"), dict) else {}
            peer = {"pc": pc, "sid": sid, "dc": None, "pending": [], "runner": None, "pipeline": None,
                    "out": None, "closed": False, "start": session}
            self.peers[sid] = peer

            def emit(payload):
                data = json.dumps(payload, ensure_ascii=False, default=str)
                dc = peer.get("dc")
                if dc is not None and dc.readyState == "open":
                    dc.send(data)
                else:
                    peer["pending"].append(data)

            @pc.on("datachannel")
            def on_datachannel(channel):
                peer["dc"] = channel

                @channel.on("open")
                def on_open():
                    for item in peer["pending"]:
                        channel.send(item)
                    peer["pending"].clear()

                @channel.on("message")
                def on_message(message):
                    if not isinstance(message, str):
                        return
                    try:
                        item = json.loads(message)
                    except json.JSONDecodeError:
                        return
                    if item.get("type") == "tool.confirm" and peer.get("pipeline") is not None:
                        ok = peer["pipeline"].confirm_tool(str(item.get("confirmation_id", "")))
                        emit({"type": "tool.confirmed", "ok": ok, "confirmation_id": item.get("confirmation_id")})
                    elif item.get("type") in {"session.end", "session.cancel"}:
                        asyncio.create_task(self.close_peer(sid, "normal" if item["type"].endswith("end") else "cancel"))

            @pc.on("track")
            def on_track(track):
                if track.kind == "audio":
                    asyncio.create_task(self._run_audio(peer, track, emit))

            @pc.on("connectionstatechange")
            async def on_state():
                if pc.connectionState in {"failed", "closed", "disconnected"}:
                    await self.close_peer(sid, "cancel")

            out = WebRtcAudioTrack(self.MediaStreamTrack, self.AudioFrame, self.MediaStreamError, asyncio.get_running_loop())
            peer["out"] = out
            pc.addTrack(out.as_track())
            await pc.setRemoteDescription(self.RTCSessionDescription(sdp=sdp, type=typ))
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
            return self.web.json_response({"type": pc.localDescription.type, "sdp": pc.localDescription.sdp,
                                           "session_id": sid})
        except ValueError as exc:
            return self.web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:  # pragma: no cover - optional runtime path
            if sid is not None and sid in self.peers:
                await self.close_peer(sid, "cancel")
            return self.web.json_response({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    async def _run_audio(self, peer, track, emit):
        sid = peer["sid"]
        try:
            first = await track.recv()
            rate = int(getattr(first, "sample_rate", 48000) or 48000)
            start = peer.get("start") or {}
            lang = str(start.get("language") or "it")
            voice = str(start.get("voice") or "")
            profile = str(start.get("turn_profile") or "balanced")
            pipeline = await asyncio.get_running_loop().run_in_executor(
                None, lambda: self.pipeline_factory(sid, lang, voice, start.get("system_prompt"),
                                                     lambda ev, data: emit({"type": "event", **data}),
                                                     scenario=start.get("scenario"), turn_profile=profile))
            peer["pipeline"] = pipeline
            from hybrid.audio.playout import Resampler
            runner = SessionRunner(pipeline, peer["out"].push, Resampler(pipeline.talker.sr, OUT_SR),
                                   Resampler(rate, 16000), rate, framed=False)
            peer["runner"] = runner
            emit({"type": "session.created", "session_id": sid, "language": lang, "voice": voice,
                  "mode": "hybrid-webrtc", "input_rate": rate, "output_rate": OUT_SR, "turn_profile": profile})
            runner.start()
            runner.push(self._pcm16(first))
            while True:
                runner.push(self._pcm16(await track.recv()))
        except Exception as exc:
            if not peer.get("closed"):
                emit({"type": "error", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            await self.close_peer(sid, "cancel")

    @staticmethod
    def _pcm16(frame) -> bytes:
        raw = np.asarray(frame.to_ndarray())
        x = raw.reshape(-1)
        if raw.ndim > 1:
            channels = raw.astype(np.float32)
            x = channels.mean(axis=0)
        if x.dtype != np.int16:
            x = np.clip(x, -32768, 32767).astype("<i2")
        return np.asarray(x, dtype="<i2").tobytes()

    async def close_peer(self, sid: str, kind: str = "cancel"):
        peer = self.peers.get(sid)
        if peer is None or peer["closed"]:
            return
        peer["closed"] = True
        runner = peer.get("runner")
        if runner is not None:
            runner.end(kind)
            await asyncio.get_running_loop().run_in_executor(None, runner.join, 60)
            peer["out"].close()
            try:
                peer["dc"].send(json.dumps({"type": "session.closed", "session_id": sid, "kind": kind,
                                             "steps": runner.steps}))
            except Exception:
                pass
        if peer.get("pipeline") is not None:
            peer["pipeline"].close()
        await peer["pc"].close()
        self.peers.pop(sid, None)

    async def serve(self):
        from aiohttp import web
        app = web.Application()
        app.router.add_post("/offer", self.offer)
        app.router.add_get("/health", lambda _: web.json_response({"status": "ok", "sessions": len(self.peers)}))
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        sockets = site._server.sockets if site._server else []
        if sockets:
            self.port = sockets[0].getsockname()[1]
        await asyncio.Future()
