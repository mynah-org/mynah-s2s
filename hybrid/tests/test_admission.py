"""The server refuses a session before memory runs out, and says so (close code 1013, GET /health 503)."""
import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from hybrid.server.multi import MultiServer, host_ram_available_gb, overload_reason


def test_overload_reasons():
    assert overload_reason(1, 4) is None
    assert overload_reason(4, 4).startswith("busy")
    assert overload_reason(1, 4, free_vram_gb=1.5, min_vram_gb=2.0).startswith("overloaded: 1.5 GB GPU")
    assert overload_reason(1, 4, free_ram_gb=0.4, min_ram_gb=1.0).startswith("overloaded: 0.4 GB host")
    assert overload_reason(1, 4, free_vram_gb=None, free_ram_gb=None, min_vram_gb=2, min_ram_gb=1) is None
    assert overload_reason(1, 4, free_vram_gb=1.0, min_vram_gb=0) is None          # 0 = no margin


def server(free=(30.0, 8.0), active=0, max_sessions=4):
    s = MultiServer(lambda *a, **k: None, max_sessions=max_sessions, resources=lambda: free,
                    min_vram_gb=2.0, min_ram_gb=1.0)
    s.active = {f"s{i}": None for i in range(active)}
    return s


def test_health_is_200_with_room_and_503_without():
    code, body = server().health()
    assert code == 200 and body["status"] == "ok" and body["free_vram_gb"] == 30.0
    code, body = server(free=(1.0, 8.0)).health()
    assert code == 503 and body["status"] == "overloaded" and "GPU" in body["reason"]
    code, body = server(active=4).health()
    assert code == 503 and body["status"] == "busy"


def test_a_failed_measurement_never_refuses():
    s = MultiServer(lambda *a, **k: None, resources=lambda: 1 / 0, min_vram_gb=2.0)
    assert s.health()[0] == 200


class FakeWS:
    def __init__(self, path="/v1/session"):
        self.request = NS(path=path)
        self.sent, self.closed = [], None

    async def send(self, m):
        self.sent.append(json.loads(m))

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)


def test_an_overloaded_server_refuses_with_1013_and_a_reason():
    s = server(free=(0.5, 8.0))
    ws = FakeWS()
    asyncio.run(s.handler(ws))
    assert ws.closed[0] == 1013 and ws.sent[0]["error"] == "overloaded" and ws.sent[0]["retry_after_s"] == 5
    assert s.refused == 1 and not s.active


def test_http_health_route():
    s = server(free=(0.5, 8.0))

    class Conn:
        def respond(self, status, text):
            return NS(status=status, text=text, headers={})
    r = s._http(Conn(), NS(path="/health"))
    assert int(r.status) == 503 and r.headers["Retry-After"] == "5" and json.loads(r.text)["status"] == "overloaded"
    assert s._http(Conn(), NS(path="/v1/session")) is None                         # the WebSocket handshake


def test_host_ram_reading_is_a_number_or_none():
    v = host_ram_available_gb()
    assert v is None or v > 0


def test_health_carries_the_talker_cache_and_never_fails_on_it():
    s = server()
    s.talker_stats = lambda: {"cap": "hard", "vram_langs": 3, "resident": ["it", "en", "fr"], "queued": ["de"]}
    code, body = s.health()
    assert code == 200 and body["talker"]["cap"] == "hard" and body["talker"]["queued"] == ["de"]
    s.talker_stats = lambda: 1 / 0
    assert s.health()[0] == 200


def test_soak_helpers():
    from hybrid.lab.soak import parse_cases, pct
    assert parse_cases("4x3,16x15,8") == [(4, 3), (16, 15), (8, 1)]
    assert pct([300, 100, 200, 900], .5) == 300 and pct([], .5) is None and pct([5], .95) == 5


def test_soak_breaks_a_turn_into_asr_llm_tts():
    from hybrid.lab.soak import breakdown
    ev = [("s", 10.0, "ears.event"), ("s", 10.3, "asr.turn"), ("s", 10.31, "llm.request"), ("s", 10.6, "llm.text"),
          ("s", 10.65, "tts.segment"), ("s", 10.8, "tts.first_audio"), ("s", 10.9, "tts.first_audio"),
          ("t", 11.0, "ears.event"), ("t", 11.1, "asr.turn"), ("t", 11.1, "llm.request"), ("t", 11.2, "llm.decided"),
          ("t", 11.25, "tts.segment"), ("t", 11.4, "tts.first_audio")]
    b = breakdown(ev)
    assert len(b) == 2                                   # one row per turn (the second first_audio is not a turn)
    assert b[0] == {"asr": 300.0, "llm": 290.0, "tts": 150.0, "total": 800.0}
    assert b[1]["llm"] == 100.0 and b[1]["total"] == 400.0


def test_soak_counts_stream_gaps_per_session():
    """A session without any underrun still counts (its engine.session event), so the mean is per session."""
    from hybrid.lab.soak import stream_gaps
    rows = [("a", "engine.session"), ("a", "audio.underrun"), ("a", "audio.underrun"), ("a", "audio.underrun"),
            ("b", "engine.session"), ("b", "tts.cancel")]
    assert stream_gaps(rows) == {"underruns_per_session": 1.5, "cancels": 1, "sessions": 2}
    assert stream_gaps([]) == {"underruns_per_session": 0.0, "cancels": 0, "sessions": 0}


def test_input_level_reports_what_the_microphone_sends():
    import numpy as np
    from hybrid.server.multi import input_level
    assert input_level(np.zeros(0, np.float32)) == {"peak": 0.0, "rms_dbfs": None}
    assert input_level(np.zeros(16000, np.float32)) == {"peak": 0.0, "rms_dbfs": None}
    x = np.full(16000, 0.1, np.float32)
    assert input_level(x) == {"peak": 0.1, "rms_dbfs": -20.0}


def test_real_time_ratio_and_input_queue_are_bounded():
    from hybrid.server.multi import INPUT_QUEUE_MAX, real_time_ratio
    assert real_time_ratio(5.0, 5.0) == 1.0 and real_time_ratio(2.0, 4.0) == 0.5
    assert INPUT_QUEUE_MAX <= 256


def test_framed_input_audio_detects_a_gap_and_keeps_legacy_pcm():
    import numpy as np
    from hybrid.server.multi import pack_input_frame, unpack_input_frame
    pcm = np.zeros(320, "<i2").tobytes()
    frame = pack_input_frame(7, pcm)
    assert unpack_input_frame(frame) == (7, 320, pcm)
    with pytest.raises(ValueError):
        unpack_input_frame(frame[:-2])


def test_output_queue_drops_audio_but_preserves_json_when_full():
    import asyncio
    from hybrid.server.multi import OUT_QUEUE_MAX, offer_output
    q = asyncio.Queue(maxsize=2)
    q.put_nowait(b"old")
    q.put_nowait("event")
    assert offer_output(q, b"new") == (True, True)
    assert q.get_nowait() == "event" and q.get_nowait() == b"new"
    assert OUT_QUEUE_MAX < 512


def test_session_runner_traces_the_input_level_every_few_seconds():
    import numpy as np
    from hybrid.server import multi

    class Tr:
        def __init__(self): self.ev = []
        def emit(self, ev, k=None, **f): self.ev.append((ev, f))

    r = multi.SessionRunner(NS(sid="s", tr=Tr()), lambda m: None, None, lambda x: x)
    for _ in range(6):
        r._report_input(np.full(16000, 0.1, np.float32))
    ev = r.p.tr.ev
    assert [e for e, _ in ev] == ["audio.input"] and ev[0][1]["seconds"] == 5.0 and ev[0][1]["rms_dbfs"] == -20.0


def test_session_runner_flushes_short_input_sessions_with_final_marker():
    import numpy as np
    from hybrid.server import multi

    class Tr:
        def __init__(self): self.ev = []
        def emit(self, ev, k=None, **f): self.ev.append((ev, f))

    p = NS(sid="s", tr=Tr())
    r = multi.SessionRunner(p, lambda m: None, None, lambda x: x)
    r._report_input(np.full(320, 0.1, np.float32))
    r._report_input(force=True)
    assert len(p.tr.ev) == 1 and p.tr.ev[0][1]["final"] is True
    assert p.tr.ev[0][1]["seconds"] == 0.0


def test_framed_session_runner_inserts_missing_audio_time():
    import numpy as np
    from hybrid.server import multi

    class Tr:
        def __init__(self): self.ev = []
        def emit(self, ev, k=None, **f): self.ev.append((ev, f))

    class P:
        def __init__(self): self.sid, self.tr, self.steps = "s", Tr(), []
        def step(self, x): self.steps.append(x); return {"audio": np.zeros(len(x), np.float32)}
        def close(self): pass

    p = P()
    r = multi.SessionRunner(p, lambda m: None, lambda x: x, lambda x: x, framed=True)
    pcm = np.zeros(320, "<i2").tobytes()
    r.push(multi.pack_input_frame(0, pcm)); r.push(multi.pack_input_frame(2, pcm))
    r.push(multi.pack_input_frame(3, pcm)); r.push(multi.pack_input_frame(4, pcm)); r.end("test")
    r.run()
    assert r.input_gap_frames == 1 and r.input_gap_s == 0.02 and len(p.steps) == 1
