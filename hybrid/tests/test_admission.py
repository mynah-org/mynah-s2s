"""The server refuses a session before memory runs out, and says so (close code 1013, GET /health 503)."""
import asyncio
import json
from types import SimpleNamespace as NS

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
