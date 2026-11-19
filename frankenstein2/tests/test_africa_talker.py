from unittest.mock import Mock

from frankenstein2.tts.procs import AfricaTalker


class FakeProc:
    def __init__(self):
        self.sent = []
        self.open_lock = Mock()
        self.open_lock.__enter__ = Mock(return_value=None)
        self.open_lock.__exit__ = Mock(return_value=None)

    def send(self, m):
        self.sent.append(m)

    def wait(self, ev, timeout=0, pred=None):
        assert ev == "voice"
        return {"ev": "voice", "id": "s1"}

    def poll(self, ss):
        return [{"ev": "audio", "sid": "0:0:0:agent", "pcm": [0.0]},
                {"ev": "done", "sid": "0:0:0:agent", "first_audio_ms": 10}]


def test_africa_talker_protocol():
    p = FakeProc()
    t = AfricaTalker(p, "s1", "sw")
    assert t.sr == 24000
    assert t.chunking == "sentence"
    assert p.sent[0] == {"op": "voice", "id": "s1", "lang": "sw", "voice": ""}
    t.say("0:0:0:agent", "habari", 0)
    assert p.sent[-1]["op"] == "say"
    t.cancel(1)
    assert p.sent[-1] == {"op": "cancel", "ss": "s1", "epoch": 1}
    out = t.poll()
    assert [x["ev"] for x in out] == ["audio", "done"]
    assert t.done_info
