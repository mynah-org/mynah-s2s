import numpy as np

from frankenstein2.ears.guard import GuardedEarsLink


class Inner:
    def __init__(self, events=None):
        self.events = events or []
        self.pushed = []
        self.resets = []

    def open(self): pass
    def close(self): pass
    def request_reset(self, keep_turn=False): self.resets.append(keep_turn)
    def push(self, u, a, mode): self.pushed.append((len(u), mode))
    def poll(self):
        out, self.events = self.events, []
        return out


def test_guard_drops_early_endpoint_and_emits_after_silence():
    inner = Inner([{"events": [{"kind": "ENDPOINT", "k": 4}], "pieces": []}])
    g = GuardedEarsLink(inner, hangover_ms=400, min_speech_ms=160)
    loud = np.ones(1280, np.float32)
    quiet = np.zeros(1280, np.float32)
    for _ in range(4):
        g.push(loud, quiet, "auto")
    assert g.poll() == []                      # endpoint while the user is still speaking is dropped
    for _ in range(5):
        g.push(quiet, quiet, "auto")
    out = g.poll()
    assert out and out[0]["events"][0]["kind"] == "ENDPOINT"
    assert out[0]["events"][0]["k"] >= 0


def test_guard_ignores_silence_only():
    g = GuardedEarsLink(Inner(), hangover_ms=400, min_speech_ms=160)
    quiet = np.zeros(1280, np.float32)
    for _ in range(20):
        g.push(quiet, quiet, "auto")
    assert g.poll() == []


def test_reset_clears_guard():
    inner = Inner()
    g = GuardedEarsLink(inner)
    g.request_reset(True)
    assert inner.resets == [True]
