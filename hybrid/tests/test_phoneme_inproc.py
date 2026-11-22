"""The in-process phoneme talker's bookkeeping (admission, pacing, cancel, events) with a fake continuous sampler."""
import numpy as np

from hybrid.tts.phonemes.inproc import InProcPhonemeTalker, chunk_text


class FakeCT:
    """Slots that each speak ``frames`` frames of 1920 samples, then end (the ContinuousPhonemeTTS API)."""

    def __init__(self, slots=2, frames=3):
        self.cap = 768
        self.keys = [None] * slots
        self.left = [0] * slots
        self.stopped = [False] * slots
        self.frames, self.steps, self.admitted = frames, 0, []

    def can_admit(self):
        return None in self.keys

    def busy(self):
        return any(k is not None for k in self.keys)

    def admit(self, k, ipa, lat):
        if ipa == "too long":
            raise ValueError("does not fit")
        b = self.keys.index(None)
        self.keys[b], self.left[b], self.stopped[b] = k, self.frames, False
        self.admitted.append(k)
        return True

    def stop(self, k):
        for b, x in enumerate(self.keys):
            if x == k:
                self.left[b], self.stopped[b] = 0, True

    def step(self):
        self.steps += 1
        out = []
        for b, k in enumerate(self.keys):
            if k is None:
                continue
            if self.left[b] > 0:
                self.left[b] -= 1
                out.append((k, "audio", np.zeros(1920, np.float32)))
            if self.left[b] == 0:
                out.append((k, "end", {"frames": self.frames, "stopped": self.stopped[b]}))
                self.keys[b] = None
        return out


class FakeSched:
    def __init__(self):
        self.items = []

    def submit(self, x):
        self.items.append(x)

    def kick(self):
        pass

    def mem(self):
        return {}


class FakeLat:
    shape = (62, 32)

    def __init__(self, path):
        self.path = path


class FakeTTS:
    sr = 24000
    max_frames = 375

    def voice_latents(self, path):
        return FakeLat(path)

    def tokens(self, ipa):
        return ipa.split()                     # one token per word: easy budgets in the tests


class FakeFront:
    def backend(self, lang):
        return self

    def ipa(self, text, lang):
        return {"": "", "!": ""}.get(text, text)


def make(slots=2, frames=3, ahead_s=10.0):
    s = FakeSched()
    t = InProcPhonemeTalker(s, FakeTTS(), FakeFront(), ["it", "en"], {}, lambda v, lang, vs: v or f"{lang}.wav",
                            ahead_s=ahead_s, ct=FakeCT(slots, frames))
    return t, s


def say(t, ss, sid, text, lang="it", epoch=0):
    t.control({"op": "say", "ss": ss, "sid": sid, "lang": lang, "text": text, "epoch": epoch})


def drain(t, n=50):
    for _ in range(n):
        t.run(1000.0)


def test_sessions_of_different_languages_share_the_slots_and_finish():
    t, _ = make(slots=2)
    say(t, "a", "a1", "ciao", "it")
    say(t, "b", "b1", "hello", "en")
    say(t, "c", "c1", "salve", "it")           # waits for a free slot
    drain(t)
    for ss, sid in (("a", "a1"), ("b", "b1"), ("c", "c1")):
        ev = t.poll(ss)
        assert [e["ev"] for e in ev] == ["audio"] * 3 + ["done"]
        assert ev[-1]["sid"] == sid and not ev[-1]["cancelled"] and ev[-1]["audio_s"] == 0.24
    assert t.ct.admitted == [("a", "a1"), ("b", "b1"), ("c", "c1")]


def test_unserved_language_empty_text_and_unfitting_text():
    t, _ = make()
    say(t, "a", "a1", "bonjour", "fr")
    say(t, "a", "a2", "!")
    say(t, "a", "a3", "too long")
    drain(t)
    ev = t.poll("a")
    assert ev[0]["ev"] == "error" and "not served" in ev[0]["error"]
    assert ev[1] == {"ev": "done", "ss": "a", "sid": "a2", "cancelled": False, "audio_s": 0.0, "first_audio_ms": None}
    assert ev[2]["ev"] == "error" and ev[2]["sid"] == "a3"


def test_cancel_stops_a_live_row_and_drops_a_waiting_one():
    t, s = make(slots=1, frames=50)
    say(t, "a", "a1", "uno", epoch=0)
    say(t, "a", "a2", "due", epoch=0)          # waiting behind a1
    t.run(0.0)                                  # one step: a1 is speaking
    t.send({"op": "cancel", "ss": "a", "epoch": 1})
    drain(t)
    ev = t.poll("a")
    done = [e for e in ev if e["ev"] == "done"]
    assert {e["sid"]: e["cancelled"] for e in done} == {"a1": True, "a2": True}
    assert t.ct.admitted == [("a", "a1")]


def test_pacing_skips_steps_once_every_row_is_ahead():
    t, _ = make(slots=1, frames=1000, ahead_s=0.1)
    say(t, "a", "a1", "lungo")
    t.run(1000.0)                               # admits, steps until the row is 0.1 s ahead, then yields
    n = t.ct.steps
    assert 1 <= n <= 3 and t.stats["paced"] >= 1
    t.run(1000.0)
    assert t.ct.steps == n                      # still ahead: no step


def test_voice_and_mem_reply_on_the_shared_box():
    t, _ = make()
    t.control({"op": "voice", "id": "a", "lang": "it", "voice": ""})
    assert t.wait("voice", 1.0)["lang"] == "it"
    t.control({"op": "mem", "id": "m"})
    assert t.wait("mem", 1.0)["slots_busy"] == 0


def test_chunk_text_cuts_at_sentences_then_commas_then_words():
    n = lambda t: len(t.split())                                   # noqa: E731
    assert chunk_text("uno due tre", n, 5) == ["uno due tre"]
    assert chunk_text("Uno due tre. Quattro cinque sei.", n, 4) == ["Uno due tre.", "Quattro cinque sei."]
    assert chunk_text("a b, c d, e f", n, 4) == ["a b, c d,", "e f"]
    assert chunk_text("a b c d e f g h", n, 3) == ["a b", "c d", "e f", "g h"]
    assert chunk_text("parolalunghissima", n, 0) == ["parolalunghissima"] and chunk_text("  ", n, 3) == []


def test_a_long_text_is_spoken_in_order_as_pieces_with_one_done():
    t, _ = make(slots=2, frames=2)
    t.ct.cap = 375 + 3 + 62 + 3                                    # a slot holds 3 text tokens (words here)
    say(t, "a", "a1", "uno due tre. quattro cinque sei. sette")
    say(t, "b", "b1", "ciao")
    drain(t)
    ev = t.poll("a")
    assert [e["ev"] for e in ev].count("done") == 1 and ev[-1]["ev"] == "done"
    assert ev[-1]["audio_s"] == round(3 * 2 * 1920 / 24000, 2)    # three pieces, two frames each
    assert [k for k in t.ct.admitted if k[0] == "a"] == [("a", "a1")] * 3 and t.stats["chunked"] == 1
    assert [e["ev"] for e in t.poll("b")][-1] == "done"


def test_words_none_readable_is_an_error_never_a_silent_done():
    class Blind(FakeFront):
        def ipa(self, text, lang):
            return ""                          # a table that reads none of the words
    s = FakeSched()
    t = InProcPhonemeTalker(s, FakeTTS(), Blind(), ["it"], {}, lambda v, lang, vs: v or f"{lang}.wav",
                            ct=FakeCT(2, 3))
    say(t, "a", "a1", "parole illeggibili")
    say(t, "a", "a2", "!")
    drain(t)
    ev = t.poll("a")
    assert ev[0]["ev"] == "error" and ev[0]["sid"] == "a1" and "phonemized" in ev[0]["error"]
    assert ev[1]["ev"] == "done" and ev[1]["sid"] == "a2"
    assert t.stats["unreadable"] == 1
