"""The phoneme talker inside the single runtime (hybrid/runtime.py): one process owns the GPU, the scheduler runs the
ears, the LLM and this talker in turn, as with the delta talker.

The model is the continuous sampler (batch.ContinuousPhonemeTTS: fixed slots, rows joining between steps, CUDA
graph, int4 weights by default); text -> IPA comes from the model's word tables (frontend.LexiconG2P), so nothing
GPL is imported here. The client side is the same ``PocketTalker`` as for the other talkers: ``send`` / ``poll`` /
``wait`` with the JSON-lines ops (voice, say, cancel, mem, close); events go to per-session boxes.

``ahead_s``: a step is skipped while every live row already has that much audio ahead of real time, so the ears and
the LLM get the GPU (the scheduler gives the talker a turn every loop)."""

from __future__ import annotations

import collections
import sys
import threading
import time


def chunk_text(text: str, ntok, budget: int) -> list:
    """A text the model's KV slot cannot hold in one row -> pieces it can, in order (pure): cut at sentence marks,
    then at commas, then between words (halves); neighbours are packed back together while they fit. ``ntok(t)``:
    the model's token count of piece t. As the delta talker's chunker (tts/pocket/own.py split_sentences), whose
    pieces always fit a slot."""
    import re
    text = (text or "").strip()
    if not text or ntok(text) <= budget:
        return [text] if text else []
    parts = [p for p in re.split(r"(?<=[.!?;:。！？።])\s+", text) if p]
    if len(parts) == 1:
        parts = [p for p in re.split(r"(?<=[,،、፣])\s+", text) if p]
    if len(parts) == 1:
        words = text.split()
        if len(words) == 1:
            return [text]                                  # one word longer than a slot: the caller reports it
        h = len(words) // 2
        parts = [" ".join(words[:h]), " ".join(words[h:])]
    out = []
    for p in parts:
        out += chunk_text(p, ntok, budget)
    packed: list = []
    for p in out:
        if packed and ntok(packed[-1] + " " + p) <= budget:
            packed[-1] += " " + p
        else:
            packed.append(p)
    return packed


class InProcPhonemeTalker:  # pragma: no cover - torch / weights (the pure parts are tested through FakeCT)
    def __init__(self, sched, tts, front, langs, voices: dict, resolve_voice, slots: int = 8, capacity: int = 768,
                 graphs: bool = True, precision: str = "w4", ahead_s: float = 1.5, ct=None, boxes=None):
        from hybrid.runtime import _Boxes
        self.s, self.tts, self.front, self.langs = sched, tts, front, tuple(langs)
        self.voices, self.resolve_voice = voices, resolve_voice
        self.sr = getattr(tts, "sr", 24000) or 24000
        if ct is None:
            from .batch import ContinuousPhonemeTTS
            ct = ContinuousPhonemeTTS(tts, slots=slots, capacity=capacity, graphs=graphs, precision=precision)
        self.ct = ct
        self.box = boxes or _Boxes()
        self.ahead_s = ahead_s
        self.waiting: collections.deque = collections.deque()     # (meta, ipa, voice latents)
        self.live: dict = {}                                       # (ss, sid) -> row info
        self.floor: dict = {}
        self.lock = threading.Lock()
        self.open_lock = threading.Lock()
        self.ready = {"ev": "ready", "inproc": True, "backend": "phoneme-pocket", "languages": list(self.langs),
                      "precision": precision, "slots": slots}
        self.stats = {"steps": 0, "paced": 0, "rows": 0}

    # client side (PocketProc interface)
    def send(self, m):
        if m.get("op") == "cancel":
            with self.lock:
                self.floor[m["ss"]] = max(self.floor.get(m["ss"], 0), int(m["epoch"]))
            self.s.kick()
            return
        self.s.submit(("talker", m))

    def poll(self, ss):
        return self.box.poll(ss)

    def wait(self, ev, timeout=300.0, pred=None):
        return self.box.wait(ev, timeout, pred)

    def close(self):
        pass

    def preload(self, lang, timeout=600.0):
        return self._latents("", lang)

    # scheduler side
    def _latents(self, voice, lang):
        return self.tts.voice_latents(self.resolve_voice(voice or "", lang, self.voices))

    def _cancelled(self, m, floor) -> bool:
        return int(m.get("epoch", 0)) < floor.get(m["ss"], 0)

    def control(self, m):
        op = m.get("op")
        if op == "voice":
            try:
                if m["lang"] not in self.langs:
                    raise ValueError(f"language {m['lang']!r} not served (served: {list(self.langs)})")
                t0 = time.monotonic()
                self._latents(m.get("voice", ""), m["lang"])
                self.box.put(None, {"ev": "voice", "id": m.get("id"), "lang": m["lang"], "sr": self.sr,
                                    "load_s": round(time.monotonic() - t0, 3)})
            except Exception as e:  # noqa: BLE001
                self.box.put(None, {"ev": "error", "op": "voice", "id": m.get("id"),
                                    "error": f"{type(e).__name__}: {e}"})
        elif op == "say":
            ss = m["ss"]
            try:
                if m["lang"] not in self.langs:
                    raise ValueError(f"language {m['lang']!r} not served (served: {list(self.langs)})")
                lang = m["lang"]
                be = self.front.backend(lang)
                n0 = getattr(be, "oov", 0)
                lat = self._latents(m.get("voice", ""), lang)
                text = m.get("text", "")
                budget = self.ct.cap - self.tts.max_frames - 3 - int(lat.shape[0])   # text tokens a slot holds
                pieces = chunk_text(text, lambda t: len(self.tts.tokens(self.front.ipa(t, lang))), budget) \
                    if budget > 0 else [text]
                ipas = [x for x in (self.front.ipa(p, lang) for p in pieces) if x]
                k = getattr(be, "oov", 0) - n0
                if k > 0:                                    # words the table lacks (dropped or sent to a fallback)
                    self.stats["oov"] = self.stats.get("oov", 0) + k
                    print(f"PHONEME_OOV {lang} {' '.join(be.oov_words[-k:])}", file=sys.stderr, flush=True)
                self.stats["words"] = self.stats.get("words", 0) + len((text or "").split())
                if not ipas:
                    from hybrid.tts.phonemes.frontend import words_of
                    if words_of(text):                       # words, none readable: an error, never a silent "done"
                        self.stats["unreadable"] = self.stats.get("unreadable", 0) + 1
                        raise ValueError(f"no word of the text could be phonemized ({lang}): {text[:120]!r}")
                    self.box.put(ss, {"ev": "done", "ss": ss, "sid": m["sid"], "cancelled": False, "audio_s": 0.0,
                                      "first_audio_ms": None})  # punctuation / symbols only: nothing to say
                    return
                if len(ipas) > 1:
                    self.stats["chunked"] = self.stats.get("chunked", 0) + 1
                meta = dict(m, t_arr=time.monotonic(), _rest=collections.deque(ipas[1:]), _lat=lat)
                self.waiting.append((meta, ipas[0], lat))
            except Exception as e:  # noqa: BLE001
                self.box.put(ss, {"ev": "error", "ss": ss, "sid": m.get("sid"), "error": f"{type(e).__name__}: {e}"})
        elif op == "mem":
            self.box.put(None, {"ev": "mem", "id": m.get("id"), **self.s.mem(), **self.stats,
                                "slots_busy": sum(1 for k in self.ct.keys if k is not None),
                                "waiting": len(self.waiting)})
        elif op == "close":
            ss = m["ss"]
            self.waiting = collections.deque(w for w in self.waiting if w[0]["ss"] != ss)
            for k in list(self.live):
                if k[0] == ss:
                    self.ct.stop(k)

    def _done(self, k, r, cancelled):
        m = r["m"]
        self.box.put(m["ss"], {"ev": "done", "ss": m["ss"], "sid": m["sid"], "cancelled": cancelled,
                               "audio_s": round(r["n"] / self.sr, 2),
                               "first_audio_ms": round(r["first"] * 1e3, 1) if r["first"] is not None else None})

    def run(self, budget_ms: float) -> bool:
        with self.lock:
            floor = dict(self.floor)
        did = False
        while self.waiting and self._cancelled(self.waiting[0][0], floor):
            m = self.waiting.popleft()[0]
            self.box.put(m["ss"], {"ev": "done", "ss": m["ss"], "sid": m["sid"], "cancelled": True, "audio_s": 0.0,
                                   "first_audio_ms": None})
            did = True
        stopping = False
        for k, r in self.live.items():
            if not r["stopping"] and self._cancelled(r["m"], floor):
                self.ct.stop(k)
                r["stopping"] = stopping = True
        while self.waiting and self.ct.can_admit():
            m, ipa, lat = self.waiting[0]
            k = (m["ss"], m["sid"])
            try:
                self.ct.admit(k, ipa, lat)
            except ValueError as e:                          # this text alone cannot fit: fail it, keep the rest
                self.waiting.popleft()
                self.box.put(m["ss"], {"ev": "error", "ss": m["ss"], "sid": m["sid"], "error": str(e)[:300]})
                continue
            self.waiting.popleft()                           # a later piece of a text carries the earlier ones' audio
            self.live[k] = {"m": m, "first": m.get("_first"), "t0a": m.get("_t0a"), "n": m.get("_n", 0),
                            "stopping": False}
            self.stats["rows"] += 1
            did = True
        if not self.ct.busy():
            return did
        t_end = time.monotonic() + budget_ms / 1e3
        while self.ct.busy():
            now = time.monotonic()
            if not stopping and not (self.waiting and self.ct.can_admit()) and self.live:
                ahead = min((r["n"] / self.sr - (now - r["t0a"])) if r["t0a"] else 0.0 for r in self.live.values())
                if ahead > self.ahead_s:                     # every row is far enough ahead: let the others run
                    self.stats["paced"] += 1
                    break
            for k, ev, x in self.ct.step():
                r = self.live.get(k)
                if r is None:
                    continue
                m = r["m"]
                if ev == "audio":
                    if r["stopping"]:
                        continue
                    if r["first"] is None:
                        r["first"] = time.monotonic() - m["t_arr"]
                        r["t0a"] = time.monotonic()
                    r["n"] += len(x)
                    self.box.put(m["ss"], {"ev": "audio", "ss": m["ss"], "sid": m["sid"], "pcm": x})
                else:
                    self.live.pop(k)
                    cancelled = bool(x.get("stopped")) or r["stopping"]
                    rest = m.get("_rest")
                    if rest and not cancelled:               # the text's next piece, before anything else
                        m.update(_first=r["first"], _t0a=r["t0a"], _n=r["n"])
                        self.waiting.appendleft((m, rest.popleft(), m["_lat"]))
                    else:
                        self._done(k, r, cancelled=cancelled)
            self.stats["steps"] += 1
            did = True
            stopping = False
            if time.monotonic() >= t_end or (self.waiting and self.ct.can_admit()):
                break
        return did
