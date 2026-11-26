"""Hybrid engine session pipeline (model-free orchestration; every model sits behind a plugin).

One ``Pipeline`` per session, advanced by ``step(user_pcm16k)`` once per 80 ms input step (the session clock):

  mic 16 kHz ──┐                                   ┌── 2nd ear (agent audio as released, delayed, 16 kHz)
               ▼                                   ▼
          EarsLink: 320 ms hops ──► ears process: streaming Nemotron ASR (transcript pieces) + GRU on layer 15
               │                                        (window regime) + rules -> ENDPOINT / BARGE / BACKCHANNEL
               ▼
          Controller (single writer; intents -> actions; epochs; ears mode = listen | speaking)
               │ REQUEST_REPLY(history)            ▲ LLM text / decided / tool / done
               ▼                                   │
          LLM plugin (Nano + tools + spoken-numbers -> digits)
               │ reply text
               ▼
          Chunker (per talker policy) -> normaliser -> Talker plugin (Pocket / Flash) -> Playout (real-time
          release; flush on cancel; played cursor -> history after barge + 2nd ear) -> transport

Everything here is per session: ears state and language, controller, conversation / history, LLM context and tool
ledger (inside the LLM plugin), chunker + normaliser locale, talker language / voice, playout, epochs. The session
language is set once at open and drives ASR prompt, LLM policy, normaliser, spoken-number parsing, talker language,
holding phrases and backchannels.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .audio.playout import Playout, SecondEar
from .control.continuation import wants_more
from .control.second_pass import SecondPassConfig, Suspicion, TurnAudio, choose
from .control.controller import Controller, ControllerConfig, Intent, St
from .control.profiles import profile_config
from .control.history import Conversation
from .ears.client import UserText
from .text.chunker import Chunker, speech_text
from .tts.base import parse_sid, seg_id

# Fixed phrases per language live in langs.py (built-in table + language.json of a package folder); these dicts are
# the built-in values, kept for callers and tests that read them.
from . import langs as _langs  # noqa: E402

HOLDING = {c: x.phrases["holding"] for c, x in _langs.BUILTIN.items()}
HOLD_REMINDER = {c: x.phrases["reminder"] for c, x in _langs.BUILTIN.items()}
BACKCHANNEL = {c: x.phrases["backchannel"] for c, x in _langs.BUILTIN.items()}
STEP = 1280
_VOICED_DB = -50.0          # an ears frame louder than this has voice (the ears' VAD level, ears/rules.py)


def _tag(p: str) -> bool:
    s = p.strip().replace("\u2581", "")
    return s.startswith("<") and s.endswith(">")


@dataclass
class PipelineConfig:
    lang: str = "it"
    chunking: str | None = None            # None = the talker's policy
    client_delay_steps: int = 1            # transport + client playback buffer, in 80 ms steps
    overlap_grace_frames: int = 6          # speech this close to a turn's end is kept for the next user turn
    trace_frames: bool = True
    barge_assist: bool = True              # echo-aware energy onset + ASR word confirmation (control/barge.py)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    second_pass: SecondPassConfig = field(default_factory=SecondPassConfig)   # uncertain turns re-heard offline
    continuation_hold_steps: int = 10      # an endpoint on a text that wants more (control/continuation.py) waits
                                           # this many steps for more words (0 = off)
    omni: object | None = None             # optional OmniBridge: the turn's text comes from the Omni CTC (African
                                           # profile); it replaces the second pass
    preemptive_llm: bool = False            # optional speculative LLM only; TTS/tools wait for confirmed endpoint
    preemptive_min_words: int = 3
    preemptive_ttl_steps: int = 38           # do not keep a stale speculative job beyond ~3 seconds
    preemptive_max_speech_s: float = 10.0    # long, mutation-prone utterances stay endpoint-confirmed
    preemptive_max_retries: int = 3          # cap speculative restarts while one utterance is still changing
    turn_profile: str = "balanced"          # quick | balanced | patient; transport-safe UX tuning only
    history_max_messages: int = 40
    history_max_chars: int = 12000


@dataclass
class TurnOut:
    epoch: int
    turn: int
    chunker: Chunker
    n_seg: int = 0
    text: str = ""
    segs: list = field(default_factory=list)
    started: bool = False
    played_out_posted: bool = False


class Pipeline:
    def __init__(self, sid: str, ears, llm, talker, cfg: PipelineConfig, tracer):
        ctl_cfg, hold_steps = profile_config(cfg.turn_profile, cfg.controller)
        # A caller that explicitly set the legacy hold value (notably 0 to
        # disable continuation holding) keeps that choice over the profile.
        if cfg.continuation_hold_steps != PipelineConfig.__dataclass_fields__["continuation_hold_steps"].default:
            hold_steps = cfg.continuation_hold_steps
        cfg = replace(cfg, controller=ctl_cfg, continuation_hold_steps=hold_steps)
        self.sid, self.ears, self.llm, self.talker, self.cfg, self.tr = sid, ears, llm, talker, cfg, tracer
        self.omni = cfg.omni
        self.lang = cfg.lang
        self.ctl = Controller(cfg.controller, tracer=tracer)
        self.conv = Conversation(max_context_messages=cfg.history_max_messages, max_context_chars=cfg.history_max_chars)
        self.user = UserText()
        self.playout = Playout(client_delay_steps=cfg.client_delay_steps)
        self.ear = SecondEar(cfg.client_delay_steps, sr_in=talker.sr)
        self.k = 0
        self.turns: dict = {}                  # (epoch, turn) -> TurnOut
        self.bc_n = 0
        self.stats = {"hops": 0, "ears_ms": [], "endpoints": [], "barges": [], "backchannels": [], "cancels": [],
                      "continues": [], "late_asr": []}
        self.closed = False
        from .control.barge import BargeAssist
        self.barge = BargeAssist(min_frames=cfg.controller.interrupt_min_frames,
                                 min_words=cfg.controller.interrupt_min_words)
        self.barge_cand = None
        self.last_ep_frame = None
        self.continues_posted = False
        self.frame_db = {}                     # ears frame -> mic level: a late ASR piece over silence is not speech
        self.sp = Suspicion(cfg.second_pass)
        self.audio = TurnAudio(cfg.second_pass.keep_s)
        self.sp_wait = None                    # an endpoint held for its second ASR pass
        self.ep_hold = None                    # an endpoint held because the text wants a continuation
        self.sp_n = 0
        self.recovery = None                   # text that can be replayed after a false barge-in
        self.preemptive = None                 # speculative chat-only request, promoted only on exact transcript match
        self.preemptive_attempts = 0

    # ------------------------------------------------------------------ lifecycle
    def open(self) -> None:
        self.ears.open()
        self.tr.emit("engine.session", 0, language=self.lang, chunking=self.cfg.chunking or self.talker.chunking,
                     client_delay_steps=self.cfg.client_delay_steps)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            if self.preemptive is not None:
                self.llm.cancel(self.preemptive["rid"])
                self.preemptive = None
            self.llm.cancel(self.ctl.request_id)
            self.talker.cancel(self.ctl.epoch + 1)
        finally:
            self.ears.close()
            if self.omni is not None:
                self.omni.close()

    def confirm_tool(self, confirmation_id: str) -> bool:
        confirm = getattr(self.llm, "confirm", None)
        return bool(confirm and confirm(confirmation_id))

    # ------------------------------------------------------------------ helpers
    def _turn_out(self, epoch=None, turn=None) -> TurnOut:
        key = (self.ctl.epoch if epoch is None else epoch, self.ctl.turn if turn is None else turn)
        if key not in self.turns:
            self.turns[key] = TurnOut(key[0], key[1], Chunker(self.lang, self.cfg.chunking or self.talker.chunking))
        return self.turns[key]

    def _say(self, to: TurnOut, raw: str, speech: str, lane: str = "agent", holding: bool = False) -> None:
        if lane == "bc":
            self.bc_n += 1
            n = 10000 + self.bc_n
        else:
            n = to.n_seg
            to.n_seg += 1
        sid = seg_id(to.epoch, to.turn, n, lane)
        self.playout.register(to.epoch, to.turn, n, lane, raw, holding=holding)
        if lane == "agent":
            to.segs.append(sid)
        self.talker.say(sid, speech, to.epoch)
        self.tr.emit("tts.segment", self.k, sid=sid, lane=lane, holding=holding, text=raw, speech=speech,
                     epoch=to.epoch, turn_id=to.turn)

    # ------------------------------------------------------------------ the step
    def step(self, user: np.ndarray) -> dict:
        k = self.k
        user = np.asarray(user, np.float32)
        if self.omni is not None:
            self.omni.push(user, k)
        asr_delta = []
        heard = self.ear.take()
        self.audio.push(k, user)
        self.ears.push(user, heard, self.ctl.ears_mode)
        if self.cfg.barge_assist:
            self.barge_cand = self.barge.step(k, user, heard,
                                              self.ctl.state is St.SPEAKING and self.playout.audible())
        for r in self.ears.poll():
            self._on_hop(r, k, asr_delta)
        self._maybe_preemptive(k)
        if self.ep_hold is not None:
            self._hold_check(k)
        if self.sp_wait is not None:
            self._second_pass_check(k)
        if self.omni is not None:
            for o in self.omni.poll():
                self.ctl.post(Intent("ENDPOINT", "ears", k,
                                     payload={"text": o.get("text", ""), "frame": o.get("frame")}))
        if self.barge_cand is not None:
            on = self.barge_cand["onset"]
            to = self.turns.get((self.ctl.epoch, self.ctl.turn))
            why = self.barge.decide(self.barge_cand, [{"f": f, "p": p} for f, p in self.user.pieces if f >= on - 1],
                                    agent_text=(to.text if to else "") + " " + self._canned())
            start_boundary = self.ctl.agent_started_k is not None and \
                k - self.ctl.agent_started_k <= self.cfg.controller.start_cooldown
            if why == "long_speech" and start_boundary:
                self.tr.emit("ears.barge_deferred", k, reason="agent_start_boundary",
                             cooldown=self.cfg.controller.start_cooldown)
                why = None
            if why:
                self.stats["barges"].append({"frame": on, "step": k, "by": why})
                self.tr.emit("ears.event", k, kind="BARGE", by=why, onset_frame=on,
                             onset_s=round((k - on + 1) * 0.08, 2), **{x: self.barge_cand[x] for x in
                                                                     ("mic_db", "agent_db", "coupling_db")})
                self.ctl.post(Intent("BARGE", "ears", k, payload={"onset_s": round((k - on + 1) * 0.08, 2),
                                                                  "frame": on, "by": why}))
        for e in self.llm.poll():
            if self.preemptive is not None and e.get("rid") == self.preemptive["rid"]:
                if self.preemptive.get("active"):
                    mapped = dict(e, rid=self.preemptive["promoted_rid"])
                    self._on_llm(mapped, k)
                    if e.get("ev") == "done":
                        self.preemptive = None
                else:
                    self._on_preemptive(e, k)
            else:
                self._on_llm(e, k)
        for e in self.talker.poll():
            self._on_tts(e, k)
        for a in self.ctl.tick(k):
            self._do(a, k)
        self._check_played_out(k)
        mix, agent, info = self.playout.release()
        self.ear.push(agent)
        if info["agent"] or info["bc"]:
            self.tr.emit("audio.release", k, agent=info["agent"], bc=info["bc"], epoch=self.playout.epoch)
        for key, to in self.turns.items():
            if not to.started and key[0] == self.ctl.epoch and \
                    self.playout.turn_first_step(key[0], key[1]) is not None:
                to.started = True
                self.ctl.post(Intent("AUDIO_STARTED", "playout", k + 1, epoch=key[0], payload={"turn": key[1]}))
        if self.playout.underruns and self.playout.underruns[-1]["step"] == k:
            self.tr.emit("audio.underrun", k, missing=self.playout.underruns[-1]["missing"])
        self.k += 1
        return {"audio": mix, "agent": agent, "asr_delta": "".join(asr_delta), "state": self.ctl.state.value}

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def _pre_text(text: str) -> str:
        return " ".join((text or "").casefold().split())

    def _maybe_preemptive(self, k: int) -> None:
        if not self.cfg.preemptive_llm or self.ctl.state is not St.LISTENING:
            return
        text = self.user.pending().strip()
        pending = self.user.pieces[self.user.boundary:]
        if not text or not pending:
            self.preemptive_attempts = 0
            return
        utterance_s = max(0.0, (k - pending[0][0]) * 0.08)
        if utterance_s > self.cfg.preemptive_max_speech_s:
            if self.preemptive is not None:
                self.llm.cancel(self.preemptive["rid"])
                self.preemptive = None
            if self.preemptive_attempts:
                self.tr.emit("llm.preemptive_skipped", k, reason="speech_too_long", speech_s=round(utterance_s, 2))
                self.preemptive_attempts = 0
            return
        if self.preemptive is not None:
            if k - self.preemptive["started_k"] > self.cfg.preemptive_ttl_steps or \
                    self._pre_text(text) != self.preemptive["text"]:
                self.llm.cancel(self.preemptive["rid"])
                self.preemptive = None
            return
        if self.preemptive_attempts >= max(0, self.cfg.preemptive_max_retries):
            return
        if len(text.split()) < self.cfg.preemptive_min_words:
            return
        # Never speculate a tool call: side effects and tool latency must begin only after the endpoint is confirmed.
        if getattr(self.llm, "schemas", None):
            return
        rid = -(k + 1)
        self.preemptive_attempts += 1
        self.preemptive = {"rid": rid, "text": self._pre_text(text), "started_k": k,
                           "events": [], "unsafe": False, "active": False, "done": False}
        self.llm.submit(rid, self.conv.for_llm(self.cfg.history_max_messages, self.cfg.history_max_chars) +
                        [{"role": "user", "content": text}])
        self.tr.emit("llm.preemptive", k, request_id=rid, words=len(text.split()))

    def _on_preemptive(self, e: dict, k: int) -> None:
        p = self.preemptive
        if p is None:
            return
        if e.get("ev") in ("decided", "tool_start", "tool", "waiting"):
            p["unsafe"] = True
            self.llm.cancel(p["rid"])
            self.preemptive = None
            return
        p["events"].append(e)
        if e.get("ev") == "done":
            p["done"] = True

    def _promote_preemptive(self, rid: int, user_text: str, k: int) -> bool:
        p = self.preemptive
        if p is None or p.get("unsafe") or self._pre_text(user_text) != p["text"]:
            if p is not None:
                self.llm.cancel(p["rid"])
                self.preemptive = None
            return False
        source = p["rid"]
        p["active"] = True
        p["promoted_rid"] = rid
        buffered, p["events"] = p["events"], []
        for e in buffered:
            mapped = dict(e, rid=rid)
            self._on_llm(mapped, k)
            if mapped.get("ev") == "done":
                self.preemptive = None
        return True

    def _on_hop(self, r: dict, k: int, asr_delta: list) -> None:
        self.stats["hops"] += 1
        self.stats["ears_ms"].append(r.get("ms"))
        self.tr.emit("ears.hop", k, n=r.get("n"), ms=r.get("ms"), enc_ms=r.get("enc_ms"), win_ms=r.get("win_ms"),
                     lag_steps=k - (4 * r.get("n", 0) + 3))
        for f in r.get("frames", []):
            self.sp.frame(f.get("k", 0), f.get("db"), f.get("mode", "listen"))
            if f.get("db") is not None:
                self.frame_db[f.get("k", 0)] = f["db"]
        if len(self.frame_db) > 400:
            top = max(self.frame_db)
            self.frame_db = {f: d for f, d in self.frame_db.items() if f > top - 200}
        if self.cfg.trace_frames:
            for f in r.get("frames", []):
                self.tr.emit("ears.frame", f.get("k"), **{x: f[x] for x in ("mode", "state", "p_end", "yield_prob",
                                                                          "bc_prob", "hazard", "db") if x in f})
        if r.get("pieces"):
            late_pieces = [p for p in r["pieces"] if self.last_ep_frame is not None and p["f"] > self.last_ep_frame + 2]
            asr_delta.append(self.user.add(r["pieces"]))
            self.sp.pieces([p["f"] for p in r["pieces"] if any(ch.isalnum() for ch in p["p"]) and not _tag(p["p"])])
            to = self.turns.get((self.ctl.epoch, self.ctl.turn))
            self.barge.words(r["pieces"], (to.text if to else "") + " " + self._canned())
            self.tr.emit("asr.piece", k, pieces=[[p["f"], p["p"]] for p in r["pieces"]])
            c = self.ctl
            if c.state is not St.LISTENING and self.last_ep_frame is not None and not self.continues_posted and \
                    any(p["f"] > self.last_ep_frame + 2 and any(ch.isalnum() for ch in p["p"]) and
                        not _tag(p["p"]) and self._voiced_near(p["f"]) for p in r["pieces"]):
                self.continues_posted = True
                late_frames = max(0, max(p["f"] for p in late_pieces) - self.last_ep_frame) if late_pieces else 0
                boundary = late_frames <= self.cfg.controller.edge_cooldown
                self.stats["continues"].append({"step": k, "late_frames": late_frames, "boundary": boundary})
                self.stats["late_asr"].append({"step": k, "late_frames": late_frames})
                self.tr.emit("asr.late", k, endpoint_frame=self.last_ep_frame, late_frames=late_frames,
                             boundary_cooldown=self.cfg.controller.edge_cooldown, boundary=boundary)
                heard = self.playout.turn_first_step(c.epoch, c.turn, holding=False) is not None
                c.post(Intent("USER_CONTINUES", "ears", k, payload={"reply_heard": heard,
                                                                       "late_frames": late_frames,
                                                                       "boundary_cooldown": boundary}))
        for e in r.get("events", []):
            self.tr.emit("ears.event", e.get("k"), kind=e["kind"], **{x: v for x, v in e.items()
                                                                       if x not in ("kind", "k")})
            if e["kind"] == "ENDPOINT":
                self.stats["endpoints"].append({"frame": e["k"], "step": k})
                self.last_ep_frame, self.continues_posted = e["k"], False
                self._endpoint(k, e["k"])
            elif e["kind"] == "BARGE":
                self.stats["barges"].append({"frame": e["k"], "step": k, "onset_s": e.get("onset_s")})
                self.ctl.post(Intent("BARGE", "ears", k, payload={"onset_s": e.get("onset_s", 0.0),
                                                                  "frame": e["k"]}))
            elif e["kind"] == "BACKCHANNEL":
                self.stats["backchannels"].append({"frame": e["k"], "step": k})
                self.ctl.post(Intent("BACKCHANNEL", "ears", k, payload={"frame": e["k"]}))

    def _voiced_near(self, frame: int) -> bool:
        """Whether the microphone had voice around an ASR piece's frame. The ears' decoder can stamp a lagging piece
        on frames after the endpoint that are silent (seen with Igbo and Zulu: a piece at -120 dB): that is not the
        user going on, and cancelling the reply on it leaves the turn waiting for an endpoint that never comes.
        Frames the ears did not report a level for count as voiced (the old behaviour)."""
        dbs = [self.frame_db[f] for f in range(frame - 3, frame + 1) if f in self.frame_db]
        return not dbs or max(dbs) > _VOICED_DB

    def _endpoint(self, k: int, frame: int) -> None:
        """The ears ended the user's turn. A text that wants a continuation ("...e", "...und", a final comma) waits a
        little for more words first: they mean the GRU ended the turn inside a pause, and the ears will end it
        again later; none, and the turn ends as it was."""
        text = self.user.pending()
        n = self.cfg.continuation_hold_steps
        if n and self.ctl.state is St.LISTENING and self.sp_wait is None and wants_more(text, self.lang):
            if self.ep_hold is None:
                self.tr.emit("asr.hold", k, text=text, frame=frame, steps=n)
            self.ep_hold = {"k": k, "frame": frame, "pieces": len(self.user.pieces), "text": text}
            return
        self.ep_hold = None
        self._endpoint_now(k, frame)

    def _hold_check(self, k: int) -> None:
        h = self.ep_hold
        if len(self.user.pieces) > h["pieces"]:            # the user went on: the turn stays open
            self.ep_hold = None
            self.tr.emit("asr.hold_done", k, resumed=True, waited_ms=(k - h["k"]) * 80)
        elif k - h["k"] >= self.cfg.continuation_hold_steps:
            self.ep_hold = None
            self.tr.emit("asr.hold_done", k, resumed=False, waited_ms=(k - h["k"]) * 80)
            self._endpoint_now(k, h["frame"])

    def _endpoint_now(self, k: int, frame: int) -> None:
        """Post the endpoint, or first re-hear the turn offline when it looks uncertain (control/second_pass.py).
        With Omni the whole turn is transcribed offline anyway: the endpoint waits for its text (asr/omni/bridge.py)."""
        if self.omni is not None:
            self.omni.endpoint(frame, k)
            return
        text = self.user.pending()
        c = self.cfg.second_pass
        if self.sp_wait is not None:                       # already waiting: the later endpoint frame counts
            self.sp_wait.update(frame=frame, text=text)
            return
        why = self.sp.verdict(text) if c.enabled and self.ctl.state is St.LISTENING else None
        if why is None:
            self.ctl.post(Intent("ENDPOINT", "ears", k, payload={"text": text, "frame": frame}))
            return
        self.sp_n += 1
        rid = f"{self.sid}:sp{self.sp_n}"
        on = self.sp.onset()
        k0 = max((on if on is not None else frame) - c.pre_frames, frame - int(15 / 0.08))   # at most 15 s
        pcm = self.audio.cut(k0, frame + 2)
        self.ears.transcribe(rid, pcm, self.lang)
        self.sp_wait = {"id": rid, "k": k, "frame": frame, "text": text, "why": why}
        self.tr.emit("asr.second_pass.request", k, reason=why, streaming=text, audio_s=round(len(pcm) / 16000, 2),
                     onset_frame=on, first_piece_frame=self.sp.first_piece)

    def _second_pass_check(self, k: int) -> None:
        w = self.sp_wait
        got = getattr(self.ears, "transcripts", {}).pop(w["id"], None)
        c = self.cfg.second_pass
        if got is None and k - w["k"] < (c.timeout_steps if (w["text"] or "").strip() else c.empty_timeout_steps):
            return
        self.sp_wait = None
        text, which = choose(w["text"], got)
        from hybrid.control.second_pass import word_agreement
        self.tr.emit("asr.second_pass", k, reason=w["why"], streaming=w["text"], offline=got, used=which,
                     agreement=word_agreement(w["text"], got or ""), wait_ms=round((k - w["k"]) * 80), timed_out=got is None)
        self.ctl.post(Intent("ENDPOINT", "ears", k, payload={"text": text, "frame": w["frame"],
                                                             "second_pass": which}))

    def _canned(self) -> str:
        """Fixed phrases the agent may be saying (the barge check must not take their echo for the user)."""
        return _langs.phrase(self.lang, "holding") + " " + _langs.phrase(self.lang, "reminder")

    def _on_llm(self, e: dict, k: int) -> None:
        kind, rid = e["ev"], e.get("rid")
        if kind == "text":
            self.tr.emit("llm.text", k, request_id=rid, text=e["text"])
            self.ctl.post(Intent("LLM_TEXT", "llm", k, payload={"text": e["text"]}, request_id=rid))
        elif kind == "decided":
            self.tr.emit("llm.decided", k, request_id=rid)
            self.ctl.post(Intent("LLM_DECIDED", "llm", k, request_id=rid))
        elif kind == "retry":
            self.tr.emit("llm.retry", k, request_id=rid, attempt=e.get("attempt"), reason=e.get("reason"))
        elif kind == "reground":
            self.tr.emit("llm.reground", k, request_id=rid, reason=e.get("reason"))
        elif kind == "tool_start":
            self.tr.emit("tool.started", k, request_id=rid, name=e["name"], args=e.get("args"),
                         call_id=e.get("call_id"), turn_id=self.ctl.turn)
        elif kind == "validation_error":
            self.tr.emit("tool.validation_error", k, request_id=rid, name=e.get("name"), args=e.get("args"),
                         errors=e.get("errors"), turn_id=self.ctl.turn)
        elif kind == "confirmation_required":
            self.tr.emit("tool.confirmation_required", k, request_id=rid, name=e.get("name"), args=e.get("args"),
                         confirmation_id=e.get("confirmation_id"), confirmation_summary=e.get("confirmation_summary"),
                         turn_id=self.ctl.turn)
        elif kind == "waiting":
            po = self.playout
            silent = 0 if po.audible() else po.step - (po.last_agent_step() + po.client_delay_steps)
            self.tr.emit("tool.waiting", k, request_id=rid, s=e.get("s"), names=e.get("names"),
                         silent_steps=min(silent, 10 ** 4))
            self.ctl.post(Intent("LLM_WAIT", "llm", k, payload={"s": e.get("s"), "names": e.get("names"),
                                                                "silent_steps": silent}, request_id=rid))
        elif kind == "tool":
            self.conv.tool(e["name"], e.get("args") or {}, e.get("result", ""),
                           markup=getattr(self.llm, "call_markup", None))
            self.tr.emit("tool.completed", k, request_id=rid, name=e["name"], args=e.get("args"),
                         args_raw=e.get("args_raw"), result=e.get("result"), call_id=e.get("call_id"),
                         status=e.get("status", "completed"), ms=e.get("ms"),
                         turn_id=self.ctl.turn)
            self.ctl.post(Intent("LLM_TOOL", "llm", k, payload={"name": e["name"], "call_id": e.get("call_id")},
                                 request_id=rid))
        elif kind == "done":
            self.tr.emit("llm.done", k, request_id=rid, text=e.get("text"),
                         info={x: v for x, v in (e.get("info") or {}).items() if x in ("steps", "error", "skipped")})
            self.ctl.post(Intent("LLM_DONE", "llm", k, payload={"text": e.get("text", "")}, request_id=rid))

    def _on_tts(self, e: dict, k: int) -> None:
        sid = e.get("sid")
        if sid is None:
            return
        epoch, turn, seg, lane = parse_sid(sid)
        if e["ev"] == "audio":
            s = self.playout.segs.get((epoch, turn, seg))
            first = s is not None and s.queued == 0
            if not self.playout.enqueue(epoch, turn, seg, e["pcm"]):
                self.tr.emit("audio.stale", k, sid=sid, samples=len(e["pcm"]))
            elif first:
                self.tr.emit("tts.first_audio", k, sid=sid, lane=lane)
        elif e["ev"] == "done":
            self.playout.seg_done(epoch, turn, seg)
            self.tr.emit("tts.done", k, sid=sid, **{x: e[x] for x in ("first_audio_ms", "audio_s", "gen_s") if x in e})
        elif e["ev"] == "error":
            self.playout.seg_done(epoch, turn, seg)
            self.tr.emit("tts.error", k, sid=sid, error=e.get("error"))

    # ------------------------------------------------------------------ actions
    def _do(self, a, k: int) -> None:
        d = a.data
        if a.kind in ("OPEN_TURN", "HOLD") and (a.kind == "OPEN_TURN" or a.reason == "empty_transcript"):
            # a turn took the text, or an endpoint found none: the next turn's voice and pieces start here
            self.sp.reset(self.last_ep_frame + 1 if self.last_ep_frame is not None else k)
        if a.kind == "OPEN_TURN":
            self.recovery = None
            self.user.take()
            self.preemptive_attempts = 0
            self.conv.open_turn(a.turn, d["user_text"])
            self.tr.emit("asr.turn", k, turn_id=a.turn, text=d["user_text"], reason=a.reason)
        elif a.kind == "REQUEST_REPLY":
            if not self._promote_preemptive(d["request_id"], d.get("user_text", ""), k):
                self.llm.submit(d["request_id"], self.conv.for_llm(self.cfg.history_max_messages,
                                                                    self.cfg.history_max_chars))
            self.tr.emit("llm.request", k, request_id=d["request_id"], turn_id=a.turn,
                         n_messages=len(self.conv.messages))
        elif a.kind == "HOLDING_PHRASE":
            txt = _langs.phrase(self.lang, "reminder" if a.reason == "tool_wait" else "holding")
            self._say(self._turn_out(), txt, speech_text(txt, self.lang), holding=True)
        elif a.kind == "SPEAK":
            to = self._turn_out()
            to.text += d.get("text", "")
            for raw, sp in to.chunker.feed(d.get("text", "")):
                self._say(to, raw, sp)
        elif a.kind == "END_TEXT":
            to = self._turn_out()
            for raw, sp in to.chunker.flush():
                self._say(to, raw, sp)
            if not to.text and d.get("text"):
                to.text = d["text"]
        elif a.kind == "BACKCHANNEL":
            txt = _langs.phrase(self.lang, "backchannel")
            self._say(self._turn_out(turn=self.ctl.turn), txt, txt, lane="bc")
        elif a.kind == "EMPTY_RECOVERY":
            txt = _langs.phrase(self.lang, "repeat")
            to = self._turn_out()
            to.text = txt
            self._say(to, txt, speech_text(txt, self.lang))
            self.tr.emit("asr.empty_recovery", k, turn_id=a.turn, recovery=d.get("recovery"))
            self.ctl.state = St.SPEAKING
            self.ctl.text_done = True
            self.ctl.done_k = k
        elif a.kind == "RESUME_REPLY":
            text = (self.recovery or {}).get("text", "")
            self.recovery = None
            if text:
                to = self._turn_out()
                to.text = text
                for raw, sp in to.chunker.feed(text):
                    self._say(to, raw, sp)
                for raw, sp in to.chunker.flush():
                    self._say(to, raw, sp)
                self.tr.emit("audio.resume", k, turn_id=a.turn, text=text)
        elif a.kind == "CANCEL":
            old_epoch, turn = a.epoch, a.turn
            self.llm.cancel(d.get("cancelled_request"))
            self.talker.cancel(d["new_epoch"])
            if self.omni is not None:                       # a barge keeps the user's audio from its onset on
                barge = a.reason == "barge_in" and not d.get("unheard")
                self.omni.reset(int(d.get("barge_k", k)) - int(round(float(d.get("onset_s") or 0.0) / 0.08)) - 2
                                if barge else None)
            heard, complete = self.playout.heard_text(old_epoch, turn)
            if d.get("recover"):
                old = self.turns.get((old_epoch, turn))
                full = old.text if old is not None else ""
                remaining = full[len(heard):].lstrip() if heard and full.startswith(heard) else full
                self.recovery = {"text": remaining, "turn": turn} if remaining else None
            dropped = self.playout.flush(d["new_epoch"])
            self.stats["cancels"].append({"step": k, "reason": a.reason, "dropped": dropped, "heard": heard})
            self.tr.emit("audio.flush", k, epoch=old_epoch, new_epoch=d["new_epoch"], dropped_samples=dropped,
                         reason=a.reason)
            self.tr.emit("tts.cancel", k, epoch=d["new_epoch"])
            if d.get("drop_user_turn"):
                self.conv.drop_user_turn(turn)
                self.tr.emit("history.drop_user", k, turn_id=turn)
            elif heard:
                self.conv.agent(heard, cut=not complete)
                self.tr.emit("history.agent", k, turn_id=turn, heard=heard, cut=not complete)
            if a.reason == "barge_in" and not d.get("unheard"):
                onset_frames = int(round(float(d.get("onset_s") or 0.0) / 0.08))
                n = self.user.drop_before(int(d.get("barge_k", k)) - onset_frames - 2)
                if n:
                    self.tr.emit("asr.drop", k, pieces_dropped=n, why="before_barge_onset")
        elif a.kind == "CLOSE_TURN":
            to = self.turns.get((a.epoch, a.turn))
            if to is not None and to.text:
                heard, complete = self.playout.heard_text(a.epoch, a.turn)
                self.conv.agent(to.text if complete or not to.segs else heard, cut=False)
                self.tr.emit("history.agent", k, turn_id=a.turn, heard=to.text, cut=False)
            n = self.user.drop_before(k - self.cfg.overlap_grace_frames)
            if n:
                self.tr.emit("asr.drop", k, pieces_dropped=n, why="spoken_over_agent")
        elif a.kind == "EARS_RESET":
            self.ears.request_reset(keep_turn=a.reason == "user_continues")
            if self.omni is not None and a.reason not in ("user_continues", "barge_in"):   # barge: CANCEL kept it
                self.omni.reset()
            self.tr.emit("ears.reset", k, reason=a.reason)

    def _check_played_out(self, k: int) -> None:
        c = self.ctl
        if c.state is St.LISTENING or not c.text_done:
            return
        to = self._turn_out()
        if to.played_out_posted or to.chunker.buf:
            return
        segs = [s for s in self.playout.segs.values() if s.epoch == c.epoch and s.turn == c.turn and s.lane == "agent"]
        if not segs or self.playout.turn_audio_done(c.epoch, c.turn):
            to.played_out_posted = True
            c.post(Intent("PLAYED_OUT", "playout", k + 1, epoch=c.epoch, payload={"turn": c.turn}))
