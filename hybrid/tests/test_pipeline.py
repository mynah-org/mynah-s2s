"""The session pipeline end to end with fakes: ears script, scripted LLM with real tool handlers, fake talker."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.core import HOLD_REMINDER, HOLDING, Pipeline, PipelineConfig  # noqa: E402
from hybrid.ears.client import EarsLink  # noqa: E402
from hybrid.llm.base import ScriptedLLM  # noqa: E402
from hybrid.tests.fakes import FakeEarsBackend, pieces  # noqa: E402
from hybrid.tracing import Tracer  # noqa: E402
from hybrid.tts.base import FakeTalker  # noqa: E402

Z = np.zeros(1280, np.float32)


def orders_handler(db):
    def get_order_status(args):
        row = db.get(args.get("order_id"))
        return json.dumps({"found": row is not None, **(row or {})})
    return get_order_status


def make(sid, lang, ears_events, llm_script, tools=None, be=None, talker=None):
    """ears_events: {hop n: {"events": [...], "pieces": [...]}} (frames absolute)."""
    be = be or FakeEarsBackend(lambda s, n, mode, reset, u, a: ears_events.get(s, {}).get(n))
    llm = ScriptedLLM(llm_script, tools=tools, lang=lang)
    talker = talker or FakeTalker(lang=lang)
    tr = Tracer(session_id=sid)
    p = Pipeline(sid, EarsLink(be, sid, lang), llm, talker, PipelineConfig(lang=lang), tr)
    p.open()
    return p, be, llm, talker, tr


def run(p, steps):
    outs = []
    for _ in range(steps):
        outs.append(p.step(Z))
    return outs


def ev(kind, frame, **kw):
    return dict(kind=kind, k=frame, **kw)


def test_simple_turn_is_spoken_and_closed():
    ears = {"s": {2: {"pieces": pieces(4, "buongiorno vorrei informazioni"), "events": [ev("ENDPOINT", 10)]}}}
    p, be, llm, talker, tr = make("s", "it", ears, lambda m: [("text", "Buongiorno! "), ("text", "Mi dica.")])
    outs = run(p, 60)
    assert llm.submitted[0][1] == [{"role": "user", "content": "buongiorno vorrei informazioni"}]
    assert [s["text"] for s in talker.said] == ["Buongiorno!", "Mi dica."]
    assert sum(o["agent"].any() for o in outs) > 0
    assert p.ctl.state.value == "listening"
    assert p.conv.messages[-1] == {"role": "assistant", "content": "Buongiorno! Mi dica."}
    modes = [h["mode"] for h in be.hops]
    assert "speaking" in modes and modes[-1] == "listen"
    assert any(h["reset"] for h in be.hops[4:])                 # the turn end reset the ears


def test_opt_in_preemptive_chat_promotes_exact_transcript_without_resubmitting():
    ears = {"s": {2: {"pieces": pieces(4, "raccontami una storia"),
                       "events": [ev("ENDPOINT", 11)]}}}
    be = FakeEarsBackend(lambda s, n, mode, reset, u, a: ears.get("s", {}).get(n))
    llm = ScriptedLLM(lambda m: [("text", "Certo, ecco una storia." )], lang="it")
    talker = FakeTalker(lang="it")
    tr = Tracer(session_id="preemptive")
    cfg = PipelineConfig(lang="it", preemptive_llm=True, preemptive_min_words=3)
    p = Pipeline("preemptive", EarsLink(be, "preemptive", "it"), llm, talker, cfg, tr)
    p.open()
    run(p, 60)

    assert len(llm.submitted) == 1
    assert llm.submitted[0][0] < 0
    assert llm.submitted[0][1][-1] == {"role": "user", "content": "raccontami una storia"}
    assert [s["text"] for s in talker.said] == ["Certo, ecco una storia."]
    assert tr.of("llm.preemptive")
    assert not tr.of("llm.stale")


def test_preemptive_generation_is_capped_for_long_utterances():
    ears = {"s": {2: {"pieces": pieces(4, "raccontami una storia lunga" )},
                   3: {"pieces": pieces(20, " con molti dettagli ancora" )}}}
    be = FakeEarsBackend(lambda s, n, mode, reset, u, a: ears.get("s", {}).get(n))
    llm = ScriptedLLM(lambda m: [("text", "Certo.")], lang="it")
    tr = Tracer(session_id="preemptive-long")
    cfg = PipelineConfig(lang="it", preemptive_llm=True, preemptive_min_words=2,
                         preemptive_max_speech_s=0.8, preemptive_max_retries=3)
    p = Pipeline("preemptive-long", EarsLink(be, "preemptive-long", "it"), llm, FakeTalker(lang="it"), cfg, tr)
    p.open(); run(p, 30)
    assert tr.of("llm.preemptive") and tr.of("llm.preemptive_skipped")


def test_preemptive_generation_does_not_restart_forever_on_transcript_mutations():
    ears = {"s": {2: {"pieces": pieces(4, "raccontami una storia lunga" )},
                   3: {"pieces": pieces(8, " uno" )}, 4: {"pieces": pieces(12, " due" )},
                   5: {"pieces": pieces(16, " tre" )}, 6: {"pieces": pieces(20, " quattro" )}}}
    be = FakeEarsBackend(lambda s, n, mode, reset, u, a: ears.get("s", {}).get(n))
    llm = ScriptedLLM(lambda m: [("wait", 100)], lang="it")
    tr = Tracer(session_id="preemptive-cap")
    cfg = PipelineConfig(lang="it", preemptive_llm=True, preemptive_min_words=2, preemptive_max_retries=2)
    p = Pipeline("preemptive-cap", EarsLink(be, "preemptive-cap", "it"), llm, FakeTalker(lang="it"), cfg, tr)
    p.open(); run(p, 50)
    assert len(tr.of("llm.preemptive")) <= 2


def test_tool_turn_holding_phrase_digits_and_history():
    db = {"XYZ123": {"status": "shipped"}}
    ears = {"s": {2: {"pieces": pieces(4, "dov'è il mio ordine X Y Z uno due tre"), "events": [ev("ENDPOINT", 11)]}}}
    script = lambda m: [("decided",), ("wait", 3), ("tool", "get_order_status", {"order_id": "X Y Z uno due tre"}),
                        ("text", "Il suo ordine è stato spedito.")]
    p, be, llm, talker, tr = make("s", "it", ears, script, tools={"get_order_status": orders_handler(db)})
    run(p, 60)
    assert llm.calls[0]["args"] == {"order_id": "XYZ123"} and '"found": true' in llm.calls[0]["result"]
    assert talker.said[0]["text"] == HOLDING["it"]
    roles = [m["role"] for m in p.conv.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert HOLDING["it"] not in json.dumps(p.conv.messages)     # the holding phrase never enters the history


def test_slow_tool_gets_a_spoken_reminder_outside_the_history():
    db = {"XYZ123": {"status": "shipped"}}
    ears = {"s": {2: {"pieces": pieces(4, "dov'è il mio ordine X Y Z uno due tre"), "events": [ev("ENDPOINT", 11)]}}}
    script = lambda m: [("decided",), ("tool_start", "get_order_status", {"order_id": "X Y Z"}, "call1"),
                        ("wait", 40), ("waiting", 4.0, "get_order_status"), ("wait", 5),
                        ("tool", "get_order_status", {"order_id": "X Y Z uno due tre"}),
                        ("text", "Il suo ordine è stato spedito.")]
    p, be, llm, talker, tr = make("s", "it", ears, script, tools={"get_order_status": orders_handler(db)})
    run(p, 120)
    assert [s["text"] for s in talker.said][:2] == [HOLDING["it"], HOLD_REMINDER["it"]]
    assert talker.said[-1]["text"] == "Il suo ordine è stato spedito."
    assert HOLD_REMINDER["it"] not in json.dumps(p.conv.messages)
    assert [m["role"] for m in p.conv.messages] == ["user", "assistant", "tool", "assistant"]
    started = tr.of("tool.started")
    assert started and started[0]["call_id"] == "call1" and tr.of("tool.waiting")[0]["silent_steps"] >= 12


def test_barge_in_keeps_only_heard_text_and_flushes():
    long = "Il suo ordine è stato spedito ieri dal magazzino. Arriverà entro tre giorni lavorativi. Grazie."
    ears = {"s": {2: {"pieces": pieces(4, "dov'è il mio ordine"), "events": [ev("ENDPOINT", 11)]},
                  7: {"pieces": pieces(28, "aspetti un attimo"), "events": [ev("BARGE", 30, onset_s=0.24)]},
                  10: {"pieces": pieces(36, "ho cambiato indirizzo"), "events": [ev("ENDPOINT", 43)]}}}
    replies = iter([[("text", long)], [("text", "Va bene.")]])
    p, be, llm, talker, tr = make("s", "it", ears, lambda m: next(replies))
    outs = run(p, 80)
    fl = tr.of("audio.flush")
    assert fl and fl[0]["reason"] == "barge_in" and fl[0]["dropped_samples"] > 0
    agent_msgs = [m["content"] for m in p.conv.messages if m["role"] == "assistant"]
    assert agent_msgs[0].endswith(" —") and agent_msgs[0].startswith("Il suo ordine")
    assert len(agent_msgs[0]) < len(long)
    second = llm.submitted[1][1]
    assert second[-1] == {"role": "user", "content": "aspetti un attimo ho cambiato indirizzo"}
    assert talker.cancels == [1]
    stale_audio = [i for i, o in enumerate(outs) if o["agent"].any() and i > fl[0]["model_step"]]
    first_new = min(stale_audio) if stale_audio else None
    # after the flush only the new turn's audio plays (epoch 1)
    assert first_new is None or all(s["epoch"] == 1 for s in talker.said if s["text"] == "Va bene.")


def test_barge_before_audio_merges_turns():
    ears = {"s": {2: {"pieces": pieces(4, "cerco un divano"), "events": [ev("ENDPOINT", 9)]},
                  3: {"pieces": pieces(12, "a tre posti"), "events": [ev("BARGE", 14, onset_s=0.2)]},
                  5: {"events": [ev("ENDPOINT", 21)]}}}
    replies = iter([[("wait", 30), ("text", "x")], [("text", "Abbiamo il modello Alba.")]])
    p, be, llm, talker, tr = make("s", "it", ears, lambda m: next(replies))
    run(p, 60)
    assert llm.submitted[1][1] == [{"role": "user", "content": "cerco un divano a tre posti"}]
    assert tr.of("history.drop_user")


def test_backchannel_is_played_but_not_in_second_ear_or_history():
    ears = {"s": {1: {"pieces": pieces(3, "allora io volevo"), "events": [ev("BACKCHANNEL", 6)]}}}
    p, be, llm, talker, tr = make("s", "it", ears, lambda m: [])
    outs = run(p, 30)
    assert [s["text"] for s in talker.said] == ["Mh-mh."]
    assert any(o["audio"].any() for o in outs)
    assert not any(o["agent"].any() for o in outs)
    assert all(h["a_rms"] == 0.0 for h in be.hops)
    assert p.conv.messages == []


def test_words_after_an_early_endpoint_cancel_and_merge():
    ears = {"s": {2: {"pieces": pieces(4, "cerco un divano"), "events": [ev("ENDPOINT", 9)]},
                  3: {"pieces": pieces(12, "a tre posti")},
                  6: {"events": [ev("ENDPOINT", 24)]}}}
    replies = iter([[("decided",), ("wait", 20), ("text", "x")], [("text", "Abbiamo il modello Alba.")]])
    p, be, llm, talker, tr = make("s", "it", ears, lambda m: next(replies))
    run(p, 60)
    assert [a["reason"] for a in tr.of("ctl.action") if a["kind"] == "CANCEL"] == ["user_continues"]
    assert llm.submitted[1][1] == [{"role": "user", "content": "cerco un divano a tre posti"}]


def test_punctuation_or_tag_after_endpoint_is_not_a_continuation():
    ears = {"s": {2: {"pieces": pieces(4, "vorrei sapere dov'è il mio ordine"), "events": [ev("ENDPOINT", 10)]},
                  3: {"pieces": [{"f": 14, "p": ".", "id": 0}, {"f": 14, "p": "▁", "id": 0},
                                 {"f": 14, "p": "<it-IT>", "id": 0}]}}}
    p, be, llm, talker, tr = make("s", "it", ears, lambda m: [("wait", 10), ("text", "Certo.")])
    run(p, 40)
    assert not [a for a in tr.of("ctl.action") if a["kind"] == "CANCEL"]
    assert [s["text"] for s in talker.said] == ["Certo."]


def test_a_late_piece_over_silence_is_not_a_continuation_but_one_over_voice_is():
    """The ears' decoder can stamp a lagging piece on silent frames after the endpoint (Igbo, Zulu: -120 dB). That
    must not cancel the reply; the same piece over a voiced frame still does."""
    def script(db):
        frames = [{"k": f, "db": db if f >= 10 else -20.0} for f in range(8, 16)]
        return {"s": {2: {"pieces": pieces(4, "cerco un divano a tre posti"), "events": [ev("ENDPOINT", 9)]},
                      3: {"frames": frames, "pieces": [{"f": 14, "p": "bu", "id": 0}]}}}
    for db, cancels in ((-120.0, []), (-25.0, ["user_continues"])):
        replies = iter([[("decided",), ("wait", 20), ("text", "Abbiamo il modello Alba.")], [("text", "x")]])
        p, be, llm, talker, tr = make("s", "it", script(db), lambda m: next(replies))
        run(p, 60)
        assert [a["reason"] for a in tr.of("ctl.action") if a["kind"] == "CANCEL"] == cancels, db


def test_barge_assist_stops_audible_audio_on_the_first_user_word():
    long = "Il suo ordine è stato spedito ieri dal magazzino centrale e arriverà entro tre giorni lavorativi."
    ears = {"s": {2: {"pieces": pieces(4, "dov'è il mio ordine"), "events": [ev("ENDPOINT", 11)]},
                  8: {"pieces": pieces(30, "aspetti")}}}             # the word of a cut-in starting at step 28
    p, be, llm, talker, tr = make("s", "it", ears, lambda m: [("text", long)])
    loud = np.full(1280, 0.1, np.float32)
    for k in range(60):
        p.step(loud if 28 <= k < 45 else Z)
    b = [e for e in tr.of("ears.event") if e["kind"] == "BARGE"]
    assert b and b[0]["by"] == "asr_word" and b[0]["onset_frame"] == 28
    fl = tr.of("audio.flush")
    assert fl and fl[0]["model_step"] <= 36                      # stop <= 0.64 s after the onset


def test_long_speech_barge_is_deferred_at_agent_start_boundary():
    p, _, _, _, tr = make("start-boundary", "it", {}, lambda m: [("wait", 20)])
    p.cfg.barge_assist = False
    p.ctl.agent_started_k = 0
    p.barge_cand = {"onset": 0, "frames": 12, "now": True, "mic_db": -20.0,
                    "agent_db": -30.0, "coupling_db": -30.0}
    p.barge.decide = lambda cand, pieces, agent_text="": "long_speech"

    p.step(Z)

    assert tr.of("ears.barge_deferred")
    assert not [e for e in tr.of("ears.event") if e.get("kind") == "BARGE"]


def test_ears_link_open_error_drops_hops_without_stalling():
    """The server could not open the session (no free ears slot): the link stops sending hops and never waits."""
    import numpy as np
    from hybrid.ears.client import HOP, STEP, EarsLink

    class B:
        def __init__(self):
            self.sent, self.box = [], [{"ev": "error", "sid": "s1", "error": "ears: no free slot (6 sessions open)"}]

        def send(self, m):
            self.sent.append(m)

        def poll(self, sid, block=False):
            out, self.box = self.box, []
            return out

    b = B()
    link = EarsLink(b, "s1", "it", sync=True, sync_timeout_s=0.05)
    link.open()
    link.poll()
    for _ in range(2 * HOP // STEP):
        link.push(np.zeros(STEP, np.float32), np.zeros(STEP, np.float32), "listen")
        link.poll()
    assert link.open_error and [m["op"] for m in b.sent] == ["open"] and not link.queued
