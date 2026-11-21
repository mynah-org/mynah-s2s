import numpy as np
from hybrid.asr.omni.bridge import OmniBridge
from hybrid.asr.omni.chunking import merge_overlap, transcribe_turn


def test_merge_overlap():
    assert merge_overlap("one two three", "two three four") == "one two three four"
    assert merge_overlap("a b", "c d") == "a b c d"


def test_chunked_turn_dedups():
    calls = []
    def asr(x):
        calls.append(len(x))
        return "hello world again" if len(calls) == 1 else "world again end"
    text = transcribe_turn(asr, np.zeros(20 * 16000, np.float32), max_chunk_s=8, overlap_s=1)
    assert text.startswith("hello world again")
    assert text.endswith("end")
    assert len(calls) == 3


def test_bridge_full_segment_zero_chunk():
    b = OmniBridge(lambda x: "one whole turn", max_chunk_s=0, overlap_s=1)
    b.push(np.zeros(16000 * 3, np.float32))
    b.endpoint(10, 1)
    import time
    for _ in range(100):
        out = b.poll()
        if out:
            assert out[0]["text"] == "one whole turn"
            break
        time.sleep(0.01)
    else:
        raise AssertionError("no final")
    b.close()


def test_bridge_finalizes_on_endpoint():
    b = OmniBridge(lambda x: "one two", max_chunk_s=8, overlap_s=1)
    b.push(np.zeros(16000, np.float32))
    b.endpoint(100, 4)
    import time
    for _ in range(100):
        out = b.poll()
        if out:
            assert out[0]["text"] == "one two" and out[0]["frame"] == 100
            break
        time.sleep(0.01)
    else:
        raise AssertionError("no final")
    b.close()

def test_pipeline_waits_for_omni_final_text():
    import time
    import numpy as np
    from hybrid.core import Pipeline, PipelineConfig
    from hybrid.ears.client import EarsLink
    from hybrid.llm.base import ScriptedLLM
    from hybrid.tests.fakes import FakeEarsBackend, pieces
    from hybrid.tracing import Tracer
    from hybrid.tts.base import FakeTalker

    def event(kind, frame, **kw): return dict(kind=kind, k=frame, **kw)
    script = {"s": {2: {"pieces": pieces(4, "hello world"), "events": [event("ENDPOINT", 10)]}}}
    be = FakeEarsBackend(lambda sid, n, mode, reset, u, a: script.get(sid, {}).get(n))
    bridge = OmniBridge(lambda x: "hello world from omni", max_chunk_s=8, overlap_s=1)
    llm = ScriptedLLM(lambda m: [("text", "Hi.")])
    talker = FakeTalker(lang="en")
    tr = Tracer(session_id="s")
    p = Pipeline("s", EarsLink(be, "s", "en"), llm, talker,
                 PipelineConfig(lang="en", omni=bridge), tr)
    p.open()
    z = np.zeros(1280, np.float32)
    for _ in range(10): p.step(z)
    # endpoint is held until Omni finalizes; no request yet
    assert not llm.submitted
    for _ in range(200):
        p.step(z)
        if llm.submitted: break
        time.sleep(0.005)
    assert llm.submitted and llm.submitted[0][1][-1]["content"] == "hello world from omni"
    bridge.close()
    p.close()


def test_bridge_reset_keeps_audio_from_the_barge_onset():
    from hybrid.asr.omni.bridge import OmniBridge

    class Echo:
        def __call__(self, audio):
            return str(len(audio))
    b = OmniBridge(Echo())
    try:
        for k in range(10):
            b.push(np.ones(1280, np.float32), k)
        b.reset(keep_from=7)                    # steps 7, 8, 9 stay
        assert len(b.buf) == 3
        b.reset()
        assert b.buf == []
    finally:
        b.close()


def test_omni_input_is_normalized_like_meta_pipeline():
    from hybrid.asr.omni.torch_asr import normalize
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(16000) * 0.01 + 0.002).astype(np.float32)             # about -40 dBFS, a DC offset
    np.testing.assert_allclose(normalize(x), (x - x.mean()) / np.sqrt(x.var() + 1e-5), rtol=1e-5, atol=1e-6)
    y = normalize(x)
    assert abs(float(y.mean())) < 1e-4 and abs(float(y.std()) - 1.0) < 0.06      # layer_norm's eps = 1e-5
    assert float(normalize(x * 30).std()) > 0.99                                   # louder: the same scale


def test_merge_overlap_any_script_and_tone_marks():
    assert merge_overlap("ሰላም እንዴት ነህ", "እንዴት ነህ ዛሬ") == "ሰላም እንዴት ነህ ዛሬ"
    assert merge_overlap("mo fẹ́ ra ọjà", "ra ọjà lónìí ní ọjà") == "mo fẹ́ ra ọjà lónìí ní ọjà"
    assert merge_overlap("Habari yako,", "yako. Nzuri sana") == "Habari yako, Nzuri sana"


def test_bridge_drops_a_transcript_of_a_turn_reset_while_it_ran():
    import threading
    import time
    gate = threading.Event()

    def slow(x):
        gate.wait(2)
        return "old turn"
    b = OmniBridge(slow, max_chunk_s=0)
    b.push(np.ones(1600, np.float32), 1)
    b.endpoint(1, 1)                                  # the job runs...
    time.sleep(0.05)
    b.reset()                                         # ...and the turn is reset (a cancel) before it lands
    gate.set()
    deadline = time.time() + 2
    while b.jobs.unfinished_tasks and time.time() < deadline:
        time.sleep(0.01)
    assert b.poll() == []                             # no stale ENDPOINT
    b.push(np.ones(1600, np.float32), 5)
    b.endpoint(5, 5)
    b.jobs.join()
    assert [o["text"] for o in b.poll()] == ["old turn"]   # the next turn's own result comes through
    b.close()
