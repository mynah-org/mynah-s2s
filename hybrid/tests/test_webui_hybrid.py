"""The web UI's hybrid engine side (webui/server.py, pure Python): the Traces API over the engine's SQLite store,
the demo-dialogue script, and the page routing (v2 page at /, the lab page at /lab)."""

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "webui"))
sys.path.insert(0, str(ROOT))

import server as W  # noqa: E402
from hybrid.obs import TraceStore  # noqa: E402


def make_store(path):
    st = TraceStore(path)
    sid = "f2-abc123"
    t = time.monotonic_ns()
    for i, (ev, d) in enumerate([
        ("engine.session", {"language": "it", "voice": "default"}),
        ("asr.turn", {"turn_id": 1, "text": "avete un divano?", "reason": "endpoint"}),
        ("llm.request", {"request_id": 1, "turn_id": 1, "n_messages": 2}),
        ("tool.started", {"request_id": 1, "name": "search_catalog", "args": {"query": "divano"}, "call_id": "c1"}),
        ("tool.completed", {"request_id": 1, "name": "search_catalog", "call_id": "c1", "status": "completed",
                            "ms": 120.0, "result": "{\"items\": 1}"}),
        ("llm.done", {"request_id": 1, "text": "Sì, il divano Fjordby."}),
        ("engine.teardown", {"steps": 100}),
    ]):
        st.sink(ev, {"ev": ev, "session_id": sid, "t_ns": t + i * 10 ** 8, "model_step": i, **d})
    st.close()
    return sid


def test_trace_sessions_and_one_session(tmp_path):
    db = tmp_path / "f2_traces.sqlite"
    sid = make_store(db)
    rows = W.trace_sessions(str(db))
    assert [r["session_id"] for r in rows] == [sid]
    assert rows[0]["language"] == "it" and rows[0]["tools"] == 1 and rows[0]["errors"] == 0
    one = W.trace_session(str(db), sid)
    evs = [e["ev"] for e in one["events"]]
    assert evs[0] == "engine.session" and "tool.completed" in evs
    assert any(e["line"] and "search_catalog" in e["line"] for e in one["events"])
    assert {s["kind"] for s in one["spans"]} >= {"tool", "llm"}
    assert W.trace_session(str(db), "nope") is None
    assert W.trace_sessions(str(tmp_path / "missing.sqlite")) == []


def test_demo_script_covers_the_served_languages():
    for code in ("it", "en", "fr", "de", "es", "pt", "nl", "ko", "tr", "ja", "cs", "hi", "pl", "ru", "et"):
        lines = W.DEMO_SCRIPT[code]
        assert 2 <= len(lines) <= 4 and all(isinstance(x, str) and x for x in lines)


def _get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as r:
        return r.status, r.read()


def test_routes_v2_page_traces_api_and_lab_page(tmp_path):
    db = tmp_path / "f2_traces.sqlite"
    sid = make_store(db)
    root = ROOT / "webui"
    httpd = W.WebUIHTTPServer(("127.0.0.1", 0), lambda *a, **kw: W.StaticHandler(*a, directory=str(root), **kw),
                              v2_ws=None, profile="demo", audio_root=None)
    httpd.engine, httpd.ws_port, httpd.trace_db = "hybrid", 8788, str(db)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        port = httpd.server_address[1]
        st, body = _get(port, "/")
        assert st == 200 and "Mynah S2S · hybrid".encode() in body and b"/hybrid/hybrid.js" in body
        st, body = _get(port, "/lab")
        assert st == 200 and b"/static/app.js" in body
        st, body = _get(port, "/api/traces/sessions")
        assert json.loads(body)["sessions"][0]["session_id"] == sid
        st, body = _get(port, f"/api/traces/session/{sid}")
        assert json.loads(body)["session"]["language"] == "it"
        st, body = _get(port, "/api/demo-script?lang=fr")
        d = json.loads(body)
        assert d["lang"] == "fr" and not d["fallback"] and d["lines"][0].startswith("Bonjour")
        st, body = _get(port, "/api/demo-script?lang=xx")
        assert json.loads(body)["fallback"] is True
        cfg = json.loads(_get(port, "/api/config")[1])
        assert cfg["traces"] is True and cfg["engine"] == "hybrid"
    finally:
        httpd.shutdown()


def test_microphone_is_not_muted_by_queued_silence():
    """speakers mode sends silence instead of the microphone while the agent is audible. The engine streams silence
    between replies too; gating on "anything queued" kept the microphone muted for the whole session (the engine
    never heard the caller). Only a loud buffer still playing, or one < 600 ms ago, mutes it."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = (Path(__file__).resolve().parents[2] / "webui/hybrid/hybrid.js").read_text()
    fn = re.search(r"function agentAudible\(.*?\n}\n", js, re.S).group(0)
    assert "agentAudible(S.loudUntil, S.outCtx.currentTime" in js and "if (peak > 300) S.loudUntil = end;" in js
    cases = [((0, 10.0, 0, 50_000), False),           # only silence queued, nothing loud ever: the microphone is live
             ((12.0, 10.0, 49_000, 50_000), True),    # a reply still playing
             ((9.0, 10.0, 49_700, 50_000), True),     # its tail, < 600 ms ago
             ((9.0, 10.0, 49_000, 50_000), False)]    # reply over
    src = fn + "".join(f"console.log(agentAudible({','.join(map(str, a))}));" for a, _ in cases)
    out = subprocess.run([node, "-e", src], capture_output=True, text=True, check=True).stdout.split()
    assert out == [str(want).lower() for _, want in cases]


def test_playback_keeps_a_jitter_buffer_after_the_queue_runs_dry():
    """Chunks queue back to back while audio is buffered; a starved queue restarts 250 ms ahead (not 50 ms), so a
    late packet over a remote link does not cut the reply into pieces."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = (Path(__file__).resolve().parents[2] / "webui/hybrid/hybrid.js").read_text()
    src = re.search(r"const JITTER_S = .*?\nfunction startAt\(.*?\n", js, re.S).group(0)
    assert "S.nextPlay = startAt(S.nextPlay, ctx.currentTime)" in js
    src += "console.log(startAt(10.5, 10.0), startAt(0, 10.0), startAt(9.9, 10.0));"
    out = subprocess.run([node, "-e", src], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["10.5", "10.25", "10.25"]


def test_websocket_goes_through_the_page_origin_behind_https():
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = (Path(__file__).resolve().parents[2] / "webui/hybrid/hybrid.js").read_text()
    src = re.search(r"function wsUrl\(.*?\n}\n", js, re.S).group(0)
    src += ('console.log(wsUrl({protocol: "http:", hostname: "127.0.0.1", host: "127.0.0.1:8787"}, 8788));'
            'console.log(wsUrl({protocol: "https:", hostname: "203.0.113.5", host: "203.0.113.5:16849"}, 8788));')
    out = subprocess.run([node, "-e", src], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["ws://127.0.0.1:8788/ws", "wss://203.0.113.5:16849/ws"]


def test_echo_gate_lets_a_caller_talk_over_the_agent_but_not_its_echo():
    """speakers mode: the agent's echo (about -50 dB here) stays muted; the caller talking 20 dB louder for 160 ms
    opens the microphone and keeps it open for a second; with the agent silent everything passes."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = (Path(__file__).resolve().parents[2] / "webui/hybrid/hybrid.js").read_text()
    src = re.search(r"const GATE = .*?\nfunction echoGate\(.*?\n}\n", js, re.S).group(0)
    assert "const fallbackEchoGate = $(\"speakers\").checked && audible" in js
    assert "S.gate = echoGate(S.gate, db, fallbackEchoGate" in js
    src += """
    let g = null; const out = [];
    const run = (db, audible, n) => { for (let i = 0; i < n; i++) { g = echoGate(g, db, audible, 40); } out.push(g.pass); };
    run(-30, false, 3);          // agent silent: the caller passes
    run(-50, true, 20);          // agent talking, only its echo: muted (learning the floor)
    run(-52, true, 10);          // still echo
    run(-30, true, 2);           // the caller, 80 ms: not yet
    run(-30, true, 3);           // 200 ms: open
    run(-55, true, 10);          // a pause of 400 ms inside the hold: still open
    run(-55, true, 30);          // after the hold: muted again
    console.log(JSON.stringify(out));
    """
    out = subprocess.run([node, "-e", src], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[true,false,false,false,true,true,false]"


def test_microphone_goes_out_at_16_khz_without_dropping_samples():
    """48 kHz -> 16 kHz (a third of the uplink); 2048-sample buffers do not divide by 3, the leftover carries over."""
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = (Path(__file__).resolve().parents[2] / "webui/hybrid/hybrid.js").read_text()
    src = "const IN_RATE = 16000;\n"
    src += re.search(r"function micRate\(.*?\n", js).group(0)
    src += re.search(r"function decimate\(.*?\n}\n", js, re.S).group(0)
    assert "input_rate: mode === \"demo\" ? IN_RATE : (S.mic.worklet ? IN_RATE : micRate(S.inCtx.sampleRate))" in js
    src += """
    let carry = null, total = 0, ok = true;
    for (let b = 0; b < 30; b++) {
      const x = new Float32Array(2048).fill(0.5);
      const [y, rest] = decimate(x, 3, carry); carry = rest; total += y.length;
      ok = ok && y.every((v) => Math.abs(v - 0.5) < 1e-6);
    }
    console.log(micRate(48000), micRate(44100), micRate(16000), total, (carry || []).length, ok);
    """
    out = subprocess.run([node, "-e", src], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["16000", "44100", "16000", str(30 * 2048 // 3), str(30 * 2048 % 3), "true"]


def test_microphone_capture_uses_an_audio_worklet_and_refreshes_live_assets():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    js = (root / "webui/hybrid/hybrid.js").read_text()
    static_js = (root / "webui/static/app.js").read_text()
    constraints = (root / "webui/hybrid/mic-constraints.js").read_text()
    worklet = (root / "webui/hybrid/mic-worklet.js").read_text()
    server = (root / "webui/server.py").read_text()
    assert 'audioWorklet.addModule("/hybrid/mic-worklet.js?v=2")' in js
    assert 'new AudioWorkletNode(ctx, "mynah-mic"' in js
    assert 'audioWorklet.addModule("/hybrid/mic-worklet.js?v=2")' in static_js
    assert 'new AudioWorkletNode(ctx, "mynah-mic"' in static_js
    assert 'createScriptProcessor' in static_js  # explicit compatibility fallback only
    assert 'autoGainControl' in constraints and 'mynahMicSettings' in constraints
    assert 'mynahMicConstraints()' in js and 'mynahMicConstraints()' in static_js
    assert 'id="micDevice"' in (root / "webui/hybrid/index.html").read_text()
    assert "reportOutputStats" in js and "playbackStats" in js and "outputLatency" in js
    assert 'registerProcessor("mynah-mic", MynahMicProcessor)' in worklet
    assert 'self.send_header("Cache-Control", "no-store")' in server


def test_browser_audio_backpressure_is_bounded_and_reported():
    import re
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    js = (Path(__file__).resolve().parents[2] / "webui/hybrid/hybrid.js").read_text()
    assert "WS_BUFFER_MAX = 256000" in js and "Audio backpressure" in js and "client.metrics" in js
    assert "droppedChunks" in js and "bufferedAmount" in js
    src = re.search(r"function playbackStatsSummary\(.*?\n}\n", js, re.S).group(0)
    src += "console.log(JSON.stringify(playbackStatsSummary({underrunEvents: 2, underrunDuration: .125, averageLatency: .02, maximumLatency: .04})));"
    out = subprocess.run([node, "-e", src], capture_output=True, text=True, check=True).stdout.strip()
    assert json.loads(out) == {"underruns": 2, "underrunMs": 125, "avgLatencyMs": 20, "maxLatencyMs": 40}


def test_mic_watchdog_calibration_timing_and_webrtc_stats_are_deterministic():
    import re
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parents[2]
    js = (root / "webui/hybrid/hybrid.js").read_text()
    rtc = (root / "webui/hybrid/rtc-stats.js").read_text()
    src = re.search(r"function micCalibration\(.*?\n}\n", js, re.S).group(0)
    src += "\n" + re.search(r"function micWatchdog\(.*?\n}\n", js, re.S).group(0)
    src += "\nconst WS_BUFFER_WARN = 64000;\n"
    src += re.search(r"function mynahRtcStats\(.*?\n}\n", rtc, re.S).group(0)
    src += """
    let c = null; c = micCalibration(c, -60, false, 400); c = micCalibration(c, -20, false, 400);
    console.log(c.ready, Math.round(c.noiseDb), micWatchdog({lastCapture: -1, recoveries: 0}, 1500, "running", 0),
      micWatchdog({lastCapture: 1490, recoveries: 0}, 1500, "suspended", 0),
      JSON.stringify(mynahRtcStats([{type:"inbound-rtp",kind:"audio",jitter:.012,packetsLost:2,concealedSamples:4,totalSamplesReceived:1000,jitterBufferDelay:.8,jitterBufferEmittedCount:1000},{type:"remote-inbound-rtp",kind:"audio",roundTripTime:.045}])));
    """
    out = subprocess.run([node, "-e", src], capture_output=True, text=True, check=True).stdout.splitlines()
    assert out == ["true -60 recover resume_context {\"jitterMs\":12,\"packetsLost\":2,\"concealedSamples\":4,\"concealmentRate\":0.004,\"jitterBufferMs\":1,\"rttMs\":45}"]
    assert "captureAgeMs" in js and "captureToSendMs" in js and "Recovering microphone" in js
    assert "concealedSamples" in rtc and "jitterBufferMs" in rtc and 'rtc={k: rtc[k]' in (root / "hybrid/server/multi.py").read_text()


def test_output_audio_worklet_has_a_bounded_ring_and_flush_path():
    root = Path(__file__).resolve().parents[2]
    worklet = (root / "webui/hybrid/output-worklet.js").read_text()
    js = (root / "webui/hybrid/hybrid.js").read_text()
    assert "registerProcessor(\"mynah-output\"" in worklet
    assert "this.capacity" in worklet and "overrunFrames" in worklet and "prebuffer" in worklet and "type === \"flush\"" in worklet
    assert 'addModule("/hybrid/output-worklet.js?v=2")' in js and 'new AudioWorkletNode(S.outCtx, "mynah-output"' in js
    assert 'S.output.node.port.postMessage({ type: "flush" })' in js and "bufferedSamples" in js


def test_late_asr_boundary_is_traced_and_sent_to_the_server():
    root = Path(__file__).resolve().parents[2]
    core = (root / "hybrid/core.py").read_text()
    ctl = (root / "hybrid/control/controller.py").read_text()
    trace = (root / "hybrid/tracing.py").read_text()
    server = (root / "hybrid/server/multi.py").read_text()
    assert 'self.tr.emit("asr.late"' in core and 'edge_cooldown' in ctl
    assert '"asr.late"' in trace and '"audio.client"' in trace
    assert 't == "client.metrics"' in server


def test_browser_audio_protocol_is_framed_and_has_ptt_and_confirmation_ui():
    root = Path(__file__).resolve().parents[2]
    js = (root / "webui/hybrid/hybrid.js").read_text()
    html = (root / "webui/hybrid/index.html").read_text()
    worklet = (root / "webui/hybrid/mic-worklet.js").read_text()
    assert 'audio_framing: "seq-v1"' in js and "setUint32(0, seq, true)" in js
    assert 'id="pushToTalk"' in html and 'id="pttHold"' in html and "pttPressed" in js
    assert 'type: "ack"' in js and 'type: "chunk"' in worklet and "this.pending" in worklet
    assert 'tool.confirmation_required' in js and 'type: "tool.confirm"' in js


def test_browser_e2e_metric_parser_supports_thresholds():
    from webui.hybrid.browser_e2e import metric_number
    assert metric_number("123 ms") == 123 and metric_number("—") is None


def test_optional_browser_harness_is_checked_in():
    from pathlib import Path
    harness = Path(__file__).resolve().parents[2] / "webui/hybrid/browser_e2e.py"
    text = harness.read_text()
    assert "use-file-for-fake-audio-capture" in text
    assert "grant_permissions" in text and "Microphone" in text
    assert "expect_dialogue" in text and "mFirst" in text
