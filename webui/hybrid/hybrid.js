// hybrid engine page (hybrid-multi / hybrid-african): talk to the engine (microphone), or play a demo dialogue (the engine speaks a caller's lines
// with another voice; the page plays them and streams them in as the session's input, like a microphone), and a
// Traces tab over the engine's SQLite store. The page talks to the bridge (webui/server.py), which relays to the engine.
"use strict";
const $ = (id) => document.getElementById(id);
const S = {
  cfg: null, ws: null, mode: null, inCtx: null, outCtx: null, mic: null, nextPlay: 0, loudUntil: 0, sources: [],
  t0: 0, timer: null, turns: 0, tools: 0, tTurn: null, firstMs: [], heardMs: [], agentLoud: 0, agentEver: false,
  jitterMargin: 0.12, jitterArrival: 0, jitterGaps: [], lastPlayStart: 0, lastOutputStats: 0, lastUnderruns: 0,
  pendingTools: 0, lastAsr: 0, lastDone: 0, agentMsg: null, demo: null, closing: false,
  slowWarned: false, wsDrops: 0, outputStats: null, output: null, audioSeq: 0,
};
const IN_RATE = 16000, OUT_RATE = 22050, STEP = 1280;     // the engine's input chunk: 80 ms at 16 kHz

// ------------------------------------------------------------------ boot, tabs, engine status
async function boot() {
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("orb").addEventListener("click", () => (S.ws ? stop("user") : start("mic")));
  $("demoBtn").addEventListener("click", () => (S.ws ? stop("user") : start("demo")));
  $("logToggle").addEventListener("change", () => { $("log").hidden = !$("logToggle").checked; remember("f2.log", $("logToggle").checked); });
  $("logToggle").checked = recall("f2.log") === "true"; $("log").hidden = !$("logToggle").checked;
  $("refresh").addEventListener("click", loadSessions);
  $("langsBtn").addEventListener("click", () => $("langsDlg").showModal());
  $("speakers").checked = recall("f2.speakers") !== "false";
  $("speakers").addEventListener("change", () => remember("f2.speakers", $("speakers").checked));
  $("turnProfile").value = recall("f2.turnProfile") || "balanced";
  $("turnProfile").addEventListener("change", () => remember("f2.turnProfile", $("turnProfile").value));
  $("pushToTalk").checked = recall("f2.ptt") === "true";
  $("pushToTalk").addEventListener("change", () => {
    remember("f2.ptt", $("pushToTalk").checked);
    if (S.mic) S.mic.ptt = $("pushToTalk").checked;
  });
  const ptt = $("pttHold");
  const press = (down) => { if (S.mic) S.mic.pttPressed = down; ptt.classList.toggle("on", down); };
  ptt.addEventListener("pointerdown", (e) => { e.preventDefault(); press(true); ptt.setPointerCapture?.(e.pointerId); });
  ["pointerup", "pointercancel", "pointerleave"].forEach((ev) => ptt.addEventListener(ev, () => press(false)));
  $("lang").addEventListener("change", () => { remember("f2.lang", $("lang").value); fillScenarios(); showScenario(true); });
  $("scenario").addEventListener("change", () => { remember("f2.scenario.v2", $("scenario").value); showScenario(true); });
  $("voice").addEventListener("change", () => remember("f2.voice", $("voice").value));
  $("micDevice").addEventListener("change", () => remember("f2.micDevice", $("micDevice").value));
  navigator.mediaDevices?.addEventListener?.("devicechange", refreshMicDevices);
  await refreshMicDevices();
  if (location.hash === "#traces") showTab("traces");
  await refreshConfig();
}
function remember(k, v) { try { localStorage.setItem(k, String(v)); } catch (_) { /* storage unavailable */ } }
function recall(k) { try { return localStorage.getItem(k); } catch (_) { return null; } }

async function refreshMicDevices() {
  const sel = $("micDevice"); if (!sel || !navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput");
    const keep = recall("f2.micDevice") || sel.value;
    fill(sel, [["", "Default microphone"], ...devs.map((d, i) => [d.deviceId, d.label || `Microphone ${i + 1}`])], keep);
  } catch (_) { /* permission/device enumeration is optional */ }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) return;
  [S.inCtx, S.outCtx].forEach((ctx) => { if (ctx?.state === "suspended") ctx.resume().catch(() => {}); });
});

function showTab(name) {
  document.querySelectorAll(".tab").forEach((b) => { const on = b.dataset.tab === name; b.classList.toggle("active", on); b.setAttribute("aria-selected", on); });
  $("view-talk").hidden = name !== "talk"; $("view-traces").hidden = name !== "traces";
  history.replaceState(null, "", name === "traces" ? "#traces" : "#");
  if (name === "traces") loadSessions();
}

async function refreshConfig() {
  try {
    const c = await fetch("/api/config").then((r) => r.json());
    S.cfg = c;
    if (c.trace?.dropped) act("bad", "Trace queue overrun", `${c.trace.dropped} diagnostic events were dropped`);
    const ok = c.gpu_configured && c.v2_reachable;
    $("engine").className = "engine " + (ok ? "ok" : "bad");
    const st = c.stack || {};
    $("engineLabel").textContent = ok ? (st.mode ? `${st.mode} online` : "engine online") : (c.gpu_configured ? "engine offline" : "no engine configured");
    $("engine").title = ok && st.mode ? ["asr", "llm", "talker", "turns"].filter((k) => st[k]).map((k) => `${k}: ${st[k]}`).join("\n") : "";
    if (st.mode) { $("brandTitle").textContent = `Mynah S2S · ${st.mode}`; document.title = `Mynah S2S · ${st.mode}`; }
    if (st.asr) $("langsHint").textContent = `Each language needs the ASR (${st.asr}), the LLM (${st.llm}) and a talker voice (${st.talker}). Pick one to start a session in it.`;
    $("stack").textContent = st.mode ? [st.asr, st.llm, st.talker].filter(Boolean).join(" → ") : "full-duplex voice agent · open models";
    fill($("lang"), c.languages.slice().sort((a, b) => (b.tested - a.tested) || a.name.localeCompare(b.name))
      .map((l) => [l.code, `${FLAG[l.code] || ""} ${l.name}${l.tested ? "" : " · preview"}`.trim()]), recall("f2.lang") || "it");
    showLanguages(c.languages);
    const vs = (c.voices || []).slice().sort((a, b) => (a === "caller") - (b === "caller") || (b === "default") - (a === "default") || a.localeCompare(b));
    const keepVoice = recall("f2.voice");
    fill($("voice"), vs.map((v) => [v, v === "caller" ? "caller (the demo's caller voice)" : v]), keepVoice && keepVoice !== "caller" ? keepVoice : vs[0]);
    $("voice").closest("label").hidden = (c.voices || []).length < 2;
    S.scenarios = c.scenarios || [];
    try { S.samples = await fetch("/hybrid/samples/manifest.json").then((r) => (r.ok ? r.json() : null)); } catch (_) { S.samples = null; }
    fillScenarios();
    showScenario(true);
    $("demoBtn").disabled = !ok || !c.demo_dialogue; $("orb").disabled = !ok;
    if (!c.demo_dialogue) $("demoNote").textContent = "The demo dialogue needs an engine with a talker.";
    if (!ok) setOrb("idle", "Engine offline", "Start it with: make hybrid-multi");
  } catch (e) {
    $("engine").className = "engine bad"; $("engineLabel").textContent = "web UI server unreachable";
  }
}
function fill(sel, items, keep) {
  sel.innerHTML = "";
  items.forEach(([v, t]) => { const o = document.createElement("option"); o.value = v; o.textContent = t; sel.append(o); });
  if (keep && items.some(([v]) => v === keep)) sel.value = keep;
}

// ------------------------------------------------------------------ languages popup
const FLAG = { it: "🇮🇹", en: "🇬🇧", fr: "🇫🇷", de: "🇩🇪", es: "🇪🇸", pt: "🇵🇹", nl: "🇳🇱", ko: "🇰🇷", tr: "🇹🇷", ja: "🇯🇵",
  cs: "🇨🇿", hi: "🇮🇳", pl: "🇵🇱", ru: "🇷🇺", et: "🇪🇪", sv: "🇸🇪", uk: "🇺🇦", ar: "🇸🇦", zh: "🇨🇳", vi: "🇻🇳" };
// an engine that does not send "status" yet: the same table as hybrid/langs.py STATUS
const STATUS_FALLBACK = { it: "e2e", en: "e2e", fr: "e2e" };
// a language whose recorded demo dialogue passed the end-to-end test (webui/hybrid/samples) counts as tested end to end
const sampleVerified = (code) => !!(S.samples && S.samples.verified && Object.values(S.samples.verified[code] || {}).some(Boolean));
const statusOf = (l) => (sampleVerified(l.code) ? "e2e" : l.status || STATUS_FALLBACK[l.code] || (l.tested ? "e2e" : "suite"));
const STATUS_LABEL = { e2e: "tested end to end", suite: "suite passed", "weak-voice": "weak voice", unchecked: "not checked yet" };
let sampleAudio = null;
function playSample(file, el) {
  if (sampleAudio) { sampleAudio.pause(); document.querySelectorAll(".listen.on").forEach((x) => { x.classList.remove("on"); x.textContent = "▶ listen"; }); if (sampleAudio.dataset.f === file) { sampleAudio = null; return; } }
  sampleAudio = new Audio(`/hybrid/samples/${file}`); sampleAudio.dataset.f = file; sampleAudio.play();
  el.classList.add("on"); el.textContent = "■ stop"; sampleAudio.onended = () => { el.classList.remove("on"); el.textContent = "▶ listen"; sampleAudio = null; };
}
function showLanguages(list) {
  const ok = Array.isArray(list) && list.length; $("langsBtn").hidden = !ok; if (!ok) return;
  $("langCount").textContent = list.length;
  $("langE2e").textContent = list.filter((l) => statusOf(l) === "e2e").length;
  const order = { e2e: 0, suite: 1, "weak-voice": 2, unchecked: 3 };
  const grid = $("langGrid"); grid.innerHTML = "";
  list.slice().sort((a, b) => (order[statusOf(a)] ?? 3) - (order[statusOf(b)] ?? 3) || a.name.localeCompare(b.name)).forEach((l) => {
    const st = statusOf(l);
    const b = document.createElement("button"); b.type = "button"; b.className = "lang-card";
    b.innerHTML = '<span class="flag"></span><span><b></b><small></small> <span class="st"></span></span>';
    b.querySelector(".flag").textContent = FLAG[l.code] || "🌐"; b.querySelector("b").textContent = l.name;
    b.querySelector("small").textContent = l.code; const t = b.querySelector(".st"); t.className = `st ${st}`; t.textContent = STATUS_LABEL[st] || st;
    const dl = S.samples && S.samples.dialogues && S.samples.dialogues[l.code];
    if (dl) {                                           // a recorded demo dialogue: listen without a GPU
      const f = dl.store || Object.values(dl)[0];
      const p = document.createElement("span"); p.className = "listen"; p.textContent = "▶ listen"; p.title = "a recorded demo dialogue (caller left, agent right)";
      p.addEventListener("click", (e) => { e.stopPropagation(); playSample(f, p); });
      b.append(p);
    }
    b.addEventListener("click", () => { $("lang").value = l.code; remember("f2.lang", l.code); showScenario(); $("langsDlg").close(); });
    grid.append(b);
  });
}

// ------------------------------------------------------------------ scenarios
function scenario() { return (S.scenarios || []).find((x) => x.id === $("scenario").value) || null; }
// the scenarios offered for the selected language: the free voice assistant (the default) and the store (the server's
// own tenant) always, the others when they have demo lines or examples in that language (an African session cannot
// run the Italian / English / French lines)
const ALWAYS = ["assistant", "store"];
function fillScenarios() {
  const lang = $("lang").value;
  const ok = (x) => ALWAYS.includes(x.id) || (x.languages || []).includes(lang);
  const list = (S.scenarios || []).filter(ok);
  fill($("scenario"), list.length ? list.map((x) => [x.id, x.title[lang] || x.title.en || x.id]) : [["store", "Furniture store"]],
    recall("f2.scenario.v2") || (list.some((x) => x.id === "assistant") ? "assistant" : "store"));
}
function loc(d, lang) { return d ? (d[lang] ?? d.en ?? Object.values(d)[0]) : undefined; }
function showScenario(resetPrompt) {
  const sc = scenario(), lang = $("lang").value;
  $("blurb").textContent = sc ? loc(sc.blurb, "en") : "";
  if (resetPrompt) $("prompt").value = sc && sc.system_prompt ? sc.system_prompt : "";
  $("prompt").placeholder = sc && !sc.system_prompt ? "The store's own instructions (leave empty to keep them)" : "";
  $("toolsHint").textContent = sc && sc.tools.length ? `Tools: ${sc.tools.join(", ")}` : "Tools: the store's catalogue, customers, returns, escalation.";
  const box = $("tries"); box.innerHTML = "";
  const ex = sc ? (sc.examples[lang] || null) : null;
  if (!ex) { if (sc && sc.examples.en) box.innerHTML = '<span class="lbl">examples in Italian, English and French</span>'; return; }
  const l = document.createElement("span"); l.className = "lbl"; l.textContent = "try saying (tap: the simulated caller says it)"; box.append(l);
  ex.forEach((t) => { const b = document.createElement("button"); b.className = "try"; b.textContent = t; b.addEventListener("click", () => tryLine(t)); box.append(b); });
}
function tryLine(text) {
  if (!S.ws) return start("demo", [text]);
  if (S.mode === "demo" && S.demo) { S.demo.extra.push(text); act("", "Queued", `the caller will say: "${cut(text, 50)}"`); return; }
  act("", "Say it", `"${text}"`);
}

// ------------------------------------------------------------------ session
function setOrb(state, title, sub) {
  $("orb").dataset.s = state; $("orbState").textContent = title; if (sub !== undefined) $("orbSub").textContent = sub;
  $("orbIcon").textContent = S.ws ? "■" : "●";
}

async function start(mode, lines) {
  if (S.ws) return;
  S.lines = lines || null;
  resetView();
  S.mode = mode; S.closing = false;
  setOrb("connecting", "Connecting…", mode === "demo" ? "Preparing the demo dialogue." : "Allow the microphone when asked.");
  // microphone: a context at the device's own rate (the engine resamples; a MediaStream into a context of another
  // rate came out silent in Chrome); the demo dialogue streams 16 kHz itself and needs no capture context
  S.inCtx = mode === "mic" ? new AudioContext() : null;
  S.outCtx = new AudioContext({ sampleRate: OUT_RATE });
  await Promise.all([S.outCtx.resume(), S.inCtx ? S.inCtx.resume() : null]);
  await prepareOutput();
  if (mode === "mic") {
    if (!window.isSecureContext) { fail("The microphone needs localhost or HTTPS (see webui/README.md)."); return; }
    try {
      // mynahMicConstraints() remains the default-device policy; pass the selected device when one is chosen.
      const stream = await navigator.mediaDevices.getUserMedia(mynahMicConstraints($("micDevice")?.value));
      S.mic = { stream, worklet: false, ptt: $("pushToTalk").checked, pttPressed: false, recoveries: 0 };
      await refreshMicDevices();
      try {
        await S.inCtx.audioWorklet.addModule("/hybrid/mic-worklet.js?v=2");
        S.mic.worklet = true;
      } catch (_) {
        act("warn", "AudioWorklet unavailable", "using the compatibility microphone path; Chrome or HTTPS is recommended");
      }
    } catch (e) { fail(`Microphone unavailable: ${e.name || e}`); return; }
  }
  const ws = new WebSocket(wsUrl(location, S.cfg.ws_port));
  ws.binaryType = "arraybuffer"; S.ws = ws;
  // a scenario whose demo lines are not written in this language: the demo dialogue is the store's (its lines exist
  // in every language), with the store's own instructions
  const sc = scenario(), lang = $("lang").value;
  S.storeDemo = mode === "demo" && !lines && sc && sc.id !== "store" && !(sc.demo && sc.demo[lang]);
  if (S.storeDemo) act("", "Demo dialogue", `“${loc(sc.title, "en")}” has demo lines in ${(sc.languages || []).join(", ")}; this demo is the store's`);
  ws.onopen = () => ws.send(JSON.stringify({
    type: "session.start", transport: "gpu", language: lang, voice: $("voice").value || undefined,
    system_prompt: S.storeDemo ? undefined : ($("prompt").value.trim() || undefined),
    input_rate: mode === "demo" ? IN_RATE : (S.mic.worklet ? IN_RATE : micRate(S.inCtx.sampleRate)),
    audio_framing: "seq-v1",
    turn_profile: $("turnProfile").value || "balanced",
    scenario: S.storeDemo ? "store" : ($("scenario").value || undefined),
  }));
  ws.onmessage = (e) => (typeof e.data === "string" ? onJson(JSON.parse(e.data)) : onAudio(e.data));
  ws.onerror = () => { if (S.ws === ws) fail("Connection error: is the engine running?"); };
  ws.onclose = () => { if (S.ws === ws) teardown(S.closing ? "Session ended" : "Disconnected"); };
}

function onSessionCreated(m) {
  S.t0 = performance.now();
  S.timer = setInterval(() => { $("mTime").textContent = fmtS((performance.now() - S.t0) / 1000); }, 500);
  act("ok", "Session open", `${m.language}${m.voice ? " · voice " + m.voice : ""}`);
  reportOutputStats(true);
  $("demoBtn").textContent = "■ End"; $("demoBtn").disabled = false;
  $("pttHold").disabled = S.mode !== "mic";
  if (S.mode === "mic") startMic(); else startDemo();
}

async function prepareOutput() {
  S.output = { worklet: false, node: null, end: 0, stats: null };
  if (!S.outCtx?.audioWorklet || typeof AudioWorkletNode === "undefined") return;
  try {
    await S.outCtx.audioWorklet.addModule("/hybrid/output-worklet.js?v=2");
    const node = new AudioWorkletNode(S.outCtx, "mynah-output", { processorOptions: { capacity: OUT_RATE * 3, prebuffer: OUT_RATE * 0.18 } });
    node.port.onmessage = (e) => {
      if (e.data?.type !== "stats") return;
      S.output.stats = e.data;
      const buffered = Number(e.data.bufferedSamples) || 0;
      S.output.end = S.outCtx.currentTime + buffered / OUT_RATE;
      if (e.data.started === false && buffered === 0) S.loudUntil = S.outCtx.currentTime;
      reportOutputStats(true);
    };
    node.connect(S.outCtx.destination);
    S.output = { worklet: true, node, end: S.outCtx.currentTime, stats: null, prebuffer: OUT_RATE * 0.18, stable: 0 };
  } catch (_) {
    act("warn", "AudioWorklet output unavailable", "using the compatible buffered audio path");
  }
}

// plain http (local / SSH tunnel): the bridge's own WebSocket port; https: a TLS proxy in front (webui/README.md)
// serves the page and /ws on one origin, so the socket goes to the page's own host and port
function wsUrl(loc, wsPort) {
  return loc.protocol === "https:" ? `wss://${loc.host}/ws` : `ws://${loc.hostname}:${wsPort}/ws`;
}

function startMic() {
  const ctx = S.inCtx, src = ctx.createMediaStreamSource(S.mic.stream);
  if (S.mic.watchdog) clearInterval(S.mic.watchdog);
  if (ctx.state !== "running") ctx.resume();
  const mute = ctx.createGain(); mute.gain.value = 0;
  S.mic.peak = 0; S.mic.t0 = performance.now(); S.mic.warned = false;
  S.mic.lastCapture = performance.now(); S.mic.lastSend = S.mic.lastSend || 0; S.mic.captureIntervalMs = null;
  const capture = (x, rate) => {
    const capturedAt = performance.now();
    if (S.mic.lastCapture) S.mic.captureIntervalMs = Math.round(capturedAt - S.mic.lastCapture);
    S.mic.lastCapture = capturedAt;
    let pk = 0;
    for (let i = 0; i < x.length; i += 8) pk = Math.max(pk, Math.abs(x[i]));
    S.mic.peak = Math.max(pk, S.mic.peak * 0.9); meter(S.mic.peak);
    if (!S.mic.warned && performance.now() - S.mic.t0 > 4000 && S.mic.max < 0.003) {
      S.mic.warned = true;
      act("bad", "No microphone signal", "check the input device in the browser (site settings) and the system");
    }
    S.mic.max = Math.max(S.mic.max || 0, pk);
    // speakers: the microphone hears the agent and the engine would take it for a barge-in; while the agent is
    // audible (and 600 ms after), send silence instead (no spoken interruptions then; headphones keep them)
    const audible = S.outCtx && agentAudible(S.loudUntil, S.outCtx.currentTime, S.agentLoud, performance.now());
    let sum = 0; for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
    const db = 10 * Math.log10(sum / x.length + 1e-12);
    S.mic.calibration = micCalibration(S.mic.calibration, db, audible, x.length / rate * 1000);
    // Let the browser's WebRTC AEC do the normal work. The amplitude gate is
    // only a fallback for devices that report AEC unavailable; otherwise it
    // can clip the first syllables of a genuine barge-in.
    const fallbackEchoGate = $("speakers").checked && audible && S.mic.settings?.echoCancellation !== true;
    S.gate = echoGate(S.gate, db, fallbackEchoGate, x.length / rate * 1000, S.mic.calibration?.noiseDb);
    const k = rate / micRate(rate);
    const pttPass = !S.mic?.ptt || S.mic.pttPressed;
    const [y, rest] = decimate(pttPass && S.gate.pass ? x : new Float32Array(x.length), k, S.carry);
    S.carry = rest; sendPcm(y, capturedAt);
    upstreamCheck();
  };
  if (S.mic.worklet) {
    const node = new AudioWorkletNode(ctx, "mynah-mic", { numberOfInputs: 1, numberOfOutputs: 1,
      channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1] });
    node.port.onmessage = (e) => {
      if (e.data?.type !== "chunk") return;
      capture(new Float32Array(e.data.pcm), IN_RATE);
      node.port.postMessage({type: "ack"});
      if (e.data.dropped) S.mic.workletDropped = (S.mic.workletDropped || 0) + e.data.dropped;
    };
    src.connect(node); node.connect(mute); S.mic.node = node;
  } else {
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    proc.onaudioprocess = (e) => capture(e.inputBuffer.getChannelData(0), ctx.sampleRate);
    src.connect(proc); proc.connect(mute); S.mic.proc = proc;
  }
  mute.connect(ctx.destination); S.mic.src = src;
  const track = S.mic.stream.getAudioTracks()[0];
  const details = mynahMicSummary(track, ctx.sampleRate);
  S.mic.settings = mynahMicSettings(track);
  S.mic.capabilities = mynahMicCapabilities(track);
  S.mic.track = track;
  if (track && "contentHint" in track) track.contentHint = "speech";
  if (track) {
    track.addEventListener("mute", () => { if (S.mic?.track === track) act("warn", "Microphone muted", "the input device stopped delivering audio"); });
    track.addEventListener("unmute", () => { if (S.mic?.track === track) act("ok", "Microphone resumed", "audio input is live again"); });
    track.addEventListener("ended", () => { if (S.mic?.track === track && S.ws && !S.closing) fail("The microphone device disconnected."); });
  }
  ctx.addEventListener("statechange", () => {
    if (S.mic?.track !== track || !S.ws) return;
    if (ctx.state === "suspended") { act("warn", "Audio capture paused", "resuming the microphone context"); ctx.resume().catch(() => {}); }
  });
  act("", "Microphone", `${track ? track.label || "default input" : "?"} · ${details}`);
  act("", "Capture capabilities", `AEC ${S.mic.capabilities.echoCancellation} · NS ${S.mic.capabilities.noiseSuppression} · AGC ${S.mic.capabilities.autoGainControl}`);
  S.mic.watchdog = setInterval(() => {
    const action = micWatchdog(S.mic, performance.now(), ctx.state, S.ws?.bufferedAmount || 0);
    if (action === "resume_context") {
      act("warn", "Audio capture paused", "resuming the microphone context"); ctx.resume().catch(() => {});
    } else if (action === "recover") {
      recoverMic();
    } else if (action === "stalled" && !S.mic.warnedStalled) {
      S.mic.warnedStalled = true;
      act("bad", "Microphone stalled", "the browser stopped delivering audio; hold-to-speak or reconnect the microphone");
    } else if (action === "backpressure" && !S.mic.warnedBackpressure) {
      S.mic.warnedBackpressure = true;
      act("warn", "Microphone uplink delayed", "network buffering is high; audio frames are being dropped to stay live");
    }
  }, 700);
  setOrb("listening", "Listening", "Speak naturally; interrupt the agent whenever you like. Tap to end.");
}
// the agent is audible while a LOUD buffer is still queued or played < 600 ms ago. Not "anything queued": the engine
// streams silence between replies too, so the queue never empties and the microphone stayed muted for good.
function agentAudible(loudUntil, ctxNow, lastLoudMs, nowMs) {
  return (loudUntil || 0) > ctxNow || nowMs - (lastLoudMs || 0) < 600;
}
// speakers mode: while the agent is audible the microphone hears it back, and the engine would take that for a
// barge-in. Learn the echo's level then and let the microphone through only when it is clearly louder (the caller
// talking over the agent: 10 dB over the echo for 160 ms), and keep it open for a second after; else send silence.
const GATE = { over_db: 10, open_ms: 160, hold_ms: 1000, warm_ms: 300 };
function micCalibration(c, db, audible, ms) {
  c = c || { ms: 0, noiseDb: null, peakDb: -120, ready: false };
  // Only learn quiet ambience. A caller's first sentence arrives before the first reply and must not become the
  // supposed noise floor used by the speaker echo gate.
  if (!audible && c.ms < 1200 && db < -42) {
    c.ms += ms; c.peakDb = Math.max(c.peakDb, db);
    c.noiseDb = c.noiseDb === null ? db : 0.85 * c.noiseDb + 0.15 * db;
    c.ready = c.ms >= 300;
  }
  return c;
}
function micWatchdog(m, now, ctxState, buffered) {
  if (!m) return "none";
  if (ctxState === "suspended") return "resume_context";
  if (now - (m.lastCapture ?? now) > 1400) return (m.recoveries || 0) < 1 ? "recover" : "stalled";
  if (buffered > WS_BUFFER_WARN * 2) return "backpressure";
  return "ok";
}
async function recoverMic() {
  if (!S.mic || S.mic.recovering || S.closing || (S.mic.recoveries || 0) >= 1) return;
  const mic = S.mic;
  mic.recovering = true; mic.recoveries = (mic.recoveries || 0) + 1;
  act("warn", "Recovering microphone", "reopening the browser audio input once");
  [mic.node, mic.proc, mic.src].forEach((n) => n && n.disconnect && n.disconnect());
  mic.stream?.getTracks?.().forEach((t) => t.stop());
  try {
    const stream = await navigator.mediaDevices.getUserMedia(mynahMicConstraints($("micDevice")?.value));
    if (S.mic !== mic || S.closing) { stream.getTracks().forEach((t) => t.stop()); return; }
    mic.stream = stream; mic.recovering = false; mic.warnedStalled = false; startMic();
    act("ok", "Microphone recovered", "audio input is live again");
  } catch (e) {
    if (S.mic === mic) mic.recovering = false;
    act("bad", "Microphone recovery failed", `${e.name || e}; use Hold to speak or reconnect the device`);
  }
}
function echoGate(g, db, audible, ms, noiseDb = null) {
  g = g || { floor: null, warm: 0, loud: 0, hold: 0 };
  if (!audible) return { floor: g.floor, warm: 0, loud: 0, hold: 0, pass: true };
  const n = { ...g, warm: g.warm + ms };
  if (n.floor === null && Number.isFinite(noiseDb)) n.floor = noiseDb;
  if (n.floor === null || n.warm <= GATE.warm_ms) {                  // the first 300 ms of a reply: echo only
    n.floor = n.floor === null ? db : 0.7 * n.floor + 0.3 * db;
    return { ...n, loud: 0, hold: 0, pass: false };
  }
  const above = db > n.floor + GATE.over_db;
  n.loud = above ? g.loud + ms : 0;
  n.hold = n.loud >= GATE.open_ms ? GATE.hold_ms : Math.max(0, g.hold - ms);
  if (!above && n.hold === 0) n.floor = 0.9 * n.floor + 0.1 * db;    // follow the echo, not the caller
  n.pass = n.hold > 0;
  return n;
}
function meter(v) { const el = $("micLevel"); if (el) el.style.transform = `scaleX(${Math.min(1, v * 4).toFixed(3)})`; }

// the microphone goes out at 16 kHz when the device rate is a multiple of it (48 kHz: a third of the bytes). Raw
// 48 kHz PCM is ~770 kbit/s up; on a slow uplink (mobile, a tunnel) it arrived at half speed and the engine fell
// seconds behind the caller, no turn ever ending.
function micRate(r) { return r % IN_RATE === 0 ? IN_RATE : r; }
// average k samples (a box low-pass) and keep one; a buffer's leftover (2048 is not a multiple of 3) is carried
// into the next one, so no sample is dropped. -> [out, leftover]
function decimate(x, k, carry) {
  if (k <= 1) return [x, null];
  const c = carry && carry.length ? carry : null;
  const all = c ? new Float32Array(c.length + x.length) : x;
  if (c) { all.set(c); all.set(x, c.length); }
  const n = Math.floor(all.length / k), y = new Float32Array(n);
  for (let i = 0; i < n; i++) { let a = 0; for (let j = 0; j < k; j++) a += all[i * k + j]; y[i] = a / k; }
  return [y, all.slice(n * k)];
}
// audio piling up in the socket = the uplink is slower than real time: say so once
const WS_BUFFER_WARN = 64000, WS_BUFFER_MAX = 256000;
function upstreamCheck() {
  const buffered = S.ws ? S.ws.bufferedAmount : 0;
  if (buffered > WS_BUFFER_WARN && !S.slowWarned) {
    S.slowWarned = true;
    act("bad", "Slow connection", `the microphone audio is queuing (${Math.round(buffered / 1024)} KiB): replies may lag`);
  }
  return buffered <= WS_BUFFER_MAX;
}
function sendPcm(f32, capturedAt = null) {
  if (!S.ws || S.ws.readyState !== 1) return;
  const seq = S.audioSeq++;
  if (S.mode === "mic" && !upstreamCheck()) {
    S.wsDrops++;
    if (S.mic) S.mic.droppedChunks = (S.mic.droppedChunks || 0) + 1;
    if (!S.micDropWarned) {
      S.micDropWarned = true;
      act("bad", "Audio backpressure", "the uplink is full; dropping old microphone frames to keep the conversation live");
    }
    return false;
  }
  const pcm = new Int16Array(f32.length);
  for (let i = 0; i < f32.length; i++) pcm[i] = Math.max(-1, Math.min(1, f32[i])) * 32767;
  const packet = new ArrayBuffer(8 + pcm.byteLength), view = new DataView(packet);
  view.setUint32(0, seq, true); view.setUint32(4, pcm.length, true);
  new Uint8Array(packet, 8).set(new Uint8Array(pcm.buffer));
  S.ws.send(packet);
  if (S.mic) {
    S.mic.sentSamples = (S.mic.sentSamples || 0) + f32.length;
    S.mic.lastSend = performance.now();
    S.mic.captureToSendMs = capturedAt == null ? null : Math.round(S.mic.lastSend - capturedAt);
    S.mic.lastSeq = seq;
  }
  return true;
}

function stop(reason) {
  const ws = S.ws; if (!ws) return;
  S.closing = true;
  if (S.demo) S.demo.cancelled = true;
  try { ws.send(JSON.stringify({ type: "session.end", reason })); } catch (_) { /* closed */ }
  setOrb("idle", "Ending…", "");
  setTimeout(() => { if (ws.readyState < 2) ws.close(1000, reason); }, 1500);
}

function teardown(label) {
  if (S.demo) S.demo.cancelled = true;
  if (S.mic) {
    if (S.mic.watchdog) clearInterval(S.mic.watchdog);
    [S.mic.node, S.mic.proc, S.mic.src].forEach((n) => n && n.disconnect && n.disconnect());
    S.mic.stream.getTracks().forEach((t) => t.stop()); S.mic = null;
  }
  if (S.pump) { clearInterval(S.pump); S.pump = null; }
  clearInterval(S.timer); S.timer = null;
  if (S.output?.node) { try { S.output.node.disconnect(); } catch (_) {} }
  [S.inCtx, S.outCtx].forEach((c) => c && c.close().catch(() => {})); meter(0);
  S.inCtx = S.outCtx = null; S.ws = null; S.sources = []; S.nextPlay = 0; S.loudUntil = 0; S.gate = null;
  $("pttHold").disabled = true; $("pttHold").classList.remove("on");
  S.slowWarned = false; S.micDropWarned = false; S.wsDrops = 0; S.audioSeq = 0; S.outputStats = null; S.output = null; S.carry = null;
  S.jitterMargin = 0.12; S.jitterArrival = 0; S.jitterGaps = []; S.lastPlayStart = 0; S.lastOutputStats = 0; S.lastUnderruns = 0;
  $("demoBtn").textContent = "▶ Play a demo dialogue"; $("demoBtn").disabled = !(S.cfg && S.cfg.demo_dialogue);
  setOrb("idle", "Tap to talk", label === "Session ended" ? "Session ended. Its trace is in the Traces tab." : label);
}
function fail(msg) { act("bad", "Error", msg); if (S.ws) { S.closing = true; try { S.ws.close(); } catch (_) {} } teardown(msg); }

// ------------------------------------------------------------------ engine events
function onJson(m) {
  if (m.type === "session.created") return onSessionCreated(m);
  if (m.type === "session.closed") { act("", "Session closed", `${m.steps || 0} steps`); return; }
  if (m.type === "tool.confirmed") { act(m.ok ? "ok" : "bad", m.ok ? "Action confirmed" : "Confirmation expired", ""); return; }
  if (m.type === "error") { act("bad", "Engine error", m.error || ""); if (m.error === "busy") fail("The engine is busy (all sessions in use)."); return; }
  if (m.type === "demo.audio" || m.type === "demo.done") return S.demo && S.demo.onLine(m);
  if (m.type !== "event") return;
  if (m.log) log(m.log);
  const ev = m.ev;
  if (ev === "asr.turn") {
    if (m.reason === "endpoint_merged" && S.userMsg && S.userMsg.isConnected && !S.agentMsg) {
      // the engine cancelled the previous turn (the speaker went on) and heard it whole: same bubble
      S.userMsg.querySelector(".text").textContent = m.text || ""; return;
    }
    S.turns++; $("mTurns").textContent = S.turns; S.tTurn = performance.now(); S.lastAsr = S.turns; S.tAsr = S.tTurn; S.agentMsg = null;
    S.userMsg = say("user", m.text, S.mode === "demo" ? "caller · heard by the ASR" : "you · heard by the ASR");
    act("", "Your turn ended", `"${cut(m.text, 60)}"`);
    if (S.mode === "mic") setOrb("thinking", "Thinking…");
  } else if (ev === "asr.second_pass") {
    // an uncertain turn heard again offline before the LLM got it (hybrid/control/second_pass.py)
    act(m.used === "offline" ? "warn" : "", "Turn heard again",
      m.used === "offline" ? `kept the fuller transcript: "${cut(m.offline || "", 60)}"` : `kept the stream's text${m.timed_out ? " (no answer in time)" : ""}`);
  } else if (ev === "llm.request") {
    setOrb("thinking", "Thinking…", "");
  } else if (ev === "tool.started") {
    S.tools++; S.pendingTools++; $("mTools").textContent = S.tools;
    toolChip(m); act("tool", `Tool: ${m.name}`, args(m.args)); setOrb("tool", "Looking it up…", `${m.name}(${args(m.args)})`);
  } else if (ev === "tool.confirmation_required") {
    act("warn", "Confirmation required", m.confirmation_summary || `${m.name}(${args(m.args)})`, {label: "Confirm", click: () => confirmTool(m.confirmation_id)});
    setOrb("confirm", "Confirm action", `Press Confirm to allow ${m.name}.`);
  } else if (ev === "tool.waiting") {
    act("warn", "Tool still running", `${m.s} s`);
  } else if (ev === "tool.completed") {
    S.pendingTools = Math.max(0, S.pendingTools - 1); S.tToolDone = performance.now(); toolDone(m);
    act(m.status === "completed" ? "ok" : "bad", `Tool ${m.status || "completed"}`, `${m.name} · ${m.ms ?? "?"} ms`);
  } else if (ev === "tts.segment") {
    agentText(m.text, m.holding, m.lane === "bc");
    if (m.holding) act("", "Holding phrase", cut(m.text, 60));
  } else if (ev === "llm.done") {
    S.lastDone = S.turns;
  } else if (ev === "audio.flush") {
    flushAudio(); if (S.agentMsg) S.agentMsg.classList.add("cut");
    act("warn", "Barge-in", "the agent stopped talking");
  } else if (ev === "audio.input") {
    if (Number.isFinite(m.real_time_ratio)) { $("orb").dataset.inputRatio = String(m.real_time_ratio); $("mInput").textContent = `${m.real_time_ratio}x`; }
    // what the engine receives from the microphone, until the first turn is heard (a silent device shows here)
    if (S.mode === "mic" && !S.turns) {
      const quiet = m.rms_dbfs == null || m.rms_dbfs < -60 || m.peak < 0.01;
      act(quiet ? "bad" : "", "Engine input", `${m.seconds} s · level ${m.rms_dbfs ?? "silence"} dBFS · peak ${m.peak}` +
        (quiet ? " (almost silent: check the input device)" : ""));
    }
  } else if (ev === "engine.teardown") {
    act("", "Engine closed the session", "");
  } else if (ev === "tts.error" || ev === "ears.error") {
    act("bad", ev, m.error || "");
  }
}

// ------------------------------------------------------------------ agent audio
function onAudio(buf) {
  const ctx = S.outCtx; if (!ctx) return;
  reportOutputStats();
  const pcm = new Int16Array(buf); let peak = 0;
  const b = ctx.createBuffer(1, pcm.length, OUT_RATE), ch = b.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) { ch[i] = pcm[i] / 32768; peak = Math.max(peak, Math.abs(pcm[i])); }
  let engineMs = null;
  if (peak > 300) {                                    // the engine sends silence between replies too
    S.agentLoud = performance.now(); S.agentEver = true;
    if (S.tTurn !== null) { engineMs = Math.round(performance.now() - S.tTurn); S.firstMs.push(engineMs); $("mFirst").textContent = `${engineMs} ms`; act("ok", "Agent speaking", `first audio ${engineMs} ms after your turn`); S.tTurn = null; }
    if ($("orb").dataset.s !== "speaking") setOrb("speaking", "Speaking", S.mode === "mic" ? "Talk over it to interrupt." : "");
  } else if ($("orb").dataset.s === "speaking" && performance.now() - S.agentLoud > 700) {
    setOrb("listening", S.mode === "demo" ? "Demo dialogue" : "Listening", S.mode === "demo" ? "" : "Your turn.");
  }
  updateJitter(performance.now() / 1000, b.duration);
  const end = play(b);
  if (engineMs !== null) {
    const heard = Math.round(engineMs + Math.max(0, (S.lastPlayStart - ctx.currentTime) * 1000));
    S.heardMs.push(heard); $("mHeard").textContent = `${heard} ms`;
  }
  if (peak > 300) S.loudUntil = end;
}
// when the queue has run dry, start the next chunk JITTER_S late: the audio arrives in bursts over a remote link
// (an SSH tunnel to a GPU box), and 50 ms of margin turned every late packet into an audible gap in the reply
const JITTER_S = 0.25;
function startAt(nextPlay, now) { const margin = typeof S !== "undefined" && S.jitterMargin ? S.jitterMargin : JITTER_S; return nextPlay >= now + 0.02 ? nextPlay : now + margin; }
function updateJitter(now, duration) {
  if (S.jitterArrival) {
    const interArrival = now - S.jitterArrival;
    if (interArrival < 0.5) {               // do not mistake a quiet reply gap for network jitter
      const gap = Math.max(0, interArrival - duration);
      S.jitterGaps = (S.jitterGaps || []).concat(gap).slice(-40);
      const sorted = S.jitterGaps.slice().sort((a, b) => a - b);
      const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
      S.jitterMargin = Math.min(0.35, Math.max(0.08, p95 + 0.04));
    } else {
      S.jitterGaps = []; S.jitterMargin = 0.12;
    }
  }
  S.jitterArrival = now;
}
function playbackStatsSummary(stats) {
  const num = (key) => Number.isFinite(stats?.[key]) ? stats[key] : null;
  return { underruns: num("underrunEvents"), underrunMs: num("underrunDuration") === null ? null : Math.round(num("underrunDuration") * 1000),
    avgLatencyMs: num("averageLatency") === null ? null : Math.round(num("averageLatency") * 1000),
    maxLatencyMs: num("maximumLatency") === null ? null : Math.round(num("maximumLatency") * 1000) };
}
function sendClientMetrics() {
  if (!S.ws || S.ws.readyState !== 1 || !S.outputStats) return;
  const capture = S.mic ? { sentSeconds: Math.round((S.mic.sentSamples || 0) / IN_RATE * 10) / 10,
    droppedChunks: S.mic.droppedChunks || 0, workletDroppedChunks: S.mic.workletDropped || 0,
    wsDrops: S.wsDrops || 0, micPeak: Math.round((S.mic.max || 0) * 10000) / 10000,
    inputRatio: Number($("orb").dataset.inputRatio) || null,
    captureAgeMs: S.mic.lastCapture ? Math.round(performance.now() - S.mic.lastCapture) : null,
    captureToSendMs: S.mic.captureToSendMs ?? null, captureIntervalMs: S.mic.captureIntervalMs ?? null,
    lastSeq: S.mic.lastSeq ?? null } : {};
  if (S.rtcStats && typeof mynahRtcStats === "function") capture.rtc = S.rtcStats;
  try { S.ws.send(JSON.stringify({ type: "client.metrics", output: S.outputStats, capture })); } catch (_) { /* closing */ }
}
function reportOutputStats(force = false) {
  const ctx = S.outCtx; if (!ctx) return;
  const now = performance.now(); if (!force && now - S.lastOutputStats < 1000) return;
  S.lastOutputStats = now;
  const base = Number.isFinite(ctx.baseLatency) ? Math.round(ctx.baseLatency * 1000) : null;
  const out = Number.isFinite(ctx.outputLatency) ? Math.round(ctx.outputLatency * 1000) : null;
  const p = { ...playbackStatsSummary(ctx.playbackStats), ...(S.output?.stats || {}) };
  const underruns = p.underruns;
  if (underruns !== null && underruns > S.lastUnderruns) {
    act("warn", "Audio output underrun", `${underruns} device underrun${underruns === 1 ? "" : "s"}` +
      (p.underrunMs === null ? "" : ` · ${p.underrunMs} ms total`));
    S.lastUnderruns = underruns;
    if (S.output?.worklet) {
      const next = Math.min(OUT_RATE * 0.5, Math.max(OUT_RATE * 0.18, (S.output.prebuffer || OUT_RATE * 0.18) + OUT_RATE * 0.08));
      S.output.prebuffer = next; S.output.stable = 0;
      S.output.node.port.postMessage({type: "prebuffer", samples: next});
    }
  } else if (S.output?.worklet && S.output.prebuffer > OUT_RATE * 0.18) {
    S.output.stable = (S.output.stable || 0) + 1;
    if (S.output.stable >= 20) {
      S.output.prebuffer = Math.max(OUT_RATE * 0.18, S.output.prebuffer - OUT_RATE * 0.02);
      S.output.node.port.postMessage({type: "prebuffer", samples: S.output.prebuffer}); S.output.stable = 0;
    }
  }
  S.outputStats = { baseLatencyMs: base, outputLatencyMs: out, ...p };
  if (S.outputStats.prebufferSamples != null) S.outputStats.prebufferMs = Math.round(S.outputStats.prebufferSamples / OUT_RATE * 1000);
  sendClientMetrics();
  if (force) act("", "Audio output", `base ${base ?? "?"} ms · device ${out ?? "?"} ms` +
    (underruns === null ? "" : ` · underruns ${underruns}`) +
    (p.avgLatencyMs === null ? "" : ` · avg ${p.avgLatencyMs} ms`) +
    (p.maxLatencyMs === null ? "" : ` · max ${p.maxLatencyMs} ms`));
}
function play(b) {
  const ctx = S.outCtx;
  if (S.output?.worklet) {
    const samples = b.getChannelData(0).slice();
    const now = ctx.currentTime, start = now + (Number(S.output.stats?.bufferedSamples) || 0) / OUT_RATE;
    S.output.node.port.postMessage({ type: "push", samples: samples.buffer }, [samples.buffer]);
    S.lastPlayStart = start; S.output.end = start + b.duration;
    return S.output.end;
  }
  const src = ctx.createBufferSource(); src.buffer = b; src.connect(ctx.destination);
  S.nextPlay = startAt(S.nextPlay, ctx.currentTime); S.lastPlayStart = S.nextPlay; src.start(S.nextPlay); S.nextPlay += b.duration;
  S.sources.push(src); src.onended = () => { S.sources = S.sources.filter((x) => x !== src); };
  return S.nextPlay;
}
function flushAudio() {
  S.sources.forEach((s) => { try { s.stop(); } catch (_) {} }); S.sources = [];
  if (S.output?.worklet) { S.output.node.port.postMessage({ type: "flush" }); S.output.end = S.outCtx.currentTime; }
  if (S.outCtx) S.nextPlay = S.loudUntil = S.outCtx.currentTime;
}

// ------------------------------------------------------------------ demo dialogue
// The caller's lines (per language) are spoken by the engine with another voice (demo.say -> demo.audio). The page
// plays each line and streams it, resampled to 16 kHz, as the session's input; between lines it streams silence, so
// the engine hears exactly what a microphone would send. The next line waits until the agent has answered.
async function startDemo() {
  const lang = $("lang").value, sc = scenario();
  let script;
  if (S.lines) script = { lines: S.lines, fallback: false };
  else if (!S.storeDemo && sc && sc.demo && sc.demo[lang]) script = { lines: sc.demo[lang], fallback: false };
  else script = await fetch(`/api/demo-script?lang=${encodeURIComponent(lang)}`).then((r) => r.json());
  const d = S.demo = { cancelled: false, queue: [], lines: {}, onLine: null, extra: [] };
  d.onLine = (m) => {
    const L = d.lines[m.id] || (d.lines[m.id] = { chunks: [], done: false });
    if (m.type === "demo.audio") L.chunks.push({ sr: m.sr, pcm: b64pcm(m.pcm) }); else { L.done = true; L.resolve && L.resolve(); }
  };
  S.pump = setInterval(pump, 80);                      // real-time input: one 80 ms chunk per tick (silence or caller)
  setOrb("listening", "Demo dialogue", "A simulated caller is talking to the engine.");
  act("ok", "Demo dialogue", `${script.lines.length} caller lines${script.fallback ? " (English: no script for this language)" : ""}`);
  await sleep(1200);
  const all = script.lines.slice();
  let announced = false;
  for (let i = 0; !d.cancelled; i++) {
    while (i >= all.length && !d.cancelled) {           // the script is done: wait for a tapped example
      if (d.extra.length) { all.push(d.extra.shift()); break; }
      if (!announced) { announced = true; act("ok", "Demo finished", "tap an example to have the caller say it, talk, or End"); }
      await sleep(300);
    }
    if (d.cancelled) break;
    const text = all[i], before = S.lastAsr;
    let pcm24 = await recordedLine(text), sr = 24000;      // a recorded caller line (webui/hybrid/samples), if any
    if (!pcm24) {                                          // else the engine speaks it with the caller voice
      S.ws.send(JSON.stringify({ type: "demo.say", id: i, text }));
      const L = d.lines[i] || (d.lines[i] = { chunks: [], done: false });
      if (!L.done) await new Promise((r) => { L.resolve = r; setTimeout(r, 30000); });
      if (d.cancelled) break;
      pcm24 = concat(L.chunks.map((c) => c.pcm)); sr = L.chunks[0]?.sr || 24000;
    }
    if (!pcm24.length) { act("bad", "Demo", "the caller line came back empty"); continue; }
    callerLine(text);
    const pcm16 = await resample(pcm24, sr, IN_RATE);
    playCaller(pcm24, sr);
    d.queue.push(pcm16);
    await sleep((pcm16.length / IN_RATE) * 1000 + 300);
    await waitAgent(d, before, 25000);
  }
}
// webui/hybrid/samples/manifest.json: {"lines": {text: file}, "dialogues": {lang: {scenario: file}}}
async function recordedLine(text) {
  const f = S.samples && S.samples.lines && S.samples.lines[text];
  if (!f) return null;
  try {
    const buf = await fetch(`/hybrid/samples/${f}`).then((r) => r.arrayBuffer());
    const ctx = new OfflineAudioContext(1, 1, 24000);
    const dec = await ctx.decodeAudioData(buf);
    return dec.sampleRate === 24000 ? dec.getChannelData(0) : await resample(dec.getChannelData(0), dec.sampleRate, 24000);
  } catch (_) { return null; }
}
function pump() {
  const d = S.demo; if (!d || !S.ws || S.ws.readyState !== 1) return;
  let out = new Float32Array(STEP), off = 0;
  while (off < STEP && d.queue.length) {
    const head = d.queue[0], n = Math.min(STEP - off, head.length);
    out.set(head.subarray(0, n), off); off += n;
    d.queue[0] = head.subarray(n); if (!d.queue[0].length) d.queue.shift();
  }
  sendPcm(out);
}
// The agent has answered the caller's line: a new user turn was heard, the LLM finished it, no tool is pending, the
// agent spoke after that turn (and after the last tool result) and has been quiet for 1.4 s.
async function waitAgent(d, before, timeoutMs) {
  const t0 = performance.now();
  while (!d.cancelled && performance.now() - t0 < timeoutMs) {
    await sleep(200);
    const heard = S.lastAsr > before;
    const spoke = S.agentLoud > (S.tAsr || 0) && S.agentLoud > (S.tToolDone || 0);
    const answered = S.lastDone >= S.lastAsr && S.pendingTools === 0 && spoke;
    if (heard && answered && performance.now() - S.agentLoud > 1400) return;
  }
}
function playCaller(pcm, sr) {
  const ctx = S.outCtx; if (!ctx) return;
  const b = ctx.createBuffer(1, pcm.length, sr); b.getChannelData(0).set(pcm);
  const src = ctx.createBufferSource(); src.buffer = b; src.connect(ctx.destination); src.start();
}
async function resample(pcm, from, to) {
  if (from === to) return pcm;
  const off = new OfflineAudioContext(1, Math.ceil(pcm.length * to / from), to);
  const b = off.createBuffer(1, pcm.length, from); b.getChannelData(0).set(pcm);
  const s = off.createBufferSource(); s.buffer = b; s.connect(off.destination); s.start();
  return (await off.startRendering()).getChannelData(0);
}
function b64pcm(s) { const bin = atob(s), n = bin.length / 2, out = new Float32Array(n), v = new DataView(new ArrayBuffer(bin.length)); for (let i = 0; i < bin.length; i++) v.setUint8(i, bin.charCodeAt(i)); for (let i = 0; i < n; i++) out[i] = v.getInt16(2 * i, true) / 32768; return out; }
function concat(arrs) { const n = arrs.reduce((a, x) => a + x.length, 0), out = new Float32Array(n); let o = 0; arrs.forEach((x) => { out.set(x, o); o += x.length; }); return out; }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ------------------------------------------------------------------ conversation + activity views
function resetView() {
  $("chat").innerHTML = ""; $("act").innerHTML = ""; $("log").textContent = "";
  Object.assign(S, { turns: 0, tools: 0, tTurn: null, tAsr: 0, tToolDone: 0, firstMs: [], heardMs: [], agentLoud: 0, agentEver: false, pendingTools: 0, lastAsr: 0, lastDone: 0, agentMsg: null, demo: null });
  ["mTurns", "mTools"].forEach((k) => ($(k).textContent = "0")); $("mFirst").textContent = "—"; $("mHeard").textContent = "—"; $("mTime").textContent = "0 s";
}
function say(role, text, who) {
  const el = document.createElement("div"); el.className = `msg ${role}`;
  el.innerHTML = '<span class="who"></span><span class="text"></span>';
  el.querySelector(".who").textContent = who; el.querySelector(".text").textContent = text || "";
  $("chat").append(el); scroll($("chat")); return el;
}
function agentText(text, holding, backchannel) {
  if (backchannel) return;
  if (!S.agentMsg) S.agentMsg = say("agent", "", "agent");
  const t = S.agentMsg.querySelector(".text"), span = document.createElement("span");
  span.textContent = (t.textContent ? " " : "") + text; if (holding) span.className = "hold";
  t.append(span); scroll($("chat"));
}
function callerLine(text) { const el = document.createElement("div"); el.className = "callerline"; el.textContent = `simulated caller says: “${text}”`; $("chat").append(el); scroll($("chat")); }
function toolChip(m) {
  const el = document.createElement("div"); el.className = "chip"; el.dataset.call = m.call_id || "";
  el.innerHTML = '<span class="fn"></span><span class="st">running…</span>';
  el.querySelector(".fn").textContent = `🔧 ${m.name}(${args(m.args)})`; $("chat").append(el); scroll($("chat"));
  S.agentMsg = null;                                 // the answer after the tool is a new bubble
}
function toolDone(m) {
  const el = [...document.querySelectorAll(".chip")].reverse().find((x) => !m.call_id || x.dataset.call === String(m.call_id));
  if (!el) return; const ok = (m.status || "completed") === "completed";
  el.classList.add(ok ? "ok" : "bad"); el.querySelector(".st").textContent = `${ok ? "✓" : "✗ " + m.status} ${m.ms ?? "?"} ms`;
  el.title = typeof m.result === "string" ? m.result : JSON.stringify(m.result);
}
function act(kind, title, detail, action = null) {
  const li = document.createElement("li"); li.className = kind;
  const t = S.t0 ? fmtS((performance.now() - S.t0) / 1000) : "";
  li.innerHTML = '<span class="t"></span><b></b> <span class="d"></span>';
  li.querySelector(".t").textContent = t; li.querySelector("b").textContent = title; li.querySelector(".d").textContent = detail || "";
  if (action) { const b = document.createElement("button"); b.className = "ghost tiny"; b.type = "button"; b.textContent = action.label; b.addEventListener("click", action.click); li.append(b); }
  $("act").append(li); scroll($("act"));
}
function confirmTool(id) {
  if (!S.ws || S.ws.readyState !== 1 || !id) return;
  try { S.ws.send(JSON.stringify({type: "tool.confirm", confirmation_id: id})); } catch (_) { /* closing */ }
}
function log(line) { const el = $("log"); el.textContent += line + "\n"; if (el.textContent.length > 60000) el.textContent = el.textContent.slice(-50000); if (!el.hidden) scroll(el); }
function scroll(el) { el.scrollTop = el.scrollHeight; }
function args(a) { if (!a) return ""; if (typeof a === "string") return cut(a, 80); return cut(Object.entries(a).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", "), 80); }
function cut(s, n) { s = String(s ?? ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; }
function fmtS(s) { return s < 60 ? `${s.toFixed(0)} s` : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; }

// ------------------------------------------------------------------ traces tab
async function loadSessions() {
  const box = $("sessions");
  if (S.cfg && !S.cfg.traces) { box.innerHTML = '<div class="empty">No trace store configured (start the web UI with --trace-db; make hybrid-multi does).</div>'; return; }
  const { sessions } = await fetch("/api/traces/sessions").then((r) => r.json());
  box.innerHTML = sessions.length ? "" : '<div class="empty">No sessions recorded yet.</div>';
  sessions.forEach((s) => {
    const el = document.createElement("div"); el.className = "sess";
    const dur = s.ended_wall && s.started_wall ? fmtS(s.ended_wall - s.started_wall) : "open";
    el.innerHTML = '<div class="row1"><span class="lang"></span><span class="when"></span><span class="id"></span></div><div class="row2"></div>';
    el.querySelector(".lang").textContent = s.language || "?";
    el.querySelector(".when").textContent = new Date(s.started_wall * 1000).toLocaleString();
    el.querySelector(".id").textContent = s.session_id;
    el.querySelector(".row2").innerHTML = `${dur} · ${s.turns} turns · ${s.tools} tool calls${s.first_ms ? ` · first audio ~${Math.round(s.first_ms)} ms` : ""}${s.errors ? ` · <span class="err">${s.errors} errors</span>` : ""}`;
    el.addEventListener("click", () => { box.querySelectorAll(".sess").forEach((x) => x.classList.remove("sel")); el.classList.add("sel"); loadSession(s.session_id); });
    box.append(el);
  });
}
async function loadSession(id) {
  const det = $("detail"); det.innerHTML = '<div class="empty">Loading…</div>';
  const r = await fetch(`/api/traces/session/${encodeURIComponent(id)}`);
  if (!r.ok) { det.innerHTML = '<div class="empty">Session not found.</div>'; return; }
  const { session, events, spans } = await r.json();
  const t0 = session.started_wall, t1 = Math.max(session.ended_wall || 0, ...spans.map((x) => x.end_wall || x.start_wall), ...events.map((e) => e.wall)), span = Math.max(1, t1 - t0);
  det.innerHTML = "";
  const h = document.createElement("h3"); h.textContent = `${session.language || "?"} · ${session.session_id}`; det.append(h);
  const sub = document.createElement("p"); sub.className = "sub";
  sub.textContent = `${new Date(t0 * 1000).toLocaleString()} · ${fmtS(span)} · voice ${session.voice || "default"}`; det.append(sub);
  const wf = document.createElement("div"); wf.className = "wf";
  ["turn", "llm", "tool", "first_audio"].forEach((kind) => {
    const lane = document.createElement("div"); lane.className = "lane";
    lane.innerHTML = `<span>${{ turn: "turns", llm: "LLM requests", tool: "tool calls", first_audio: "first audio" }[kind]}</span><div class="track"></div>`;
    spans.filter((x) => x.kind === kind).forEach((x) => {
      const b = document.createElement("div"); b.className = `bar ${kind}${x.status && x.status !== "ok" ? " bad" : ""}`;
      b.style.left = `${((x.start_wall - t0) / span) * 100}%`; b.style.width = `${(((x.end_wall || x.start_wall) - x.start_wall) / span) * 100}%`;
      b.title = `${x.name || kind} · ${x.dur_ms ? Math.round(x.dur_ms) + " ms" : ""} · ${x.status || ""}`;
      lane.querySelector(".track").append(b);
    });
    wf.append(lane);
  });
  det.append(wf);
  const fl = document.createElement("div"); fl.className = "filters";
  fl.innerHTML = '<label><input type="checkbox" id="evAll"> every event (not only the ones with a log line)</label>'; det.append(fl);
  const list = document.createElement("div"); list.className = "evlist"; det.append(list);
  const render = () => {
    list.innerHTML = "";
    const all = $("evAll").checked;
    events.filter((e) => all || e.line).forEach((e) => {
      const row = document.createElement("div");
      const cls = e.ev.startsWith("tool") ? "tool" : e.ev.startsWith("asr") ? "asr" : e.ev.startsWith("tts") ? "tts" : e.ev.includes("error") ? "err" : "";
      row.innerHTML = '<span class="t"></span><span></span>'; row.firstChild.textContent = `+${(e.wall - t0).toFixed(2)}s`;
      row.lastChild.className = cls; row.lastChild.textContent = e.line || `${e.ev} ${e.data ? cut(e.data, 160) : ""}`;
      if (e.data) row.title = e.data;
      list.append(row);
    });
  };
  $("evAll").addEventListener("change", render); render();
}

boot();
