// Shared microphone policy for both WebUI clients. Browsers are allowed to
// ignore optional constraints, so callers should also inspect getSettings().
"use strict";

function mynahMicConstraints(deviceId) {
  const audio = {
    channelCount: { ideal: 1 },
    echoCancellation: { ideal: true },
    noiseSuppression: { ideal: true },
    autoGainControl: { ideal: true },
  };
  const supported = navigator.mediaDevices?.getSupportedConstraints?.() || {};
  // voiceIsolation is not consistently implemented; asking only when the
  // browser advertises it keeps older Chromium/Safari capture compatible.
  if (supported.voiceIsolation) audio.voiceIsolation = { ideal: true };
  if (deviceId) audio.deviceId = { exact: deviceId };
  return { audio };
}

function mynahMicSettings(track) {
  const s = track?.getSettings?.() || {};
  return {
    sampleRate: s.sampleRate || null,
    channelCount: s.channelCount || null,
    echoCancellation: s.echoCancellation ?? null,
    noiseSuppression: s.noiseSuppression ?? null,
    autoGainControl: s.autoGainControl ?? null,
    voiceIsolation: s.voiceIsolation ?? null,
  };
}

function mynahMicCapabilities(track) {
  const c = track?.getCapabilities?.() || {};
  const choices = (v) => Array.isArray(v) ? v.map(String).join("/") : (v == null ? "?" : String(v));
  return { echoCancellation: choices(c.echoCancellation), noiseSuppression: choices(c.noiseSuppression),
    autoGainControl: choices(c.autoGainControl), sampleRate: c.sampleRate ? `${c.sampleRate.min}-${c.sampleRate.max}` : "?" };
}

function mynahMicSummary(track, fallbackRate) {
  const s = mynahMicSettings(track);
  const flag = (v) => v === null ? "?" : (v ? "on" : "off");
  return `${s.sampleRate || fallbackRate || "?"} Hz · ${s.channelCount || 1} ch · `
    + `AEC ${flag(s.echoCancellation)} · NS ${flag(s.noiseSuppression)} · AGC ${flag(s.autoGainControl)}`
    + (s.voiceIsolation === null ? "" : ` · isolation ${flag(s.voiceIsolation)}`);
}
