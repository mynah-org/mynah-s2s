"use strict";

// Browser-side WebRTC telemetry is transport-neutral: the current UI stays on WebSocket, while the optional
// WebRTC client can pass RTCPeerConnection.getStats() here without teaching the engine about browser objects.
function mynahRtcStats(report) {
  const rows = [];
  if (report && typeof report.forEach === "function") report.forEach((x) => rows.push(x));
  else if (Array.isArray(report)) rows.push(...report);
  const out = {};
  rows.filter((x) => x && x.kind === "audio").forEach((x) => {
    if (x.type === "inbound-rtp") {
      if (Number.isFinite(x.jitter)) out.jitterMs = Math.round(x.jitter * 1000);
      if (Number.isFinite(x.packetsLost)) out.packetsLost = x.packetsLost;
      if (Number.isFinite(x.concealedSamples)) out.concealedSamples = x.concealedSamples;
      if (Number.isFinite(x.totalSamplesReceived) && x.totalSamplesReceived > 0) {
        out.concealmentRate = Math.round((x.concealedSamples || 0) / x.totalSamplesReceived * 10000) / 10000;
      }
      if (Number.isFinite(x.jitterBufferDelay) && Number.isFinite(x.jitterBufferEmittedCount) && x.jitterBufferEmittedCount > 0) {
        out.jitterBufferMs = Math.round(x.jitterBufferDelay / x.jitterBufferEmittedCount * 1000);
      }
    }
    if (x.type === "remote-inbound-rtp" && Number.isFinite(x.roundTripTime)) out.rttMs = Math.round(x.roundTripTime * 1000);
  });
  return out;
}
