"use strict";

// A bounded output ring. The main thread only posts PCM blocks; playback and underrun accounting stay on the audio
// thread, so transcript rendering or WebSocket bursts cannot create one AudioBufferSourceNode per packet.
class MynahOutputProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.capacity = Math.max(16000, options.processorOptions?.capacity || 22050 * 3);
    this.ring = new Float32Array(this.capacity);
    this.read = 0; this.write = 0; this.frames = 0;
    this.underruns = 0; this.underrunFrames = 0; this.overrunFrames = 0; this.reported = 0;
    this.port.onmessage = (event) => {
      const m = event.data || {};
      if (m.type === "flush") { this.read = this.write; this.frames = 0; return; }
      if (m.type !== "push" || !m.samples) return;
      const x = new Float32Array(m.samples), keep = Math.min(x.length, this.capacity);
      if (x.length > keep) this.overrunFrames += x.length - keep;
      const start = x.length - keep;
      if (this.frames + keep > this.capacity) {
        const drop = this.frames + keep - this.capacity;
        this.read += drop; this.frames -= drop; this.overrunFrames += drop;
      }
      for (let i = start; i < x.length; i++) this.ring[(this.write++) % this.capacity] = x[i];
      this.frames += keep;
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0]?.[0];
    if (!out) return true;
    let got = 0;
    for (; got < out.length && this.frames; got++) {
      out[got] = this.ring[(this.read++) % this.capacity]; this.frames--;
    }
    for (; got < out.length; got++) out[got] = 0;
    if (got < out.length) {
      // Silence intentionally queued by the server is indistinguishable from an empty ring, so this is a diagnostic
      // trend only; it becomes actionable when it correlates with a non-silent server output segment.
      this.underruns += 1; this.underrunFrames += out.length - got;
    }
    this.reported += out.length;
    if (this.reported >= sampleRate) {
      this.port.postMessage({type: "stats", underruns: this.underruns,
        underrunMs: Math.round(this.underrunFrames / sampleRate * 1000),
        overrunSamples: this.overrunFrames, bufferedSamples: this.frames});
      this.reported = 0;
    }
    return true;
  }
}

registerProcessor("mynah-output", MynahOutputProcessor);
