"use strict";

// Keep capture and resampling on the audio thread. The page's main thread may be busy painting the transcript,
// decoding agent audio, or servicing a WebSocket; none of that should make microphone time pass at half speed.
const OUTPUT_RATE = 16000;
const CHUNK = 320;                                      // 20 ms of PCM at the engine's input rate

class MynahMicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / OUTPUT_RATE;
    this.input = [];
    this.position = 0;
    this.output = new Float32Array(CHUNK);
    this.n = 0;
    this.pending = false;
    this.dropped = 0;
    this.port.onmessage = (event) => {
      if (event.data?.type === "ack") this.pending = false;
    };
  }

  process(inputs) {
    const x = inputs[0] && inputs[0][0];
    if (!x) return true;
    for (let i = 0; i < x.length; i++) this.input.push(x[i]);
    while (this.position + 1 < this.input.length) {
      const i = Math.floor(this.position), f = this.position - i;
      this.output[this.n++] = this.input[i] + f * (this.input[i + 1] - this.input[i]);
      this.position += this.step;
      if (this.n === CHUNK) {
        if (this.pending) {
          this.dropped += 1;
        } else {
          this.pending = true;
          this.port.postMessage({type: "chunk", pcm: this.output.buffer, dropped: this.dropped}, [this.output.buffer]);
          this.dropped = 0;
        }
        this.output = new Float32Array(CHUNK); this.n = 0;
      }
    }
    // Keep the last sample used by the interpolation pair. The next callback may need it when the ratio is not
    // integral (for example a 44.1 kHz device), and dropping past it would skip input time.
    const drop = Math.min(Math.floor(this.position), Math.max(0, this.input.length - 1));
    if (drop) { this.input.splice(0, drop); this.position -= drop; }
    return true;
  }
}

registerProcessor("mynah-mic", MynahMicProcessor);
