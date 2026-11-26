# Mynah S2S web UI

Minimal HTML5 client and Python bridge (no Node.js, no build step). One page serves the demos of the
repository's three modes; start the mode you want and open <http://127.0.0.1:8787>:

| mode | start | what the page offers |
|---|---|---|
| hybrid (recommended, 15 languages) | `make hybrid-multi` | talk, demo dialogue (simulated caller), Traces tab; language and voice selectors from the server |
| african (ten languages) | `make hybrid-african` | the same page, with the African languages and voices |
| VoiceChat 11B (English) | `make voicechat` (= `make webui-gpu`) | talk, guided samples, tool-call events |

The page adapts to the running server: it lists the languages and voices that server reports. The
hybrid page is described in [`docs/hybrid-multi.md`](../docs/hybrid-multi.md) ("The web UI").

## Local demo

From the repository root:

```bash
uv run --project webui --no-sync python webui/server.py
```

Open <http://127.0.0.1:8787>. The demo mode uses the three scenario presets,
simulates a tool call, and uses the browser's speech synthesis for the spoken
answer. It does not require a checkpoint or a GPU. Click `Connect`, then
`Run guided example`; `Reset` clears the transcript and event stream.

## GPU-backed session

Start the existing V2 server first, then point the bridge at its WebSocket. The
GPU extra installs the optional upstream client library:

```bash
python v2/scripts/serve.py --trace-dir /tmp/mynah-traces --host 127.0.0.1
uv run --project webui --extra gpu python webui/server.py --v2-ws ws://127.0.0.1:8765/v1/session
```

The WebUI GPU target starts V2 with the measured lower-latency INT4 path by
default (and enables cuDNN benchmarking):

```bash
make webui-gpu
```

### Choosing the speech-to-speech engine

One start serves one engine; loading takes minutes, so the choice is made with
`make`, not in the browser:

| Engine | Start | Languages | Browser |
|---|---|---|---|
| Official VoiceChat (default) | `make voicechat` (= `make webui-gpu`) | English only | no language or voice selector |
| hybrid (recommended, `hybrid/`) | `make hybrid-multi` (= `make hybrid-multi`) | the served languages (15 with the standard setup) | its own page: tap to talk, demo dialogue, Traces tab (see `docs/hybrid-multi.md`, "The web UI"); the lab page stays at `/lab` |
| african (`hybrid/ --talker africa`) | `make hybrid-african` | the served African languages (ten by default) | the same page as the hybrid-multi profile (see `docs/hybrid-african.md`) |
| Frankenstein v1 (experimental, `frankenstein/`) | `make webui-gpu ENGINE=frankenstein FRANK_SERVE_ARGS="…"` | the text-to-speech languages (Italian, English, French, German, Spanish, Portuguese, Russian, Chinese, Japanese, Korean) | LANGUAGE and VOICE selectors |

The bridge reports the engine in `/api/config`, and the page shows the LANGUAGE
and VOICE selectors only for the Frankenstein engines. Frankenstein v1's server needs the
paths of its components, for example:

```bash
make webui-gpu ENGINE=frankenstein FRANK_SERVE_ARGS="--trace-dir /tmp/frank-traces \
  --lab-scripts /path/to/labs-scripts --nano-dir /path/to/nemotron-nano \
  --flash-python /path/to/tts-env/bin/python --flash-harness /path/to/harness \
  --flash-root /path/to/tts-weights --flash-voice /path/to/voice.pt \
  --clone Aria=/path/to/reference.wav"
```

See `frankenstein/README.md` and `frankenstein/INTEGRATION.md` for what each
component is and the current limits (one session at a time, slower than real
time while the agent speaks).

The control strip reports the profile of the server that was started. Keep the
label aligned with the V2 flags when comparing profiles:

```bash
make webui-gpu WEBUI_GPU_PROFILE=bf16 V2_SERVE_ARGS="--perf-profile optimized-bf16"
make webui-gpu WEBUI_GPU_PROFILE=q8 V2_SERVE_ARGS="--int8-pack /path/to/voicechat-w8.safetensors"
```

The profile is selected at server startup; changing the label in the browser
does not reload model weights.

To override that default, pass an explicit `V2_SERVE_ARGS` value, for example
`make webui-gpu V2_SERVE_ARGS="--cudnn-benchmark"` for BF16. Direct
`make serve` remains BF16 unless `--int4` or `MYNAH_INT4=1` is supplied.

For an explicit BF16 EarTTS measurement, use
`V2_SERVE_ARGS="--perf-profile optimized-bf16"`. The profile converts the
backbone to BF16 and enables the fused norms and cached RVQ constants before
graph capture; it is opt-in because FP32 EarTTS remains the quality reference.

For INT4/Q8 profiles, fusion coverage, offline packs, and validation results,
see [`docs/q8-quantization.md`](../docs/q8-quantization.md). The short startup
forms are:

```bash
make w8-pack W8_PACK=/path/to/voicechat-w8.safetensors
make webui-gpu V2_SERVE_ARGS="--int8-pack /path/to/voicechat-w8.safetensors"
```

For repeatable startup, export the native packed weights once and pass the bundle
instead:

```bash
make int4-pack INT4_PACK=/path/to/voicechat-int4.safetensors
make webui-gpu V2_SERVE_ARGS="--int4-pack /path/to/voicechat-int4.safetensors"
```

Both commands write `.safetensors` plus a sibling `.json` manifest. No
quantization option means the normal BF16 server path.

To open it from another device on the LAN, use `--host 0.0.0.0` and pass the
machine address so the bridge prints a copy/pasteable URL.

```bash
uv run --project webui --no-sync python webui/server.py --host 0.0.0.0 --advertise-host 192.0.2.20
```

The top bar shows bridge and voice-agent state separately. The button becomes
`Disconnect` during a session and sends `session.cancel` before closing the
browser WebSocket; after a dropped socket it becomes `Reconnect`. The GPU
status changes to `V2 GPU connected` only after the bridge has opened a session
with the V2 server. The conversation header keeps the current `session_id` and
latest tool `call_id` visible for tracing a live interaction.

Select `GPU · v2 server`, click `Connect`, then `Start microphone`. The bridge
forwards browser PCM16 frames and relays V2's PCM16 22.05 kHz audio plus its
JSON event stream. The UI surfaces `thinker.step`, `text.generated`, ASR and
all `tool.*` events without exposing hidden chain-of-thought text.

### Guided real-audio input

When the bridge has access to the generated test corpus, the `INPUT` control
offers guided WAV samples. Choose one, click `Connect`, then `Play guided
sample`. The browser streams the selected user recording at realtime pace to
the actual V2 session; ASR, tool calls, and model TTS are real. The bridge only
serves the explicitly listed corpus files under `WEBUI_AUDIO_ROOT` (default
`~/mynah-s2s/data/agent`), and hides the option when a sample is unavailable.
This is useful for a repeatable demo before granting microphone access.

### Microphone from another machine

Browsers allow microphone capture only from `localhost`, HTTPS, or another
secure origin. If the UI is running on a remote machine, forward its ports to
your computer and open the local URL instead:

```bash
ssh -N -L 8787:127.0.0.1:8787 -L 8788:127.0.0.1:8788 <user>@<host>
```

Then open <http://127.0.0.1:8787>. The browser will be able to request the
microphone after you click `Start microphone`. Speaker output normally does not
have a separate permission prompt; audio playback starts after that user click.

The bridge listens on two small localhost ports: HTTP `8787`, WebSocket `8788`.
It deliberately has no persistence or auth and is intended as a local lab
prototype, not an internet-facing deployment.

Without a tunnel, put a TLS proxy in front of both ports, on one origin: over
HTTPS the hybrid page opens its WebSocket at `/ws` of its own host and port. If
the host is reachable by untrusted users, add authentication to the proxy. A
Caddy example (self-signed certificate: the browser warns once; with a real
domain drop `tls internal` and Caddy gets a certificate itself):

```
{
	admin off
	default_sni <public-ip>
}
https://<public-ip>:<port> {
	tls internal
	handle /ws* {
		reverse_proxy 127.0.0.1:8788
	}
	handle {
		reverse_proxy 127.0.0.1:8787
	}
}
```

Anyone who reaches the port can use the GPU behind it, so restrict the port or
add `basic_auth` when this is not a trusted LAN.

### Optional WebRTC transport

WebSocket is the default and remains the simplest self-hosted path. The hybrid
engine can additionally expose a browser-native WebRTC offer endpoint when the
optional extra is installed:

```bash
uv pip install -e '.[webrtc]'
python hybrid/server/serve.py --trace-dir /tmp/mynah-traces --webrtc-port 8790
```

The endpoint is `POST /offer` on port `8790`; send the browser SDP offer plus an
optional `session` object containing the same `language`, `voice`,
`system_prompt`, `scenario`, and `turn_profile` fields used by WebSocket. The
data channel carries JSON events and tool confirmations; audio is the WebRTC
audio track. Put the endpoint behind the same HTTPS origin (for example
`handle /offer { reverse_proxy 127.0.0.1:8790 }`) before enabling a WebRTC
client. This adapter is intentionally opt-in: it does not change the existing
WebSocket UI or its protocol.

### LAN access with Docker Compose

For a Linux GPU host such as DGX2, `compose.yaml` runs only Caddy. The engine
and bridge stay on the host, so the container does not need CUDA, model mounts,
or the Python environment. Caddy exposes one HTTPS origin and proxies the page
and its WebSocket while keeping ports `8787` and `8788` on localhost. This LAN
mode has no login prompt; anyone who can reach the LAN address can use the GPU.

From `webui/` on the host:

```bash
cp .env.example .env
# Set WEBUI_HOST to the host's LAN IP or a DNS name visible to the client.
docker compose up -d
```

Open `https://<WEBUI_HOST>` from a LAN client.
The first certificate is issued by Caddy's local CA. Install Caddy's root CA
on the client for a warning-free browser session; otherwise accept the browser
warning once. Microphone capture requires HTTPS, and the browser must be able
to resolve `WEBUI_HOST` to the host's LAN address.

The Caddy data volume preserves the local CA across restarts. Stop it with
`docker compose down`; this does not stop the GPU engine or the bridge.

For a deterministic browser microphone smoke test, install the optional
Playwright Chromium runner and feed it a WAV file:

```bash
pip install playwright
playwright install chromium
python webui/hybrid/browser_e2e.py --url https://127.0.0.1/ --audio /tmp/caller.wav \
  --language it --expect-dialogue --insecure
```

The harness uses Chromium's fake capture device, checks the permission path,
visible mic diagnostics and page errors, and with `--expect-dialogue` waits for
one ASR turn plus first agent audio and prints the WebUI latency/tool metrics.
It never opens a real microphone. Run it only against an idle test server; it
does not start DGX2.
