"""Hybrid engine realtime WebSocket server: V2's VoiceServer (protocol unchanged) on HybridEngine.

  python hybrid/server/serve.py --trace-dir DIR --port N  (+ the resource options of server/build.py)

Protocol additions (optional fields only, as Frankenstein v1): session.start {"language": "it"|"en"|"fr",
"voice": NAME}, also as URL query parameters. One language per session, declared at start (never detected); it
drives ASR prompt, LLM policy, normaliser, spoken-numbers parsing, talker language, holding phrase and backchannel.
Prints ``READY port=N`` when it accepts connections.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "frankenstein"))

# Expandable CUDA segments for this process and every model process it starts (they inherit the environment):
# with the default allocator the per-session ears grew about 1.3 GiB per concurrent session (cached, fragmented
# blocks); with it the v3 stack at 8 concurrent dialogues peaked at 16.9 GiB instead of 30.4. Set before torch loads.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def language_list(res) -> list:
    """The served languages with their names, for the web UI's selector."""
    from hybrid import langs
    from hybrid.server.engine import served_languages
    return [{"code": c, "name": langs.get(c).name, "tested": langs.get(c).tested, "status": langs.status(c)}
            for c in served_languages(res)]


def free_memory():
    """(free GPU memory, available host memory) in GB for the admission check; the GPU figure is the device's own
    (cudaMemGetInfo), so it counts every process on it."""
    import torch
    from hybrid.server.multi import host_ram_available_gb
    free = torch.cuda.mem_get_info()[0] / 2 ** 30 if torch.cuda.is_available() else None
    return free, host_ram_available_gb()


def observability(a, td: Path):
    """The server's trace listeners: the SQLite store and the short event log (hybrid/obs.py)."""
    import logging
    from hybrid.obs import LogSink, TraceStore
    sinks, store = [], None
    if a.trace_db != "off":
        import atexit
        store = TraceStore(a.trace_db or td / "f2_traces.sqlite", level=a.trace_db_level)
        atexit.register(store.close)                 # flush the last batch on exit
        sinks.append(store.sink)
    if a.log_events != "off":
        lg = logging.getLogger("hybrid.trace")
        lg.setLevel(logging.INFO)
        lg.propagate = False
        h = logging.StreamHandler(sys.stdout) if a.log_events == "stdout" else logging.FileHandler(td / "events.log")
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(h)
        sinks.append(LogSink(lg).sink)
    return sinks, store


def main():  # pragma: no cover - GPU
    import faulthandler
    import signal
    # kill -USR1 <pid>: every thread's Python stack to stderr (where a stalled server is waiting), no runtime cost
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    from hybrid.server import build as B
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8772)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--idle-timeout", type=float, default=60.0)
    ap.add_argument("--max-sessions", type=int, default=4, help="concurrent sessions (each with its own language)")
    ap.add_argument("--trace-db", default="", help="SQLite trace store (default: TRACE_DIR/f2_traces.sqlite); "
                    "'off' disables it. View it with: python -m hybrid.obs DB")
    ap.add_argument("--trace-db-level", default="normal", choices=["normal", "all"],
                    help="all = also per-frame / per-hop events (large)")
    ap.add_argument("--trace-no-text", action="store_true", help="drop user / agent text from every trace")
    ap.add_argument("--log-events", default="file", choices=["file", "stdout", "off"],
                    help="short per-event lines to TRACE_DIR/events.log (file), the console, or nowhere")
    ap.add_argument("--min-free-vram-gb", type=float, default=2.0,
                    help="refuse a new session (close code 1013, GET /health 503) when less GPU memory is free: the "
                         "next session or language load could run the GPU out of memory and take every session down")
    ap.add_argument("--min-free-ram-gb", type=float, default=1.0,
                    help="the same for the host's available memory (MemAvailable)")
    ap.add_argument("--webrtc-port", type=int, default=0,
                    help="also expose the optional WebRTC /offer server on this port; 0 keeps WebSocket-only (default)")
    ap.add_argument("--v2-server", action="store_true",
                    help="V2's single-session VoiceServer instead of the multi-session server")
    B.add_args(ap)
    a = ap.parse_args()
    from hybrid import profiles
    profiles.apply(a)                            # --profile hybrid-african: its talker, LLM and runtime defaults
    # v3 African profile defaults: 1B Omni int4.  A standard v2 profile keeps its
    # explicit model/path (and omni_factory remains off when none is given).
    if a.talker == "africa" and not a.omni_safetensors and not a.omni_size:
        # Omni CTC v2 1B in int4 (0.55 GB, close to 3B in most of the ten languages); 3B only when it is the one
        # configured or asked for (--omni-size 3b)
        if os.environ.get("HYBRID_OMNI_1B_SAFETENSORS") or not os.environ.get("HYBRID_OMNI_3B_SAFETENSORS"):
            a.omni_size = "1b"
            if a.omni_precision == "bf16":
                a.omni_precision = "int4"
        else:
            a.omni_size = "3b"
    if a.talker == "africa":
        # Default the African profile to the merged tool LoRA, not the CPT base.
        # An explicit non-base --qwen-model still wins; HYBRID_QWEN_MODEL / HYBRID_AFRIQUE_QWEN
        # are treated as the base defaults.
        lora = os.environ.get("HYBRID_AFRIQUE_QWEN_LORA", "")
        base = {os.environ.get("HYBRID_QWEN_MODEL", ""), os.environ.get("HYBRID_AFRIQUE_QWEN", "")}
        if lora and (not a.qwen_model or a.qwen_model in base):
            a.qwen_model = lora
    B.check_setup(a)
    B.resolve_llm(a)
    B.talker_mode(a, check_runtime=True)         # a wrong --talker-mode / --talker / --runtime fails before any load
    td = Path(a.trace_dir)
    td.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    ears = B.start_ears(a, td)
    spec = B.tenant(a)
    pocket = B.start_talker(a, td)               # delta packages / AfricaTTS (defaults), or a phoneme model
    qproc = None
    if a.llm_backend == "qwen":                  # Qwen3.5 on our own inference engine (default), in its process
        qproc = B.start_qwen(a, td)
        make_llm, llm_info = B.qwen_factory(a, qproc, spec), qproc.ready
    else:                                        # Nemotron Nano 9B v2 in this process (fallback)
        from hybrid.llm.nano import NanoShared
        shared = NanoShared(a.nano_dir, str(Path(a.lab_scripts) / "multilingual"), a.nano_precision, a.nano_graph)
        make_llm, llm_info = B.llm_factory(a, shared, spec), shared.mem
    from hybrid.server.engine import HybridEngine, Resources, make_pipeline, voice_for, voice_names
    sinks, store = observability(a, td)
    res = Resources(ears=ears, make_llm=make_llm, make_talker=B.talker_factory(a, pocket),
                    voices=B.voices(a), voice_map=B.voice_map(a),
                    second_pass=getattr(a, "asr_second_pass", "on") == "on", ears_thr=B.thresholds(a),
                    trace_dir=str(td), sinks=sinks, store_text=not a.trace_no_text, omni_factory=B.omni_factory(a),
                    preemptive_llm=bool(getattr(a, "preemptive_llm", False)),
                    preemptive_max_speech_s=float(getattr(a, "preemptive_max_speech_s", 10.0)),
                    preemptive_max_retries=int(getattr(a, "preemptive_max_retries", 3)),
                    africa_guard=bool(getattr(a, "africa_guard", False) and a.talker == "africa"
                                      and (a.omni_size or (a.omni_safetensors and a.omni_tokens))))
    cat = getattr(getattr(pocket, "catalog", None), "languages", None)
    served = B.talker_languages(a)
    if served is not None:                       # AfricaTTS / a phoneme model: the languages of its profile
        res.languages = served
    elif cat is not None:                        # packages: every language folder is served, found by scanning
        res.languages = cat
    from hybrid.server.engine import served_languages
    text = B.text_coverage(served_languages(res), getattr(a, "respell", ""))   # numbers, dates, tool arguments
    import torch
    cfg = B.config_summary(a)
    cfg["torch"] = torch.__version__
    cfg["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print("CONFIG " + json.dumps(cfg, default=str), flush=True)      # what really runs, before READY
    loads = {"load_s": round(time.monotonic() - t0, 1), "config": cfg, "ears": ears.ready, "talker": pocket.ready,
             "llm": llm_info, "text": text}
    (td / "server_loads.json").write_text(json.dumps(loads, indent=1, default=str))
    import asyncio
    if not a.v2_server:
        from hybrid.server.multi import MultiServer
        from hybrid import scenarios as SC
        make = lambda sid, lang, voice, prompt, sink, **kw: make_pipeline(res, sid, lang, voice, prompt, sink, **kw)
        srv = MultiServer(make,
                          max_sessions=a.max_sessions, idle_timeout_s=a.idle_timeout,
                          profile=f"hybrid-{a.llm_backend}", languages=lambda: language_list(res),
                          voices=lambda: voice_names(res),
                          make_caller=lambda sid, lang, voice: res.make_talker(sid, lang, voice_for(res, voice, lang)),
                          scenarios=SC.public, stack=B.stack(a, getattr(pocket, "ready", None)),
                          resources=free_memory, min_vram_gb=a.min_free_vram_gb, min_ram_gb=a.min_free_ram_gb,
                          talker_stats=getattr(getattr(pocket, "langs", None), "stats", None),
                          trace_stats=getattr(store, "stats", None))
        rtc = None
        if a.webrtc_port:
            from hybrid.server.webrtc import WebRtcServer
            rtc = WebRtcServer(make, host=a.host, port=a.webrtc_port)

        async def serve_all():
            tasks = [srv.serve(a.host, a.port, ready=lambda: print(
                f"READY port={a.port} " + json.dumps({**loads, "webrtc_port": rtc.port if rtc else None}, default=str),
                flush=True))]
            if rtc is not None:
                tasks.append(rtc.serve())
            await asyncio.gather(*tasks)

        try:
            asyncio.run(serve_all())
        finally:
            pocket.close()
            ears.close()
            if qproc is not None:
                qproc.close()
        return
    eng = HybridEngine(res)
    from server.serve import make_server                     # v1's server wrapper (language / voice fields)
    from mynah_v2.transport.ws_server import ServerConfig
    cfg = ServerConfig(host=a.host, port=a.port, trace_dir=str(td), idle_timeout_s=a.idle_timeout)
    cfg.backend_profile = f"hybrid-{a.llm_backend}"
    srv = make_server(eng, cfg)
    try:
        asyncio.run(srv.serve(ready=lambda: print(f"READY port={a.port} " + json.dumps(loads, default=str),
                                                  flush=True)))
    finally:
        pocket.close()
        ears.close()


if __name__ == "__main__":
    main()
