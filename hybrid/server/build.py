"""Load the shared resources of a hybrid engine server (or lab run) from command-line options.

Placement and memory are options, so the same code serves a 24 GB card, a 48 GB card and a unified-memory host:
  --ears-device cuda|cpu        the ears process (Nemotron 0.6B fp32 + GRU): ~2.5 GB on the device
  --nano-precision bf16|int4-decode   the text LLM (bf16 weights ~17 GB; int4-decode adds INT4 copies for decode)
  --talker-device cuda|cpu      Pocket (24-layer: ~1.5 GB per loaded language on the device)
  --pocket-max-langs N          languages kept loaded by the Pocket process (LRU; pocket_swap will plan this)
  --threads N                   CPU threads per process (torch intra-op), for hosts with few vCPUs
Every process reports its own CUDA allocated / reserved / peak and host RSS (``mem`` op), so the per-component
footprint is measured, not assumed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


TALKER_MODES = ("auto", "delta", "phonemes-eu", "africatts", "phonemes-africa")
# Hugging Face repositories of the phoneme models (make hybrid-multi-setup / hybrid-african-setup TALKER=phonemes download them).
PHONEME_REPOS = {"phonemes-eu": "gabrione/pocket-tts-phonemes-multilang",
                 "phonemes-africa": "gabrione/pocket-tts-phonemes-africa"}
PHONEME_SETUP = {"phonemes-eu": "make hybrid-multi-setup TALKER=phonemes",
                 "phonemes-africa": "make hybrid-african-setup TALKER=phonemes"}
PHONEME_ENV = {"phonemes-eu": "HYBRID_PHONEME_EU_MODEL", "phonemes-africa": "HYBRID_PHONEME_AFRICA_MODEL"}


def add_args(ap) -> None:
    env = os.environ.get
    ap.add_argument("--lab-scripts", default=str(ROOT / "labs" / "multilingual" / "scripts"),
                    help="agentbench + multilingual lab scripts (tenant tools; default: this repository's copy)")
    ap.add_argument("--tenant", default="tenant_furniture.json")
    ap.add_argument("--nano-dir", default=env("HYBRID_NANO_DIR", ""))
    ap.add_argument("--profile", default=env("HYBRID_PROFILE", ""), choices=["", "hybrid-multi", "hybrid-african"],
                    help="the profile's defaults (hybrid/profiles.py): hybrid-african = --talker africa --llm-preset "
                         "afrique --runtime procs; explicit flags win")
    ap.add_argument("--respell", default=env("HYBRID_RESPELL", ""),
                    help="pronunciation overrides, a TSV of lang <TAB> written <TAB> spoken ('*' = every language): "
                         "brand and product names said the tenant's way, before the number normaliser")
    ap.add_argument("--tool-retry", default=env("HYBRID_TOOL_RETRY", "auto"),
                    help="auto|N: a tool call the model opened but wrote wrongly is answered with the expected format "
                         "and retried up to N times per request (auto: 2 on the African profile, 0 elsewhere)")
    ap.add_argument("--tool-grounding", default=env("HYBRID_TOOL_GROUNDING", "auto"), choices=["auto", "on", "off"],
                    help="hold a reply after a tool result until it says one of the result's values, else regenerate "
                         "it once with a reminder (auto: on for the African profile; costs the reply's generation "
                         "time before speech, only after tools whose results carry numbers)")
    ap.add_argument("--repeat-guard", default=env("HYBRID_REPEAT_GUARD", "auto"), choices=["auto", "on", "off"],
                    help="cut an answer that repeats its first sentence (auto = on for every profile)")
    ap.add_argument("--llm-preset", dest="llm_choice", default=env("HYBRID_LLM", "qwen4b"),
                    choices=["qwen4b", "moe", "moe-awq", "nano", "afrique"],
                    help="the brain (env HYBRID_LLM): qwen4b = Qwen3.5-4B int8 (recommended), moe = Qwen3.6-35B-A3B "
                         "(NVFP4 or AWQ checkpoint), nano = Nemotron Nano 9B v2 (legacy); sets --llm-backend and "
                         "--qwen-mode unless they are given")
    ap.add_argument("--llm-backend", default="", choices=["", "nano", "qwen"],
                    help="nano = Nemotron Nano 9B v2 in this process; qwen = a Qwen3.5 process (own inference engine "
                         "if --qwen-src points at it, else HF generate)")
    ap.add_argument("--qwen-python", default=sys.executable,
                    help="procs runtime: Qwen process's Python (default: this interpreter)")
    ap.add_argument("--qwen-src", default="", help="root that contains hybrid.llm.qwen_own (own engine)")
    ap.add_argument("--qwen-model", default=env("HYBRID_QWEN_MODEL", ""), help="Qwen3.5 snapshot dir (env HYBRID_QWEN_MODEL)")
    ap.add_argument("--qwen-mode", default="", help="own engine weights: int8 | bf16 (quantised checkpoints such as "
                    "NVFP4 / AWQ are detected); default from --llm-preset")
    ap.add_argument("--qwen-slots", type=int, default=8)
    ap.add_argument("--pocket-voices", default=os.environ.get("HYBRID_POCKET_VOICES", ""),
                    help="a snapshot of kyutai/pocket-tts(-without-voice-cloning) with languages/<lang>/embeddings: "
                         "voices named native:<name> (--voice giovanni=native:giovanni) use Kyutai's predefined voice "
                         "of each session's language (community languages fall back to the default voice)")
    ap.add_argument("--asr-second-pass", default=os.environ.get("HYBRID_ASR_SECOND_PASS", "on"), choices=("on", "off"),
                    help="an uncertain user turn (voice before the first transcribed word, or voice and no text) is "
                         "transcribed again offline before the LLM gets it (hybrid/control/second_pass.py)")
    ap.add_argument("--ears-thread", default="off", choices=("on", "off"),
                    help="ears on their own thread and CUDA stream (talker stress: fewer audio gaps, but ears, LLM "
                         "and talker all slower from GIL and GPU contention; off: on the scheduler, before the talker)")
    ap.add_argument("--nano-precision", default="int4-decode", choices=["bf16", "int4-decode"])
    ap.add_argument("--nano-graph", action="store_true", help="decode CUDA graph for the spoken reply (v1 G8)")
    ap.add_argument("--ears-python", default=sys.executable, help="procs runtime: the ears process's Python")
    ap.add_argument("--ears-bundle", default=env("HYBRID_EARS_BUNDLE", ""),
                    help="nineninesix/tyger snapshot dir (env HYBRID_EARS_BUNDLE)")
    ap.add_argument("--ears-device", default="cuda")
    ap.add_argument("--ears-procs", type=int, default=1, help="ears processes; sessions are spread across them")
    ap.add_argument("--talker", default="swap", choices=["pocket", "swap", "flash", "africa"],
                    help="pocket = one Pocket model per language; swap = pocket_swap (shared base + language packages); "
                         "africa = AfriSpeech Africa TTS (one 110M model for many languages, separate process)")
    ap.add_argument("--swap-root", default=str(ROOT / "pocket_swap"))
    ap.add_argument("--swap-base", default="", help="pocket_swap base checkpoint (english_2026-09_24l)")
    ap.add_argument("--swap-packages", default="", help="pocket_swap language packages: w4 (default choice), w8, wfp8 or bf16")
    ap.add_argument("--swap-mode", default="ondemand", choices=["ondemand", "materialise"],
                    help="ondemand = mode (b): compressed language terms applied on the fly (default)")
    ap.add_argument("--swap-preset", default="l40s-16g", help="pocket_swap preset: l40s-16g | gb10 | l4-24g")
    ap.add_argument("--pocket-python", default="")
    ap.add_argument("--pocket-hf-home", default="")
    ap.add_argument("--talker-device", default="cuda")
    ap.add_argument("--pocket-max-langs", type=int, default=3)
    ap.add_argument("--flash-python", default="")
    ap.add_argument("--flash-harness", default="")
    ap.add_argument("--flash-root", default="")
    ap.add_argument("--voice", action="append", default=[], help="NAME=reference.wav (first = default)")
    ap.add_argument("--voice-map", default=os.environ.get("HYBRID_VOICE_MAP", ""),
                    help="JSON file {lang: {NAME: reference.wav | native:<name>}}: per-language voices (a native "
                         "speaker's reference, or Kyutai's predefined voice) that override --voice for that "
                         "language; relative paths are resolved from the file's folder")
    ap.add_argument("--chunking", default="", help="talker chunking override: sentence | whole | progressive")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ep-thr", action="append", default=[], help="LANG=threshold for the endpoint head")
    ap.add_argument("--omni-safetensors", default="", help="Omni .safetensors (our Torch model)")
    ap.add_argument("--omni-tokens", default="", help="Omni token table (official tokenizer-derived)")
    ap.add_argument("--omni-size", default="", choices=["", "300m", "1b", "3b"],
                    help="named Omni model; uses HYBRID_OMNI_300_SAFETENSORS / HYBRID_OMNI_1B_SAFETENSORS / "
                         "HYBRID_OMNI_3B_SAFETENSORS and HYBRID_OMNI_TOKENS (one release: v1 or v2). "
                         "For --talker africa the default is 1b + int4.")
    ap.add_argument("--omni-device", default="cuda", choices=["cpu", "cuda"], help="Torch Omni device")
    ap.add_argument("--omni-precision", default="bf16", choices=["bf16", "int8", "int4"],
                    help="weight-only Omni precision (safetensors master weights are bf16)")
    ap.add_argument("--omni-batch-size", type=int, default=8, help="cross-session Omni endpoint batch size")
    ap.add_argument("--omni-batch-wait-ms", type=float, default=8.0, help="wait to collect concurrent endpoints")
    ap.add_argument("--omni-chunk-s", type=float, default=8.0, help="0 = transcribe the whole endpoint segment")
    ap.add_argument("--omni-overlap-s", type=float, default=1.0)
    ap.add_argument("--omni-max-seconds", type=float, default=40.0)
    ap.add_argument("--africa-python", default=env("HYBRID_AFRICA_PYTHON", ""),
                    help="interpreter with africa-tts + africa-g2p + pocket-tts (--talker africa)")
    ap.add_argument("--africa-hf-home", default=env("HYBRID_AFRICA_HF_HOME", ""),
                    help="HF cache for the Africa TTS process (fallback: --pocket-hf-home)")
    ap.add_argument("--africa-model", default=env("HYBRID_AFRICA_MODEL", "africa-tts"),
                    help="Africa TTS model repo id or local folder")
    ap.add_argument("--africa-device", default=env("HYBRID_AFRICA_DEVICE", "cpu"), choices=["cpu", "cuda"])
    ap.add_argument("--africa-langs", default=env("HYBRID_AFRICA_LANGS", "sw,sn,lg,zu,xh,ha,ig,yo,rw,am"),
                    help="comma-separated session languages served by the African profile")
    ap.add_argument("--africa-temperature", type=float, default=0.3)
    ap.add_argument("--africa-emit-ms", type=float, default=160.0)
    ap.add_argument("--africa-codeswitch", default="on", choices=["on", "off"])
    ap.add_argument("--africa-english-lexicon", default=env("HYBRID_ENGLISH_LEXICON", ""),
                    help="single runtime: the English word table for AfricaTTS's code-switched English words "
                         "(the setup's lexicon/en.tsv; without it they use the language's own rules, never espeak-ng)")
    ap.add_argument("--africa-guard", action=argparse.BooleanOptionalAction, default=True,
                    help="wrap the ears with the energy/hangover guard (default on for the African profile)")
    ap.add_argument("--africa-no-tools", action=argparse.BooleanOptionalAction, default=False,
                    help="disable v2 tools for the African base LLM (default off: tools enabled)")
    ap.add_argument("--africa-tool-router", action=argparse.BooleanOptionalAction, default=False,
                    help="route catalogue requests to search_catalog before the LLM and answer with a completion "
                         "prompt (a fallback for a base model without tool training; off by default: the tool LoRA "
                         "calls the tools itself)")
    ap.add_argument("--africa-download", action="store_true", help="allow the first Africa TTS model download")
    ap.add_argument("--africa-workers", type=int, default=2,
                    help="Africa TTS model instances when tensor batching is disabled")
    ap.add_argument("--africa-tensor-batch", action=argparse.BooleanOptionalAction, default=True,
                    help="use AfricaBatchTTS true tensor batching (one model, multiple rows)")
    ap.add_argument("--africa-batch-size", type=int, default=4)
    ap.add_argument("--africa-batch-wait-ms", type=float, default=12.0)
    ap.add_argument("--talker-mode", default=env("HYBRID_TALKER_MODE", "auto"), choices=TALKER_MODES,
                    help="auto = today's talker of the profile (delta packages, or AfricaTTS with --talker africa); "
                         "phonemes-eu = one phoneme-input Pocket model for 14 European/Asian languages; "
                         "phonemes-africa = one phoneme-input Pocket model for the African profile (with --talker "
                         "africa); delta / africatts name today's talkers explicitly. Phoneme modes need --runtime "
                         "procs and --phoneme-python (env HYBRID_TALKER_MODE)")
    ap.add_argument("--phoneme-python", default=env("HYBRID_PHONEME_PYTHON", ""),
                    help="interpreter with torch + pocket-tts>=4.0.1 + phonemizer/libespeak-ng (written by the setup "
                         "with the talker mode); env HYBRID_PHONEME_PYTHON")
    ap.add_argument("--phoneme-model", default="",
                    help="frozen phoneme model folder (default: env HYBRID_PHONEME_EU_MODEL / HYBRID_PHONEME_AFRICA_MODEL; "
                         "downloaded from " + ", ".join(PHONEME_REPOS.values()) + " by the setup)")
    ap.add_argument("--phoneme-tokenizer", default=env("HYBRID_PHONEME_TOKENIZER", ""),
                    help="the IPA tokenizer (default: found in the model folder or named by its smoke.yaml)")
    ap.add_argument("--phoneme-langs", default=env("HYBRID_PHONEME_LANGS", ""),
                    help="served codes (default: every language of the mode's profile)")
    ap.add_argument("--phoneme-g2p", default=env("HYBRID_PHONEME_G2P", ""),
                    help="G2P overrides LANG=espeak|rules|africa-g2p, comma-separated (default: the profile's map)")
    ap.add_argument("--phoneme-voice", action="append", default=[],
                    help="LANG=reference.wav or default=reference.wav (repeatable); sessions whose voice is an "
                         "audio file use it (default: --voice's default voice)")
    ap.add_argument("--phoneme-device", default=env("HYBRID_PHONEME_DEVICE", "cuda"), choices=["cpu", "cuda"])
    ap.add_argument("--phoneme-temperature", type=float, default=0.3)
    ap.add_argument("--phoneme-cfg", type=float, default=2.0, help="classifier-free guidance (1 = off, half the work)")
    ap.add_argument("--phoneme-eos-threshold", type=float, default=-1.0)
    ap.add_argument("--phoneme-batch-size", type=int, default=8)
    ap.add_argument("--phoneme-batching", default="continuous", choices=["continuous", "batch"],
                    help="phoneme talker: rows join a running batch (continuous) or wait for fixed batches")
    ap.add_argument("--phoneme-kv-capacity", type=int, default=768,
                    help="phoneme talker (continuous): FlowLM positions per slot (rebased when full; >= prefix + max frames)")
    ap.add_argument("--phoneme-precision", default="w4", choices=["w4", "w8", "bf16", "fp32"],
                    help="phoneme talker (continuous): transformer weights int4 (w4, default) / int8 (w8) with bf16 "
                         "activations and KV, or bf16, or fp32 as trained")
    ap.add_argument("--phoneme-graphs", default="on", choices=["on", "off"],
                    help="phoneme talker (continuous): the decode step captured as a CUDA graph")
    ap.add_argument("--phoneme-batch-wait-ms", type=float, default=12.0)
    ap.add_argument("--phoneme-emit-ms", type=float, default=160.0)
    ap.add_argument("--phoneme-lexicon", default=env("HYBRID_PHONEME_LEXICON", ""),
                    help="single runtime: the word -> IPA tables (<lang>.tsv; default <phoneme model>/lexicon)")
    ap.add_argument("--phoneme-ahead-s", type=float, default=1.5,
                    help="single runtime: skip a talker step while every row has this much audio ahead of real time")
    ap.add_argument("--phoneme-keep-stress", action="store_true",
                    help="phoneme talker: IPA with word stress (default: the model's manifest.json keep_stress)")
    ap.add_argument("--phoneme-espeak-require", action="store_true", help=argparse.SUPPRESS)   # now the default
    ap.add_argument("--phoneme-espeak-any", action="store_true",
                    help="phoneme talker: start with another espeak-ng than 1.51, the training version (it refuses by default)")
    ap.add_argument("--tool-timeout", type=float, default=10.0,
                    help="seconds a tool call may run (e.g. 10 or 30); then it is stopped: its later result is "
                         "recorded in the ledger as late and never used")
    ap.add_argument("--tool-timeout-reply", default="canned", choices=["canned", "model"],
                    help="when every call of a round timed out: canned = say a fixed 'sorry, I could not retrieve "
                         "it' line in the session language (no extra LLM round); model = the LLM answers from the "
                         "timeout error")
    ap.add_argument("--tool-first-wait-s", type=float, default=1.5,
                    help="from this many seconds into a tool call the engine checks every second whether the agent "
                         "is silent and says an on-hold reminder (0 = never)")
    ap.add_argument("--tool-max-calls", type=int, default=8,
                    help="maximum tool executions allowed in one caller turn")
    ap.add_argument("--preemptive-llm", action="store_true",
                    help="start chat-only LLM speculation from a stable transcript; tools and TTS still wait for endpoint")
    ap.add_argument("--preemptive-max-speech-s", type=float, default=10.0,
                    help="maximum utterance duration eligible for speculative chat generation")
    ap.add_argument("--preemptive-max-retries", type=int, default=3,
                    help="maximum speculative restarts while one utterance is changing")
    ap.add_argument("--tool-delay-s", type=float, default=0.0, help="lab: every tool backend sleeps N seconds first")
    ap.add_argument("--no-tool-rule", dest="tool_rule", action="store_false",
                    help="v2b: without the tool rule in the system prompt and the localized decision question")
    ap.add_argument("--runtime", default="single", choices=["procs", "single"],
                    help="single = ONE process owns the GPU: our own ears, Qwen and Pocket runtimes under one scheduler "
                         "(hybrid/runtime.py); procs = the ears / talker / Qwen processes")
    ap.add_argument("--pocket-weights", default=env("HYBRID_POCKET_WEIGHTS", ""),
                    help="single: the Pocket cloning snapshot (languages/<lang>/model.safetensors; env HYBRID_POCKET_WEIGHTS)")
    ap.add_argument("--pocket-tokenizers", default=env("HYBRID_POCKET_TOKENIZERS", ""),
                    help="single: where languages/<lang>/tokenizer.json are (env HYBRID_POCKET_TOKENIZERS)")
    ap.add_argument("--pocket-preload", default="it,en,fr", help="single: talker languages loaded at start")
    ap.add_argument("--pocket-packages", default=env("HYBRID_POCKET_PACKAGES", ""),
                    help="single: the talker language folder <root>/<code>/<precision>/ (env HYBRID_POCKET_PACKAGES; "
                         "docs/hybrid-multi-languages.md); without it each language loads from its full checkpoint")
    ap.add_argument("--pocket-precision", default=env("HYBRID_POCKET_PRECISION", "int4"),
                    help="which package of each language: int4 / int8 / bf16 (deltas on the English base, default "
                         "int4) or w4 / w8 (weight-only)")
    ap.add_argument("--pocket-families", default=env("HYBRID_POCKET_FAMILIES", "24l,6l"),
                    help="model families in order of preference (24-layer, then 6-layer)")
    ap.add_argument("--pocket-base-precision", default="bf16", choices=["bf16", "int8", "int4"],
                    help="the shared base backbone of the delta packages: bf16 (exact) or quantised once")
    ap.add_argument("--pocket-base", default=env("HYBRID_POCKET_BASE", ""),
                    help="single + packages: the checkpoint whose Mimi (codec + voice-cloning encoder) every language "
                         "shares (default: the English checkpoint under --pocket-weights)")
    ap.add_argument("--talker-vram-langs", type=int, default=4,
                    help="talker languages kept resident on the GPU (LRU; a language in use is never evicted)")
    ap.add_argument("--talker-vram-cap", default=env("HYBRID_TALKER_VRAM_CAP", "hard"), choices=["soft", "hard"],
                    help="soft: a language in use is never evicted, so more concurrent languages than "
                         "--talker-vram-langs go over it for a while; hard: never more than --talker-vram-langs on the "
                         "GPU (a new language takes the slot of one that is not speaking, else waits), bounded memory")
    ap.add_argument("--talker-host-langs", type=int, default=8, help="language packages kept in host RAM (LRU)")
    ap.add_argument("--talker-rotate", type=int, default=0,
                    help="lab: spread the sessions of a language over N package copies NAME@00..NAME@N-1 "
                         "(a stress test of the language cache)")
    ap.add_argument("--talker-budget-ms", type=float, default=40.0)
    ap.add_argument("--child-env", action="append", default=[],
                    help="KEY=VALUE for the ears and talker processes (their own environments' caches / headers)")


def session_lang(code: str):
    """frankenstein_s2s's SessionLanguage for the LLM prompt; a language it does not list (one added by a package
    folder's language.json) is built from hybrid.langs."""
    from frankenstein_s2s.lang import SessionLanguage, session_language
    try:
        return session_language(code)
    except ValueError:
        from hybrid import langs
        x = langs.get(code)
        return SessionLanguage(code, x.asr_locale, x.name, x.pocket)


def check_setup(a) -> None:
    """Fail at once, with what to do, when the models are not set up (pure but for the file checks): the serve
    targets read the paths from the env file the setup writes; without it the ears bundle path is empty."""
    b = getattr(a, "ears_bundle", "") or ""
    if not b or not (Path(b) / "nemotron" / "config.json").exists():
        raise SystemExit(f"the ears bundle is missing ({b or 'HYBRID_EARS_BUNDLE not set'}): run the profile's setup "
                         "first (make hybrid-multi-setup / make hybrid-african-setup, or bash scripts/install.sh); it "
                         "downloads the models and writes the env file the serve and test targets read")


def resolve_llm(a) -> None:
    """Fill --llm-backend / --qwen-mode from --llm-preset when they were not given (call right after parse_args)."""
    from hybrid import profiles
    profiles.apply(a)                                      # --profile first: it may set --llm-preset
    ch = getattr(a, "llm_choice", "qwen4b")
    if not getattr(a, "llm_backend", ""):
        a.llm_backend = "nano" if ch == "nano" else "qwen"
    if not getattr(a, "qwen_mode", ""):
        a.qwen_mode = "int8" if ch in ("qwen4b", "afrique") else "bf16"
    if ch in ("qwen4b", "afrique"):
        os.environ.setdefault("QWEN_OWN_LMHEAD", "int8")      # the measured default: int8 lm_head too
    if ch == "afrique":
        a.qwen_model = getattr(a, "qwen_model", "") or os.environ.get("HYBRID_AFRIQUE_QWEN", "")   # explicit / LoRA first


def stack(a, talker_ready: dict | None = None) -> dict:
    """What this server runs, for the web UI's header (sent with server.ready): the mode and one line per part.
    ``talker_ready``: the talker process's ready event (a phoneme talker reports its model and espeak-ng there)."""
    from hybrid import profiles
    africa = getattr(a, "talker", "") == "africa"
    omni = bool(getattr(a, "omni_safetensors", "") or getattr(a, "omni_size", ""))
    size = (getattr(a, "omni_size", "") or "").upper()
    if not size:                                       # an explicit file: omni3b_v2.safetensors -> 3B
        import re
        m = re.search(r"omni[-_]?(300m|1b|3b)", Path(getattr(a, "omni_safetensors", "") or "").name, re.I)
        size = m.group(1).upper() if m else "custom"
    asr = f"Omni CTC v2 {size} {getattr(a, 'omni_precision', '') or ''} (whole turn)".replace("  ", " ") if omni \
        else "Nemotron streaming ASR (Tyger ears)"
    ch = getattr(a, "llm_choice", "qwen4b")
    model = Path(getattr(a, "qwen_model", "") or "").name
    for part in Path(getattr(a, "qwen_model", "") or "").parts:   # an HF cache snapshot: name the repository
        if part.startswith("models--"):
            model = part[len("models--"):].replace("--", "/", 1)
    llm = {"qwen4b": "Qwen3.5 4B", "moe": "Qwen3.6 35B-A3B", "moe-awq": "Qwen3.6 35B-A3B AWQ",
           "nano": "Nemotron Nano 9B v2"}.get(ch, "AfriqueQwen3.5 4B 50Langs Instruct + tool LoRA")
    if ch in ("qwen4b", "afrique"):
        llm += f", {getattr(a, 'qwen_mode', '') or 'int8'}"
    return {"mode": profiles.of(a),
            "turns": "Tyger GRU" + (" + energy guard" if africa and getattr(a, "africa_guard", False) else ""),
            "asr": asr, "llm": llm, **({"llm_model": model} if model else {}),
            "tools": tools_label(a),
            "talker_cache": f"{getattr(a, 'talker_vram_langs', 4)} languages in VRAM ({getattr(a, 'talker_vram_cap', 'soft')} cap), "
                            f"{getattr(a, 'talker_host_langs', 8)} in RAM",
            "talker": talker_label(a, talker_ready)}


def tools_label(a) -> str:
    """The tool-call safety nets really active (pure): malformed-call retries and result grounding."""
    from hybrid.llm.qwen import grounding_for, tool_retry_for
    n, g = tool_retry_for(a), grounding_for(a)
    return f"retry {n}" + (", grounding on" if g else ", grounding off")


def config_summary(a) -> dict:
    """What this server really runs, printed at start (CONFIG line) and kept in server_loads.json (pure): the
    profile, the talker, each model's precision, the preloaded languages, the talker language cache and the limits."""
    from hybrid import profiles
    from hybrid.llm.qwen import grounding_for, tool_retry_for
    tm = getattr(a, "talker_mode", "") or "auto"
    phon = tm.startswith("phonemes")
    africa = getattr(a, "talker", "") == "africa"
    q = {"llm": f"{getattr(a, 'llm_choice', '')} {getattr(a, 'qwen_mode', '') or 'auto'}".strip()}
    if phon:
        q["talker"] = f"phoneme model {getattr(a, 'phoneme_precision', '')}"
    elif africa:
        q["talker"] = "AfricaTTS"
    else:
        q["talker"] = (f"delta packages {getattr(a, 'pocket_precision', '')}, "
                       f"base {getattr(a, 'pocket_base_precision', '')}")
    if africa or getattr(a, "omni_size", ""):
        q["asr"] = f"Omni CTC v2 {getattr(a, 'omni_size', '') or 'custom'} {getattr(a, 'omni_precision', '')}"
    out = {"profile": profiles.of(a), "talker_mode": tm, "precision": q,
           "preload": getattr(a, "pocket_preload", ""),
           "limits": {"max_sessions": getattr(a, "max_sessions", None), "llm_slots": getattr(a, "qwen_slots", None),
                      "min_free_vram_gb": getattr(a, "min_free_vram_gb", None),
                      "min_free_ram_gb": getattr(a, "min_free_ram_gb", None)},
           "tools": {"retry": tool_retry_for(a), "grounding": grounding_for(a)}}
    if not phon and not africa:
        out["talker_cache"] = {"vram_langs": getattr(a, "talker_vram_langs", None),
                               "cap": getattr(a, "talker_vram_cap", None),
                               "host_langs": getattr(a, "talker_host_langs", None)}
    return out


def talker_label(a, ready: dict | None = None) -> str:
    """One line for the web UI: which talker runs (and, for a phoneme model, its name and espeak-ng version)."""
    if (getattr(a, "talker_mode", "") or "").startswith("phonemes"):
        r = ready or {}
        label = "Phoneme Pocket TTS (one model, IPA input"
        if r.get("model"):
            label += f", {r['model']}"
        es = r.get("espeak") or {}
        if es.get("version"):
            label += f", espeak-ng {es['version']}" + (" - not the training version" if es.get("warning") else "")
        return label + ")"
    if getattr(a, "talker", "") == "africa":
        return "AfricaTTS (one model, per-language phonemes)"
    return "Pocket TTS (English base + per-language delta)"


def child_env(a, extra: dict | None = None) -> dict:
    """The parent's environment minus PYTHONPATH and HF_HUB_CACHE (a child environment has its own cache, given
    as HF_HOME through --child-env / --pocket-hf-home), plus --child-env."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HF_HUB_CACHE")}
    env.update(dict(x.split("=", 1) for x in getattr(a, "child_env", []) or []))
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    if a.threads:
        env.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    env.update(extra or {})
    return env


def _single(a, log_dir):  # pragma: no cover - GPU
    if getattr(a, "_single", None) is None:
        from hybrid import runtime
        a._single = runtime.start(a, log_dir)
    return a._single


def start_ears(a, log_dir: Path):  # pragma: no cover - process
    """One ears process, or a pool of --ears-procs processes (sessions spread across them)."""
    if a.runtime == "single":
        return _single(a, log_dir)["ears"]
    from hybrid.ears.client import EarsPool, EarsProc
    procs = []
    for i in range(max(1, a.ears_procs)):
        p = EarsProc([a.ears_python, str(ROOT / "hybrid" / "ears" / "server.py"), "--bundle", a.ears_bundle,
                      "--device", a.ears_device], child_env(a),
                     str(log_dir / ("ears_server.log" if i == 0 else f"ears_server_{i}.log")))
        p.start()
        p.wait_ready(600)                         # one at a time: never two model loads at once
        procs.append(p)
    return procs[0] if len(procs) == 1 else EarsPool(procs)


def start_pocket(a, log_dir: Path):  # pragma: no cover - process
    if a.runtime == "single":
        return _single(a, log_dir)["talker"]
    from hybrid.tts.procs import PocketProc
    extra = {"HF_HOME": a.pocket_hf_home} if a.pocket_hf_home else {}
    thr = ["--threads", str(a.threads)] if a.threads else []
    if a.talker == "swap":                       # pocket_swap's own talker process (same JSON-lines protocol)
        argv = [a.pocket_python, "-m", "pocket_swap.talker_server", "--base", a.swap_base, "--packages",
                a.swap_packages, "--mode", a.swap_mode, "--preset", a.swap_preset, "--device", a.talker_device]
        extra = dict(extra, PYTHONPATH=a.swap_root)
    else:
        argv = [a.pocket_python, str(ROOT / "hybrid" / "tts" / "pocket" / "server.py"), "--device",
                a.talker_device, "--max-langs", str(a.pocket_max_langs), *thr]
    p = PocketProc(argv, child_env(a, extra), str(log_dir / f"{a.talker}_server.log"))
    p.start()
    p.wait_ready(600)
    return p


def start_africa(a, log_dir: Path):  # pragma: no cover - process
    """Africa TTS in its own interpreter/process.  It needs africa-tts + africa-g2p and
    pocket-tts>=4; keep it out of the main process so its torch version cannot collide."""
    if a.runtime == "single":                         # AfricaTTS's model on the engine's continuous sampler
        return _single(a, log_dir)["talker"]
    if not a.africa_python:
        raise SystemExit("--talker africa needs --africa-python (an interpreter with africa-tts + africa-g2p + pocket-tts)")
    from hybrid.tts.procs import PocketProc
    script = "batch_server.py" if getattr(a, "africa_tensor_batch", True) else "server.py"
    argv = [a.africa_python, str(ROOT / "hybrid" / "tts" / "africatts" / script),
            "--model", a.africa_model, "--device", a.africa_device, "--langs", a.africa_langs,
            "--temperature", str(a.africa_temperature), "--emit-ms", str(a.africa_emit_ms),
            "--codeswitch", a.africa_codeswitch]
    if getattr(a, "africa_tensor_batch", True):
        argv += ["--batch-size", str(a.africa_batch_size), "--batch-wait-ms", str(a.africa_batch_wait_ms)]
    else:
        argv += ["--workers", str(max(1, a.africa_workers))]
    if a.africa_download:
        argv.append("--download")
    # offline like every child (the setup downloaded the model); --africa-download alone may fetch at start
    extra = {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"} if a.africa_download else {}
    hf_home = a.africa_hf_home or a.pocket_hf_home
    if hf_home:
        extra["HF_HOME"] = hf_home
    p = PocketProc(argv, child_env(a, extra), str(log_dir / "africa_server.log"))
    p.start()
    p.wait_ready(900)
    return p


def talker_mode(a, check_runtime: bool = False) -> str:
    """--talker-mode resolved and checked against the profile: delta | africatts | phonemes-eu | phonemes-africa.
    ``check_runtime``: kept for callers; a phoneme talker runs in either runtime (single: in the engine's process,
    with its word tables)."""
    mode = getattr(a, "talker_mode", "auto") or "auto"
    africa = getattr(a, "talker", "") == "africa"
    if mode == "auto":
        return "africatts" if africa else "delta"
    if mode in ("africatts", "phonemes-africa") and not africa:
        raise SystemExit(f"--talker-mode {mode} is the African profile's talker: add --talker africa")
    if mode in ("delta", "phonemes-eu") and africa:
        raise SystemExit(f"--talker-mode {mode} is not a talker of the African profile (--talker africa): use "
                         "africatts or phonemes-africa")
    return mode


def phoneme_argv(a, mode: str) -> list:
    """The phoneme talker process's command line (pure: paths are not checked here)."""
    if not a.phoneme_python:
        raise SystemExit(f"--talker-mode {mode} needs --phoneme-python (torch + pocket-tts>=4.0.1 + phonemizer "
                         f"with libespeak-ng): run {PHONEME_SETUP[mode]}")
    model = a.phoneme_model or os.environ.get(PHONEME_ENV[mode], "")
    if not model:
        raise SystemExit(f"--talker-mode {mode} needs --phoneme-model DIR (a frozen model folder) or "
                         f"{PHONEME_ENV[mode]}: run {PHONEME_SETUP[mode]} (downloads {PHONEME_REPOS[mode]})")
    profile = "africa" if mode == "phonemes-africa" else "eu"
    argv = [a.phoneme_python, str(ROOT / "hybrid" / "tts" / "phonemes" / "server.py"), "--model", model,
            "--profile", profile, "--device", a.phoneme_device,
            "--temperature", str(a.phoneme_temperature), "--cfg", str(a.phoneme_cfg),
            "--eos-threshold", str(a.phoneme_eos_threshold), "--batch-size", str(a.phoneme_batch_size),
            "--batching", getattr(a, "phoneme_batching", "continuous"), "--graphs", getattr(a, "phoneme_graphs", "on"),
            "--kv-capacity", str(getattr(a, "phoneme_kv_capacity", 768)),
            "--precision", getattr(a, "phoneme_precision", "w4"),
            "--batch-wait-ms", str(a.phoneme_batch_wait_ms), "--emit-ms", str(a.phoneme_emit_ms)]
    for flag, v in (("--tokenizer", a.phoneme_tokenizer), ("--langs", a.phoneme_langs), ("--g2p", a.phoneme_g2p)):
        if v:
            argv += [flag, v]
    for v in phoneme_voices(a, mode):
        argv += ["--voice", v]
    if getattr(a, "phoneme_espeak_any", False):
        argv.append("--espeak-any")
    if getattr(a, "phoneme_keep_stress", False):
        argv.append("--keep-stress")
    if a.threads:
        argv += ["--threads", str(a.threads)]
    return argv


def phoneme_voices(a, mode: str) -> list:
    """The phoneme talker's reference voices, ["LANG=wav", ..., "default=wav"] (pure: paths are not checked)."""
    profile = "africa" if mode == "phonemes-africa" else "eu"
    pv = list(a.phoneme_voice or [])
    given = {v.split("=", 1)[0] for v in pv}
    for v in (os.environ.get("HYBRID_PHONEME_VOICES", "") or "").split(","):   # the setup's native voice per language
        code = v.split("=", 1)[0].strip()
        if "=" in v and code and code not in given:
            pv.append(v.strip())
    if not any(v.startswith("default=") for v in pv):
        vs = voices(a)                                   # --voice "default", else its first non-caller voice
        default = vs.get("default") or next((v for k, v in vs.items() if k != "caller"), "")
        given = {v.split("=", 1)[0] for v in pv}
        folder = os.environ.get("HYBRID_AGENT_VOICES", "") if profile == "africa" else ""
        if folder and not default:                       # f3-setup: the AfricaTTS reference voice of each language
            from hybrid.tts.africatts.langs import MAP
            for code in phoneme_languages(a, mode):
                wav = Path(folder) / f"{MAP.get(code, code)}.wav"
                if code not in given and wav.exists():
                    pv.append(f"{code}={wav}")
        default = default or vs.get("caller", "")        # never a session without a voice
        if default:
            pv.append(f"default={default}")
    return pv


def phoneme_languages(a, mode: str) -> tuple:
    """The session languages a phoneme talker serves (pure; the process checks the same list)."""
    from hybrid.tts.phonemes.frontend import parse_g2p, served
    codes = served(a.phoneme_langs, parse_g2p(a.phoneme_g2p, "africa" if mode == "phonemes-africa" else "eu"))
    if mode == "phonemes-africa":
        from hybrid.tts.africatts.langs import session_codes
        session_codes(",".join(codes))                # the African profile's language table must know each code
    return codes


def talker_languages(a):
    """Resources.languages for the talker mode: a tuple, or None = keep the caller's default."""
    mode = talker_mode(a)
    if mode.startswith("phonemes"):
        return phoneme_languages(a, mode)
    if mode == "africatts":
        from hybrid.tts.africatts.langs import session_codes
        return session_codes(a.africa_langs)
    return None


def start_phonemes(a, log_dir: Path, mode: str):  # pragma: no cover - process
    if a.runtime == "single":                         # the model in the engine's process (word tables as G2P)
        return _single(a, log_dir)["talker"]
    from hybrid.tts.procs import PocketProc
    p = PocketProc(phoneme_argv(a, mode), child_env(a), str(log_dir / "phoneme_server.log"))
    p.start()
    p.wait_ready(900)
    return p


def start_talker(a, log_dir: Path):  # pragma: no cover - process
    """The talker process of --talker / --talker-mode."""
    mode = talker_mode(a)
    if mode.startswith("phonemes"):
        return start_phonemes(a, log_dir, mode)
    return start_africa(a, log_dir) if mode == "africatts" else start_pocket(a, log_dir)


def start_qwen(a, log_dir: Path):  # pragma: no cover - process
    """The Qwen LLM process: our own inference engine (hybrid.llm.qwen_own.server under --qwen-src) or the HF
    generate stand-in (llm/qwen_server.py); both speak the same JSON lines."""
    if a.runtime == "single":
        return _single(a, log_dir)["llm"]
    from hybrid.llm.qwen_own.repeat import repeat_guard_on
    from hybrid.tts.procs import PocketProc               # generic JSON-lines process, replies routed by "ss"
    if a.qwen_src:
        argv = [a.qwen_python, "-m", "hybrid.llm.qwen_own.server", "--model", a.qwen_model, "--mode",
                a.qwen_mode, "--slots", str(a.qwen_slots)] + (["--repeat-guard"] if repeat_guard_on(a) else [])
        env = child_env(a, {"PYTHONPATH": a.qwen_src})
    else:
        argv = [a.qwen_python, str(ROOT / "hybrid" / "llm" / "qwen_server.py"), "--model", a.qwen_model]
        env = child_env(a)
    p = PocketProc(argv, env, str(log_dir / "qwen_server.log"))
    # QwenOwn's JSON-lines server owns one slot per `ss`; without this flag QwenLLM.close()
    # never sends `{"op":"close"}` and a long run leaks all slots after qwen_slots sessions.
    p.releases_slots = True
    p.start()
    p.wait_ready(900)
    return p


def slowed(handlers: dict, delay_s: float) -> dict:
    """Lab: tool backends that take ``delay_s`` first (a slow CRM / network), to exercise the async tool path."""
    if not delay_s:
        return handlers

    def mk(fn):
        def h(args):
            time.sleep(delay_s)
            return fn(args)
        return h
    return {n: mk(f) for n, f in handlers.items()}


def qwen_factory(a, proc, spec):  # pragma: no cover - process
    sys.path.insert(0, str(ROOT / "frankenstein"))
    from tenant_backend import TenantBackend
    from mynah_v2.agent.tools import ToolLedger, ToolRegistry
    from e1.tools_bench import POLICY as P1, tool_schemas
    from frankenstein_s2s.lang import session_language, with_language
    from hybrid.llm.nano import BRIEF, POLICY, TOOL_RULE
    from hybrid.llm.qwen import QwenLLM, side_effects_from_schemas
    policy = {**P1, **POLICY}

    from hybrid import scenarios as SC

    def make(sid, lang, system_prompt=None, scenario=None):
        L = session_lang(lang)
        said: list = []
        sc = SC.get(scenario)
        backend = TenantBackend(spec, user_activity=lambda: len(said), user_transcript=lambda: said)
        backend._said = said
        reg = ToolRegistry()
        if sc.tools:                     # a demo scenario: its own tools (scenarios.py), its own persona
            for t in sc.tools:
                def handler(args, _handler=t.handler, _lang=lang):
                    payload = dict(args or {})
                    payload["_language"] = _lang
                    if said:
                        payload["_user_text"] = said[-1]
                    return _handler(payload)
                reg.register(t.name, slowed({t.name: SC.timed(handler)}, getattr(a, "tool_delay_s", 0.0))[t.name],
                             t.description, t.parameters)
            base_prompt, rules = sc.system_prompt, SC.TOOL_RULE
        else:                            # the store: the tenant's tools and prompt
            hs = slowed(backend.handlers(), getattr(a, "tool_delay_s", 0.0))
            for t in spec["tools"]:
                reg.register(t["name"], hs[t["name"]], t["description"], t["parameters"])
            base_prompt, rules = spec["system_prompt"], TOOL_RULE
        led = ToolLedger(sid, None)
        tmo = getattr(a, "tool_timeout", 10.0)
        bound = reg.bind(led, lambda: 0, lambda: None, timeout_s=tmo)   # backend in its own thread, ledger timeout
        no_tools = bool(getattr(a, "talker", "") == "africa" and getattr(a, "africa_no_tools", True))
        router = bool(getattr(a, "talker", "") == "africa" and not no_tools and
                      getattr(a, "africa_tool_router", True))
        rule = ("\n" + rules.get(lang, rules["en"])) if (a.tool_rule and not no_tools and not router) else ""
        if no_tools or router:
            system = (f"You are a helpful multilingual assistant. The caller speaks {L.name}. "
                      f"Answer in {L.name} with one short sentence, using only the caller's words and tool result.")
        else:
            system = (with_language(system_prompt or base_prompt, L) + "\n" + policy.get(lang, policy["en"])
                      + "\n" + BRIEF.get(lang, BRIEF["en"]) + rule)
        schemas = [] if (no_tools or router) else tool_schemas(reg)
        llm = QwenLLM(proc, sid, system, schemas, bound, lang,
                      tool_timeout_s=tmo + 0.5, first_wait_s=getattr(a, "tool_first_wait_s", 1.5),
                      timeout_reply=getattr(a, "tool_timeout_reply", "canned"),
                      max_tool_calls=getattr(a, "tool_max_calls", 8),
                      max_rounds=1 if (no_tools or router) else 3,
                      side_effects=side_effects_from_schemas(schemas))
        if no_tools or router:
            llm.force_calls = False
            llm.strip_think = True
            llm.stops = ("Question:", "\nQuestion:", "\nAnswer:", "</think>")
            # A base CPT checkpoint is not an instruction-tuned chat model. Use a
            # completion prompt; the router appends a tool result as a message.
            def raw_prompt(messages, L=L):
                user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
                tool = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "tool"), "")
                extra = f"\nTool result: {tool}" if tool else ""
                return (f"Text: {user}{extra}\nQuestion: What is the text about? "
                        f"Answer in {L.name} with one short sentence.\nAnswer:")
            llm.raw_prompt = raw_prompt
        if router:
            from hybrid.llm.africa import RoutedQwenLLM
            llm = RoutedQwenLLM(llm, lang)
        if not (no_tools or router):
            from hybrid.llm.qwen import grounding_for, tool_retry_for
            llm.tool_retry, llm.ground = tool_retry_for(a), grounding_for(a)
        llm.backend, llm.ledger = backend, led
        return llm
    return make


def tenant(a):
    lab = Path(a.lab_scripts)
    for d in ("agentbench", "multilingual"):
        if str(lab / d) not in sys.path:
            sys.path.insert(0, str(lab / d))
    return json.load(open(lab / "agentbench" / a.tenant))


def llm_factory(a, shared, spec, on_ledger=None):  # pragma: no cover - GPU
    """-> make_llm(session_id, lang, system_prompt): a NanoLLM with this session's tools, ledger and language."""
    sys.path.insert(0, str(ROOT / "frankenstein"))
    from tenant_backend import TenantBackend
    from mynah_v2.agent.tools import ToolLedger, ToolRegistry
    from e1.tools_bench import POLICY as P1, tool_schemas
    from frankenstein_s2s.lang import session_language, with_language
    from hybrid.llm.nano import BRIEF, POLICY, TOOL_RULE, NanoLLM
    policy = {**P1, **POLICY}

    def make(sid, lang, system_prompt=None, scenario=None):   # Nano (legacy): the store scenario only
        L = session_lang(lang)
        said: list = []
        backend = TenantBackend(spec, user_activity=lambda: len(said), user_transcript=lambda: said)
        backend._said = said
        reg = ToolRegistry()
        hs = slowed(backend.handlers(), getattr(a, "tool_delay_s", 0.0))
        for t in spec["tools"]:
            reg.register(t["name"], hs[t["name"]], t["description"], t["parameters"])
        led = ToolLedger(sid, None)
        bound = reg.bind(led, lambda: 0, lambda: None, timeout_s=None)
        rule = ("\n" + TOOL_RULE.get(lang, TOOL_RULE["en"])) if a.tool_rule else ""
        system = (with_language(system_prompt or spec["system_prompt"], L) + "\n" + policy.get(lang, policy["en"])
                  + "\n" + BRIEF.get(lang, BRIEF["en"]) + rule + " /no_think")
        llm = NanoLLM(shared, system, tool_schemas(reg), bound, lang, backend=backend,
                      localized_step=a.tool_rule)
        llm.backend, llm.ledger = backend, led
        if on_ledger:
            on_ledger(sid, led, backend)
        return llm
    return make


def talker_factory(a, proc):  # pragma: no cover - process
    from hybrid.tts.procs import AfricaTalker, PhonemeTalker, PocketTalker
    mode = talker_mode(a)
    K = PhonemeTalker if mode.startswith("phonemes") else AfricaTalker if a.talker == "africa" else PocketTalker

    def make(sid, lang, voice):
        t = K(proc, sid, lang, voice)
        if a.chunking:
            t.chunking = a.chunking
        return t
    return make


def omni_paths(a) -> tuple[str, str]:
    """Resolve the official-weights safetensors and token table (Torch only)."""
    model = getattr(a, "omni_safetensors", "")
    tokens = getattr(a, "omni_tokens", "")
    size = (getattr(a, "omni_size", "") or "").lower()
    env = os.environ.get
    if size == "300m":
        model = model or env("HYBRID_OMNI_300_SAFETENSORS", "")
    elif size == "1b":
        model = model or env("HYBRID_OMNI_1B_SAFETENSORS", "")
    elif size == "3b":
        model = model or env("HYBRID_OMNI_3B_SAFETENSORS", "")
    tokens = tokens or env("HYBRID_OMNI_TOKENS", "")
    if not model or not tokens:
        raise SystemExit(f"--omni-size {size or '<empty>'} needs HYBRID_OMNI_300_SAFETENSORS/"
                         "HYBRID_OMNI_1B_SAFETENSORS/HYBRID_OMNI_3B_SAFETENSORS and HYBRID_OMNI_TOKENS, or explicit --omni-safetensors/--omni-tokens")
    return model, tokens


def omni_factory(a):
    """Optional (sid, lang) -> OmniBridge. No model path => None: v2 streaming text remains in use."""
    if not (getattr(a, "omni_safetensors", "") or getattr(a, "omni_size", "")):
        return None
    model, tokens = omni_paths(a)
    from hybrid.asr.omni import OmniBridge
    from hybrid.asr.omni.torch_asr import OmniTorchASR
    asr = OmniTorchASR(model, tokens, device=a.omni_device, precision=a.omni_precision,
                       max_seconds=getattr(a, "omni_max_seconds", 40.0),
                       batch_size=getattr(a, "omni_batch_size", 8),
                       batch_wait_ms=getattr(a, "omni_batch_wait_ms", 8.0))
    return lambda sid, lang: OmniBridge(asr, max_chunk_s=a.omni_chunk_s, overlap_s=a.omni_overlap_s)


def thresholds(a) -> dict:
    """Per language: the endpoint thresholds of hybrid/langs.py EP_THR, then --ep-thr LANG=x on top."""
    from hybrid import langs as LG
    out = {lang: {"ep_thr": v} for lang, v in LG.EP_THR.items()}
    for x in a.ep_thr:
        lang, _, v = x.partition("=")
        out[lang] = {"ep_thr": float(v)}
    return out


def voice_map(a) -> dict:
    """--voice-map: {lang: {name: wav path | native:<name>}}; relative wav paths are relative to the map file."""
    path = getattr(a, "voice_map", "")
    if not path:
        return {}
    base = Path(path).resolve().parent
    raw = json.loads(Path(path).read_text())
    out = {}
    for lang, m in raw.items():
        if lang.startswith("_"):                          # "_comment", "_sources": documentation only
            continue
        out[lang] = {n: (v if v.startswith("native:") or Path(v).is_absolute() else str(base / v))
                     for n, v in m.items()}
    return out


def voices(a) -> dict:
    """--voice NAME=wav (repeatable); without any, the reference WAV of setup_multi.py (env HYBRID_VOICE) as "default"."""
    vs = dict(x.split("=", 1) for x in a.voice)
    if not vs and os.environ.get("HYBRID_VOICE"):
        vs["default"] = os.environ["HYBRID_VOICE"]
        if os.environ.get("HYBRID_CALLER_VOICE"):             # setup's second voice: the demo dialogue's caller
            vs["caller"] = os.environ["HYBRID_CALLER_VOICE"]
    return vs


def text_coverage(langs, respell: str = "") -> dict:
    """The text side of every served language, checked at start: the number normaliser (numbers, dates, times,
    prices, units, codes), its number rules (CLDR or ours, verified or not) and the spoken-number tables of tool
    arguments, built now. A served language the normaliser lacks is named (its replies keep their digits)."""
    import sys
    from hybrid.text import rbnf
    from hybrid.text import spoken_numbers as SN
    from hybrid.text.locales import SPEC
    from hybrid.text import lexis
    from hybrid.text.normalize import LANGS, load_respell, resolve
    langs = list(langs or [])
    words = load_respell(respell) if respell else {}
    SN.warm([resolve(c)[0] for c in langs if resolve(c)])
    missing = [c for c in langs if not resolve(c)]
    borrowed = {c: resolve(c)[0] for c in langs if resolve(c) and resolve(c)[1] == "borrowed"}
    unverified = sorted(c for c in langs if c in SPEC and (SPEC[c].get("verified") is False or
                                                           getattr(rbnf._load(c), "verified", True) is False))
    if missing:
        print(f"TEXT: no number normaliser for {missing}: digits in their replies reach the talker as digits",
              file=sys.stderr, flush=True)
    if borrowed:
        print(f"TEXT: numbers said in another language (no number rules of their own): {borrowed}", file=sys.stderr,
              flush=True)
    return {"normaliser": [c for c in langs if c in LANGS], "borrowed": borrowed, "missing": missing,
            "unverified_patterns": unverified,
            "unverified_words": sorted(c for c in langs if c in lexis.VERIFIED_NOT),
            "respell": {k: len(v) for k, v in words.items()}}
