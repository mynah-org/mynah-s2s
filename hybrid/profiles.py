"""The two profiles of the hybrid engine, in one place: what each one serves and the server defaults it implies.

    serve.py --profile hybrid-african ...   = --talker africa --llm-preset afrique --runtime procs (unless given)

hybrid-multi needs no flag (its defaults are the server's own). The talker is chosen on top with --talker-mode
(make: TALKER=phonemes): delta packages or the phoneme model for hybrid-multi, AfricaTTS or the phoneme model for
hybrid-african. Pure: no model is imported here.
"""

from __future__ import annotations

PROFILES = {
    "hybrid-multi": {
        "what": "15 languages: Tyger ears + streaming ASR, Qwen3.5 4B, Pocket TTS (delta packages or phonemes)",
        "port": 8772,
        "talkers": ("delta", "phonemes-eu"),
        "defaults": {},
    },
    "hybrid-african": {
        "what": "10 African languages: Tyger ears + Omni CTC v2, AfriqueQwen 4B + tool LoRA, AfricaTTS or phonemes",
        "port": 8773,
        "talkers": ("africatts", "phonemes-africa"),
        # attribute: (the server's own default it replaces, the profile's value)
        "defaults": {"talker": ("swap", "africa"), "llm_choice": ("qwen4b", "afrique"), "runtime": ("single", "procs")},
    },
}


def apply(a) -> str:
    """Fill a parsed namespace with its --profile's defaults where the option was left at the server's default
    (pure). Returns the profile name ("" = none given: the flags decide, as before)."""
    name = getattr(a, "profile", "") or ""
    if not name:
        return ""
    if name not in PROFILES:
        raise SystemExit(f"unknown --profile {name!r}: {' | '.join(PROFILES)}")
    phon = str(getattr(a, "talker_mode", "") or "").startswith("phonemes")
    for attr, (server_default, value) in PROFILES[name]["defaults"].items():
        if attr == "runtime" and phon:                 # the phoneme talker runs in the single runtime
            continue
        if getattr(a, attr, server_default) == server_default:
            setattr(a, attr, value)
    return name


def of(a) -> str:
    """The profile a parsed namespace runs (pure): hybrid-african when the African talker is on."""
    return "hybrid-african" if getattr(a, "talker", "") == "africa" else "hybrid-multi"
