"""Session language codes -> Africa TTS (AfriSpeech) ISO-639-3 codes.

Africa TTS is one 110M Pocket-FlowLM checkpoint for many languages; the language
selects the G2P tables and the bundled voice.  This module is deliberately
dependency-free (the model package is only imported by the talker process), so
the default test tier can import it on a laptop.

Only languages actually trained by Africa TTS should be listed.  Nigerian Pidgin
(``pcm``) is intentionally absent: it is not in the model's trained set.
"""

from __future__ import annotations

# session code (usually ISO-639-1) -> Africa TTS code
MAP: dict[str, str] = {
    "sw": "swh",   # Swahili
    "sn": "sna",   # Shona
    "lg": "lug",   # Luganda
    "zu": "zul",   # Zulu
    "xh": "xho",   # Xhosa
    "ha": "hau",   # Hausa
    "ig": "ibo",   # Igbo
    "yo": "yor",   # Yoruba
    "rw": "kin",   # Kinyarwanda
    "am": "amh",   # Amharic
    "en": "eng",   # English (bundled voice)
}

# The profile's default served set.  Add more only after an intelligibility gate.
AFRICAN_CODES: tuple[str, ...] = ("sw", "sn", "lg")


def lang3(code: str) -> str:
    """Return the Africa TTS code for a session language.

    A supported three-letter code is accepted verbatim (``swh`` -> ``swh``).
    Unknown codes raise: silently falling back to English would be worse than a
    visible talker error.
    """
    code = (code or "").strip()
    if code in MAP:
        return MAP[code]
    if code in set(MAP.values()):
        return code
    raise ValueError(f"language {code!r} is not supported by Africa TTS "
                     f"(supported session codes: {sorted(MAP)}; trained codes: {sorted(set(MAP.values()))})")


def is_supported(code: str) -> bool:
    try:
        lang3(code)
    except ValueError:
        return False
    return True


def session_codes(spec: str | None = None) -> tuple[str, ...]:
    """Parse ``sw,sn,lg`` (or use the default) and validate every code.

    The result is used for ``Resources.languages``: a typo must fail at startup,
    not at the first session.
    """
    raw = (spec or "").strip()
    codes = tuple(x.strip() for x in raw.split(",") if x.strip()) if raw else AFRICAN_CODES
    for c in codes:
        lang3(c)  # raises with a useful message
    return codes


def languages(spec: str | None = None) -> dict[str, str]:
    """Mapping served session code -> Africa TTS code (for docs / tests)."""
    return {c: lang3(c) for c in session_codes(spec)}
