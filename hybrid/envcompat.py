"""The engine's environment variables are HYBRID_*; the first versions wrote F2_* (Frankenstein v2, hybrid-multi) and
F3_* (Frankenstein v3, hybrid-african). ``apply`` copies every F2_X / F3_X into HYBRID_X when HYBRID_X is not set, so
env files written by an older setup keep working. It runs once, when the ``hybrid`` package is imported (pure)."""

from __future__ import annotations

import os

LEGACY = ("F2_", "F3_")


def apply(environ=None) -> dict:
    """{HYBRID_X: value} added from the legacy names (pure with the given mapping; default os.environ)."""
    env = os.environ if environ is None else environ
    added = {}
    for k, v in list(env.items()):
        for p in LEGACY:
            if k.startswith(p) and len(k) > len(p):
                new = "HYBRID_" + k[len(p):]
                if new not in env and new not in added:
                    added[new] = v
    env.update(added)
    return added
