"""Small, explicit conversation profiles for a voice UI.

Profiles only tune the existing controller and endpoint guard. They do not change
the ASR, LLM or talker and are deliberately serialisable over the session wire.
"""

from __future__ import annotations

from dataclasses import replace

from .controller import ControllerConfig

TURN_PROFILES = {
    "quick": {
        "description": "faster replies; may end on shorter pauses",
        "controller": {"edge_cooldown": 4, "start_cooldown": 4, "continue_window": 19,
                        "false_barge_timeout": 19, "interrupt_min_frames": 2},
        "continuation_hold_steps": 6,
        "endpoint_delta": -0.02,
    },
    "balanced": {
        "description": "balanced response time and pause tolerance",
        "controller": {},
        "continuation_hold_steps": 10,
        "endpoint_delta": 0.0,
    },
    "patient": {
        "description": "waits longer through pauses and false interruptions",
        "controller": {"edge_cooldown": 9, "start_cooldown": 8, "continue_window": 31,
                        "false_barge_timeout": 31, "interrupt_min_frames": 4},
        "continuation_hold_steps": 16,
        "endpoint_delta": 0.02,
    },
}


def profile_names() -> tuple[str, ...]:
    return tuple(TURN_PROFILES)


def controller_for(profile: str, base: ControllerConfig | None = None) -> ControllerConfig:
    """Return a copied controller config; invalid client values fail closed."""
    if profile not in TURN_PROFILES:
        raise ValueError(f"unknown turn profile {profile!r}; choose one of {list(TURN_PROFILES)}")
    cfg = base or ControllerConfig()
    return replace(cfg, **TURN_PROFILES[profile]["controller"])


def endpoint_override(profile: str, base: dict | None = None) -> dict:
    """Apply the small per-profile endpoint adjustment to an existing language threshold."""
    if profile not in TURN_PROFILES:
        raise ValueError(f"unknown turn profile {profile!r}; choose one of {list(TURN_PROFILES)}")
    out = dict(base or {})
    if "ep_thr" in out:
        out["ep_thr"] = min(0.999, max(0.5, float(out["ep_thr"]) + TURN_PROFILES[profile]["endpoint_delta"]))
    return out


def profile_config(profile: str, base: ControllerConfig | None = None) -> tuple[ControllerConfig, int]:
    """Return controller settings and continuation hold steps for a named profile."""
    if profile not in TURN_PROFILES:
        raise ValueError(f"unknown turn profile {profile!r}; choose one of {list(TURN_PROFILES)}")
    return controller_for(profile, base), TURN_PROFILES[profile]["continuation_hold_steps"]
