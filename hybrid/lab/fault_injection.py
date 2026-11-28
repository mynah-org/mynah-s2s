"""Deterministic offline transport faults for engine and WebUI regression tests.

This module does not open sockets or touch models. It transforms timestamped test chunks so a local fake session can
exercise delayed, bursty, dropped and disconnected audio without requiring a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FaultPlan:
    delay_steps: int = 0
    drop_every: int = 0
    burst_size: int = 1
    disconnect_at: int | None = None

    def __post_init__(self):
        if self.delay_steps < 0 or self.drop_every < 0 or self.burst_size < 1:
            raise ValueError("delay_steps/drop_every must be >= 0 and burst_size must be >= 1")


def inject(items: list, plan: FaultPlan) -> dict:
    """Return ``delivered`` timestamped items and deterministic fault counters.

    Items are supplied in input order. A burst releases consecutive retained items at the same scheduled step;
    this models a stalled socket flushing several microphone chunks at once.
    """
    delivered, dropped = [], 0
    retained = []
    disconnected = False
    for step, item in enumerate(items):
        if plan.disconnect_at is not None and step >= plan.disconnect_at:
            disconnected = True
            break
        if plan.drop_every and (step + 1) % plan.drop_every == 0:
            dropped += 1
            continue
        retained.append((step + plan.delay_steps, item))
    for i in range(0, len(retained), plan.burst_size):
        batch = retained[i:i + plan.burst_size]
        release_step = batch[-1][0]
        delivered.extend((release_step, item) for _, item in batch)
    return {"delivered": delivered, "dropped": dropped, "disconnected": disconnected,
            "input": len(items), "output": len(delivered)}
