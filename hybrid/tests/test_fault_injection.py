import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402

from hybrid.lab.fault_injection import FaultPlan, inject  # noqa: E402


def test_fault_injection_delays_drops_and_bursts_without_reordering():
    r = inject(["a", "b", "c", "d", "e"], FaultPlan(delay_steps=2, drop_every=3, burst_size=2))
    assert r == {"delivered": [(3, "a"), (3, "b"), (6, "d"), (6, "e")], "dropped": 1,
                 "disconnected": False, "input": 5, "output": 4}


def test_fault_injection_can_model_a_disconnect():
    r = inject([1, 2, 3, 4], FaultPlan(disconnect_at=2))
    assert r["delivered"] == [(0, 1), (1, 2)] and r["disconnected"]


def test_fault_plan_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        FaultPlan(delay_steps=-1)
