import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.control.controller import ControllerConfig  # noqa: E402
from hybrid.control.profiles import controller_for, endpoint_override, profile_config, profile_names  # noqa: E402


def test_profiles_are_explicit_and_preserve_custom_base_settings():
    assert profile_names() == ("quick", "balanced", "patient")
    base = ControllerConfig(reminder_gap=77)
    quick = controller_for("quick", base)
    patient, hold = profile_config("patient", base)
    assert quick.edge_cooldown < base.edge_cooldown
    assert patient.reminder_gap == 77 and patient.continue_window > base.continue_window and hold > 10
    assert quick.interrupt_min_frames < base.interrupt_min_frames < patient.interrupt_min_frames


def test_profile_endpoint_adjustment_is_small_and_rejects_unknown_values():
    assert endpoint_override("quick", {"ep_thr": 0.8})["ep_thr"] == pytest.approx(0.78)
    assert endpoint_override("patient", {"ep_thr": 0.8})["ep_thr"] == pytest.approx(0.82)
    with pytest.raises(ValueError):
        controller_for("turbo")
