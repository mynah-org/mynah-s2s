import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.audio.frontend import EnergyVAD, rms_dbfs, score_vad  # noqa: E402


def test_energy_vad_has_hangover_and_rejects_silence():
    v = EnergyVAD(threshold_dbfs=-40, hangover_frames=2)
    silence = np.zeros(320, np.float32)
    speech = np.ones(320, np.float32) * 0.2
    assert rms_dbfs(silence) < -100 and not v.step(silence)["voiced"]
    assert v.step(speech)["voiced"]
    assert v.step(silence)["voiced"] and v.step(silence)["voiced"]
    assert not v.step(silence)["voiced"]


def test_vad_score_is_deterministic():
    assert score_vad([False, True, True, False], [False, True, False, True]) == {
        "frames": 4, "tp": 1, "tn": 1, "fp": 1, "fn": 1,
        "precision": 0.5, "recall": 0.5, "false_positive_rate": 0.5}


def test_optional_frontend_bench_is_not_enabled_by_import():
    from hybrid.audio.frontend import optional_backend_status
    status = optional_backend_status()
    assert set(status) == {"webrtc_apm", "rnnoise", "silero_vad"}
    assert all("available" in item and "modules" in item for item in status.values())
