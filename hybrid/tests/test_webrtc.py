import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.server.webrtc import validate_offer  # noqa: E402


def test_webrtc_offer_validation_is_transport_only_and_does_not_load_models():
    assert validate_offer({"type": "offer", "sdp": "v=0\r\n"}) == ("offer", "v=0\r\n")
    with pytest.raises(ValueError):
        validate_offer({"type": "answer", "sdp": "v=0"})
    with pytest.raises(ValueError):
        validate_offer({"type": "offer"})


def test_webrtc_pcm_adapter_downmixes_stereo_frames():
    import numpy as np
    from hybrid.server.webrtc import WebRtcServer

    class Frame:
        def to_ndarray(self):
            return np.array([[1000, -1000], [1000, -1000]], dtype=np.int16)

    assert WebRtcServer._pcm16(Frame()) == np.array([1000, -1000], dtype="<i2").tobytes()


def test_webrtc_server_is_optional_dependency_boundary():
    from hybrid.server.webrtc import WebRtcServer
    try:
        WebRtcServer(lambda *args, **kwargs: None)
    except RuntimeError as exc:
        assert "optional dependencies" in str(exc)
