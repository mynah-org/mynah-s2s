"""A model process that dies must fail its sessions, not leave them waiting (fake children: plain Python)."""
import sys
import time

import pytest

from hybrid.ears.client import EarsProc
from hybrid.tts.procs import PocketProc

CHILD = [sys.executable, "-c", "import json; print(json.dumps({'ev': 'ready'}), flush=True); "
         "print(json.dumps({'ev': 'audio_meta', 'ss': 's1', 'sid': 's1'}), flush=True)"]


def _wait_eof(p):
    t = time.time() + 10
    while not p.eof and time.time() < t:
        time.sleep(0.02)
    assert p.eof


def test_talker_process_exit_fails_the_session(tmp_path):
    p = PocketProc(CHILD, {}, str(tmp_path / "t.log"))
    p.start()
    assert p.wait_ready(10)["ev"] == "ready"
    _wait_eof(p)
    assert [m["ev"] for m in p.poll("s1")] == ["audio_meta"]      # what it sent before dying is delivered
    with pytest.raises(RuntimeError, match="talker process exited"):
        p.poll("s1")
    p.log.close()


def test_ears_process_exit_fails_the_session(tmp_path):
    p = EarsProc(CHILD, {}, str(tmp_path / "e.log"))
    p.start()
    assert p.wait_ready(10)["ev"] == "ready"
    _wait_eof(p)
    assert len(p.poll("s1")) == 1
    with pytest.raises(RuntimeError, match="ears process exited"):
        p.poll("s1", block=True)
    p.log.close()
