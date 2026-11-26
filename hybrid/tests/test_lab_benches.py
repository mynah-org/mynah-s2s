import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.lab.llm_ab import aggregate, measure_text  # noqa: E402


def test_llm_ab_metrics_are_model_agnostic():
    case = {"expected_tool": "search_catalog", "must_include": ["divano", "499"]}
    m = measure_text("Ho trovato il divano: 499 euro. Non uso <tool_call>.", case)
    assert m["tool_markers"] == 1 and m["mentions_expected_tool"] is False
    assert m["required_hits"] == 2 and m["required_total"] == 2
    assert aggregate([{**m, "ok": True, "latency_ms": 100}, {**m, "ok": False, "latency_ms": 300}])["avg_latency_ms"] == 200


def test_audio_bench_module_has_a_stable_cli_contract():
    from hybrid.lab.audio_frontend_bench import run
    import numpy as np

    path = Path("/tmp/mynah-audio-bench-test.npz")
    try:
        np.savez(path, frames=np.zeros((2, 320), np.float32), speech=np.array([False, False]))
        report = run(str(path))
        assert report["backend"] == "energy" and report["score"]["frames"] == 2
    finally:
        path.unlink(missing_ok=True)
