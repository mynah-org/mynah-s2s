import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.lab.llm_ab import aggregate, measure_text, recommend_model  # noqa: E402


def test_llm_ab_metrics_are_model_agnostic():
    case = {"expected_tool": "search_catalog", "must_include": ["divano", "499"]}
    m = measure_text("Ho trovato il divano: 499 euro. Non uso <tool_call>.", case)
    assert m["tool_markers"] == 1 and m["mentions_expected_tool"] is False
    assert m["required_hits"] == 2 and m["required_total"] == 2
    summary = aggregate([{**m, "ok": True, "latency_ms": 100}, {**m, "ok": False, "latency_ms": 300}])
    assert summary["avg_latency_ms"] == 200 and summary["p95_latency_ms"] == 300


def test_llm_ab_recommends_large_chat_only_model_only_inside_budget():
    small = {"required_hit_rate": .50, "avg_latency_ms": 400, "p95_latency_ms": 500}
    large = {"required_hit_rate": .70, "avg_latency_ms": 1200, "p95_latency_ms": 1500}
    assert recommend_model(small, large)["chat_model"] == "large"
    assert recommend_model(small, {**large, "p95_latency_ms": 2200})["chat_model"] == "small"


def test_trace_replay_is_ordered_and_reports_timestamp_errors(tmp_path):
    from hybrid.lab.replay import read, replay
    path = tmp_path / "trace.jsonl"
    path.write_text('{"ev":"engine.session","t_ns":10}\n{"ev":"asr.turn","t_ns":5}\n')
    seen = []
    report = replay(read(path), lambda ev, row: seen.append(ev))
    assert seen == ["engine.session", "asr.turn"] and "timestamp moved backwards" in report["errors"][0]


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
