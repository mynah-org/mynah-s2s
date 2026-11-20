import argparse
import os

from frankenstein2.server import build


def _parse(monkeypatch, *argv, env=None):
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    ap = argparse.ArgumentParser()
    build.add_args(ap)
    return ap.parse_args(list(argv))


def test_afrique_preset_uses_env_model(monkeypatch):
    a = _parse(monkeypatch, "--llm-preset", "afrique", "--qwen-model", "", env={"F2_AFRIQUE_QWEN": "afr"})
    build.resolve_llm(a)
    assert a.llm_backend == "qwen"
    assert a.qwen_mode == "int8"
    assert a.qwen_model == "afr"


def test_afrique_preset_keeps_an_explicit_model(monkeypatch):
    """An explicit --qwen-model (the tool LoRA, an instruct checkpoint) wins over the base model's env."""
    a = _parse(monkeypatch, "--llm-preset", "afrique", "--qwen-model", "/lora", env={"F2_AFRIQUE_QWEN": "/base"})
    build.resolve_llm(a)
    assert a.qwen_model == "/lora"


def test_omni_size_env_paths(monkeypatch):
    a = _parse(monkeypatch, "--omni-size", "300m",
               env={"F2_OMNI_300_SAFETENSORS": "/s300", "F2_OMNI_TOKENS": "/tok"})
    assert build.omni_paths(a) == ("/s300", "/tok")
    a = _parse(monkeypatch, "--omni-size", "1b",
               env={"F2_OMNI_1B_SAFETENSORS": "/s1b", "F2_OMNI_TOKENS": "/tok"})
    assert build.omni_paths(a) == ("/s1b", "/tok")
    a = _parse(monkeypatch, "--omni-size", "3b",
               env={"F2_OMNI_3B_SAFETENSORS": "/s3b", "F2_OMNI_TOKENS": "/tok"})
    assert build.omni_paths(a) == ("/s3b", "/tok")

def test_africa_talker_defaults_and_codes(monkeypatch):
    a = _parse(monkeypatch, "--talker", "africa")
    assert a.talker == "africa"
    assert a.africa_langs == "sw,sn,lg,zu,xh,ha,ig,yo,rw,am"
    from frankenstein2.tts.africa_langs import session_codes
    assert session_codes(a.africa_langs) == ("sw", "sn", "lg", "zu", "xh", "ha", "ig", "yo", "rw", "am")
    assert a.africa_tool_router is False          # native tool calls by default; the router is a fallback


def test_omni_full_segment(monkeypatch):
    a = _parse(monkeypatch, "--omni-safetensors", "/m", "--omni-tokens", "/t", "--omni-chunk-s", "0")
    assert a.omni_chunk_s == 0
    assert a.omni_precision == "bf16"


def test_stack_tells_the_web_ui_what_runs(monkeypatch):
    a = _parse(monkeypatch, "--talker", "africa", "--llm-preset", "afrique", "--qwen-model", "/m/tools-v5",
               "--omni-size", "3b", "--omni-precision", "bf16")
    build.resolve_llm(a)
    s = build.stack(a)
    assert s["mode"] == "Frankenstein v3 (African profile)"
    assert s["asr"].startswith("Omni CTC v2 3B bf16") and "AfriqueQwen" in s["llm"] and "AfricaTTS" in s["talker"]
    assert s["llm_model"] == "tools-v5"
    h = _parse(monkeypatch, "--talker", "africa", "--llm-preset", "afrique",
               "--qwen-model", "/hf/hub/models--gabrione--afriqueqwen-tools/snapshots/6075dd9b")
    assert build.stack(h)["llm_model"] == "gabrione/afriqueqwen-tools"
    f = _parse(monkeypatch, "--talker", "africa", "--omni-safetensors", "/x/omni1b_v2_int4.safetensors",
               "--omni-precision", "int4")
    assert build.stack(f)["asr"].startswith("Omni CTC v2 1B int4")
    v2 = _parse(monkeypatch)
    build.resolve_llm(v2)
    s2 = build.stack(v2)
    assert s2["mode"] == "Frankenstein v2" and "Nemotron" in s2["asr"] and "Pocket" in s2["talker"]
    assert s2["llm"].startswith("Qwen3.5 4B")
