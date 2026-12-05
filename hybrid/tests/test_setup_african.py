import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("setup_african", Path(__file__).resolve().parents[1] / "scripts" / "setup_african.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def test_plan_fetches_the_tool_model_and_one_omni_size():
    steps = S.plan("1b", "int4")
    repos = [r for r, _, _ in steps]
    assert S.LLM in repos and S.EARS in repos and S.PHONEMES in repos
    assert all("africa-tts" not in r and "africa-g2p" not in r for r in repos)
    omni = dict((r, p) for r, p, _ in steps)[S.OMNI]
    assert omni[0] == "omni1b_v2_int4.safetensors" and "omni_v2_tokens.txt" in omni


def test_env_points_the_server_at_the_tool_model_and_the_chosen_omni():
    paths = {S.EARS: "/e", S.OMNI: "/o", S.LLM: "/l", S.PHONEMES: "/p"}
    env = S.env_lines(paths, "3b", "bf16", "/v/bin/python", "/hf", "sw,sn,lg")
    assert env["HYBRID_OMNI_3B_SAFETENSORS"] == "/o/omni3b_v2.safetensors"
    assert env["HYBRID_AFRIQUE_QWEN_LORA"] == "/l"
    assert env["HYBRID_PHONEME_PYTHON"] == env["HYBRID_EARS_PYTHON"] == "/v/bin/python"
    assert env["HYBRID_PHONEME_AFRICA_MODEL"] == "/p"


def test_talker_download_skips_the_mobile_g2p_files():
    repos = [r for r, _, _ in S.plan("3b", "bf16")]
    assert S.PHONEMES in repos
    assert "AfriSpeech/africa-tts" not in repos
    assert all("africa-g2p" not in r for r in repos)
