from hybrid.envcompat import apply


def test_legacy_names_fill_the_new_ones_only_when_missing():
    env = {"F2_LANGS": "it,en", "F3_EARS_PYTHON": "/py", "HYBRID_VOICE": "new.wav", "F2_VOICE": "old.wav", "F2_": "x"}
    added = apply(env)
    assert env["HYBRID_LANGS"] == "it,en" and env["HYBRID_EARS_PYTHON"] == "/py"
    assert env["HYBRID_VOICE"] == "new.wav"                      # a new name already set wins
    assert set(added) == {"HYBRID_LANGS", "HYBRID_EARS_PYTHON"}
