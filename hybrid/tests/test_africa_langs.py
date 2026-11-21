import pytest

from hybrid.tts.africatts import langs as africa_langs


def test_known_codes_and_aliases():
    assert africa_langs.lang3("sw") == "swh"
    assert africa_langs.lang3("sna") == "sna"
    assert africa_langs.session_codes("sw,sna,lg") == ("sw", "sna", "lg")


def test_unknown_language_is_loud():
    with pytest.raises(ValueError, match="not supported"):
        africa_langs.lang3("pcm")
    with pytest.raises(ValueError):
        africa_langs.session_codes("sw,xx")


def test_default_profile():
    assert africa_langs.session_codes("") == africa_langs.AFRICAN_CODES
    assert africa_langs.languages("sw,lg") == {"sw": "swh", "lg": "lug"}
