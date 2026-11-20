import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "labs" / "phoneme_tts"))
import eval_samples as E  # noqa: E402
import ipa_words as I  # noqa: E402


def test_tie_bars_and_stress():
    assert I.clean("ˈtʃao") == "t͡ʃao"
    assert I.clean("ˌdʒorno") == "d͡ʒorno"
    assert I.clean("pittsa") == "pitt͡sa"              # geminate t + the affricate ts
    assert I.clean("t͡ʃao") == "t͡ʃao"                 # an existing tie is kept, not doubled
    assert I.clean("ˈkaza", keep_stress=True) == "ˈkaza"


def test_step_of_sample_paths():
    assert E.step_of("/r/run/samples/step_00000400/sample_1.wav") == 400
    assert E.step_of("/r/run/samples/x.wav") == -1
