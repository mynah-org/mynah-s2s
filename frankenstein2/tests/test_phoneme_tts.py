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


def test_mls_helpers():
    import prepare_mls as P
    assert P.spread(list(range(10)), 3) == [0, 3, 6] and P.spread([1, 2], 5) == [1, 2]
    assert P.transcripts("a_1\tciao mondo\nbad line\nb_2\t buongiorno ") == {"a_1": "ciao mondo", "b_2": "buongiorno"}


def test_round_robin_puts_every_speakers_first_book_first():
    import prepare_mls as P
    tars = ["a/audio/7_1_000.tar.gz", "a/audio/7_2_000.tar.gz", "a/audio/7_3_000.tar.gz", "a/audio/9_5_000.tar.gz",
            "a/audio/12_4_000.tar.gz"]
    out = P.round_robin(tars)
    assert [t.rsplit("/", 1)[-1].split("_")[0] for t in out[:3]] == ["12", "7", "9"] and len(out) == 5


def test_head_keeps_the_sentence_length():
    assert E.head("il treno parte", "il treno parte alle otto alle otto") == "il treno parte"


def test_say_voice_picks_the_chosen_languages():
    import say_voice as V
    meta = {"text": ["a", "b", "c"], "ipa": ["A", "B", "C"], "langs": ["it", "es", "it"]}
    assert V.pick(meta, ["it"]) == [("it", 0, "a", "A"), ("it", 1, "c", "C")]


def test_fleurs_eval_distinct_and_summary():
    import fleurs_eval as F
    rows = [{"ref": "Uno due."}, {"ref": "uno due."}, {"ref": "Nel 2010 era."}, {"ref": "Tre quattro."}]
    assert [r["ref"] for r in F.distinct(rows, 5)] == ["Uno due.", "Tre quattro."]
    s = F.summary([{"tag": "a", "lang": "it", "voice": "clone", "wer": 0.2, "cer": 0.1},
                   {"tag": "a", "lang": "it", "voice": "clone", "wer": 0.4, "cer": 0.1}])
    assert s == {"a": {"it": {"clone": {"wer": 0.3, "cer": 0.1, "n": 2}}}}
