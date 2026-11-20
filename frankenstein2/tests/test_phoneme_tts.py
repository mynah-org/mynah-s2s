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


def test_recipe_profiles_plan_and_resume(tmp_path):
    import recipe as R
    eu = R.load_profile(Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/eu.json")
    assert R.languages_until(eu, "s3") == ["it", "es", "fr", "de"]
    w = tmp_path / "eu"
    assert R.checkpoint_of("base", w) is None
    assert R.checkpoint_of("s2@4000", w) == w / "s2" / "run" / "checkpoint_00004000.pt"
    assert R.checkpoint_of("eu:s3@5000", tmp_path / "africa") == tmp_path / "eu" / "s3" / "run" / "checkpoint_00005000.pt"
    cmds = R.plan(eu, w, "s4")
    whats = [c[0] for c in cmds]
    assert whats[0] == "prepare en" and "resume from s3@5000" in whats and whats[-1] == "train"
    mix = next(c[1] for c in cmds if c[0] == "mix")
    assert [Path(x).name for x in mix[2:]] == ["it", "es", "fr", "de", "en", "nl", "pt", "pl"]
    cfg = next(c[1] for c in cmds if c[0] == "config")
    assert cfg[cfg.index("--steps") + 1] == "8000" and "en" in cfg[cfg.index("--lang") + 1].split(",")
    af = R.load_profile(Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/africa.json")
    a = R.plan(af, tmp_path / "africa", "a1", resume="/x/checkpoint_00005000.pt")
    assert ("resume from /x/checkpoint_00005000.pt" in [c[0] for c in a])
    assert "--romanize" in next(c[1] for c in a if c[0] == "align sw train")


def test_fleurs_rows_skip_digits():
    import prepare_fleurs as PF
    tsv = "1\ta.wav\tCiao a tutti\tciao\n2\tb.wav\tNel 2010\tnel\n3\tnot-audio\tx\tx\n"
    assert PF.rows_of(tsv) == [("a.wav", "Ciao a tutti")]


def test_recipe_only_selects_step_kinds(tmp_path):
    import recipe as R
    eu = R.load_profile(Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/eu.json")
    cmds = R.plan(eu, tmp_path, "s4")
    assert {c[0].split()[0] for c in R.selected(cmds, "prepare")} == {"prepare"}
    assert R.selected(cmds, "") == cmds
