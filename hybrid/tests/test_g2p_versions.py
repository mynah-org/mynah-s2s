"""The rule tables are versioned (labs/phoneme_tts/g2p/v1, v2): v1 is frozen and must give exactly what main gave
before the split (the released models are served with it), v2 is selected only by a model / profile that declares it."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "labs" / "phoneme_tts"
sys.path.insert(0, str(LAB))
import ipa_words as IW  # noqa: E402

from hybrid.tts.phonemes import frontend as PF  # noqa: E402

FIXTURE = json.loads((Path(__file__).parent / "data" / "g2p_v1_main.json").read_text(encoding="utf-8"))


def test_v1_files_are_frozen():
    """Every v1 file is listed in v1/SHA256SUMS with the hash it had on main, and nothing else is in the folder."""
    d = LAB / "g2p" / "v1"
    sums = dict(reversed(line.split("  ", 1)) for line in (d / "SHA256SUMS").read_text().splitlines() if line)
    have = {p.name for p in d.iterdir() if p.name not in ("SHA256SUMS", "PROVENANCE.md")}
    assert have == set(sums)
    for name, h in sums.items():
        assert hashlib.sha256((d / name).read_bytes()).hexdigest() == h, name


def test_v1_is_the_default_and_reads_every_word_as_main_did():
    assert set(FIXTURE["words"]) == {p.stem for p in (LAB / "g2p" / "v1").glob("*.csv")}
    for lang, pairs in FIXTURE["words"].items():
        words = [w for w, _ in pairs]
        want = [x for _, x in pairs]
        assert IW.phonemize_words(IW.RuleG2P(lang), words) == want, lang
        assert IW.phonemize_words(IW.RuleG2P(lang, version="v1"), words) == want, lang


def test_v1_sentences_through_the_serving_frontend_match_main():
    """The serving frontend with no table version (every released model) and with v1 gives main's sentence IPA,
    including the word split (Hausa 'y stripped as a quote mark, as on main)."""
    for g2p_tables in (None, "v1"):
        front = PF.PhonemeFrontend({lang: "rules" for lang in FIXTURE["sentences"]}, g2p_tables=g2p_tables)
        for lang, pairs in FIXTURE["sentences"].items():
            for text, want in pairs:
                assert front.ipa(text, lang) == want, (lang, text)
                assert IW.to_ipa(text, lang, g2p="rules", g2p_tables=g2p_tables) == want, (lang, text)


def test_v2_is_selectable_and_differs_where_the_review_changed_the_tables():
    front = PF.PhonemeFrontend({"zu": "rules", "ha": "rules", "yo": "rules"}, g2p_tables="v2")
    assert front.ipa("abantu ngenxa", "zu") == "aɓantu ŋɡeᵑǁa"
    assert front.ipa("'yan tsuntsu", "ha") == "ʔʲan t͡sʼunt͡sʼu"
    assert front.ipa("ní", "yo") == "ni˥"
    old = PF.PhonemeFrontend({"zu": "rules", "ha": "rules", "yo": "rules"})
    assert old.ipa("abantu ngenxa", "zu") == "abantu nɡeᵑǂa"
    assert old.ipa("'yan tsuntsu", "ha") == "yan t͡sunt͡su"           # v1: y kept as y (main)
    assert old.ipa("ní", "yo") == "ŋi˥"


def test_v2_changes_no_language_whose_tables_are_unchanged():
    """A language whose table files are byte-identical in v1 and v2 reads every fixture word the same way."""
    v1, v2 = LAB / "g2p" / "v1", LAB / "g2p" / "v2"

    def files(d, lang):
        return {p.name.split(".", 1)[1]: p.read_bytes() for p in d.glob(f"{lang}.*")}
    same = [lang for lang in FIXTURE["words"] if files(v1, lang) == files(v2, lang)]
    assert same                                  # nso, ig?, ... at least one table untouched by the review
    for lang in same:
        words = [w for w, _ in FIXTURE["words"][lang]]
        assert IW.phonemize_words(IW.RuleG2P(lang, version="v2"), words) == [x for _, x in FIXTURE["words"][lang]]


def test_backends_for_only_rebinds_the_rule_tables():
    assert PF.backends_for(None) is PF.BACKENDS and PF.backends_for("v1") is PF.BACKENDS
    b2 = PF.backends_for("v2")
    assert b2 is not PF.BACKENDS and b2["rules"] is not PF.BACKENDS["rules"]
    assert all(b2[k] is PF.BACKENDS[k] for k in PF.BACKENDS if k != "rules")


def test_espeak_languages_are_not_affected_by_the_table_version():
    class Fake:
        def __init__(self, lang, keep_stress=False):
            self.lang = lang

        def phonemize(self, words):
            return [f"{self.lang}:{w}" for w in words]
    for v in (None, "v1", "v2"):
        f = PF.PhonemeFrontend({"it": "fake", "ha": "fake"}, backends={"fake": Fake}, g2p_tables=v)
        assert f.ipa("Ciao, mondo!", "it") == "it:Ciao it:mondo"
    # the only word-split difference: v2 keeps Hausa 'y (a letter there), nothing else
    assert PF.words_of("'yan l'amico «x»", "it", "v2") == PF.words_of("'yan l'amico «x»", "it") == ["yan", "l'amico", "x"]
    assert PF.words_of("'yan", "ha", "v2") == ["'yan"] and PF.words_of("'yan", "ha") == ["yan"]


def test_lexicon_fallback_reads_the_models_table_version(tmp_path):
    (tmp_path / "zu.tsv").write_text("sawubona\tsawubona\n", encoding="utf-8")
    for v, want in ((None, "sawubona abantu"), ("v1", "sawubona abantu"), ("v2", "sawubona aɓantu")):
        be = {"lexicon": PF.lexicon_factory(tmp_path, "rules", v)}
        f = PF.PhonemeFrontend({"zu": "lexicon"}, backends=be, g2p_tables=v)
        assert f.ipa("sawubona abantu", "zu") == want, v


def test_model_manifest_selects_the_tables(tmp_path):
    from hybrid.tts.phonemes.server import manifest_g2p_tables
    assert manifest_g2p_tables(str(tmp_path)) == "v1"                    # no manifest
    (tmp_path / "manifest.json").write_text(json.dumps({"languages": ["zu"], "keep_stress": True}))
    assert manifest_g2p_tables(str(tmp_path)) == "v1"                    # every released model
    (tmp_path / "manifest.json").write_text(json.dumps({"g2p_tables": "v2"}))
    assert manifest_g2p_tables(str(tmp_path)) == "v2"
    (tmp_path / "manifest.json").write_text(json.dumps({"g2p_tables": "v9"}))
    with pytest.raises(ValueError):
        manifest_g2p_tables(str(tmp_path))
    assert PF.rule_tables_dir() == LAB / "g2p" / "v1" and PF.rule_tables_dir("v2") == LAB / "g2p" / "v2"


def test_unknown_versions_fail_closed():
    with pytest.raises(ValueError):
        IW.RuleG2P("zu", version="v3")
    with pytest.raises(ValueError):
        PF.PhonemeFrontend({"zu": "rules"}, g2p_tables="latest")
    assert IW.G2P_TABLES == PF.G2P_TABLES and IW.DEFAULT_G2P_TABLES == PF.DEFAULT_G2P_TABLES == "v1"


def test_recipe_passes_a_declared_table_version_and_nothing_otherwise():
    import recipe as R
    L = {"source": "fleurs", "hours": 10, "aligner": "omni", "g2p": "rules"}
    plain = R.data_cmds("zu", L, Path("/d/zu"), "py", "OMNI", "SPM")
    assert not any("--g2p-tables" in argv for _, argv in plain)
    v2 = R.data_cmds("zu", {**L, **R.tables_of({"g2p_tables": "v2"})}, Path("/d/zu"), "py", "OMNI", "SPM")
    ipa = [argv for what, argv in v2 if what.startswith("ipa ")]
    assert ipa and all(argv[-2:] == ["--g2p-tables", "v2"] for argv in ipa)
    assert R.tables_of({}) == {} and R.tables_args({}) == []


def test_v2_drops_symbols_inside_words_as_its_training_labels_do():
    """The v2 labels were cleaned of punctuation, digits and symbols inside words; v1 keeps main's behaviour."""
    v2 = PF.PhonemeFrontend({"sw": "rules", "ha": "rules", "zu": "rules"}, g2p_tables="v2")
    assert v2.ipa("sera/mkataba, ofisini,kibwebwe", "sw") == "seramkataba ofisinikibwebwe"
    assert v2.ipa("Kasar U.S. ta", "ha") == "kasaɾ us ta"
    assert v2.ipa("ama-“black box” 10", "zu") == "amaɓlaǀk ɓoǁ"                 # the digit-only word is dropped
    v1 = PF.PhonemeFrontend({"ha": "rules"})
    assert v1.ipa("Kasar U.S. ta", "ha") == "kasaɾ u.s ta"
    assert IW.drop_symbols("ä˩wɔ̃˥") == "ä˩wɔ̃˥" and IW.drop_symbols("ʔʲa") == "ʔʲa"
