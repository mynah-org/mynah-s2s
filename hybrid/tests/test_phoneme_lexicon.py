"""The precomputed word -> IPA tables: the lexicon builder's pure parts and the frontend's lexicon backend."""
import json
import sys
from pathlib import Path

from hybrid.tts.phonemes import frontend as PF

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "labs" / "phoneme_tts"))
import build_lexicon as BL  # noqa: E402


def test_vocabulary_counts_words_and_adds_numbers(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [{"transcript_orig": "Ciao, ciao amico!", "transcript": "x"},
                                                   {"text": "Amico mio."}, {"other": 1}]) + "\nnot json\n")
    q = tmp_path / "b.txt"
    q.write_text("ciao\n\n")
    texts = [s for f in (p, q) for s in BL.sentences(f)]
    assert texts == ["Ciao, ciao amico!", "Amico mio.", "ciao"]
    v = BL.vocabulary(texts, PF.words_of, numbers=2)
    assert v[0] == "ciao" and set(v) == {"Ciao", "ciao", "amico", "Amico", "mio", "0", "1", "2"} | set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def test_table_round_trip(tmp_path):
    BL.write_table(tmp_path / "it.tsv", {"ciao": "t͡ʃˈao", "amico": "amˈiko"})
    assert (tmp_path / "it.tsv").read_text(encoding="utf-8") == "amico\tamˈiko\nciao\tt͡ʃˈao\n"
    assert PF.read_lexicon(tmp_path / "it.tsv") == {"amico": "amˈiko", "ciao": "t͡ʃˈao"}


class _Fallback:
    def __init__(self):
        self.asked = []

    def phonemize(self, words):
        self.asked += words
        return [w.upper() if w != "zzz" else "" for w in words]


def test_lexicon_lookup_case_stress_and_oov():
    lex = PF.LexiconG2P({"ciao": "t͡ʃˈao", "Roma": "rˈoma"}, keep_stress=True)
    assert lex.phonemize(["Ciao", "roma", "xyz"]) == ["t͡ʃˈao", "rˈoma", ""]
    assert lex.oov == 1 and lex.oov_words == ["xyz"] and lex.hits == 2
    plain = PF.LexiconG2P({"ciao": "t͡ʃˈao"}, keep_stress=False)
    assert plain.phonemize(["ciao"]) == ["t͡ʃao"]
    fb = _Fallback()
    lex = PF.LexiconG2P({"ciao": "t͡ʃˈao"}, fallback=fb)
    assert lex.phonemize(["ciao", "abc", "zzz"]) == ["t͡ʃˈao", "ABC", ""] and fb.asked == ["abc", "zzz"]


def test_frontend_over_a_lexicon_folder(tmp_path):
    BL.write_table(tmp_path / "it.tsv", {"buongiorno": "bwond͡ʒˈorno", "Roma": "rˈoma"})
    be = {"lexicon": PF.lexicon_factory(tmp_path)}
    f = PF.PhonemeFrontend({"it": "lexicon"}, backends=be, keep_stress=True)
    assert f.ipa("Buongiorno, Roma!", "it") == "bwond͡ʒˈorno rˈoma"


def test_lexicon_reads_a_hyphenated_compound_from_its_parts():
    lex = PF.LexiconG2P({"three": "θɹˈiː", "seater": "sˈiːɾɚ"})
    assert lex.phonemize(["three-seater", "three-xyz"]) == ["θɹˈiːsˈiːɾɚ", ""]
    assert lex.oov == 1


def test_voice_language_from_the_word_tables():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import pick_phoneme_voices as P
    tables = {"it": {"ciao", "come", "stai"}, "en": {"hello", "how", "are", "you"}}
    assert P.language_of("Ciao, come stai?".split(), tables) == ("it", 1.0)
    assert P.language_of("hello how are tu".split(), tables) == ("en", 0.75)
    assert P.language_of([], tables) == ("", 0.0)


def test_lexicon_spells_codes_and_acronyms():
    lex = PF.LexiconG2P({"M": "ˈɛm", "H": "ˈeɪt͡ʃ", "2002": "tˈuːθˈaʊzənd", "Smith": "smˈɪθ"})
    assert lex.phonemize(["MH", "MH2002", "MH-2002", "Smith", "Mx"]) == \
        ["ˈɛmˈeɪt͡ʃ", "ˈɛmˈeɪt͡ʃtˈuːθˈaʊzənd", "ˈɛmˈeɪt͡ʃtˈuːθˈaʊzənd", "smˈɪθ", ""]


def test_lexicon_splits_a_word_on_inner_punctuation():
    lex = PF.LexiconG2P({"euro": "ˈeuro", "le": "le"})
    assert lex.phonemize(["euro.Le", "euro,le"]) == ["ˈeurole", "ˈeurole"]


def test_lexicon_reads_grouped_numbers_and_times():
    lex = PF.LexiconG2P({"10000": "tsˈeːntaʊzənt", "22": "tsvˈaɪʊnttsvantsɪç", "0": "nˈʊl", "3": "dɾˈaɪ", "5": "fˈʏnf"})
    assert lex.phonemize(["10.000", "22:00", "3,5", "10,000"]) == \
        ["tsˈeːntaʊzənt", "tsvˈaɪʊnttsvantsɪçnˈʊl", "dɾˈaɪfˈʏnf", "tsˈeːntaʊzənt"]


def test_a_missing_word_is_never_silent(tmp_path):
    BL.write_table(tmp_path / "it.tsv", {"ciao": "t͡ʃˈao", "X": "ˈiks", "Y": "ˈipsilon"})
    BL.write_table(tmp_path / "en.tsv", {"fjordby": "fjˈɔːdbi"})
    be = {"lexicon": PF.lexicon_factory(tmp_path, "spell")}
    f = PF.PhonemeFrontend({"it": "lexicon"}, backends=be, keep_stress=True)
    assert f.ipa("Ciao Fjordby XY", "it") == "t͡ʃˈao fjˈɔːdbi ˈiksˈipsilon"
