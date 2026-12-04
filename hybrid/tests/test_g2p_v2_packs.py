"""The clean-room v2 packs (zu yo ha lg rw), adapted from their own tests (g2p/v2/packs/<lang>/fixtures.tsv): every
fixture word reads as written through the pack loader AND through the production path (ipa_words.RuleG2P v2 +
phonemize_words), carries its expected ambiguity flags, and gives a structurally valid IPA (ipa_structure). The UPB
feature-v2 parse of every segment is checked on the worker (relabel preflight), not here: the segmenter is not part
of this repository."""
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[2] / "labs" / "phoneme_tts"
PACKS = LAB / "g2p" / "v2" / "packs"
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(PACKS / "tools"))
import ipa_structure  # noqa: E402
import ipa_words as IW  # noqa: E402
from flags import flags  # noqa: E402
from g2p import g2p  # noqa: E402

LANGS = ("zu", "yo", "ha", "lg", "rw")
ROWS = [(lang, *line.split("\t")) for lang in LANGS
        for line in (PACKS / lang / "fixtures.tsv").read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
IDS = [f"{r[0]}|{r[1]}|{r[5]}" for r in ROWS]


def test_every_pack_has_its_docs_and_enough_fixtures():
    for lang in LANGS:
        for f in ("PROVENANCE.md", "AMBIGUITY.md", "fixtures.tsv"):
            assert (PACKS / lang / f).is_file(), (lang, f)
        assert sum(1 for r in ROWS if r[0] == lang) >= 40, lang


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_fixture_through_the_pack_loader(row):
    lang, word, ipa, _group, _kind, variant, _flags = row
    assert g2p(lang, word, None if variant == "-" else variant) == ipa


@pytest.mark.parametrize("row", [r for r in ROWS if r[5] == "-"], ids=[i for r, i in zip(ROWS, IDS) if r[5] == "-"])
def test_fixture_through_the_production_path(row):
    lang, word, ipa = row[:3]
    be = IW.RuleG2P(lang, version="v2")
    assert be.phonemize([word]) == [ipa]
    assert IW.phonemize_words(be, [word]) == [IW.drop_symbols(IW.clean(ipa))]
    assert ipa_structure.problems(IW.phonemize_words(be, [word])[0]) == []


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_fixture_flags(row):
    lang, word, flagcol = row[0], row[1], row[6]
    assert flags(lang, word) == ([] if flagcol.strip() == "-" else flagcol.strip().split(","))
