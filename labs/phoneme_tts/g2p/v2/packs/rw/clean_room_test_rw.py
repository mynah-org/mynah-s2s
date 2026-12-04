"""Engine conformance test for the rw clean-room pack (pure python). Each fixture row gives the expected IPA (hand-
written from the rule specification), the pre-rule variant ("-" = default) and the expected ambiguity flags; every
emitted segment must parse under upb_phonetics feature version 2 with a base symbol."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packs" / "tools"))
sys.path.insert(0, str(ROOT / "engine"))
from flags import flags  # noqa: E402
from g2p import g2p  # noqa: E402
import upb_phonetics as up  # noqa: E402

LANG = "rw"
ROWS = [l.split("\t") for l in (Path(__file__).parent / "fixtures.tsv").read_text(encoding="utf-8").splitlines()[1:]]
IDS = [f"{r[0]}|{r[4]}" for r in ROWS]


def test_enough_fixtures():
    assert len(ROWS) >= 40


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_fixture(row):
    word, ipa, _group, _kind, variant, _flags = row
    assert g2p(LANG, word, None if variant == "-" else variant) == ipa


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_flags(row):
    expected = [] if row[5] == "-" else row[5].split(",")
    assert flags(LANG, row[0]) == expected


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_segments_parse_v2(row):
    cfg = up.SegmenterConfig(feature_version=2)
    for tok in up.segment_utterance(g2p(LANG, row[0], None if row[4] == "-" else row[4]), cfg):
        p = up._parse_segment(tok.text, 2)
        assert not p.unknown and p.bases, tok.text
