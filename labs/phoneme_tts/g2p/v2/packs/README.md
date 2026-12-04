# Clean-room packs zu yo ha lg rw (v2)

The packs as delivered by the clean-room implementation and reviewed independently, integrated 2026-12-04. The rule
tables (`<lang>.csv`, `<lang>.pre.json`) are flat in `g2p/v2/`, where `ipa_words.RuleG2P(lang, version="v2")` reads
them; each `packs/<lang>/` keeps the pack's `PROVENANCE.md`, `AMBIGUITY.md` and `fixtures.tsv` (Yoruba also the
non-default `yo.pre.fullymarked.json`).

- `tools/g2p.py` (pack loader) and `tools/flags.py` (per-word ambiguity flags): paths adapted to this layout; the
  relabel preflight calls `flags.py`.
- `tools/checks.py`, `tools/build_packs.py`, `tools/mkfix.py` and `<lang>/clean_room_test_<lang>.py`: the clean-room
  build and test record, kept unchanged with their original paths (they need the clean-room layout and the UPB
  segmenter; renamed so the suite does not collect them). The repository suite runs the same fixtures through the
  pack loader and the production path: `hybrid/tests/test_g2p_v2_packs.py`.
