from frankenstein2.lab import africa_tts_intelligibility as T


def test_gap_rows_average_per_language_and_source():
    rows = [{"lang": "sw", "source": "real", "wer": 0.1, "cer": 0.05}, {"lang": "sw", "source": "real", "wer": 0.3, "cer": 0.15},
            {"lang": "sw", "source": "default", "wer": 0.5, "cer": 0.2}]
    s = T.gap_rows(rows)
    assert s["sw"]["real"] == {"wer": 0.2, "cer": 0.1, "n": 2} and s["sw"]["default"]["n"] == 1


def test_table_has_a_column_pair_per_source_and_blank_cells_for_missing():
    md = T.table({"rw": {"default": {"wer": 0.4, "cer": 0.1, "n": 3}}}, ["default", "kin"])
    assert md.splitlines()[0].count("WER") == 3 and "| rw |  |  | 0.400 | 0.100 |  |  |" in md
