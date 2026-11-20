from frankenstein2.lab import asr_bench as A


def test_norm_and_rates_any_script():
    assert A.norm("Hello, World!  ") == "hello world"
    assert A.norm("こんにちは、世界。") == "こんにちは 世界"
    assert A.wer("a b c d", "a b x d") == 0.25
    assert A.cer("abcd", "abxd") == 0.25
    assert A.wer("Habari, mna sofa?", "habari mna sofa") == 0.0


def test_summary_and_table_use_cer_for_character_languages():
    rows = [{"model": "m", "source": "fleurs", "lang": "ja", "wer": 1.0, "cer": 0.1},
            {"model": "m", "source": "fleurs", "lang": "sw", "wer": 0.2, "cer": 0.05},
            {"model": "m", "source": "fleurs", "lang": "sw", "wer": 0.4, "cer": 0.15}]
    s = A.summarize(rows)
    assert s["m"]["fleurs"]["sw"] == {"n": 2, "wer": 0.3, "cer": 0.1}
    t = A.table(s, "fleurs", ["sw", "ja"])
    assert "| sw | 2 | 0.300 |" in t and "0.100 (CER)" in t
