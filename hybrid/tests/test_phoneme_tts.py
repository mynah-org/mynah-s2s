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
    assert [Path(x.rpartition("=")[0]).name for x in mix[3:]] == ["it", "es", "fr", "de", "en", "nl", "pt", "pl"]
    cfg = next(c[1] for c in cmds if c[0] == "config")
    assert cfg[cfg.index("--steps") + 1] == "8000" and "en" in cfg[cfg.index("--lang") + 1].split(",")
    af = R.load_profile(Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/africa.json")
    a = R.plan(af, tmp_path / "africa", "a1", resume="/x/checkpoint_00005000.pt")
    assert ("resume from /x/checkpoint_00005000.pt" in [c[0] for c in a])
    assert "omni_align.py" in " ".join(next(c[1] for c in a if c[0] == "align sw train"))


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


def test_ctc_forced_alignment_places_tokens_in_order():
    import numpy as np
    import omni_align as A
    T, V = 12, 4
    logp = np.full((T, V), -9.0)
    want = [0, 0, 1, 1, 0, 2, 2, 2, 0, 3, 0, 0]          # blank=0; labels 1, 2, 3
    for t, k in enumerate(want):
        logp[t, k] = -0.01
    spans = A.ctc_align(logp, [1, 2, 3])
    assert spans == [(2, 3), (5, 7), (9, 9)]
    w = A.word_times(["ab", "c"], [2, 1], spans)
    assert w == [{"word": "ab", "start": 0.04, "end": 0.16}, {"word": "c", "start": 0.18, "end": 0.2}]
    assert A.ctc_align(logp[:2], [1, 2, 3]) is None              # 3 labels do not fit in 2 frames


def test_ctc_alignment_repeated_label_needs_a_blank():
    import numpy as np
    import omni_align as A
    logp = np.log(np.full((5, 3), 1 / 3))
    spans = A.ctc_align(logp, [1, 1])
    assert spans is not None and spans[0][1] < spans[1][0] - 0          # a blank between the two 1s
    assert spans[1][0] - spans[0][1] >= 2


def test_recipe_skip_checks_the_step_output_not_its_input(tmp_path):
    import recipe as R
    eu = R.load_profile(Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/eu.json")
    cmds = dict(R.plan(eu, tmp_path, "s4"))
    assert R.output_of("ipa en train", cmds["ipa en train"]).endswith("data/en/train_ipa.jsonl")
    assert R.output_of("align en train", cmds["align en train"]).endswith("data/en/train_aligned.jsonl")
    assert R.output_of("prepare en", cmds["prepare en"]).endswith("data/en/train.jsonl")
    assert R.output_of("train", cmds["train"]) is None



def test_recipe_polish_stage_weights_extra_data_and_lr(tmp_path):
    import random
    import recipe as R
    eu = R.load_profile(Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/eu.json")
    cmds = R.plan(eu, tmp_path, "s5")
    whats = [c[0] for c in cmds]
    assert "prepare it" in whats and "resume from s4@7000" in whats        # extra FLEURS data for it, pl, nl
    mix = dict(x.rpartition("=")[::2] for x in next(c[1] for c in cmds if c[0] == "mix")[2:])
    assert mix[str(tmp_path / "data" / "it")] == "2.0" and mix[str(tmp_path / "data" / "it.fleurs")] == "2.0"
    assert mix[str(tmp_path / "data" / "es")] == "1.0" and str(tmp_path / "data" / "pl.fleurs") in mix
    cfg = next(c[1] for c in cmds if c[0] == "config")
    assert cfg[cfg.index("--lr") + 1] == "5e-05"
    assert len(R.weighted(["a", "b"], 2.0, random.Random(0))) == 4
    assert len(R.weighted(["a"] * 1000, 0.5, random.Random(0))) in range(400, 600)


def test_freeze_manifest_and_checksum(tmp_path):
    import freeze as Z
    f = tmp_path / "x.bin"; f.write_bytes(b"abc")
    assert Z.sha256(f) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    m = Z.manifest("eu8", ["it", "es"], 8000, {"x.bin": "h"}, "n", {"run": "r"})
    assert m["step"] == 8000 and m["languages"] == ["it", "es"] and "MIT" in m["licences"]["trainer"]


def test_words_of_keeps_combining_marks_inside_words():
    assert I.words_of("नमस्ते, मैं एक टेबल।") == ["नमस्ते", "मैं", "एक", "टेबल"]
    assert I.words_of("L'incidente, «avvenuto» in alta-montagna!") == ["L'incidente", "avvenuto", "in", "alta-montagna"]


def test_recipe_reports_missing_paths_before_running(tmp_path):
    import recipe as R
    eu = R.load_profile(Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/eu.json")
    cmds = R.selected(R.plan(eu, tmp_path, "s6"), "align,ipa,mix,config,resume,train")
    assert len(R.missing_paths(cmds, "OMNI", "OMNI_SPM", "BASE")) == 2
    assert R.missing_paths(cmds, "/o.safetensors", "/o.model", "/b.safetensors") == []


def test_compare_prompts_take_the_next_sentence_of_the_same_language():
    import compare_say as Q
    items = [{"lang": "sw", "i": 0, "text": "a", "real": "a.wav"}, {"lang": "sw", "i": 1, "text": "b", "real": "b.wav"},
             {"lang": "am", "i": 0, "text": "c", "real": "c.wav"}]
    assert Q.prompts(items) == [("b.wav", "b"), ("a.wav", "a"), ("c.wav", "c")]


def test_cv_rows_filter_and_choose_round_robin_with_speaker_cap():
    import prepare_cv as CV
    dur = CV.durations("clip\tduration[ms]\na.mp3\t4000\nb.mp3\t5000\nc.mp3\t3000\nd.mp3\t20000\ne.mp3\t2000\nf.mp3\t500\n")
    assert dur["a.mp3"] == 4.0 and "x" not in dur
    head = "client_id\tpath\tsentence_id\tsentence\tsentence_domain\tup_votes\tdown_votes\tage\tgender\taccents\tvariant\tlocale\tsegment"
    def row(spk, clip, text, up=2, down=0):
        return f"{spk}\t{clip}\tid\t{text}\t\t{up}\t{down}\t\t\t\t\tsw\t"
    tsv = "\n".join([head, row("s1", "a.mp3", "habari yako"), row("s1", "b.mp3", "asante sana"),
                     row("s2", "c.mp3", "karibu \"nyumbani\""), row("s2", "d.mp3", "too long"),
                     row("s3", "e.mp3", "nambari 12"), row("s3", "f.mp3", "short"),
                     row("s3", "g.mp3", "no duration"), row("s4", "b.mp3", "voted down", 1, 1)])
    rows = CV.rows_of(tsv, dur, 15.0)
    assert [r["clip"] for r in rows] == ["a.mp3", "b.mp3", "c.mp3"]
    assert rows[2]["text"] == 'karibu "nyumbani"'
    assert [r["clip"] for r in CV.choose(rows, 100, 0)] == ["a.mp3", "c.mp3", "b.mp3"]
    assert [r["clip"] for r in CV.choose(rows, 100, 6.0)] == ["a.mp3", "c.mp3"]
    assert [r["clip"] for r in CV.choose(rows, 6.0, 0)] == ["a.mp3", "c.mp3"]
    assert CV.rows_of("", dur, 15.0) == []


def test_recipe_cv_source_prepares_with_prepare_cv():
    import recipe as R
    cmds = R.data_cmds("lg", {"source": "cv", "hours": 20, "aligner": "omni", "g2p": "africa-g2p"}, Path("/d/lg"),
                       "py", "o.st", "o.txt")
    what, argv = cmds[0]
    assert what == "prepare lg" and argv[1].endswith("prepare_cv.py") and argv[argv.index("--lang") + 1] == "lg"
    assert [w for w, _ in cmds][1:] == ["align lg train", "ipa lg train", "align lg valid", "ipa lg valid"]


def test_fleurs_eval_longs_join_consecutive_sentences_per_language():
    import fleurs_eval as FE
    items = [{"lang": "it", "i": i, "text": f"frase {i}.", "real": f"it{i}.wav"} for i in range(9)]
    items += [{"lang": "es", "i": i, "text": f"frase {i}.", "real": f"es{i}.wav"} for i in range(4)]
    li = FE.longs(items, 4)
    assert [(x["lang"], x["i"]) for x in li] == [("it", 0), ("it", 1), ("es", 0)]
    assert li[1]["text"] == "frase 4. frase 5. frase 6. frase 7." and li[1]["real"] == "it4.wav"
    assert li[0]["long"] and li[0]["parts"] == ["frase 0.", "frase 1.", "frase 2.", "frase 3."]
    assert li[2]["reals"] == ["es0.wav", "es1.wav", "es2.wav", "es3.wav"]


def test_rule_g2p_longest_match_rewrites_and_agreement():
    import rule_g2p as G
    rules = G.load_map("Orth,Phon\na,a\nn,n\nng,ŋɡ\nth,tʰ\nc,ǀ\nhl,ɬ\n")
    assert G.apply_rules("Ngi-thanda", rules) == "ŋɡitʰanda"         # longest match, case, hyphen out, unknown kept
    assert G.apply_rules("cha", rules, [["ǀh", "ǀʰ"]]) == "ǀʰa"
    aligned = [{"path": "p1", "words": [{"word": "Nathi"}, {"word": "hla"}]}, {"path": "p2", "words": [{"word": "x"}]}]
    ipa = [{"path": "p1", "words": [{"word": "natʰi"}, {"word": "ɬa,"}]}, {"path": "p2", "words": []}]
    pairs = G.word_pairs(aligned, ipa)
    assert pairs == [("Nathi", "natʰi"), ("hla", "ɬa,")]
    r = G.agreement(pairs + [("na", "ne")], rules)
    assert r["words"] == 3 and r["same"] == 2 and r["top"] == [(("ne", "na"), 1)]


def test_espeak_ipa_parse_and_trained_form():
    import espeak_ipa as EI
    assert EI.parse(" bʊondʒˈɔrno\n\ntʃˈao\n", 2) == ["bʊondʒˈɔrno", "tʃˈao"]
    assert EI.parse("a\n", 2) is None
    assert EI.to_trained("bʊondʒˈɔrno") == "bʊond͡ʒɔrno"
    assert EI.to_trained("(en)hˈaʊs(it)", flags="drop") == "haʊs"
    assert EI.to_trained("t_ʃa") == "t͡ʃa"


def test_our_african_rule_tables_read_known_words():
    """v1 (the released models' tables, the default): as on main before the tables were versioned."""
    import ipa_words as IW
    cases = {"zu": [("ngenxa", "nɡeᵑǂa"), ("ukuthi", "ukutʰi"), ("indlela", "inɮela"), ("njengoba", "ɲd͡ʒenɡoba")],
             "ha": [("cikin", "t͡ʃikin"), ("tare", "taɾe"), ("ƙetare", "kʼetaɾe")],
             "rw": [("cyane", "cane"), ("abantu", "aβantu"), ("ibyo", "ibɟo"), ("umwe", "umŋe")],
             "lg": [("abaana", "abaːna"), ("nnyo", "nɲo"), ("gye", "ɡje")],
             "yo": [("àwọn", "ä˩wɔ̃"), ("ní", "ŋi˥"), ("wọ́n", "wɔ˥ŋ"), ("pẹ̀lú", "k͡pɛ˩lu˥"), ("kan", "kã")]}
    for lang, pairs in cases.items():
        for be in (IW.RuleG2P(lang), IW.RuleG2P(lang, version="v1")):
            assert IW.phonemize_words(be, [w for w, _ in pairs]) == [p for _, p in pairs], lang


def test_v2_rule_tables_read_known_words():
    import ipa_words as IW
    cases = {"zu": [("ngenxa", "ŋɡeᵑǁa"), ("ukuthi", "ukutʰi"), ("indlela", "inɮela"), ("njengoba", "ɲd͡ʒeŋɡoɓa")],
             "ha": [("cikin", "t͡ʃikin"), ("tare", "taɾe"), ("ƙetare", "kʼetaɾe")],
             "rw": [("cyane", "cane"), ("abantu", "aβantu"), ("ibyo", "ibɟo"), ("umwe", "umŋe")],
             "lg": [("abaana", "abaːna"), ("nnyo", "ɲːo"), ("gye", "ɡje")],
             "yo": [("àwọn", "ä˩wɔ̃"), ("ní", "ni˥"), ("wọ́n", "wɔ̃˥"), ("pẹ̀lú", "k͡pɛ˩lu˥"), ("kan", "kã")]}
    for lang, pairs in cases.items():
        be = IW.RuleG2P(lang, version="v2")
        assert IW.phonemize_words(be, [w for w, _ in pairs]) == [p for _, p in pairs], lang


def test_rule_tables_review_fixes_2026_12():
    """One case per fix of the 2026-12 independent table review (tables v2), and the neighbours each fix must leave
    alone."""
    import ipa_words as IW
    cases = {
        "zu": [("abantu", "aɓantu"), ("imbali", "imbali"), ("umbhalo", "umbʱalo"), ("bhala", "bʱala"),
               ("ingane", "iŋɡane"), ("inkosi", "iŋkosi"), ("ukuxoxa", "ukuǁoǁa"), ("Xhosa", "ǁʰosa"),
               ("gxa", "ᶢǁʱa"), ("nxa", "ᵑǁa"), ("ngxa", "ᵑǁʱa"), ("ngcono", "ᵑǀʱono"), ("iqanda", "iǃanda")],
        "xh": [("abantu", "aɓantu"), ("lombhali", "lombʱali"), ("ingoma", "iŋɡoma"), ("intyatyambo", "iɲcacambo"),
               ("ndyebo", "ɲɟeɓo"), ("ntyhila", "ɲcʰila"), ("xa", "ǁa"), ("ngqa", "ᵑǃʱa")],
        "sn": [("mbudzi", "mbud͡zi"), ("ndima", "ndima"), ("ngoma", "ŋɡoma"), ("n'anga", "ŋaŋɡa"),
               ("ndzvi", "nd͡zʷi"), ("mbva", "mbva"), ("ndhiri", "ndiɾi"), ("baba", "ɓaɓa"), ("kupfuura", "kupfuuɾa")],
        "rw": [("ishuri", "iʃuɾi"), ("shwa", "ʃkwa"), ("inka", "iŋka"), ("ingoma", "iŋɡoma"), ("imbere", "imbeɾe"),
               ("imbwa", "imbɡa"), ("mbyo", "mbɟo"), ("abantu", "aβantu")],
        "lg": [("nnyo", "ɲːo"), ("nyabo", "ɲabo")],
        "ha": [("'yan", "ʔʲan"), ("‘yar", "ʔʲaɾ"), ("'ya'ya", "ʔʲaʔʲa"), ("shari'a", "ʃaɾiʔa"), ("yaro", "jaɾo"),
               ("tsuntsu", "t͡sʼunt͡sʼu")],
        "sw": [("mji", "m̩ɟi"), ("mgeni", "m̩ɡeni"), ("mdogo", "m̩doɡo"), ("mzuri", "m̩zuri"), ("mbwa", "mbwa"),
               ("mvua", "mvua"), ("mtu", "m̩tu"), ("ndio", "ndio"), ("benki", "beŋki"), ("Tutankhamuni", "tutanxamuni")],
        "am": [("ፀሐይ", "t͡sʼəhaj"), ("ጸሎት", "t͡sʼəlot"), ("ብሏል", "bɨlwal"), ("ፂ", "t͡sʼi"), ("ጬ", "t͡ʃʼe"), ("ዠ", "ʒə"),
               ("ይህ", "jɨh")],
        "yo": [("inú", "inu˥"), ("ọ̀nà", "ɔ˩nä˩"), ("fún", "fũ˥"), ("wọn", "wɔ̃"), ("ìyàn", "i˩jã˩"), ("ń", "ŋ˥"),
               ("nínú", "ni˥nu˥")],
        "wo": [("réew", "reːw"), ("góor", "ɡoːr"), ("jàng", "ɟaŋɡ")],
        "ln": [("mɔ̀tɔ", "mɔ˩tɔ"), ("ngomba", "ŋɡomba")],
        "ny": [("ngoma", "ŋɡoma"), ("ng'ombe", "ŋombe")],
        "ig": [("n'ụlọ", "nʊlɔ")]}
    for lang, pairs in cases.items():
        got = IW.phonemize_words(IW.RuleG2P(lang, version="v2"), IW.words_of(" ".join(w for w, _ in pairs), lang, "v2"))
        assert got == [p for _, p in pairs], (lang, got)


def test_pre_step_and_leading_apostrophe_are_language_guarded():
    import ipa_words as IW
    import rule_g2p as G
    assert IW.words_of("'yan ‘yar.", "ha", "v2") == ["'yan", "‘yar"]
    assert IW.words_of("'yan ‘yar.") == ["yan", "yar"] == IW.words_of("'yan ‘yar.", "zu", "v2")
    assert IW.words_of("'yan ‘yar.", "ha") == ["yan", "yar"] == IW.words_of("'yan ‘yar.", "ha", "v1")   # v1 = main
    assert IW.words_of("'hello'", "ha", "v2") == ["hello"]
    pre = G.load_pre('[["\'y", "ƴ"]]')
    rules = G.load_map("Orth,Phon\nƴ,ʔʲ\ny,j\na,a\nn,n\n")
    assert G.apply_rules("'yan", rules, pre=pre) == "ʔʲan" and G.apply_rules("'yan", rules) == "jan"


def test_recipe_keep_stress_stage_rephonemises_every_language_and_mixes_stress_files():
    import json
    import recipe as R
    p = json.loads((Path(__file__).resolve().parents[2] / "labs/phoneme_tts/profiles/eu.json").read_text())
    cmds = R.plan(p, Path("/w"), "s8", omni="o", omni_tokenizer="t")
    stress = [c for c in cmds if c[0].endswith(" stress")]
    langs = {c[0].split()[1] for c in stress}
    assert {"it", "es", "ko", "cs"} <= langs and all("--keep-stress" in c[1] for c in stress)
    assert R.output_of(stress[0][0], stress[0][1]).endswith("_ipa_stress.jsonl")
    mix = next(c for c in cmds if c[0] == "mix")[1]
    assert mix[2] == "--name=_ipa_stress"
    assert "--keep-stress" in next(c for c in cmds if c[0] == "config")[1]
    s7 = R.plan(p, Path("/w"), "s7", omni="o", omni_tokenizer="t")
    assert next(c for c in s7 if c[0] == "mix")[1][2] == "--name=_ipa"


def test_stress_suite_focus_words_are_in_their_sentences():
    import stress_suite as SS
    for lang, rows in SS.SUITE.items():
        for s, focus in rows:
            low = s.lower()
            assert all(w.lower() in low for w in focus), (lang, s)
    items = SS.texts(["it", "es"])
    assert {x["lang"] for x in items} == {"it", "es"} and all(x["real"] == "" for x in items)


def test_dialogue_ratio_ignores_diacritics_the_asr_adds():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hybrid.lab.demo_dialogue_check import ratio
    assert ratio("bàwó ṣé o ní àga", "Bawo, ṣe o ni aga") == 1.0
    assert ratio("habari", "kwaheri") < 0.7


def test_pron_eval_phones_alignment_and_per():
    import pron_eval as PE
    inv = {"t͡ʃ".replace("͡", ""), "tʃ", "ɛ", "e", "a", "o", "ɔ", "k", "s", "p", "ː"}
    assert PE.phones("pˈɛska", inv) == ["p", "ɛ", "s", "k", "a"]
    assert PE.phones("t͡ʃa o", inv) == ["tʃ", "a", "o"]
    ops = PE.align_ops(["p", "ɛ", "s", "k", "a"], ["p", "e", "s", "a"])
    assert [o[0] for o in ops] == ["=", "S", "=", "D", "="] and ops[1][1:] == ("ɛ", "e")
    assert PE.per(ops) == 0.4


def test_stress_eval_expected_vowel_and_heard_vowel():
    import numpy as np
    import stress_eval as SE
    inv = {"n", "e", "m", "i", "k", "o", "p", "r", "d", "a", "t", "ʃ", "ɪ"}
    w = SE.word_targets("nemˈitʃɪ predˈominano", inv)
    assert w[0][2] == 1 and w[1][2] == 1                  # ne-MI-ci, pre-DO-minano: the second vowel
    assert len(w[1][1]) == 5
    spans = [(k * 2, k * 2 + 1) for k in range(len(w[0][0]))]
    energy = np.ones(20); energy[2:4] = 5.0                # the vowel of phone 1 (e) is loud
    assert SE.heard_stress(spans, w[0][1], energy, 0) == 0


def test_stress_eval_drops_language_marks_and_unknown_phones():
    import stress_eval as SE
    inv = {"h", "ɛ", "l", "o", "k", "a", "z", "e", "n"}
    w = SE.word_targets("(en)hɛlˈo(it) ˈka(za", inv)
    assert w[0][0] == ["h", "ɛ", "l", "o"] and w[0][2] == 1   # no "e n" from the "(en)" mark
    assert w[1][0] == ["k", "a", "z", "a"]                    # a stray "(" is not a phone
