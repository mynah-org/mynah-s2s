"""Phoneme-input Pocket TTS talker: frontend (training IPA form, G2P registry, espeak-ng selection), sampler bookkeeping,
server helpers and the --talker-mode wiring. Pure Python with fakes: no torch, phonemizer, espeak or weights."""

import argparse
import json
import queue
import random
import sys
from pathlib import Path

import pytest

from hybrid.server import build
from hybrid.tts.phonemes import batch as PB
from hybrid.tts.phonemes import frontend as PF
from hybrid.tts.phonemes import server as PS

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ frontend

def test_profiles_match_the_training_profiles():
    """The serving G2P map is the one the models were trained with (labs/phoneme_tts/profiles)."""
    for name in ("eu", "africa"):
        prof = json.loads((ROOT / "labs/phoneme_tts/profiles" / f"{name}.json").read_text())
        assert PF.PROFILES[name] == {k: v["g2p"] for k, v in prof["languages"].items()}


def test_parse_g2p_and_served():
    m = PF.parse_g2p("", "africa")
    assert m["sw"] == "espeak" and m["yo"] == "rules"
    m = PF.parse_g2p("yo=own-tables, xx=espeak", "africa")
    assert m["yo"] == "own-tables" and m["xx"] == "espeak"
    assert PF.parse_g2p("", "eu") == PF.PROFILES["eu"] and len(PF.PROFILES["eu"]) == 14
    with pytest.raises(ValueError):
        PF.parse_g2p("yo", "africa")
    with pytest.raises(ValueError):
        PF.parse_g2p("", "asia")
    assert PF.served("it, es", PF.PROFILES["eu"]) == ("it", "es")
    assert PF.served("", PF.PROFILES["africa"]) == tuple(PF.PROFILES["africa"])
    with pytest.raises(ValueError):
        PF.served("it,ja", PF.PROFILES["eu"])


def test_espeak_library_prefers_the_env_then_espeak_ng_never_old_espeak():
    assert PF.espeak_library({"PHONEMIZER_ESPEAK_LIBRARY": "/x/libespeak-ng.so.1"}, exists=lambda p: False) \
        == "/x/libespeak-ng.so.1"
    first = PF.ESPEAK_NG_CANDIDATES[1]
    assert PF.espeak_library({}, exists=lambda p: p == first) == first
    assert PF.espeak_library({}, exists=lambda p: False, find_library=lambda n: "libespeak-ng.so.1") \
        == "libespeak-ng.so.1"
    # only the old libespeak (1.48) on the machine: refuse to guess
    assert PF.espeak_library({}, exists=lambda p: False, find_library=lambda n: None) == ""
    assert all("espeak-ng" in p for p in PF.ESPEAK_NG_CANDIDATES)


def test_espeak_version_check():
    assert PF.check_espeak_version((1, 51, 0)) == ""
    w = PF.check_espeak_version((1, 52, 1))
    assert w.startswith("WARNING") and "1.52.1" in w and "1.51" in w
    assert PF.check_espeak_version(()).startswith("WARNING")
    with pytest.raises(RuntimeError):
        PF.check_espeak_version((1, 48, 3), require=True)


def test_setup_espeak_points_phonemizer_at_espeak_ng(monkeypatch, capsys):
    monkeypatch.setattr(PF, "ESPEAK_NG_CANDIDATES", ("/lib/libespeak-ng.so.1",))
    monkeypatch.setattr(PF.os.path, "exists", lambda p: p == "/lib/libespeak-ng.so.1")
    env, seen = {}, []
    r = PF.setup_espeak(environ=env, version_fn=lambda: (1, 51), set_library=seen.append)
    assert env["PHONEMIZER_ESPEAK_LIBRARY"] == "/lib/libespeak-ng.so.1" and seen == ["/lib/libespeak-ng.so.1"]
    assert r == {"library": "/lib/libespeak-ng.so.1", "version": "1.51", "warning": ""}
    r = PF.setup_espeak(environ={}, version_fn=lambda: (1, 52, 0), set_library=seen.append)
    assert r["warning"] and "WARNING" in capsys.readouterr().err
    with pytest.raises(RuntimeError):
        PF.setup_espeak(require=True, environ={}, version_fn=lambda: (1, 48, 3), set_library=seen.append)


class FakeG2P:
    made = 0

    def __init__(self, lang, keep_stress=False):
        FakeG2P.made += 1
        self.lang = lang

    def phonemize(self, words):
        return ["" if w == "zzz" else f"{self.lang}:{w.lower()}" for w in words]


def test_frontend_words_cache_and_registry():
    FakeG2P.made = 0
    f = PF.PhonemeFrontend({"it": "fake", "sw": "fake"}, backends={"fake": FakeG2P})
    assert f.ipa("Ciao, mondo!", "it") == "it:ciao it:mondo"          # punctuation off both ends, one space
    assert f.ipa("«Buongiorno» zzz tutti.", "it") == "it:buongiorno it:tutti"   # unreadable word dropped
    assert f.ipa(" ... !", "it") == ""                                 # nothing to say
    f.ipa("habari", "sw")
    f.ipa("ancora", "it")
    assert FakeG2P.made == 2                                           # one backend per (language, G2P)
    with pytest.raises(ValueError):
        f.ipa("hello", "en")                                           # not served
    with pytest.raises(ValueError):
        PF.PhonemeFrontend({"it": "missing"}, backends={}).ipa("ciao", "it")
    PF.register_backend("own-test", FakeG2P)
    try:
        assert PF.PhonemeFrontend({"yo": "own-test"}).ipa("bawo ni", "yo") == "yo:bawo yo:ni"
    finally:
        PF.BACKENDS.pop("own-test")


def test_frontend_equals_the_training_conversion(monkeypatch):
    """The built-in backends go through ipa_words.backend + phonemize_words, so serving == ipa_words.to_ipa."""
    I = PF._ipa_words()
    calls = []

    def fake_backend(lang, g2p="espeak"):
        calls.append((lang, g2p))
        return ("be", lang, g2p)

    def fake_phonemize(be, words, keep_stress=False):
        return [I.clean("ˈ" + w.lower()) if w != "x" else "" for w in words]
    monkeypatch.setattr(I, "backend", fake_backend)
    monkeypatch.setattr(I, "phonemize_words", fake_phonemize)
    text = "Pizza e tsunami, x per tutti!"
    f = PF.PhonemeFrontend({"it": "espeak", "yo": "africa-g2p"})
    assert f.ipa(text, "it") == I.to_ipa(text, "it", g2p="espeak") == "pizza e t͡sunami per tutti"
    assert f.ipa(text, "yo") == I.to_ipa(text, "yo", g2p="africa-g2p")
    assert ("it", "espeak") in calls and ("yo", "africa-g2p") in calls


def test_core_modules_import_no_gpl_package_or_torch():
    """phonemizer (GPL-3.0) and torch load only inside the phoneme talker's own process."""
    import subprocess
    code = ("import sys; import hybrid.server.build, hybrid.tts.phonemes.frontend, "
            "hybrid.tts.phonemes.batch, hybrid.tts.phonemes.server; "
            "bad = [m for m in ('phonemizer', 'torch', 'africa_g2p') if m in sys.modules]; print(bad); "
            "sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ sampler helpers

def test_model_config_points_at_the_frozen_weights_and_ipa_tokenizer(tmp_path):
    base = {"weights_path": "hf://kyutai/pocket-tts/languages/english_2026-09_24l/model.safetensors",
            "weights_path_without_voice_cloning": "hf://x", "capitalize_first_letter": True,
            "flow_lm": {"lookup_table": {"dim": 1024, "n_bins": 4000, "tokenizer": "tokenizers",
                                         "tokenizer_path": "hf://english/tokenizer.json"}}, "mimi": {"dtype": "f"}}
    m = PB.model_config(base, "/m/model.safetensors", "/t/ipa_sp4000.json", 4000)
    assert m["weights_path"] == "/m/model.safetensors" and "weights_path_without_voice_cloning" not in m
    assert m["flow_lm"]["lookup_table"] == {"dim": 1024, "n_bins": 4000, "tokenizer": "tokenizers",
                                            "tokenizer_path": "/t/ipa_sp4000.json"}
    assert m["capitalize_first_letter"] is False
    assert base["flow_lm"]["lookup_table"]["tokenizer_path"] == "hf://english/tokenizer.json"   # not modified
    assert PB.model_config(base, "w", "/t/sp.model", 2000)["flow_lm"]["lookup_table"]["tokenizer"] == "sentencepiece"


def test_tokenizer_and_bins_lookup(tmp_path):
    smoke = {"model_overrides": {"flow_lm.lookup_table.tokenizer_path": "/r/ipa_sp4000.json",
                                 "flow_lm.lookup_table.n_bins": 4000}}
    assert PB.find_tokenizer(tmp_path, smoke) == "/r/ipa_sp4000.json"
    assert PB.find_tokenizer(tmp_path, smoke, "/explicit.json") == "/explicit.json"
    (tmp_path / "ipa_sp4000.json").write_text("{}")
    assert PB.find_tokenizer(tmp_path, smoke) == str(tmp_path / "ipa_sp4000.json")
    with pytest.raises(FileNotFoundError):
        PB.find_tokenizer(tmp_path / "none", None)
    assert PB.n_bins_of(smoke) == 4000 and PB.n_bins_of(None) == 4000 and PB.n_bins_of(smoke, 512) == 512
    (tmp_path / "manifest.json").write_text(json.dumps({"languages": ["it", "es"]}))
    assert PB.manifest_languages(tmp_path) == ["it", "es"] and PB.manifest_languages(tmp_path / "x") == []


def test_right_align():
    assert PB.right_align([5, 3, 1]) == (5, [0, 2, 4])


def _reference_ends(fired, countdown, max_frames):
    """TrainableTTS.generate's tensor logic, row by row in plain Python."""
    B = len(fired[0]) if fired else 0
    cd, ends = [-1] * B, [max_frames] * B
    for t in range(max_frames):
        for b in range(B):
            f = fired[t][b] and cd[b] < 0
            if f:
                cd[b] = countdown
            if cd[b] > 0:
                cd[b] -= 1
            if cd[b] == 0:
                ends[b] = min(ends[b], t)
        if all(c == 0 for c in cd):
            break
    return ends


@pytest.mark.parametrize("countdown", [0, 1, 2, 4])
def test_row_ends_match_the_training_sampler(countdown):
    rnd = random.Random(countdown)
    for _ in range(200):
        B, T = rnd.randint(1, 5), rnd.randint(1, 30)
        fired = [[rnd.random() < 0.15 for _ in range(B)] for _ in range(T)]
        r = PB.RowEnds(B, countdown, T)
        kept = [0] * B
        for t in range(T):
            if r.done():
                break
            for b in r.step(t, fired[t]):
                kept[b] += 1
        assert r.done()
        ref = _reference_ends(fired, countdown, T)
        assert r.end == ref and kept == ref          # frames kept = the training sampler's ends


def test_row_ends_stop_on_cancel():
    r = PB.RowEnds(2, 1, 50)
    r.step(0, [False, False])
    r.stop(1, 1)
    assert r.step(1, [False, False]) == [0] and r.end[1] == 1 and r.stopped == [False, True]


def test_collect_batch():
    q = queue.Queue()
    for x in ({"op": "say", "n": 2}, {"op": "say", "n": 3}, {"op": "cancel"}, {"op": "say", "n": 4}):
        q.put(x)
    t = [0.0]

    def clock():
        return t[0]

    def get(timeout):
        return q.get_nowait()
    batch, back = PB.collect_batch({"op": "say", "n": 1}, get, 8, 1.0, clock)
    assert [x["n"] for x in batch] == [1, 2, 3] and back == {"op": "cancel"}
    batch, back = PB.collect_batch({"op": "say", "n": 1}, get, 1, 1.0, clock)
    assert len(batch) == 1 and back is None
    batch, back = PB.collect_batch({"op": "say"}, get, 8, 1.0, clock)           # the queue runs empty
    assert len(batch) == 2 and back is None


# ------------------------------------------------------------------------------------------------ server helpers

def test_voices():
    vs = PS.parse_voices(["it=/v/it.wav", "default=/v/d.wav"])
    assert vs == {"it": "/v/it.wav", "default": "/v/d.wav"}
    with pytest.raises(ValueError):
        PS.parse_voices(["/v/it.wav"])
    ex = {"/s/own.wav"}.__contains__
    assert PS.resolve_voice("/s/own.wav", "it", vs, exists=ex) == "/s/own.wav"
    assert PS.resolve_voice("native:giovanni", "it", vs, exists=ex) == "/v/it.wav"
    assert PS.resolve_voice("/s/missing.wav", "es", vs, exists=ex) == "/v/d.wav"
    with pytest.raises(ValueError):
        PS.resolve_voice("", "es", {"it": "/v/it.wav"}, exists=ex)


# ------------------------------------------------------------------------------------------------ wiring

def _parse(monkeypatch, *argv, env=None):
    for k in ("HYBRID_TALKER_MODE", "HYBRID_PHONEME_EU_MODEL", "HYBRID_PHONEME_AFRICA_MODEL", "HYBRID_PHONEME_PYTHON", "HYBRID_VOICE",
              "HYBRID_PHONEME_LANGS", "HYBRID_PHONEME_G2P"):
        monkeypatch.delenv(k, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    ap = argparse.ArgumentParser()
    build.add_args(ap)
    return ap.parse_args(list(argv))


def test_defaults_are_unchanged(monkeypatch):
    a = _parse(monkeypatch)
    assert a.talker_mode == "auto" and build.talker_mode(a) == "delta" and build.talker_languages(a) is None
    assert "Pocket TTS (English base" in build.stack(a)["talker"]
    f = _parse(monkeypatch, "--talker", "africa")
    assert build.talker_mode(f) == "africatts" and "AfricaTTS" in build.stack(f)["talker"]
    assert build.talker_languages(f) == ("sw", "sn", "lg", "zu", "xh", "ha", "ig", "yo", "rw", "am")


def test_talker_mode_checks_the_profile_and_runtime(monkeypatch):
    with pytest.raises(SystemExit):
        build.talker_mode(_parse(monkeypatch, "--talker-mode", "phonemes-africa"))
    with pytest.raises(SystemExit):
        build.talker_mode(_parse(monkeypatch, "--talker", "africa", "--talker-mode", "phonemes-eu"))
    # the phoneme talker runs in the single runtime (the default) too: the model in the engine's process
    assert build.talker_mode(_parse(monkeypatch, "--talker-mode", "phonemes-eu"), check_runtime=True) == "phonemes-eu"
    a = _parse(monkeypatch, "--talker-mode", "phonemes-eu", "--runtime", "procs")
    assert build.talker_mode(a, check_runtime=True) == "phonemes-eu"
    assert build.talker_mode(_parse(monkeypatch, env={"HYBRID_TALKER_MODE": "phonemes-eu"})) == "phonemes-eu"


def test_phoneme_argv_eu(monkeypatch):
    a = _parse(monkeypatch, "--talker-mode", "phonemes-eu", "--runtime", "procs", "--voice", "anna=/v/anna.wav",
               "--voice", "caller=/v/caller.wav", "--phoneme-langs", "it,es", "--phoneme-cfg", "1.0",
               env={"HYBRID_PHONEME_PYTHON": "/py/bin/python", "HYBRID_PHONEME_EU_MODEL": "/m/eu14-s7-12000"})
    argv = build.phoneme_argv(a, "phonemes-eu")
    assert argv[0] == "/py/bin/python" and argv[1].endswith("hybrid/tts/phonemes/server.py")
    s = " ".join(argv)
    assert "--model /m/eu14-s7-12000" in s and "--profile eu" in s and "--langs it,es" in s and "--cfg 1.0" in s
    assert "--voice default=/v/anna.wav" in s and "caller" not in s
    assert build.talker_languages(a) == ("it", "es")
    assert build.stack(a)["talker"].startswith("Phoneme Pocket TTS")
    label = build.stack(a, {"model": "eu14-s7-12000", "espeak": {"version": "1.52", "warning": "W"}})["talker"]
    assert "eu14-s7-12000" in label and "espeak-ng 1.52" in label and "not the training version" in label


def test_phoneme_argv_africa_and_missing_paths(monkeypatch):
    a = _parse(monkeypatch, "--talker", "africa", "--talker-mode", "phonemes-africa", "--runtime", "procs",
               "--phoneme-voice", "sw=/v/sw.wav", "--phoneme-model", "/m/africa-a6-11000",
               "--phoneme-python", "/py", "--phoneme-espeak-any")
    s = " ".join(build.phoneme_argv(a, "phonemes-africa"))
    assert "--profile africa" in s and "--voice sw=/v/sw.wav" in s and "--espeak-any" in s
    assert build.talker_languages(a) == ("sw", "am", "zu", "yo", "ha", "lg", "rw")
    b = _parse(monkeypatch, "--talker", "africa", "--talker-mode", "phonemes-africa", "--phoneme-python", "/py")
    with pytest.raises(SystemExit, match="pocket-tts-phonemes-africa"):
        build.phoneme_argv(b, "phonemes-africa")
    c = _parse(monkeypatch, "--talker-mode", "phonemes-eu", "--phoneme-model", "/m")
    with pytest.raises(SystemExit, match="phoneme-python"):
        build.phoneme_argv(c, "phonemes-eu")
    d = _parse(monkeypatch, "--talker", "africa", "--talker-mode", "phonemes-africa", "--phoneme-langs", "sw,xx")
    with pytest.raises(ValueError):
        build.talker_languages(d)


def test_setup_african_phonemes_adds_the_repo_and_the_env_paths():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import setup_african as S
    assert S.PHONEMES not in [r for r, *_ in S.plan("1b", "int4")]
    assert [r for r, *_ in S.plan("1b", "int4", True)][-1] == S.PHONEMES
    assert S.ENGLISH_TABLE[0] in [r for r, *_ in S.plan("1b", "int4")]
    paths = {S.EARS: "/e", S.OMNI: "/o", S.LLM: "/l", S.TTS: "/t", S.PHONEMES: "/p", S.ENGLISH_TABLE[0]: "/en"}
    env = S.env_lines(paths, "1b", "int4", "/v/bin/python", "/h", "sw")
    assert env["HYBRID_ENGLISH_LEXICON"] == "/en/lexicon/en.tsv"
    assert env["HYBRID_PHONEME_AFRICA_MODEL"] == "/p" and "HYBRID_PHONEME_PYTHON" not in env   # in the engine
    del paths[S.PHONEMES]
    assert "HYBRID_PHONEME_AFRICA_MODEL" not in S.env_lines(paths, "1b", "int4", "/v/bin/python", "/h", "sw")


def test_phoneme_argv_africa_agent_voices_from_the_setup(monkeypatch, tmp_path):
    for f in ("swh.wav", "zul.wav", "kin.wav"):
        (tmp_path / f).write_bytes(b"")
    a = _parse(monkeypatch, "--talker", "africa", "--talker-mode", "phonemes-africa", "--runtime", "procs",
               "--voice", f"caller={tmp_path / 'kin.wav'}", "--phoneme-model", "/m", "--phoneme-python", "/py",
               "--phoneme-voice", "zu=/v/zu.wav", env={"HYBRID_AGENT_VOICES": str(tmp_path)})
    s = " ".join(build.phoneme_argv(a, "phonemes-africa"))
    assert f"--voice sw={tmp_path / 'swh.wav'}" in s and f"--voice rw={tmp_path / 'kin.wav'}" in s
    assert "--voice zu=/v/zu.wav" in s and "zul.wav" not in s            # an explicit voice wins
    assert f"--voice default={tmp_path / 'kin.wav'}" in s                  # no session without a voice


def test_slot_ends_each_slot_counts_from_its_own_start():
    e = PB.SlotEnds(3, countdown=1, max_frames=4)
    e.start(0, 0)
    assert e.step(0, [False, False, False]) == [0]
    e.start(1, 1)                                         # joins one step later
    assert e.step(1, [False, False, False]) == [0, 1]
    assert e.step(2, [True, False, False]) == [1]         # slot 0's EOS: it ends with 2 frames
    assert e.end[0] == 2 and e.running(1)
    assert e.step(3, [False, False, False]) == [1]
    assert e.step(4, [False, False, False]) == [1] and e.end[1] == 4   # its 4th frame, the last: max_frames from ITS start
    e.release(0)
    assert e.free() == [0, 2]
    e.start(2, 5); e.stop(2, 7)
    assert e.end[2] == 2 and e.stopped[2]


def test_rebase_never_cuts_a_live_row_and_drops_keys_out_of_context():
    assert PB.rebase_amount(700, [300, 450]) == 300        # FlowLM (no window): down to the oldest live row
    assert PB.rebase_amount(700, []) == 700                # nothing live: everything can go
    assert PB.rebase_amount(700, [100], context=250) == 449   # a windowed cache: keys out of the window go too
    assert PB.rebase_amount(700, [600], context=250) == 600
    assert PB.rebase_amount(5, [10]) == 5


def test_admit_plan_does_not_reserve_the_joiners_future():
    # the load-test failure: 16 live rows, the shared position near the end, a 124-token prefix
    assert PB.admit_plan(600, 124, 375, 640, [310, 420, 590]) == (310, 0)   # rebased now, down to the oldest row
    assert PB.admit_plan(250, 124, 375, 640, [10]) == (0, 0)                 # room left: nothing moves
    assert PB.admit_plan(600, 124, 375, 640, []) == (476, 0)                 # nothing live: rebase to the prefix
    assert PB.admit_plan(600, 124, 375, 640, [560]) == (476, 0)              # never below the prefix
    assert PB.admit_plan(80, 124, 375, 640, [40]) == (0, 44)                 # short of the prefix: move right


def test_admit_plan_rejects_only_a_row_that_cannot_fit_alone():
    with pytest.raises(ValueError):
        PB.admit_plan(256, 300, 375, 640, [])
    assert PB.admit_plan(256, 263, 375, 640, []) == (0, 7)                    # 263 + 375 + 2 = 640: just fits


def test_admit_plan_with_step_rebases_never_overflows():
    """Simulate the shared position under random joins / ends (the model's own bookkeeping, pure): every row
    gets its frames without the step ever finding the cache full."""
    rng = random.Random(3)
    cap, mf, slots = 640, 375, 16
    P, rows = 256, {}                                   # slot -> [pad, frames left]
    for t in range(20000):
        free = [b for b in range(slots) if b not in rows]
        if free and rng.random() < 0.3:
            w = rng.randint(20, 160)
            ls, rs = PB.admit_plan(P, w, mf, cap, [r[0] for r in rows.values()])
            P -= ls
            for r in rows.values():
                r[0] = max(0, r[0] - ls) + rs
            P += rs
            assert P >= w
            rows[free[0]] = [P - w, rng.randint(1, mf)]
        if rows:
            if P + 2 >= cap:                            # the step's rebase
                s = PB.rebase_amount(P, [r[0] for r in rows.values()])
                P -= s
                for r in rows.values():
                    r[0] -= s
            assert P + 2 < cap
            assert all(0 <= r[0] <= P for r in rows.values())
            P += 1
            for b in list(rows):
                rows[b][1] -= 1
                if rows[b][1] == 0:
                    del rows[b]


def test_inproc_g2p_plan_needs_a_table_for_espeak_languages():
    from hybrid.tts.phonemes.inproc_build import g2p_plan
    plan, missing = g2p_plan({"it": "espeak", "sw": "rules", "yo": "africa-g2p", "de": "espeak"}, {"it", "sw"})
    assert plan == {"it": ("lexicon", "spell"), "sw": ("lexicon", "rules"), "yo": ("africa-g2p", None)}
    assert missing == ["de"]


def test_profile_keeps_the_single_runtime_for_the_phoneme_talker():
    from hybrid import profiles
    a = argparse.Namespace(profile="hybrid-african", talker="swap", llm_choice="qwen4b", runtime="single",
                           talker_mode="phonemes-africa")
    profiles.apply(a)
    assert (a.talker, a.llm_choice, a.runtime) == ("africa", "afrique", "single")
    a = argparse.Namespace(profile="hybrid-african", talker="swap", llm_choice="qwen4b", runtime="single",
                           talker_mode="auto")
    profiles.apply(a)
    assert a.runtime == "single"                                 # AfricaTTS too: its model on the continuous sampler


def test_africa_front_reads_through_africatts_g2p():
    from hybrid.tts.africatts.inproc import AfricaFront
    seen = []
    f = AfricaFront(lambda text, code, codeswitch=True: seen.append((text, code, codeswitch)) or "ipa", codeswitch=False)
    assert f.backend("sw") is f and f.ipa("Habari", "sw") == "ipa" and f.ipa("  ", "sw") == ""
    assert seen == [("Habari", "swh", False)]


def test_inproc_g2p_plan_falls_back_to_our_rules_for_espeak_languages():
    from hybrid.tts.phonemes.inproc_build import g2p_plan
    plan, _ = g2p_plan({"sw": "espeak", "am": "espeak", "zu": "rules"}, {"sw", "am", "zu"}, {"sw", "zu"})
    assert plan == {"sw": ("lexicon", "rules"), "am": ("lexicon", "spell"), "zu": ("lexicon", "rules")}


def test_phoneme_voices_take_the_setups_native_voice_per_language(monkeypatch):
    a = _parse(monkeypatch, "--talker-mode", "phonemes-eu", "--voice", "anna=/v/anna.wav",
               "--phoneme-voice", "it=/v/mine.wav",
               env={"HYBRID_PHONEME_VOICES": "it=/d/it.wav,de=/d/de.wav", "HYBRID_PHONEME_EU_MODEL": "/m"})
    pv = build.phoneme_voices(a, "phonemes-eu")
    assert "it=/v/mine.wav" in pv and "it=/d/it.wav" not in pv            # an explicit voice wins
    assert "de=/d/de.wav" in pv and "default=/v/anna.wav" in pv


def test_multi_setup_downloads_the_phoneme_voices():
    import sys as _s
    from pathlib import Path as _P
    _s.path.insert(0, str(_P(__file__).resolve().parents[1] / "scripts"))
    import setup_multi as SM
    steps = SM.plan(["it"], "qwen4b", "alba-mackenna/casual.wav", phonemes=True)
    voices = [p for r, p, _ in steps if r == SM.VOICES][0]
    assert set(SM.PHONEME_VOICES.values()) <= set(voices) and voices[0] == "alba-mackenna/casual.wav"


def test_slot_limits_follow_the_text_and_an_early_eos_waits():
    assert PB.frame_limit(30, 375) == 150 and PB.frame_limit(3000, 375) == 375 and PB.frame_limit(0, 375) == 25
    e = PB.SlotEnds(2, countdown=1, max_frames=375)
    e.start(0, 0, limit=4, min_eos=2)
    assert e.step(0, [True, False]) == [0]                 # an EOS at frame 0 is too early: the row goes on
    assert e.step(1, [False, False]) == [0]
    assert e.step(2, [True, False]) == [] and e.end[0] == 2   # from frame 2 the EOS counts (countdown 1: ends now)
    e.start(1, 0, limit=3)
    for t in range(3):
        e.step(t, [False, False])
    assert e.end[1] == 3                                    # its own limit, not max_frames


def test_africatts_english_words_come_from_our_table():
    from hybrid.tts.africatts.inproc import TableEnglish
    b = TableEnglish({"hello": "həlˈoʊ", "world": "wˈɜːld", "M": "ˈɛm", "H": "ˈeɪt͡ʃ"})
    assert b.phonemize(["Hello, world!", "MH", "zq"]) == ["həlˈoʊ wˈɜːld", "ˈɛmˈeɪt͡ʃ", ""]
