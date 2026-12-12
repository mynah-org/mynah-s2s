"""Build the in-process phoneme talker from the server's flags (--phoneme-*), for hybrid/runtime.py.

The G2P is the model's word tables (``<model>/lexicon/<lang>.tsv``, or --phoneme-lexicon DIR): a language served
through espeak-ng needs its table, since nothing GPL is imported into the engine's process; the rule tables
(ours, MIT) of the model's own version (manifest.json "g2p_tables", default v1 = the released models' tables)
stay usable as the fallback for words a table lacks."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def g2p_plan(g2p: dict, tables: set, rule_langs: set = frozenset()) -> tuple:
    """{lang: g2p name}, languages with a table -> ({lang: (backend, fallback)}, [missing]) (pure). A table wins; a
    language without one keeps its own G2P unless it is espeak (not allowed in this process). The fallback for the
    words a table lacks: the language's own G2P, or for an espeak language our rule table when there is one."""
    plan, missing = {}, []
    for lang, name in g2p.items():
        if lang in tables:
            fb = ("rules" if lang in rule_langs else "spell") if name == "espeak" else name
            plan[lang] = ("lexicon", fb)
        elif name == "espeak":
            missing.append(lang)
        else:
            plan[lang] = (name, None)
    return plan, missing


def lexicon_dir(a, model: str) -> str:
    return getattr(a, "phoneme_lexicon", "") or os.environ.get("HYBRID_PHONEME_LEXICON", "") or str(Path(model) / "lexicon")


def start_phoneme_talker(a, sched, mode: str):  # pragma: no cover - torch / weights
    from hybrid.server.build import PHONEME_ENV, phoneme_languages, phoneme_voices
    from hybrid.tts.phonemes import frontend as PF
    from hybrid.tts.phonemes.batch import DEFAULTS, PhonemeBatchTTS
    from hybrid.tts.phonemes.inproc import InProcPhonemeTalker
    from hybrid.tts.phonemes.server import (check_manifest, declared_languages, manifest_g2p_tables, manifest_keep_stress, parse_voices,
                                            resolve_voice)
    model = a.phoneme_model or os.environ.get(PHONEME_ENV[mode], "")
    if not model:
        raise SystemExit(f"--talker-mode {mode} needs --phoneme-model DIR or {PHONEME_ENV[mode]}")
    profile = "africa" if mode == "phonemes-africa" else "eu"
    langs = phoneme_languages(a, mode)
    g2p = {c: PF.parse_g2p(a.phoneme_g2p, profile)[c] for c in langs}
    root = Path(lexicon_dir(a, model))
    tables = {p.stem for p in root.glob("*.tsv")} if root.is_dir() else set()
    g2p_tables = manifest_g2p_tables(model)            # the tables the model was trained on (v1 when undeclared)
    rule_dir = PF.rule_tables_dir(g2p_tables)
    plan, missing = g2p_plan(g2p, tables, {p.stem for p in rule_dir.glob("*.csv")} if rule_dir.is_dir() else set())
    if missing:
        raise SystemExit(f"phoneme talker in the single runtime: no word table for {missing} under {root} "
                         "(espeak-ng is not loaded into the engine; run the model setup again, or --runtime procs)")
    backends, front_g2p = dict(PF.backends_for(g2p_tables)), {}
    for lang, (name, fb) in plan.items():
        if name == "lexicon":
            key = f"lexicon+{fb}" if fb else "lexicon"
            backends.setdefault(key, PF.lexicon_factory(root, fb, g2p_tables))
            front_g2p[lang] = key
        else:
            front_g2p[lang] = name
    manifest_stress = manifest_keep_stress(model)          # read first: a broken manifest is an error also when the flag is given
    keep_stress = bool(getattr(a, "phoneme_keep_stress", False)) or manifest_stress
    front = PF.PhonemeFrontend(front_g2p, backends=backends, keep_stress=keep_stress, g2p_tables=g2p_tables)
    for c in langs:
        front.backend(c)                                  # every table read now: a broken one fails at start
    emit_frames = max(1, int(round(a.phoneme_emit_ms / 1000 * 12.5)))
    tts = PhonemeBatchTTS.load(model, device=a.phoneme_device, tokenizer=a.phoneme_tokenizer, temp=a.phoneme_temperature,
                               cfg=a.phoneme_cfg, eos_threshold=a.phoneme_eos_threshold,
                               eos_countdown=DEFAULTS["eos_countdown"], max_frames=DEFAULTS["max_frames"],
                               voice_sec=DEFAULTS["voice_sec"], emit_frames=emit_frames)
    check_manifest(langs, declared_languages(getattr(tts, "info", {})))   # an untrained language fails the start
    voices = parse_voices(phoneme_voices(a, mode))
    t = InProcPhonemeTalker(sched, tts, front, langs, voices, resolve_voice, slots=a.phoneme_batch_size,
                            capacity=getattr(a, "phoneme_kv_capacity", 768), graphs=getattr(a, "phoneme_graphs", "on") == "on",
                            precision=getattr(a, "phoneme_precision", "w4"),
                            ahead_s=float(getattr(a, "phoneme_ahead_s", 1.5)))
    for c in langs:                                       # each language's default voice, encoded once now
        try:
            t.preload(c)
        except Exception as e:  # noqa: BLE001
            print(f"phoneme talker: no default voice for {c}: {e}", file=sys.stderr, flush=True)
    t.ready.update({"model": str(model), "g2p": {k: v[0] + (f"+{v[1]}" if v[1] else "") for k, v in plan.items()},
                    "lexicon": str(root), "g2p_tables": g2p_tables, "keep_stress": keep_stress, **getattr(tts, "info", {})})
    return t
