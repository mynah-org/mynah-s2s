#!/usr/bin/env python3
"""The recipe of a single multilingual phoneme-input Pocket TTS, in stages: each stage adds languages and resumes
from a checkpoint of an earlier stage (or the English base), so a model grows a language group at a time and any
stage can be redone from where it started.

    python labs/phoneme_tts/recipe.py plan --profile labs/phoneme_tts/profiles/eu.json --work DIR
    python labs/phoneme_tts/recipe.py run  --profile labs/phoneme_tts/profiles/eu.json --work DIR --stage s2 \
        --trainer-repo AFRICA_TTS_REPO --base-weights english_2026-09_24l/model.safetensors [--dry-run]

A profile (JSON) names the languages (data source, hours, per-speaker cap, forced aligner, G2P backend, a native
voice prompt for the evaluation), the trainer settings and the stages:

    {"name": "eu", "trainer": {"batch": 32, "every": 500, "tokenizer": "recipes/africa/tokenizer/ipa_sp4000.json"},
     "languages": {"it": {"source": "mls", "mls": "italian", "hours": 20, "per_speaker_min": 15,
                          "aligner": "jonatasgrosman/wav2vec2-large-xlsr-53-italian", "g2p": "espeak"}, ...},
     "stages": [{"name": "s1", "add": ["it"], "to_step": 2000, "from": "base"},
                {"name": "s2", "add": ["es"], "to_step": 4000, "from": "s1@2000"}, ...]}

A stage trains on every language added so far (its own and the earlier stages'), so the earlier languages are kept.
"from" is "base" (the English model, a fresh IPA text table), "<stage>@<step>" of this profile, or "<path to a
checkpoint_*.pt>" (another profile's stage: e.g. the African profile from the European model). Steps per stage:
for each language: prepare (mls | fleurs) -> align (our omni_align.py with Omni CTC, or a wav2vec2 CTC model of the
language through the trainer's align_data.py) -> ipa (ipa_words.py),
then config (smoke_config.py) -> train (the trainer, resuming from the copied checkpoint) -> samples in native voices
(say_voice.py) and Omni WER (eval_samples.py); fleurs_eval.py measures a chosen checkpoint on varied text.

The trainer is the africa-tts repository (MIT; git clone it next to this repo); its IPA tokenizer and the English
24-layer Pocket checkpoint (kyutai/pocket-tts) are inputs. Data must allow the use you intend (MLS / FLEURS: CC-BY-4.0).
`plan` is pure Python (no models); `run` needs a GPU machine with the trainer's environment.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_profile(path) -> dict:
    p = json.loads(Path(path).read_text())
    names = [s["name"] for s in p["stages"]]
    if len(set(names)) != len(names):
        raise ValueError("stage names must be unique")
    for s in p["stages"]:
        for lang in s["add"]:
            if lang not in p["languages"]:
                raise ValueError(f"stage {s['name']} adds {lang}, which the profile does not describe")
    return p


def languages_until(profile: dict, stage: str) -> list:
    """Every language a stage trains on: its own and the earlier stages' (pure)."""
    out = []
    for s in profile["stages"]:
        out += [x for x in s["add"] if x not in out]
        if s["name"] == stage:
            return out
    raise KeyError(stage)


def checkpoint_of(source: str, work: Path) -> Path | None:
    """The checkpoint a stage resumes from: None for "base"; <work>/<stage>/run/checkpoint_<step>.pt for
    "<stage>@<step>"; another profile's stage, "<profile>:<stage>@<step>", lives in the sibling work dir
    <work>/../<profile>; anything else is a checkpoint path as given (pure)."""
    if source == "base":
        return None
    if "@" in source and not source.endswith(".pt"):
        where, step = source.split("@", 1)
        root, st = (work.parent / where.split(":", 1)[0], where.split(":", 1)[1]) if ":" in where else (work, where)
        return root / st / "run" / f"checkpoint_{int(step):08d}.pt"
    return Path(source)


def plan(profile: dict, work: Path, stage: str, trainer_repo: str = "TRAINER", base_weights: str = "BASE",
         python: str = "python", resume: str = "", omni: str = "OMNI", omni_tokenizer: str = "OMNI_SPM") -> list:
    """The commands of one stage, in order: [(what, argv)] (pure). Data steps are skipped at run time when their
    output exists, so a stage can be run again after a failure."""
    st = next(s for s in profile["stages"] if s["name"] == stage)
    t = profile.get("trainer", {})
    langs = languages_until(profile, stage)
    sdir = work / stage
    cmds = []
    tab = tables_args(profile)
    for lang in st["add"]:
        cmds += data_cmds(lang, {**profile["languages"][lang], **tables_of(profile)}, work / "data" / lang, python,
                          omni, omni_tokenizer)
    for lang, spec in (st.get("extra") or {}).items():          # a second data source for a language already in
        base = {**profile["languages"][lang], **tables_of(profile)}
        cmds += data_cmds(lang, {**base, **spec}, work / "data" / f"{lang}.{spec['source']}", python, omni,
                          omni_tokenizer)
    weights = {**{k: v for s in profile["stages"][:stage_index(profile, stage) + 1] for k, v in
                  (s.get("weights") or {}).items()}}
    dirs = [(work / "data" / x, x) for x in langs] + [(work / "data" / f"{x}.{sp['source']}", x)
                                                      for x, sp in extras_until(profile, stage)]
    # word stress kept in the IPA (espeak-ng's ˈ ˌ; the tokenizer reads them through its byte fallback) from the
    # first stage that sets "keep_stress" on: every language's IPA again, from its aligned words
    stress = any(s.get("keep_stress") for s in profile["stages"][:stage_index(profile, stage) + 1])
    name = "_ipa_stress" if stress else "_ipa"
    if stress:
        for d, x in dirs:
            for split in ("train", "valid"):
                cmds.append((f"ipa {x} {split} stress", [python, str(HERE / "ipa_words.py"),
                                                          str(d / f"{split}_aligned.jsonl"), str(d / f"{split}{name}.jsonl"),
                                                          "--lang", x, "--g2p", profile["languages"][x].get("g2p", "espeak"),
                                                          "--keep-stress"] + tab))
    cmds.append(("mix", ["mix", str(sdir), f"--name={name}"] + [f"{d}={weights.get(x, 1.0)}" for d, x in dirs]))
    cmds.append(("config", [python, str(HERE / "smoke_config.py"), "--repo", trainer_repo, "--weights", base_weights,
                            "--train", str(sdir / "train_ipa.jsonl"), "--valid", str(sdir / "valid_ipa.jsonl"),
                            "--tokenizer", str(Path(trainer_repo) / t.get("tokenizer", "recipes/africa/tokenizer/ipa_sp4000.json")),
                            "--n-bins", str(t.get("n_bins", 4000)), "--lang", ",".join(x for x in langs if x in sample_langs()),
                            "--g2p", profile["languages"][(st["add"] or langs)[0]].get("g2p", "espeak"),
                            "--out-dir", str(sdir), "--steps", str(st["to_step"]), "--batch", str(t.get("batch", 32)),
                            "--every", str(t.get("every", 500))] + (["--lr", str(st["lr"])] if "lr" in st else []) + tab
                           + (["--keep-stress"] if stress else [])))
    src = resume or st.get("from", "base")
    ck = checkpoint_of(src, work)
    if ck is not None:
        cmds.append(("resume from " + src, ["copy", str(ck), str(sdir / "run" / ck.name)]))
    cmds.append(("train", [python, "-m", "training.train", str(sdir / "smoke.yaml")]))
    return cmds


def data_cmds(lang: str, L: dict, d: Path, python: str, omni: str, omni_tokenizer: str) -> list:
    """prepare -> align -> ipa for one language's data source into directory d (pure)."""
    cmds = []
    if L["source"] == "mls":
        cmds.append(("prepare " + lang, [python, str(HERE / "prepare_mls.py"), "--lang", L["mls"], "--out", str(d),
                                         "--hours", str(L.get("hours", 20)), "--per-speaker-min",
                                         str(L.get("per_speaker_min", 15)), "--valid", "100"]))
    elif L["source"] == "fleurs":
        cmds.append(("prepare " + lang, [python, str(HERE / "prepare_fleurs.py"), "--lang", lang, "--out", str(d),
                                         "--hours", str(L.get("hours", 10)), "--valid", "100"]))
    elif L["source"] == "cv":                  # Common Voice 17 (CC0), --lang is its locale (default: ours)
        cmds.append(("prepare " + lang, [python, str(HERE / "prepare_cv.py"), "--lang", L.get("cv", lang), "--out",
                                         str(d), "--hours", str(L.get("hours", 20)), "--per-speaker-min",
                                         str(L.get("per_speaker_min", 15)), "--valid", "100"]))
    else:
        raise ValueError(f"{lang}: unknown source {L['source']}")
    for split in ("train", "valid"):
        src, dst = str(d / f"{split}.jsonl"), str(d / f"{split}_aligned.jsonl")
        if L["aligner"] == "omni":            # ours: Omni CTC forced alignment, any language (omni_align.py)
            argv = [python, str(HERE / "omni_align.py"), src, dst, "--omni", omni, "--tokenizer", omni_tokenizer]
        else:                                  # a wav2vec2 CTC model of the language (the trainer's align_data)
            argv = [python, "-m", "training.scripts.align_data", src, dst, "--model", L["aligner"], "--device", "cuda"]
        cmds.append((f"align {lang} {split}", argv))
        cmds.append((f"ipa {lang} {split}", [python, str(HERE / "ipa_words.py"), dst, str(d / f"{split}_ipa.jsonl"),
                                             "--lang", lang, "--g2p", L.get("g2p", "espeak")] + tables_args(L)))
    return cmds


def tables_of(spec: dict) -> dict:
    """{"g2p_tables": v} when a profile (or a language spec built from it) declares its rule-table version, else {}:
    a profile without it labels with v1, the released models' tables, and its commands stay as they were (pure)."""
    return {"g2p_tables": spec["g2p_tables"]} if spec.get("g2p_tables") else {}


def tables_args(spec: dict) -> list:
    """["--g2p-tables", v] for a spec that declares a rule-table version, else [] (pure)."""
    return ["--g2p-tables", spec["g2p_tables"]] if spec.get("g2p_tables") else []


def stage_index(profile: dict, stage: str) -> int:
    return [s["name"] for s in profile["stages"]].index(stage)


def extras_until(profile: dict, stage: str) -> list:
    """[(lang, extra source spec)] of a stage and the earlier ones (pure): extra data stay in later stages' mix."""
    out = []
    for s in profile["stages"][:stage_index(profile, stage) + 1]:
        out += list((s.get("extra") or {}).items())
    return out


def sample_langs() -> tuple:
    """The languages smoke_config.py has sample sentences for (add a language's sentences there)."""
    sys.path.insert(0, str(HERE))
    from smoke_config import SAMPLES
    return tuple(SAMPLES)


def weighted(lines: list, weight: float, rng) -> list:
    """A language's training lines repeated by its weight (2.0 = every line twice, 0.5 = half of them; pure but for
    the random draw of the fractional part)."""
    whole, frac = int(weight), weight - int(weight)
    return lines * whole + [x for x in lines if rng.random() < frac]


def mix(sdir: Path, data_dirs: list) -> None:  # pragma: no cover - files
    import random
    sdir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    name = "_ipa"
    if data_dirs and data_dirs[0].startswith("--name="):
        name, data_dirs = data_dirs[0].split("=", 1)[1], data_dirs[1:]
    for split in ("train", "valid"):
        lines = []
        for spec in data_dirs:
            d, _, w = spec.rpartition("=") if "=" in spec else (spec, "", "1")
            got = Path(d, f"{split}{name}.jsonl").read_text().splitlines(keepends=True)
            lines += weighted(got, float(w), rng) if split == "train" else got    # validation stays unweighted
        rng.shuffle(lines)
        (sdir / f"{split}_ipa.jsonl").write_text("".join(lines))
        print("MIXED", split, len(lines), flush=True)


def output_of(what: str, argv: list) -> str | None:
    """The file a data step writes, to skip it when it exists (pure): align -> *_aligned.jsonl, ipa -> *_ipa.jsonl,
    prepare -> <out>/train.jsonl; None for the other steps (they always run)."""
    kind = what.split()[0]
    if kind == "align":
        return next((a for a in argv if a.endswith("_aligned.jsonl")), None)
    if kind == "ipa":
        return next((a for a in argv if a.endswith(("_ipa.jsonl", "_ipa_stress.jsonl"))), None)
    if kind == "prepare":
        return str(Path(argv[argv.index("--out") + 1]) / "train.jsonl")
    return None


def missing_paths(cmds: list, omni: str, omni_tokenizer: str, base_weights: str) -> list:
    """What a stage would need but was not given (pure): the Omni model and tokenizer for "aligner": "omni"
    languages, the base weights for the config step. Checked before anything runs."""
    out = []
    if any("omni_align.py" in " ".join(c[1]) for c in cmds) and "OMNI" in (omni, omni_tokenizer):
        out.append("--omni and --omni-tokenizer (a language uses the Omni aligner)")
    if any(c[0] == "config" for c in cmds) and base_weights == "BASE":
        out.append("--base-weights")
    return out


def selected(cmds: list, only: str) -> list:
    """The commands whose kind (the first word: prepare, align, ipa, mix, config, resume, train) is in ``only``
    (comma list; empty = all), e.g. only=prepare to download the data without the GPU (pure)."""
    kinds = {x for x in only.split(",") if x}
    return [c for c in cmds if not kinds or c[0].split()[0] in kinds]


def run(cmds: list, trainer_repo: str, dry: bool) -> None:  # pragma: no cover - GPU machine
    import os
    import shutil
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([trainer_repo, str(HERE), str(HERE.parents[1])]))
    for what, argv in cmds:
        out = output_of(what, argv)
        if out and Path(out).exists():
            print("SKIP", what, "(done:", out, ")", flush=True)
            continue
        print("STEP", what, "|", " ".join(shlex.quote(a) for a in argv), flush=True)
        if dry:
            continue
        if argv[0] == "mix":
            mix(Path(argv[1]), argv[2:])
        elif argv[0] == "copy":
            Path(argv[2]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(argv[1], argv[2])
        else:
            subprocess.run(argv, check=True, env=env, cwd=trainer_repo)


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run"])
    ap.add_argument("--profile", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--stage", default="", help="run: the stage to run; plan: all stages when empty")
    ap.add_argument("--trainer-repo", default="TRAINER"); ap.add_argument("--base-weights", default="BASE")
    ap.add_argument("--omni", default="OMNI", help="Omni CTC v2 .safetensors, for languages with \"aligner\": \"omni\"")
    ap.add_argument("--omni-tokenizer", default="OMNI_SPM", help="omniASR_tokenizer_written_v2.model")
    ap.add_argument("--from", dest="resume", default="", help="override the stage's \"from\" (a checkpoint path, "
                    "<stage>@<step> or <profile>:<stage>@<step>)")
    ap.add_argument("--only", default="", help="run only these step kinds (comma list: prepare, align, ipa, mix, "
                    "config, resume, train); prepare needs no GPU")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    p, work = load_profile(a.profile), Path(a.work)
    stages = [a.stage] if a.stage else [s["name"] for s in p["stages"]]
    for st in stages:
        cmds = plan(p, work, st, a.trainer_repo, a.base_weights, sys.executable, a.resume, a.omni, a.omni_tokenizer)
        if a.cmd == "run" and missing_paths(selected(cmds, a.only), a.omni, a.omni_tokenizer, a.base_weights):
            raise SystemExit(f"stage {st}: {missing_paths(selected(cmds, a.only), a.omni, a.omni_tokenizer, a.base_weights)}")
        if a.cmd == "plan":
            print(f"== {st}: languages {languages_until(p, st)}")
            for what, argv in cmds:
                print(f"  {what}: {' '.join(argv[:3])} ...")
        else:
            run(selected(cmds, a.only), a.trainer_repo, a.dry_run)


if __name__ == "__main__":
    main()
