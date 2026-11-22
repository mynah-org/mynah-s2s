"""Download and set up the hybrid-african profile (docs/hybrid-african.md), and write its env file.

  ears    nineninesix/tyger                                    turn-taking (the same bundle as hybrid-multi)
  ASR     gabrione/omniasr-ctc-v2-safetensors                  Omni CTC v2, one size (3b / 1b / 300m), bf16 or int4
  LLM     gabrione/afriqueqwen3.5-4b-50langs-instruct-tools    AfriqueQwen 4B 50Langs Instruct + our tool LoRA, merged
                                                               (without it the model never calls the store's tools)
  talker  AfriSpeech/africa-tts                                AfricaTTS (weights CC-BY-NC-4.0: non-commercial)
  talker  gabrione/pocket-tts-phonemes-africa                  with --phonemes: our phoneme-input Pocket (CC-BY-4.0,
                                                               sw am zu yo ha lg rw) with its word -> IPA tables;
                                                               it runs in the engine's process (pocket-tts, MIT,
                                                               is installed there without touching torch)

AfricaTTS runs in its own Python (its pocket-tts must not meet the engine's Pocket loader): a venv that sees the
engine's packages (torch) and adds africa-tts and librosa; the ears use it too (--runtime procs).

    python hybrid/scripts/setup_african.py [--omni 3b|1b|300m] [--omni-precision bf16|int4] [--phonemes] [--dry-run]
    make hybrid-african
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
from pathlib import Path

EARS = "nineninesix/tyger"
OMNI = "gabrione/omniasr-ctc-v2-safetensors"
LLM = "gabrione/afriqueqwen3.5-4b-50langs-instruct-tools"
TTS = "AfriSpeech/africa-tts"
PHONEMES = "gabrione/pocket-tts-phonemes-africa"
ENGLISH_TABLE = ("gabrione/pocket-tts-phonemes-multilang", ["lexicon/en.tsv"])   # AfricaTTS's English words, no espeak
OMNI_FILE = {"3b": "omni3b_v2", "1b": "omni1b_v2", "300m": "omni300m_v2"}
ENV_KEY = {"3b": "HYBRID_OMNI_3B_SAFETENSORS", "1b": "HYBRID_OMNI_1B_SAFETENSORS", "300m": "HYBRID_OMNI_300_SAFETENSORS"}
TALKER_PIP = ["africa-tts==0.5.2", "pocket-tts==4.0.1", "librosa==1.0.1"]
TTS_FILES = ["config.yaml", "model.safetensors", "tokenizer.json", "voices/*", "README.md"]   # not the mobile G2P
CALLER = "kin.wav"                     # a voice of another language as the demo caller, so it differs from the agent's


def omni_files(size: str, precision: str) -> list:
    name = OMNI_FILE[size] + ("_int4" if precision == "int4" else "")
    return [f"{name}.safetensors", "omni_v2_tokens.txt", "README.md"]


def plan(size: str, precision: str, phonemes: bool = False) -> list:
    """(repo, allow_patterns or None, role) in download order."""
    out = [(EARS, None, "ears"), (OMNI, omni_files(size, precision), f"ASR Omni CTC v2 {size} {precision}"),
           (LLM, None, "LLM with the store tools"), (TTS, TTS_FILES, "talker AfricaTTS")]
    out.append((ENGLISH_TABLE[0], ENGLISH_TABLE[1], "English word table (AfricaTTS's code-switched words)"))
    return out + ([(PHONEMES, None, "talker phoneme Pocket (opt-in)")] if phonemes else [])


def env_lines(paths: dict, size: str, precision: str, venv_python: str, hf_home: str, langs: str) -> dict:
    omni = Path(paths[OMNI])
    return {"HYBRID_EARS_BUNDLE": paths[EARS], "HYBRID_EARS_PYTHON": venv_python,
            ENV_KEY[size]: str(omni / omni_files(size, precision)[0]), "HYBRID_OMNI_TOKENS": str(omni / "omni_v2_tokens.txt"),
            "HYBRID_AFRIQUE_QWEN": paths[LLM], "HYBRID_AFRIQUE_QWEN_LORA": paths[LLM],
            "HYBRID_AFRICA_PYTHON": venv_python, "HYBRID_AFRICA_HF_HOME": hf_home, "HYBRID_AFRICA_LANGS": langs,
            "HYBRID_CALLER_VOICE": str(Path(paths[TTS]) / "voices" / CALLER), "HF_HOME": hf_home,
            "HYBRID_AGENT_VOICES": str(Path(paths[TTS]) / "voices"),       # <lang3>.wav per language, the agent's
            **({"HYBRID_ENGLISH_LEXICON": str(Path(paths[ENGLISH_TABLE[0]]) / ENGLISH_TABLE[1][0])}
               if ENGLISH_TABLE[0] in paths else {}),
            **({"HYBRID_PHONEME_AFRICA_MODEL": paths[PHONEMES]} if PHONEMES in paths else {})}


def espeak_ng() -> str:  # pragma: no cover - system library
    """The libespeak-ng the phoneme talker will load, or "" (never the old libespeak 1.48)."""
    import ctypes.util
    lib = os.environ.get("PHONEMIZER_ESPEAK_LIBRARY") or ctypes.util.find_library("espeak-ng") or ""
    return lib


# The phoneme talker runs in the engine's own process (single runtime): pocket-tts (MIT) goes into the engine's
# environment without its dependencies (they would replace the engine's torch), plus the light ones it imports.
# exact versions: the same as pyproject.toml's phonemes / african extras (a test keeps them equal)
ENGINE_PHONEME_PIP = ["einops==0.8.2", "sentencepiece==0.2.3", "tokenizers==0.23.3", "safetensors==0.8.0",
                      "scipy==1.18.1", "pyyaml==6.0.4", "soundfile==0.14.0", "requests==2.34.2", "pydantic==2.14.4"]
ENGINE_PHONEME_NODEPS = ["pocket-tts==4.0.1"]
ENGINE_AFRICA_NODEPS = ["africa-tts==0.5.2", "africa-g2p==0.3.5"]   # AfricaTTS's model + G2P in the engine's process
ENGINE_AFRICA_PIP = ["librosa==1.0.1"]          # the one-process African profile loads audio with it (ears, Omni)


# never reinstalled from a talker package's dependencies: the engine's own CUDA build stays
KEEP = {"torch", "torchaudio", "torchvision", "triton"}


def other_deps(requires) -> list:
    """A package's requirement strings (importlib.metadata.requires) without the ones the engine owns (torch...) and
    without extras-only or platform-excluded entries (pure)."""
    import re
    out = []
    for r in requires or []:
        if "extra ==" in r:
            continue
        name = re.split(r"[\s<>=!~;\[(]", r.strip(), maxsplit=1)[0].lower().replace("_", "-")
        if name and name not in KEEP:
            out.append(r.split(";")[0].strip())
    return out


def engine_phoneme_pip(base_python: str, africa: bool = False) -> None:  # pragma: no cover - installs packages
    """pocket-tts (and with ``africa`` AfricaTTS's package and G2P) into the engine's environment for the
    in-process talkers: the packages without their dependencies (they would replace the engine's torch), then every
    dependency they declare except torch and its kin, read from their own metadata."""
    nodeps = ENGINE_PHONEME_NODEPS + (ENGINE_AFRICA_NODEPS if africa else [])
    subprocess.run([base_python, "-m", "pip", "install", "-q", "--no-deps", *nodeps], check=True)
    names = [x.split("=")[0].split(">")[0].split("<")[0] for x in nodeps]
    deps = subprocess.run([base_python, "-c", "import json,sys,importlib.metadata as m; print(json.dumps("
                           "[r for n in sys.argv[1:] for r in (m.requires(n) or [])]))", *names],
                          check=True, capture_output=True, text=True).stdout
    import json
    subprocess.run([base_python, "-m", "pip", "install", "-q", *ENGINE_PHONEME_PIP,
                    *(ENGINE_AFRICA_PIP if africa else []), *other_deps(json.loads(deps))], check=True)
    subprocess.run([base_python, "-c", "import pocket_tts, torch, yaml, soundfile" + (", africa_tts, africa_g2p, librosa" if africa else "")],
                   check=True)


def make_venv(venv: Path, base_python: str, pip: list, imports: str) -> str:  # pragma: no cover - installs packages
    """A venv whose own packages come first and that also sees the engine's (torch, transformers): a .pth file with
    the engine's site-packages (``--system-site-packages`` would only give the base interpreter's, not a venv's)."""
    py = venv / "bin" / "python"
    if not py.exists():
        subprocess.run([base_python, "-m", "venv", str(venv)], check=True)
    engine = subprocess.run([base_python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                            check=True, capture_output=True, text=True).stdout.strip()
    own = subprocess.run([str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                         check=True, capture_output=True, text=True).stdout.strip()
    Path(own, "zz_engine_packages.pth").write_text(engine + "\n")
    subprocess.run([str(py), "-m", "pip", "install", "-q", *pip], check=True)
    subprocess.run([str(py), "-c", "import " + imports], check=True)
    return str(py)


def main(argv=None) -> int:  # pragma: no cover - downloads
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    home = Path(os.environ.get("MYNAH_HOME", Path.home() / "mynah-s2s"))
    ap.add_argument("--hf-home", default=os.environ.get("HF_HOME") or str(home / "hf"))
    ap.add_argument("--omni", default="1b", choices=list(OMNI_FILE),
                    help="Omni CTC v2 size (1b int4: the default; 3b: best WER, 6 GB in bf16)")
    ap.add_argument("--omni-precision", default="", choices=["", "bf16", "int4"],
                    help="default: bf16 for 3b, int4 for 1b / 300m")
    ap.add_argument("--langs", default="sw,sn,lg,zu,xh,ha,ig,yo,rw,am")
    ap.add_argument("--venv", default=str(home / "f3-venv"), help="the talker's (and ears') Python environment")
    ap.add_argument("--env-file", default="", help="default <hf-home>/hybrid-african.env")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded and its size")
    ap.add_argument("--phonemes", action="store_true",
                    help="also our phoneme-input Pocket talker (make hybrid-african TALKER=phonemes)")
    a = ap.parse_args(argv)
    precision = a.omni_precision or ("bf16" if a.omni == "3b" else "int4")
    from huggingface_hub import HfApi, snapshot_download
    token = os.environ.get("HF_TOKEN") or None
    cache = Path(a.hf_home) / "hub"
    steps = plan(a.omni, precision, a.phonemes)
    if a.dry_run:
        api, total = HfApi(), 0
        for repo, pats, role in steps:
            info = api.model_info(repo, files_metadata=True, token=token)
            n = sum((s.size or 0) for s in info.siblings
                    if pats is None or any(fnmatch.fnmatch(s.rfilename, p) for p in pats))
            total += n
            print(f"{role:<32} {repo:<52} {n / 2 ** 30:6.2f} GiB")
        print(f"total {total / 2 ** 30:.2f} GiB -> {cache}; plus the talker venv ({' '.join(TALKER_PIP)})")
        return 0
    paths = {}
    for repo, pats, role in steps:
        print(f"[african-setup] {role}: {repo}", flush=True)
        paths[repo] = snapshot_download(repo, allow_patterns=pats, cache_dir=str(cache), token=token)
    print(f"[african-setup] talker / ears Python: {a.venv}", flush=True)
    py = make_venv(Path(a.venv), sys.executable, TALKER_PIP, "africa_tts, librosa, torch")   # --runtime procs only
    print("[african-setup] AfricaTTS / phoneme talker: pocket-tts and africa-tts into the engine's environment", flush=True)
    engine_phoneme_pip(sys.executable, africa=True)    # the whole server runs in one process
    env = env_lines(paths, a.omni, precision, py, a.hf_home, a.langs)
    out = Path(a.env_file or Path(a.hf_home) / "hybrid-african.env")
    out.write_text("".join(f"export {k}={v}\n" for k, v in env.items()))
    print(f"[african-setup] wrote {out}\n\nNext:\n  make hybrid-african     # server + web UI on http://127.0.0.1:8787"
          + ("\n  make hybrid-african TALKER=phonemes   # the phoneme talker" if a.phonemes else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
