"""Download the recorded e2e caller lines (Hugging Face dataset gabrione/mynah-s2s-e2e-samples) so that a new machine
can run the end-to-end tests with the same audio every time, without generating any:

    python hybrid/scripts/fetch_e2e_samples.py [--part multi|african|all] [--out DIR] [--dry-run]

  multi    hybrid-multi/: the 15 languages' store lines and the it / en / fr scenario lines (Pocket TTS voices,
           CC-BY-4.0 / CC0-1.0 / CC-BY-SA-4.0 per language, as listed in its SOURCES.md)
  african  hybrid-african/: the ten African languages' store and scenario lines (AfricaTTS output,
           CC-BY-NC-4.0: non-commercial)

(``v2`` / ``v3`` are the old names of the parts; the dataset's folders were first called frankenstein-v2/ and
frankenstein-v3-african/, read when the new ones are not there.) Each part has a manifest.json ({"lines": {text:
file}}). Point the tests at it:

    HYBRID_SAMPLES=<out>/hybrid-multi make test-hybrid-multi-e2e
    HYBRID_AFRICA_SAMPLES=<out>/hybrid-african make test-hybrid-african-e2e
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = "gabrione/mynah-s2s-e2e-samples"
PARTS = {"multi": ("hybrid-multi", "frankenstein-v2"), "african": ("hybrid-african", "frankenstein-v3-african")}
ALIASES = {"v2": "multi", "v3": "african"}


def folders(part: str, files=None) -> list:
    """The dataset folders of a part: the new name, or the old one where the dataset has only that (pure)."""
    part = ALIASES.get(part, part)
    out = []
    for p in (list(PARTS) if part == "all" else [part]):
        new, old = PARTS[p]
        have_new = files is None or any(f.startswith(new + "/") for f in files)
        out.append(new if have_new else old)
    return out


def patterns(part: str, files=None) -> list:
    """The dataset files a part needs (pure)."""
    dirs = folders(part, files)
    return ["README.md"] + [f"{d}/*" for d in dirs] + [f"{d}/**/*" for d in dirs]


def main(argv=None) -> int:  # pragma: no cover - network
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    home = Path(os.environ.get("MYNAH_HOME", Path.home() / "mynah-s2s"))
    ap.add_argument("--part", default="all", choices=["multi", "african", "all", "v2", "v3"])
    ap.add_argument("--out", default=str(home / "e2e-samples"))
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi, snapshot_download
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=a.revision)
    if a.dry_run:
        from fnmatch import fnmatch
        sel = [f for f in files if any(fnmatch(f, p) for p in patterns(a.part, files))]
        print(f"{len(sel)} files from {REPO} -> {a.out}")
        return 0
    path = snapshot_download(REPO, repo_type="dataset", revision=a.revision, local_dir=a.out,
                             allow_patterns=patterns(a.part, files))
    for part, names in PARTS.items():
        for d in names:
            m = Path(path) / d / "manifest.json"
            if m.exists():
                print(f"[e2e-samples] {part}: {m.parent}")
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
