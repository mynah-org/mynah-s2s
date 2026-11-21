"""Download the recorded e2e caller lines (Hugging Face dataset gabrione/mynah-s2s-e2e-samples) so that a new machine
can run the end-to-end tests with the same audio every time, without generating any:

    python hybrid/scripts/fetch_e2e_samples.py [--part v2|v3|all] [--out DIR] [--dry-run]

  v2   frankenstein-v2/: the 15 languages' store lines and the it / en / fr scenario lines (Pocket TTS voices,
       CC-BY-4.0 / CC0-1.0 / CC-BY-SA-4.0 per language, as listed in its SOURCES.md)
  v3   frankenstein-v3-african/: the ten African languages' store and scenario lines (AfricaTTS output,
       CC-BY-NC-4.0: non-commercial)

Each part has a manifest.json ({"lines": {text: file}}). Point the tests at it:

    HYBRID_SAMPLES=<out>/frankenstein-v2 make test-f2-e2e
    HYBRID_AFRICA_SAMPLES=<out>/frankenstein-v3-african make test-f3-e2e
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = "gabrione/mynah-s2s-e2e-samples"
PARTS = {"v2": "frankenstein-v2", "v3": "frankenstein-v3-african"}


def patterns(part: str) -> list:
    """The dataset files a part needs (pure)."""
    dirs = list(PARTS.values()) if part == "all" else [PARTS[part]]
    return ["README.md"] + [f"{d}/*" for d in dirs] + [f"{d}/**/*" for d in dirs]


def main(argv=None) -> int:  # pragma: no cover - network
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    home = Path(os.environ.get("MYNAH_HOME", Path.home() / "mynah-s2s"))
    ap.add_argument("--part", default="all", choices=["v2", "v3", "all"])
    ap.add_argument("--out", default=str(home / "e2e-samples"))
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    from huggingface_hub import HfApi, snapshot_download
    if a.dry_run:
        from fnmatch import fnmatch
        files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=a.revision)
        sel = [f for f in files if any(fnmatch(f, p) for p in patterns(a.part))]
        print(f"{len(sel)} files from {REPO} -> {a.out}")
        return 0
    path = snapshot_download(REPO, repo_type="dataset", revision=a.revision, local_dir=a.out,
                             allow_patterns=patterns(a.part))
    for part, d in PARTS.items():
        m = Path(path) / d / "manifest.json"
        if m.exists():
            print(f"[e2e-samples] {part}: {m.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
