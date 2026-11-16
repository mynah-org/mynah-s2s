"""Map checkpoint module paths to source lines (``self.<name> = ...``) in a git checkout at a pinned commit.

Only ``git grep`` / ``git rev-parse`` are run: the code is read, never imported. The recorded location is the
repository's public remote URL + commit, never the local path.
"""
from __future__ import annotations

import re
import subprocess


def _git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, check=False).stdout


def source_map(report, repo, rev="HEAD", max_hits=4):
    commit = _git(repo, "rev-parse", rev).strip()
    if not commit:
        raise ValueError(f"cannot resolve {rev!r} in the source checkout")
    remote = _git(repo, "remote", "get-url", "origin").strip()
    remote = re.sub(r"^git@([^:]+):", r"https://\1/", remote).removesuffix(".git") or "unknown-remote"
    names = {}
    for u in report["units"]:
        for c in u["components"]:
            seg = c["path"].rsplit(".", 1)[-1]
            if seg and not seg.isdigit():
                names.setdefault(seg, []).append(f"{u['name']}:{c['path']}")
    found = {}
    for seg in sorted(names):
        pat = rf"self\.{re.escape(seg)}[[:space:]]*(:[^=]+)?=([^=]|$)"
        out = _git(repo, "grep", "-n", "-E", pat, commit, "--", "*.py")
        found[seg] = []
        for line in out.splitlines():
            parts = line.split(":", 3)  # commit:path:line:text
            if len(parts) == 4:
                found[seg].append((parts[1], f"{parts[1]}:{parts[2]}  {parts[3].strip()[:90]}"))
    # rank files by how many of this model's attribute names they define: the model's own classes float up
    score = {}
    for hits in found.values():
        for f in {f for f, _ in hits}:
            score[f] = score.get(f, 0) + 1
    rows = []
    for seg in sorted(names):
        hits = sorted(found[seg], key=lambda h: (-score[h[0]], h[1]))
        for path in names[seg]:
            rows.append({"path": path, "attribute": seg, "hits": [h for _, h in hits[:max_hits]],
                         "n_hits": len(hits), "evidence": "SOURCE_VERIFIED" if hits else "UNKNOWN"})
    return {"repo": remote, "commit": commit,
            "note": "an assignment `self.<name> =` shows where an attribute with this name is defined; it does not "
                    "prove it is the class that produced this checkpoint (check n_hits)"}, rows
