"""Side-by-side comparison of static reports (Phase 5, first cut). Every cell keeps its evidence tag."""
from __future__ import annotations

import json

from .analyze import WIKI_TAG
from .render import hbytes, human


def _cell(e, key=""):
    v = e.get("value")
    if key.endswith("_bytes") and isinstance(v, int):
        return f"{hbytes(v)} [{WIKI_TAG[e['evidence']]}]"
    if v is None:
        return f"unknown [{WIKI_TAG[e['evidence']]}]"
    if isinstance(v, float):
        v = f"{v:g}"
    elif isinstance(v, int) and not isinstance(v, bool) and v > 10000:
        v = human(v)
    elif isinstance(v, (list, dict)):
        v = json.dumps(v, ensure_ascii=False)
        v = v if len(v) <= 60 else v[:57] + "…"
    return f"{v} [{WIKI_TAG[e['evidence']]}]".replace("|", "\\|")


def compare_md(reports):
    names = [r["model"] for r in reports]
    keys = []
    for r in reports:
        keys += [k for k in r["summary"] if k not in keys]
    L = ["# Model comparison (mynah-inspect)", "",
         "Cells carry the wiki evidence tag; numbers come from checkpoint headers and configs at the pinned revision.",
         "", "| field | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|" + "---|" * len(names)]
    L.append("| revision | " + " | ".join(f"`{(r['source'].get('revision') or 'n/a')[:12]}`" for r in reports) + " |")
    for k in keys:
        L.append(f"| {k} | " + " | ".join(_cell(r["summary"].get(k, {"value": None, "evidence": "UNKNOWN"}), k)
                                          for r in reports) + " |")
    L += shared_components(reports)
    L += identical_files(reports)
    L += ["", "## Components by heuristic role [H]", ""]
    for r in reports:
        L += [f"### `{r['model']}`", "", "| unit | component | params | role | blocks |", "|---|---|---:|---|---|"]
        for u in r["units"]:
            for c in u["components"]:
                if c["depth"] > 1 and not c["repeated"]:
                    continue
                blocks = ""
                if c["repeated"]:
                    blocks = ", ".join(f"{t['count']}× {t['label']}" for t in c["repeated"]["types"])
                role = c["role"]["value"] if c["role"] else ""
                L.append(f"| {u['name']} | `{c['path']}` | {human(c['params'])} | {role} | {blocks} |")
        L.append("")
    return "\n".join(L) + "\n"


def shared_components(reports, min_params=1_000_000):
    """Components (or whole units) whose structure hash is equal across different models [V].

    ``exact`` = same relative tensor names, shapes and dtypes; ``shapes`` = same multiset of shapes/dtypes only
    (a renamed copy or a re-implementation). Equal structure is not equal weights: header sha256 / file sha256
    say whether the bytes are the same.
    """
    groups = {}
    for r in reports:
        for u in r["units"]:
            items = [(u["name"] + " (whole unit)", u["params"]["value"], u.get("structure"))]
            items += [(f"{u['name']}:{c['path']}", c["params"], c.get("structure")) for c in u["components"]]
            for label, params, st in items:
                if not st or params < min_params:
                    continue
                for kind in ("exact", "shapes"):
                    groups.setdefault((kind, st[kind]), []).append((r["model"], label, params))
    def outer(members):  # a wrapper and its only child share a shapes hash: keep the wrapper
        labs = {(m, l) for m, l, _ in members}
        return [x for x in members if not any((x[0], a) in labs for a in _ancestors(x[1]))]

    def depth(members):
        return min(l.count(".") + l.count(":") for _, l, _ in members)

    rows = [(k, h, outer(m)) for (k, h), m in groups.items()]
    rows = sorted((r for r in rows if len({x[0] for x in r[2]}) >= 2),
                  key=lambda r: (-r[2][0][2], depth(r[2]), r[0], r[1]))
    out = ["", "## Shared structures across models [V]", ""]
    kept, seen = set(), set()
    body = []
    for kind, h, members in rows:
        labels = frozenset((m, l) for m, l, _ in members)
        if labels in seen:  # an exact match is also a shapes match: report it once
            continue
        seen.add(labels)
        if all(any((m, a) in kept for a in _ancestors(l)) for m, l in labels):
            continue  # implied by a shared parent already listed
        kept |= labels
        body.append(f"| {kind} `{h}` | {human(members[0][2])} | " +
                    "<br>".join(f"`{m}` · `{l}`" for m, l, _ in sorted(members)) + " |")
    if not body:
        return out + ["None found above 1M parameters."]
    return out + ["Same structure hash in different models (`exact` = names+shapes+dtypes, `shapes` = shapes only). "
                  "Structure, not weights: compare file / header sha256 for byte identity.", "",
                  "| match | params | members |", "|---|---:|---|"] + body


def _ancestors(label):
    unit, _, path = label.partition(":")
    if not path:
        return []
    unit_label = unit + " (whole unit)"
    segs = path.split(".")
    return [unit_label] + [f"{unit}:{'.'.join(segs[:i])}" for i in range(1, len(segs))]


def identical_files(reports):
    """Checkpoint files with the same content sha256 (Hub LFS oid) in different models [V]."""
    by = {}
    for r in reports:
        for u in r["units"]:
            for f in u["files"]:
                if f.get("sha256"):
                    by.setdefault(f["sha256"], []).append((r["model"], f["file"], f["size"]))
    rows = [(h, m) for h, m in sorted(by.items()) if len({x[0] for x in m}) >= 2]
    if not rows:
        return []
    out = ["", "Byte-identical checkpoint files (same sha256 on the Hub) [V]:", ""]
    for h, m in rows:
        out.append(f"- `{h[:16]}` ({hbytes(m[0][2])}): " + ", ".join(f"`{a}` · `{b}`" for a, b, _ in sorted(m)))
    return out
