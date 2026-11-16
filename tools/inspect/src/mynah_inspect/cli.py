"""mynah-inspect CLI.

  mynah-inspect static SOURCE --out DIR [--name N] [--src-repo PATH[@REV]]
  mynah-inspect merge-trace REPORT.json TRACE.json --out DIR
  mynah-inspect compare A.json B.json [...] --out FILE.md

SOURCE: ``hf:org/name[@rev]`` (HF Hub, header ranges only; HF_TOKEN from env), ``ssh:HOST:PATH`` (collector runs on
the host with stdlib python3, niced), or a local directory. A PATH may be an HF-cache ``models--org--name`` dir.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from . import analyze as A
from . import render


def load_bundle(spec):
    if spec.startswith("hf:"):
        from .collect import HubFS, collect
        return collect(HubFS(spec[3:]))
    if spec.startswith("ssh:"):
        from .remote import collect_ssh
        host, _, path = spec[4:].partition(":")
        return collect_ssh(host, path)
    from .collect import LocalFS, collect
    return collect(LocalFS(spec))


def write_outputs(report, out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(render.to_json(report))
    (out / "report.md").write_text(render.to_markdown(report))
    (out / "overview.mmd").write_text(render.to_mermaid(report))
    (out / "index.html").write_text(render.to_html(report))
    return out


def cmd_static(a):
    bundle = load_bundle(a.source)
    if a.save_bundle:
        pathlib.Path(a.save_bundle).write_text(json.dumps(bundle, sort_keys=True))
    report = A.analyze(bundle, name=a.name)
    if a.src_repo:
        from .source_map import source_map
        repo, _, rev = a.src_repo.partition("@")
        report["source_code"], report["source_map"] = source_map(report, repo, rev or "HEAD")
    out = write_outputs(report, a.out)
    s = report["summary"]
    print(f"{report['model']}: {render.human(s['params_total']['value'])} params in {len(report['units'])} unit(s) "
          f"-> {out}/index.html")
    return 0


def cmd_merge_trace(a):
    from .trace import merge_trace
    report = json.loads(pathlib.Path(a.report).read_text())
    trace = json.loads(pathlib.Path(a.trace).read_text())
    if "modules" in trace:
        report["trace"] = merge_trace(report, trace)
    if trace.get("timeline"):
        report["timeline"] = trace["timeline"]
    write_outputs(report, a.out)
    print(f"merged trace into {a.out}")
    return 0


def cmd_compare(a):
    reps = [json.loads(pathlib.Path(p).read_text()) for p in a.reports]
    from .compare import compare_md
    pathlib.Path(a.out).write_text(compare_md(reps))
    print(f"wrote {a.out}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="mynah-inspect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("static", help="architecture report from headers + configs (no weights)")
    s.add_argument("source")
    s.add_argument("--out", required=True)
    s.add_argument("--name")
    s.add_argument("--src-repo", help="local git checkout of the model's code, optionally @REV")
    s.add_argument("--save-bundle", help="also write the raw collected bundle (JSON) here")
    s.set_defaults(fn=cmd_static)
    m = sub.add_parser("merge-trace", help="annotate a static report with an execution trace")
    m.add_argument("report")
    m.add_argument("trace")
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_merge_trace)
    c = sub.add_parser("compare", help="side-by-side Markdown table of several reports")
    c.add_argument("reports", nargs="+")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_compare)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
