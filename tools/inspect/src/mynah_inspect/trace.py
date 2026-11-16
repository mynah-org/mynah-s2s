"""Runtime instrumentation: which modules run, with what shapes, for how long; plus a temporal event timeline.

``ModuleTracer`` uses PyTorch forward pre/post hooks. It records shapes, dtypes, devices, call counts and wall time
(inclusive of children) — never tensor contents. Overhead is bounded: per-module stats are O(1); the ordered event
log stops at ``max_events``.

Limits (also written into every trace): hooks see ``nn.Module.__call__`` only — functional ops, custom CUDA kernels
and code inside a module's forward are invisible; ``torch.compile`` / CUDA graphs replay without hooks after
capture; GPU timings are host-side unless ``sync_cuda=True`` (which serialises execution and changes the timing it
measures); modules called via ``.forward()`` directly bypass hooks.

``Timeline`` is the model-agnostic sink that model adapters call for temporal events (audio chunks, tokens, control
symbols, tool calls, cancels). Text payloads are reduced to a length + hash unless ``keep_text=True``.
"""
from __future__ import annotations

import hashlib
import time

TRACE_SCHEMA = "trace/0.1"
LIMITATIONS = [
    "only nn.Module.__call__ is hooked: functional ops, custom kernels and inline code are invisible",
    "torch.compile / CUDA-graph replays bypass hooks after capture",
    "module wall time is inclusive of children and host-side unless sync_cuda=True (which perturbs timing)",
    "modules invoked via .forward() directly are not seen",
    "shapes/dtypes/devices only; no tensor contents are recorded",
]


def describe(x, depth=0):
    """Compact, content-free description of a forward input/output."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None
    if torch is not None and isinstance(x, torch.Tensor):
        return f"{str(x.dtype).replace('torch.', '')}{list(x.shape)}@{x.device.type}"
    if depth >= 2:
        return type(x).__name__
    if isinstance(x, (list, tuple)):
        items = [describe(v, depth + 1) for v in x[:6]]
        return "(" + ", ".join(items) + (", …" if len(x) > 6 else "") + ")"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}: {describe(v, depth + 1)}" for k, v in list(x.items())[:6]) + "}"
    if x is None or isinstance(x, (bool, int, float)):
        return repr(x) if not isinstance(x, float) else "float"
    return type(x).__name__


class ModuleTracer:
    def __init__(self, model, label="trace", max_events=20000, sync_cuda=False, leaf_only=False):
        self.model, self.label, self.max_events, self.sync_cuda = model, label, max_events, sync_cuda
        self.leaf_only = leaf_only
        self.stats, self.events, self._stack, self._handles = {}, [], {}, []
        self.instantiated = []
        self.t0 = None
        self.dropped = 0

    def _sync(self):
        if self.sync_cuda:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    def _pre(self, name):
        def hook(mod, args):
            self._sync()
            self._stack.setdefault(name, []).append((time.perf_counter(), args))
        return hook

    def _post(self, name):
        def hook(mod, args, out):
            self._sync()
            t1 = time.perf_counter()
            start, a = self._stack[name].pop()
            st = self.stats.get(name)
            if st is None:
                st = self.stats[name] = {"calls": 0, "ms": 0.0, "first_seq": len(self.stats),
                                         "type": type(mod).__name__, "in": describe(a), "out": describe(out)}
            st["calls"] += 1
            st["ms"] += (t1 - start) * 1e3
            if len(self.events) < self.max_events:
                self.events.append({"m": name, "t": round((start - self.t0) * 1e3, 3),
                                    "dur": round((t1 - start) * 1e3, 3)})
            else:
                self.dropped += 1
        return hook

    def __enter__(self):
        self.t0 = time.perf_counter()
        for name, mod in self.model.named_modules():
            if not name:
                continue
            if self.leaf_only and any(True for _ in mod.children()):
                continue
            self.instantiated.append(name)
            self._handles.append(mod.register_forward_pre_hook(self._pre(name)))
            self._handles.append(mod.register_forward_hook(self._post(name)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False

    def to_json(self, extra=None):
        import platform

        import torch
        d = {"schema": TRACE_SCHEMA, "label": self.label, "torch": torch.__version__,
             "python": platform.python_version(), "sync_cuda": self.sync_cuda,
             "instantiated": sorted(self.instantiated),
             "modules": {k: {**v, "ms": round(v["ms"], 3)} for k, v in sorted(self.stats.items())},
             "events": self.events, "events_dropped": self.dropped, "limitations": LIMITATIONS}
        if extra:
            d.update(extra)
        return d


class Timeline:
    """Temporal event sink for model adapters. ``mark(lane, kind, **attrs)``; times are ms since start."""

    def __init__(self, keep_text=False, clock=time.perf_counter):
        self.keep_text, self.clock, self.t0, self.events = keep_text, clock, clock(), []

    def mark(self, lane, kind, dur_ms=None, text=None, **attrs):
        e = {"t": round((self.clock() - self.t0) * 1e3, 3), "lane": lane, "kind": kind}
        if dur_ms is not None:
            e["dur"] = round(dur_ms, 3)
        if text is not None:
            if self.keep_text:
                e["text"] = text
            else:
                e["text_len"] = len(text)
                e["text_sha1"] = hashlib.sha1(text.encode()).hexdigest()[:10]
        e.update({k: v for k, v in attrs.items() if isinstance(v, (int, float, str, bool)) or v is None})
        self.events.append(e)
        return e

    def to_json(self):
        return {"schema": "timeline/0.1", "events": self.events, "keep_text": self.keep_text}


# --- merge a trace into a static report -----------------------------------------------------------------------------
def _tree_paths(report):
    paths = set()

    def walk(n):
        if n.get("path"):
            paths.add(n["path"])
        for c in n.get("children", []):
            walk(c)
        rep = n.get("repeated")
        if rep:
            for b in rep["types"]:
                for i in b["indices"]:
                    paths.add(f"{n['path']}.{i}")

                    def sub(m, base):
                        for c in m.get("children", []):
                            rel = c["path"].split(".", len(b["template"]["path"].split(".")))[-1]
                            paths.add(f"{base}.{rel}")
                            sub(c, base)
                    sub(b["template"], f"{n['path']}.{i}")
    for u in report["units"]:
        walk(u["tree"])
    return paths


def merge_trace(report, trace, top=40):
    """Map traced module names onto checkpoint paths (auto-detecting a stripped/extra leading prefix)."""
    paths = _tree_paths(report)
    names = list(trace["modules"])

    def score(fn):
        return sum(1 for n in names if fn(n) in paths)

    cands = {"": lambda n: n}
    firsts = {n.split(".", 1)[0] for n in names if "." in n}
    for f in firsts:
        cands[f"-{f}."] = (lambda f: lambda n: n[len(f) + 1:] if n.startswith(f + ".") else n)(f)
    for p in sorted({p.split(".", 1)[0] for p in paths}):
        cands[f"+{p}."] = (lambda p: lambda n: f"{p}.{n}")(p)
    key = max(sorted(cands), key=lambda k: score(cands[k]))
    fn = cands[key]
    executed = sorted({fn(n) for n in names})
    inst = sorted({fn(n) for n in trace["instantiated"]})
    exec_set = set(executed)
    for e in executed:  # containers (ModuleList/Dict) are never called: active if any descendant ran
        parts = e.split(".")
        exec_set.update(".".join(parts[:i]) for i in range(1, len(parts)))
    never = [p for p in inst if p not in exec_set and p in paths]
    never_top = [p for p in never if not any(p.startswith(q + ".") for q in never if q != p)]
    mods = trace["modules"]
    ranked = sorted(names, key=lambda n: -mods[n]["ms"])[:top]
    return {
        "label": trace.get("label"), "schema": trace.get("schema"), "evidence": "MEASURED",
        "name_mapping": key or "identity", "mapped": score(fn), "traced": len(names),
        "instantiated_modules": len(trace["instantiated"]), "executed_modules": len(names),
        "calls": sum(m["calls"] for m in mods.values()),
        "executed": sorted(exec_set), "never_executed": never_top,
        "top": [{"module": fn(n), "type": mods[n]["type"], "calls": mods[n]["calls"], "ms": mods[n]["ms"],
                 "io": f"{mods[n]['in']} → {mods[n]['out']}"} for n in ranked],
        "limitations": trace.get("limitations", LIMITATIONS),
    }
