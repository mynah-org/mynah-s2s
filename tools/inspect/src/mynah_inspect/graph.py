"""Graph view of a report: lanes (one column per component), nodes, expandable repeated blocks, seam edges.

Layout semantics, all heuristic and labelled as such in the page:
- a node is split into lanes when it has >= 2 "big" children (>= 3 % of the unit or >= 10 % of the node);
- lanes are ordered by role (input encoders -> bridges -> LLM -> heads -> talker -> codec);
- inside a lane, modules are ordered by name cues (pre/embed first, layers in the middle, norm/proj/head last),
  which is NOT a verified execution order; cross-lane edges come only from seams (H).
"""
from __future__ import annotations

import re

from .analyze import leaf_kind, role_hint

ROLE_RANK = {
    "audio encoder (perception)": 0, "vision encoder": 0.5, "encoder (input modality not determined)": 0.7,
    "embeddings": 1, "projection / bridge": 2, "language model backbone": 3, "output head": 4,
    "speech generator (talker / TTS)": 5, "codec / audio tokenizer": 6,
}
ORDER_CUES = [(r"(featurizer|preprocess|pre_encode|pre_|input|embed|emb|wte|tok|stem|patch|in_proj|downsample|"
               r"^conv\d|^conv$|conv2d\d|subsampl)", 0),
              (r"(encoder|layers|blocks|blk|transformer|model|backbone|mixer|h$)", 1),
              (r"(adapter|post|norm|final|ln_f|norm_f)", 2),
              (r"(proj|out|head|logits|upsample|decoder|output)", 3)]


def _order(name):
    low = name.lower()
    for rx, rank in ORDER_CUES:
        if re.search(rx, low):
            return rank
    return 1.5


def _sorted_children(n):
    return sorted(n.get("children", []), key=lambda c: (_order(c["name"]), c["name"]))


def _leaves(n, pre=""):
    for t in n.get("tensors", []):
        yield pre + t["name"], t, 1
    for c in n.get("children", []):
        yield from _leaves(c, pre + c["name"] + ".")
    rep = n.get("repeated")
    if rep:
        for b in rep["types"]:
            for rel, t, mult in _leaves(b["template"], pre + "<i>."):
                yield rel, t, mult * b["count"]


CONTEXT_KINDS = ("ssm", "moe")  # a module holding these makes its plain linears / convs part of them


def kind_params(node, with_name=False):
    out, leaves = {}, list(_leaves(node, (node.get("name") + ".") if with_name and node.get("name") else ""))
    mod_ctx = {}
    for rel, t, _ in leaves:
        k = leaf_kind(rel, t["shape"], t["dtype"])
        if k in CONTEXT_KINDS:
            mod_ctx[rel.rsplit(".", 1)[0]] = k
    for rel, t, mult in leaves:
        k = leaf_kind(rel, t["shape"], t["dtype"])
        if k in ("linear", "conv", "other"):
            parent = rel.rsplit(".", 1)[0]
            while parent and parent not in mod_ctx and "." in parent:
                parent = parent.rsplit(".", 1)[0]
            k = mod_ctx.get(parent, k)
        out[k] = out.get(k, 0) + t["params"] * mult
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _dominant_kind(node):
    kp = kind_params(node, with_name=True)
    kp.pop("norm", None) if len(kp) > 1 else None
    return next(iter(kp), "other")


def _shape_hint(node):
    for t in sorted(node.get("tensors", []), key=lambda t: -t["params"]):
        s = t["shape"]
        if t["name"].endswith("weight") or t["name"].endswith("weight_g") or len(s) >= 2:
            if len(s) == 2:
                return f"{s[1]}→{s[0]}"
            if len(s) >= 3:
                return f"{s[1]}→{s[0]} k{'×'.join(map(str, s[2:]))}"
    return None


def _ops(template, max_ops=40):
    """Leaf modules of a block template: the 'operations' shown when a block is expanded."""
    ops = []

    def walk(n, rel):
        if n.get("tensors"):
            ops.append({"label": rel or n["name"], "kind": _dominant_kind({"tensors": n["tensors"]}) if rel else
                        _dominant_kind(n), "params": sum(t["params"] for t in n["tensors"]), "shape": _shape_hint(n),
                        "tensors": [[t["name"], t["shape"], t["dtype"]] for t in n["tensors"]]})
        for c in _sorted_children(n):
            walk(c, f"{rel}.{c['name']}" if rel else c["name"])
    walk(template, "")
    # name the op kinds with their own path for context (e.g. self_attn.linear_q -> attention)
    for o in ops:
        kinds = {}
        for name, shape, dtype in o["tensors"]:
            k = leaf_kind(f"{o['label']}.{name}", shape, dtype)
            kinds[k] = kinds.get(k, 0) + 1
        if kinds:
            o["kind"] = max(sorted(kinds), key=lambda k: kinds[k] if k != "norm" or len(kinds) == 1 else -1)
    return ops[:max_ops]


def _module_node(n, lane_path):
    rel = n["path"][len(lane_path) + 1:] if n["path"].startswith(lane_path + ".") else n["path"]
    node = {"id": n["path"], "path": n["path"], "label": rel or n["name"], "params": n["params"],
            "dtypes": n["dtypes"]}
    rep = n.get("repeated")
    if rep:
        node.update({"type": "block", "kind": "block", "count": rep["count"], "pattern": rep["pattern"],
                     "types": [{"type": b["type"], "count": b["count"], "label": b["label"]["value"],
                                "params_each": b["params_each"], "ops": _ops(b["template"])}
                               for b in rep["types"]]})
    else:
        node.update({"type": "module", "kind": _dominant_kind(n), "shape": _shape_hint(n),
                     "tensors": [[t["name"], t["shape"], t["dtype"]] for t in n.get("tensors", [])][:24],
                     "n_tensors": n["n_tensors"]})
    return node


def _lane_nodes(lane):
    total = lane["params"] or 1
    nodes = []

    def walk(n, depth):
        expand = (not n.get("repeated") and n.get("children") and not n.get("tensors") and depth < 3
                  and (n is lane or n["params"] >= 0.2 * total))
        if expand:
            for c in _sorted_children(n):
                walk(c, depth + 1)
        else:
            nodes.append(_module_node(n, lane["path"]))
    if lane.get("tensors") and lane.get("children"):
        nodes.append(_module_node({**lane, "children": [], "repeated": None,
                                   "params": sum(t["params"] for t in lane["tensors"])}, lane["path"]))
        walk({**lane, "tensors": []}, 0)
    else:
        walk(lane, 0)
    return nodes


MODALITY_ROLES = {"audio encoder (perception)", "vision encoder", "codec / audio tokenizer",
                  "speech generator (talker / TTS)", "encoder (input modality not determined)"}


def _role(n):
    r = role_hint(n["name"]) if n.get("name") else None
    return r["value"] if r else None


def _split(node, unit_total, group, out, depth=0):
    kids = node.get("children", [])
    sized = node["params"] >= 0.05 * unit_total or node["path"] == ""
    big = [c for c in kids if c["params"] >= 0.03 * unit_total or (sized and c["params"] >= 0.10 * node["params"])
           or (_role(c) in MODALITY_ROLES and _role(c) != _role(node) and c["params"] >= 0.003 * unit_total)]
    if depth < 4 and (len(big) >= 2 or (node["path"] == "" and kids)) and not node.get("repeated"):
        small = [c for c in kids if c not in big]
        for c in big:
            _split(c, unit_total, node["path"], out, depth + 1)
        if small or node.get("tensors"):
            rest = {**node, "children": small, "repeated": None,
                    "params": sum(c["params"] for c in small) + sum(t["params"] for t in node.get("tensors", []))}
            out.append(("rest", rest, node["path"]))
    else:
        out.append(("lane", node, group))


STAGES = ["input · perception", "language model", "speech generation", "codec · audio tokenizer", "other"]


def STAGE_OF(rank):  # noqa: N802 - small table
    return 0 if rank < 3 else 1 if rank < 5 else 2 if rank < 6 else 3 if rank < 7 else 4


def graph_view(report):
    roles = {}
    for u in report["units"]:
        for c in u["components"]:
            if c.get("role"):
                roles[(u["name"], c["path"])] = c["role"]["value"]
    trace_exec = set((report.get("trace") or {}).get("executed", []))
    units = []
    for u in report["units"]:
        tree, total = u["tree"], u["params"]["value"] or 1
        raw = []
        _split(tree, total, "", raw)
        lanes = []
        for kind, n, group in raw:
            if n["params"] <= 0:
                continue
            path = n["path"]
            r = role_hint(path, u["name"]) if path else None
            role = r["value"] if r else roles.get((u["name"], path))
            title = (path.rsplit(".", 1)[-1] if path else "(top level)") + (" · other" if kind == "rest" else "")
            nodes = _lane_nodes(n)
            for nd in nodes:
                nd["executed"] = (nd["path"] in trace_exec) if trace_exec else None
            rank = ROLE_RANK.get(role, 3.5 if kind == "lane" else 7)
            lanes.append({"id": f"{path}#{kind}", "stage": STAGE_OF(rank), "path": path, "title": title, "group": group, "role": role,
                          "rank": ROLE_RANK.get(role, 3.5 if kind == "lane" else 7), "params": n["params"],
                          "share": n["params"] / total, "nodes": nodes})
        tiny = [l for l in lanes if l["id"].endswith("#rest") and l["share"] < 0.002]
        if len(tiny) > 1:
            lanes = [l for l in lanes if l not in tiny]
            lanes.append({"id": "misc#rest", "stage": 4, "path": "", "title": "small modules", "group": "", "role": None,
                          "rank": 8, "params": sum(l["params"] for l in tiny),
                          "share": sum(l["share"] for l in tiny), "nodes": [n for l in tiny for n in l["nodes"]]})
        lanes.sort(key=lambda l: (l["rank"], -l["params"], l["path"]))
        node_lane = {nd["id"]: l["id"] for l in lanes for nd in l["nodes"]}
        edges = []
        for b in u["bridges"]:
            v = b["value"]
            host = v["tensor"].rsplit(".", 1)[0]
            src_node = next((nid for nid in sorted(node_lane, key=len, reverse=True)
                             if host == nid or host.startswith(nid + ".")), None)
            if not src_node:
                continue

            def best_lane(paths):
                cands = [l for p in paths for l in lanes if l["path"] and l["id"] != node_lane[src_node] and
                         (p == l["path"] or p.startswith(l["path"] + ".") or l["path"].startswith(p + "."))]
                return max(cands, key=lambda l: l["params"])["id"] if cands else None
            lid = best_lane(v["in_width_matches"])
            if lid:
                edges.append({"from_lane": lid, "to": src_node, "label": str(v["shape"][1])})
            lid = best_lane(v["out_width_matches"])
            if lid:
                edges.append({"from": src_node, "to_lane": lid, "label": str(v["shape"][0])})
        units.append({"name": u["name"], "format": u["format"], "params": total, "lanes": lanes, "edges": edges,
                      "kinds": kind_params(tree), "variants": u.get("variants", [])})
    return {"units": units, "stages": STAGES}
