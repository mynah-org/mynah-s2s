"""Turn a collected bundle into a normalized, deterministic architecture report.

Evidence levels (every derived fact carries one):
  OBSERVED         read from a checkpoint header, config file or trace (re-checkable at the pinned revision)
  SOURCE_VERIFIED  found in source code at a pinned commit (defined, not necessarily executed)
  REPORTED         stated by the authors (model card)
  HYPOTHESIS       inferred by a heuristic here (names, shapes); the rule is given in ``why``
  UNKNOWN          not discoverable automatically
"""
from __future__ import annotations

import collections
import json
import os
import re

from .formats import numel

SCHEMA_VERSION = "0.1"
WIKI_TAG = {"OBSERVED": "V", "SOURCE_VERIFIED": "V", "REPORTED": "R", "HYPOTHESIS": "H", "UNKNOWN": "U",
            "MEASURED": "M"}


def ev(value, evidence, source=None, why=None):
    d = {"value": value, "evidence": evidence}
    if source:
        d["source"] = source
    if why:
        d["why"] = why
    return d


# --- units: which checkpoint files form one model -------------------------------------------------------------------
_SHARD = re.compile(r"-\d{5}-of-\d{5}(?=\.safetensors$)")


def unit_name(ck):
    path = ck["file"]
    if ck["format"] == "gguf":
        return os.path.splitext(path)[0]
    d = os.path.dirname(path)
    stem = _SHARD.sub("", os.path.basename(path))[: -len(".safetensors")]
    if stem in ("model", "diffusion_pytorch_model", "pytorch_model"):
        return d or "model"
    return os.path.join(d, stem) if d else stem


# --- module classification ------------------------------------------------------------------------------------------
KIND_RULES = [  # (kind, regex on a leaf tensor's relative name)
    ("ssm", r"(^|\.)(a_log|dt_bias|d|ssm_a|ssm_d|ssm_conv1d.*|dt_proj.*|x_proj.*)(\.|$)"),
    ("attention", r"(q_proj|k_proj|v_proj|o_proj|qkv|c_attn|linear_q|linear_k|linear_v|attn_q|attn_k|attn_v|"
                  r"attn_output|in_proj_weight|query|key|value|wq|wk|wv|self_attn|cross_attn|attention)"),
    ("moe", r"(experts|router|ffn_gate_inp|_exps\.|(^|\.)gate\.weight$)"),
    ("mlp", r"(up_proj|down_proj|gate_proj|fc1|fc2|feed_forward|ffn|mlp|linear1|linear2|w1|w2|w3|gating|pos_ff)"),
    ("codebook", r"(codebook|quantizer|rvq|_vq|vq\.|embed_sum|cluster_usage|codebooks)"),
    ("embedding", r"(embed|wte|wpe|tok_embeddings|token_embd|embedding|(^|[._])emb(\.|$))"),
    ("head", r"(lm_head|_head\.|head\.weight|output\.weight|classifier)"),
    ("norm", r"(norm|ln_|layernorm|layer_norm|\.ln\.|bn\.|batch_norm)"),
]
KIND_RES = [(k, re.compile(r)) for k, r in KIND_RULES]
INT_DTYPES = {"I64", "I32", "I16", "I8", "U8", "U16", "U32", "U64", "BOOL"}


def leaf_kind(rel, shape, dtype):
    if dtype in INT_DTYPES:
        return "buffer"
    low = rel.lower()
    for k, rx in KIND_RES:
        if rx.search(low):
            return k
    if len(shape) >= 3:
        return "conv"
    if len(shape) == 2:
        return "linear"
    return "other"


def block_label(kinds):
    k = set(kinds) - {"norm", "buffer", "other"}
    if "ssm" in k:
        return "ssm block (Mamba-like)" if "attention" not in k else "hybrid ssm+attention block"
    if "moe" in k and "attention" in k:
        return "transformer block (MoE)"
    if {"attention", "mlp", "conv"} <= k:
        return "conformer-like block (attention+conv+ffn)"
    if {"attention", "mlp"} <= k:
        return "transformer block"
    if "attention" in k:
        return "attention-only block"
    if "moe" in k:
        return "MoE ffn block"
    if "mlp" in k:
        return "ffn block"
    if "conv" in k:
        return "conv block"
    if "codebook" in k:
        return "codebook / quantizer"
    return "+".join(sorted(k)) or "params"


ROLE_HINTS = [  # (role, regex on one path segment); a HYPOTHESIS, the regex is printed as ``why``
    ("codec / audio tokenizer", r"(^codec$|^audio_codec$|codec_model|vocoder|mimi|snac|^dac$|encodec|vae|"
                                r"speech_tokenizer|audio_tokenizer|quantizer|code2wav|token2wav|^flow$)"),
    ("vision encoder", r"^(visual|vision.*|vpm|vit|siglip.*|image_encoder)$"),
    ("speech generator (talker / TTS)", r"(tts|talker|speech_decoder|audio_decoder|depformer|depth|acoustic)"),
    ("audio encoder (perception)", r"(perception|audio_tower|audio_encoder|whisper|conformer|^apm$|feature_extractor)"),
    ("encoder (input modality not determined)", r"^encoder$"),
    ("projection / bridge", r"(proj$|projector|adapter|connector|bridge|modality|mlp1|aligner)"),
    ("language model backbone", r"(llm|thinker|language_model|lm$|^model$|backbone|transformer$|decoder$|"
                                r"text_model|gpt)"),
    ("output head", r"(head$|lm_head|function_head)"),
    ("embeddings", r"(embed|wte|token_embd)"),
]


CODEC_UNIT = re.compile(r"(tokenizer|codec|vocoder|mimi|snac|dac|vae|code2wav|token2wav)", re.I)


GENERIC_ROLES = {"language model backbone", "output head", "projection / bridge", "embeddings"}


def role_hint(name, unit=""):
    """Most specific path segment wins, except that a generic role (backbone, head, projection, embeddings) under
    an ancestor with a modality role (talker, codec, audio/vision encoder) takes the ancestor's role. A whole unit
    named like a codec/tokenizer makes everything inside a codec."""
    if CODEC_UNIT.search(os.path.basename(unit)):
        return ev("codec / audio tokenizer", "HYPOTHESIS", why=f"checkpoint unit {unit!r} named like a codec")
    segs = name.lower().split(".")
    found = []  # (index, role, seg, rx) from most specific to least
    for i in range(len(segs), 0, -1):
        seg = segs[i - 1]
        for role, rx in ROLE_HINTS:
            if re.search(rx, seg):
                found.append((i, role, seg, rx))
                break
    if not found:
        return None
    _, role, seg, rx = found[0]
    if role in GENERIC_ROLES:
        anc = next((f for f in found[1:] if f[1] not in GENERIC_ROLES), None)
        if anc:
            return ev(anc[1], "HYPOTHESIS", why=f"{seg!r} is generic; ancestor segment {anc[2]!r} matches /{anc[3]}/")
    return ev(role, "HYPOTHESIS", why=f"path segment {seg!r} matches /{rx}/")


# --- tree ----------------------------------------------------------------------------------------------------------
def _new(name, path):
    return {"name": name, "path": path, "params": 0, "bytes": 0, "n_tensors": 0, "dtypes": {}, "children": {},
            "tensors": []}


def build_tree(tensors):
    root = _new("", "")
    for t in tensors:
        parts = t["name"].split(".")
        node, n = root, numel(t["shape"])
        chain = [root]
        for i, seg in enumerate(parts[:-1]):
            node = node["children"].setdefault(seg, _new(seg, ".".join(parts[: i + 1])))
            chain.append(node)
        node["tensors"].append({"name": parts[-1], "shape": t["shape"], "dtype": t["dtype"], "params": n})
        for c in chain:
            c["params"] += n
            c["bytes"] += t["nbytes"] or 0
            c["n_tensors"] += 1
            c["dtypes"][t["dtype"]] = c["dtypes"].get(t["dtype"], 0) + n
    return root


def _leaves(node, prefix=""):
    for t in node["tensors"]:
        yield (prefix + t["name"], t)
    for name, ch in node["children"].items():
        yield from _leaves(ch, prefix + name + ".")


def _signature(node):
    return tuple(sorted((rel, tuple(t["shape"]), t["dtype"]) for rel, t in _leaves(node)))


def _kinds(node, prefix=""):
    return sorted({leaf_kind(prefix + rel, t["shape"], t["dtype"]) for rel, t in _leaves(node)})


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def finalize(node, depth=0):
    """Convert the dict tree to sorted lists; collapse numeric children into typed repeated-block groups."""
    kids = node.pop("children")
    out = {k: node[k] for k in ("name", "path", "params", "bytes", "n_tensors")}
    out["dtypes"] = dict(sorted(node["dtypes"].items()))
    if node["tensors"]:
        out["tensors"] = sorted(node["tensors"], key=lambda t: t["name"])
    numeric = {k: v for k, v in kids.items() if k.isdigit()}
    if len(numeric) >= 2:
        groups = collections.OrderedDict()
        for idx in sorted(numeric, key=int):
            groups.setdefault(_signature(numeric[idx]), []).append(int(idx))
        blocks, pattern = [], {}
        for letter, (sig, idxs) in zip(LETTERS, groups.items()):
            first = numeric[str(idxs[0])]
            kinds = _kinds(first, f"{node['name']}.{idxs[0]}." if node["name"] else "")
            blocks.append({
                "type": letter, "count": len(idxs), "indices": idxs,
                "params_each": first["params"], "params_total": first["params"] * len(idxs),
                "label": ev(block_label(kinds), "HYPOTHESIS", why=f"leaf kinds {kinds}"),
                "template": finalize(first, depth + 1),
            })
            for i in idxs:
                pattern[i] = letter
        out["repeated"] = {
            "count": len(numeric), "types": blocks,
            "pattern": "".join(pattern[i] for i in sorted(pattern)),
        }
    rest = [finalize(v, depth + 1) for k, v in sorted(kids.items()) if k not in numeric or len(numeric) < 2]
    if rest:
        out["children"] = rest
    return out


# --- components, widths, bridges ------------------------------------------------------------------------------------
def components(tree, total, min_share=0.01, max_depth=3):
    """Nodes worth a row in a summary: skip single-child wrappers, keep anything above min_share."""
    rows = []

    def walk(n, depth):
        kids = n.get("children", [])
        if n is not tree and n["params"] >= min_share * total:
            rows.append((depth, n))
        if depth >= max_depth:
            return
        for c in kids:
            walk(c, depth + (0 if n is tree else 1))

    walk(tree, 0)
    return rows


def structure_hashes(node):
    """exact: relative names + shapes + dtypes; shapes: multiset of (shape, dtype) only (renamed copies match)."""
    import hashlib
    rows = []

    def walk(n, pre):
        for t in n.get("tensors", []):
            rows.append((pre + t["name"], tuple(t["shape"]), t["dtype"]))
        for c in n.get("children", []):
            walk(c, pre + c["name"] + ".")
        rep = n.get("repeated")
        if rep:
            for b in rep["types"]:
                for i in b["indices"]:
                    walk(b["template"], f"{pre}{i}.")
    walk(node, "")
    exact = hashlib.sha256(json.dumps(sorted(rows)).encode()).hexdigest()[:16]
    shapes = hashlib.sha256(json.dumps(sorted((r[1], r[2]) for r in rows)).encode()).hexdigest()[:16]
    return exact, shapes


def dominant_width(node):
    cnt = collections.Counter()

    def walk(n):
        for t in n.get("tensors", []):
            if len(t["shape"]) == 2:
                cnt.update(t["shape"])
        for c in n.get("children", []):
            walk(c)
        for b in (n.get("repeated") or {}).get("types", []):
            for _ in range(b["count"]):
                walk(b["template"])

    walk(node)
    if not cnt:
        return None
    best = max(cnt.values())
    return min(d for d, c in cnt.items() if c == best)  # ties (e.g. a lone [vocab, hidden] matrix): smaller dim


BRIDGE_NAME = re.compile(r"(proj|projector|adapter|connector|bridge|modality|aligner|linear|mlp1|fc)", re.I)


def _is_anc(a, b):
    return b == a or b.startswith(a + ".")


def _match(widths, w, host):
    """Most specific components of width w that neither contain nor sit inside the tensor's host module."""
    c = [p for p, x in widths.items() if x == w and not _is_anc(p, host) and not _is_anc(host, p)]
    return sorted(p for p in c if not any(q != p and _is_anc(p, q) for q in c))


def find_bridges(comps):
    """2-D tensors whose shape is [width(Y), width(X)] for two sibling components X, Y: candidate swap seams."""
    widths = {}
    for _, n in comps:
        w = dominant_width(n)
        if w:
            widths[n["path"]] = w
    out = []
    for _, n in comps:
        def walk(m):
            for t in m.get("tensors", []):
                if len(t["shape"]) != 2 or t["shape"][0] == t["shape"][1]:
                    continue
                if not BRIDGE_NAME.search(m["path"].rsplit(".", 1)[-1]):
                    continue
                a, b = t["shape"]
                src, dst = _match(widths, b, m["path"]), _match(widths, a, m["path"])
                if src and dst and src != dst:
                    out.append({"tensor": f"{m['path']}.{t['name']}", "shape": t["shape"],
                                "in_width_matches": src[:4], "out_width_matches": dst[:4]})
            for c in m.get("children", []):
                walk(c)
        walk(n)
    uniq = {b["tensor"]: b for b in out}
    return [ev(b, "HYPOTHESIS", why="non-square linear whose dims equal the dominant widths of other components")
            for _, b in sorted(uniq.items())]


# --- config & card --------------------------------------------------------------------------------------------------
CONFIG_KEYS = re.compile(
    r"(sample_rate|sampling_rate|hz|frame|fps|hop|codebook|n_q|num_quantizers|vocab|hidden_size|d_model|n_embd|"
    r"num_hidden_layers|n_layer|num_layers|num_attention_heads|num_key_value_heads|n_head|head_dim|"
    r"intermediate_size|max_position|rope|dtype|tie_word|architectures|model_type|_target_|delay|lookahead|"
    r"chunk|att_context|subsampling|n_mels|feat_in|num_experts|experts_per_tok|layers_block_type|"
    r"hybrid_override_pattern|ssm|mamba|conv_kernel|window|streaming|cache)", re.I)


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list) and obj and all(isinstance(x, (dict, list)) for x in obj):
        for i, v in enumerate(obj[:8]):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def config_facts(texts):
    facts = []
    for path in sorted(texts):
        body = texts[path]
        if body is None or not path.endswith(".json"):
            continue
        try:
            obj = json.loads(body)
        except ValueError:
            continue
        for k, v in flatten(obj):
            leaf = k.rsplit(".", 1)[-1]
            if CONFIG_KEYS.search(leaf) and not isinstance(v, dict):
                if isinstance(v, list) and len(v) > 16:
                    v = {"list_len": len(v), "head": v[:8]}
                if isinstance(v, str) and len(v) > 200:
                    v = v[:200] + "..."
                facts.append({"file": path, "key": k, "value": v})
    return facts


def card_front_matter(texts):
    body = next((v for k, v in sorted(texts.items()) if os.path.basename(k).lower() == "readme.md" and v), None)
    if not body or not body.startswith("---"):
        return {}
    fm = body.split("---", 2)[1]
    out, key = {}, None
    for line in fm.splitlines():
        m = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if m:
            key, val = m.group(1), m.group(2).strip()
            out[key] = val if val else []
        elif key and re.match(r"^\s*-\s+", line) and isinstance(out.get(key), list):
            out[key].append(line.split("-", 1)[1].strip())
    return {k: out[k] for k in ("license", "license_name", "language", "pipeline_tag", "library_name", "base_model",
                                "tags") if k in out}


# --- cross-checks config vs checkpoint ------------------------------------------------------------------------------
def cross_checks(units, facts):
    checks = []
    counts = {}
    for u in units:
        def walk(n):
            if n.get("repeated"):
                counts.setdefault(n["repeated"]["count"], []).append(f"{u['name']}:{n['path']}")
            for c in n.get("children", []):
                walk(c)
        walk(u["tree"])
    widths = {u["name"]: {dominant_width(n) for _, n in u["components"]} for u in units}
    all_widths = set().union(*widths.values()) if widths else set()
    for f in facts:
        leaf = f["key"].rsplit(".", 1)[-1]
        if not isinstance(f["value"], int) or isinstance(f["value"], bool):
            continue
        if leaf in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
            hit = counts.get(f["value"])
            checks.append(ev({"config": f"{f['file']}:{f['key']}={f['value']}",
                              "matches_repeated_blocks": hit[:4] if hit else []},
                             "OBSERVED", why="config layer count vs repeated-block counts in the checkpoint"))
        if leaf in ("hidden_size", "d_model", "n_embd"):
            checks.append(ev({"config": f"{f['file']}:{f['key']}={f['value']}",
                              "is_a_dominant_width": f["value"] in all_widths},
                             "OBSERVED", why="config width vs dominant 2-D tensor widths in the checkpoint"))
    return checks


# --- top level -----------------------------------------------------------------------------------------------------
def analyze(bundle, name=None):
    by_unit = collections.OrderedDict()
    for ck in sorted(bundle["checkpoints"], key=lambda c: c["file"]):
        by_unit.setdefault(unit_name(ck), []).append(ck)
    # units with an identical structure (names, shapes, dtypes) are variants (languages, voices): count once
    sizes = {u: sum(numel(t["shape"]) for ck in cks for t in ck["tensors"]) for u, cks in by_unit.items()}
    big = max(sizes.values(), default=0)
    variants, order = collections.OrderedDict(), []
    for uname, cks in sorted(by_unit.items(), key=lambda kv: (-sizes[kv[0]], kv[0])):
        if sizes[uname] < 0.01 * big:  # tiny units (voice presets, prompts): same tensor names = same kind
            sig = ("tiny",) + tuple(sorted({(t["name"], t["dtype"]) for ck in cks for t in ck["tensors"]}))
        else:
            sig = tuple((t["name"], tuple(t["shape"]), t["dtype"]) for ck in cks for t in ck["tensors"])
        if sig in variants:
            variants[sig][1].append(uname)
        else:
            variants[sig] = (uname, [])
            order.append(uname)
    variant_of = {v[0]: v[1] for v in variants.values()}
    units = []
    for uname in order:
        cks = by_unit[uname]
        tensors = [t for ck in cks for t in ck["tensors"]]
        tree = finalize(build_tree(tensors))
        total = tree["params"]
        comps = components(tree, total)
        comp_rows = []
        for depth, n in comps:
            h_exact, h_shapes = structure_hashes(n)
            comp_rows.append({"depth": depth, "path": n["path"], "params": n["params"], "bytes": n["bytes"],
                              "structure": {"exact": h_exact, "shapes": h_shapes},
                              "share": round(n["params"] / total, 4) if total else 0,
                              "dtypes": n["dtypes"], "width": dominant_width(n),
                              "role": role_hint(n["path"], uname),
                              "repeated": ({"count": n["repeated"]["count"], "pattern": n["repeated"]["pattern"],
                                            "types": [{"type": b["type"], "count": b["count"],
                                                       "label": b["label"]["value"],
                                                       "params_each": b["params_each"]}
                                                      for b in n["repeated"]["types"]]}
                                           if n.get("repeated") else None)})
        meta = {}
        for ck in cks:
            meta.update({k: v for k, v in (ck.get("metadata") or {}).items()})
        units.append({
            "name": uname,
            "structure": dict(zip(("exact", "shapes"), structure_hashes(tree))),
            "variants": variant_of[uname],
            "files": [{"file": ck["file"], "format": ck["format"], "size": ck["size"], "sha256": ck.get("sha256"),
                       "header_sha256": ck.get("header_sha256")} for ck in cks],
            "format": cks[0]["format"],
            "params": ev(total, "OBSERVED", why="sum of tensor shapes in checkpoint headers"),
            "bytes": tree["bytes"],
            "dtypes": tree["dtypes"],
            "n_tensors": tree["n_tensors"],
            "file_metadata": {k: v for k, v in sorted(meta.items()) if not isinstance(v, dict) or len(v) < 8},
            "components": comp_rows,
            "bridges": find_bridges(comps),
            "tree": tree,
            "_components": comps,
        })
    facts = config_facts(bundle["texts"])
    checks = cross_checks([{"name": u["name"], "tree": u["tree"], "components": u["_components"]} for u in units],
                          facts)
    for u in units:
        u.pop("_components")
    card = card_front_matter(bundle["texts"])
    remote_code = sorted(p for p, v in bundle["texts"].items() if p.endswith(".py"))
    src = bundle["source"]
    report = {
        "schema_version": SCHEMA_VERSION,
        "model": name or src.get("hf_repo") or "unnamed",
        "source": src,
        "summary": summary_card(units, facts, card, remote_code),
        "units": units,
        "config_facts": facts,
        "cross_checks": checks,
        "model_card": {k: ev(v, "REPORTED", source="README.md front matter") for k, v in card.items()},
        "files": bundle["files"],
        "skipped": bundle["skipped"],
        "remote_code_files": remote_code,
        "not_observable_statically": NOT_OBSERVABLE,
    }
    return report


NOT_OBSERVABLE = [
    "which modules actually run for a given input (needs a trace: `mynah-inspect trace`)",
    "data flow between components: static names and shapes only suggest it (bridges are HYPOTHESIS)",
    "weight tying: tied tensors are usually stored once; only config flags (tie_word_embeddings) say so",
    "frozen vs trained components: not stored in inference checkpoints",
    "streaming behaviour, cache sizes and lifetimes, control tokens' semantics: need source reading + trace",
    "numerics of custom kernels / compiled graphs (CUDA graphs, torch.compile) under hooks",
    "pickle checkpoints (.nemo/.pt/.bin): listed, never loaded",
]


def summary_card(units, facts, card, remote_code):
    total = sum(u["params"]["value"] for u in units)
    dt = collections.Counter()
    for u in units:
        dt.update(u["dtypes"])

    def fact(*keys):
        seen = {}
        for f in facts:
            if f["key"].rsplit(".", 1)[-1] in keys and not isinstance(f["value"], (dict, list)):
                seen.setdefault(json.dumps(f["value"]), f)
        if not seen:
            return ev(None, "UNKNOWN")
        vals = [json.loads(k) for k in seen]
        return ev(vals[0] if len(vals) == 1 else vals, "OBSERVED",
                  source="; ".join(f"{f['file']}:{f['key']}" for f in seen.values()))

    moe = any("MoE" in t["label"] for u in units for r in u["components"] if r.get("repeated")
              for t in r["repeated"]["types"])
    return {
        "params_total": ev(total, "OBSERVED", why="sum over all checkpoint units"),
        "params_active": (ev(None, "UNKNOWN", why="MoE detected: active count needs routing config")
                          if moe else ev(total, "HYPOTHESIS", why="no MoE block detected, so all params are dense")),
        "precision": ev(dict(dt.most_common()), "OBSERVED", why="params per stored dtype"),
        "checkpoint_bytes": ev(sum(f["size"] or 0 for u in units for f in u["files"]), "OBSERVED"),
        "units": ev([u["name"] + (f" (+{len(u['variants'])} identical variants)" if u["variants"] else "")
                     for u in units], "OBSERVED", why="identical-structure checkpoints counted once"),
        "audio_sample_rate": fact("sample_rate", "sampling_rate", "output_sample_rate", "input_sample_rate"),
        "codec_num_codebooks": fact("num_quantizers", "n_q", "num_codebooks", "n_codebooks", "num_code_groups"),
        "codec_codebook_size": fact("codebook_size", "codebook_dim_size"),
        "frame_seconds_or_rate": fact("frame_length", "frame_rate", "fps", "frame_hz", "token_rate"),
        "languages": ev(card.get("language"), "REPORTED", source="model card") if card.get("language")
        else ev(None, "UNKNOWN"),
        "license": ev(card.get("license_name") or card.get("license"), "REPORTED", source="model card")
        if card.get("license") else ev(None, "UNKNOWN"),
        "requires_remote_code": ev(bool(remote_code), "OBSERVED", why=f"{len(remote_code)} .py files in the repo"),
        "streaming_support": ev(None, "UNKNOWN", why="needs source reading + temporal trace"),
        "kv_cache": ev(None, "UNKNOWN", why="attention blocks imply a KV cache at inference; size/lifetime need a "
                                            "trace"),
        "trainable_components": ev(None, "UNKNOWN", why="not stored in inference checkpoints"),
        "hardware_benchmark": ev(None, "UNKNOWN", why="profile mode not run"),
    }
