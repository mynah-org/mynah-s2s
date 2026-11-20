"""Chat vector: move Qwen's own post-training (chat, tool calls) onto AfriqueQwen by weight arithmetic, no training.

AfriqueQwen3.5 4B 50Langs is Qwen3.5-4B-Base plus African continued pre-training; Qwen3.5-4B is the same Base plus
Qwen's post-training, which is where its tool calls come from. With delta = Qwen3.5-4B - Qwen3.5-4B-Base:

    analyze : where the delta lives (relative size per layer and per module type) and how it overlaps the African
              drift (target - Base): cosine per tensor. A delta concentrated in few modules could be moved alone.
    merge   : out = target + alpha * delta, for every tensor the three checkpoints share (the language model; the
              vision tower and MTP head that AfriqueQwen does not ship are skipped). --skip drops tensors by name
              (e.g. embed_tokens), --only keeps a subset (e.g. "mlp" or "attn").

    python frankenstein2/lab/chat_vector.py analyze --instruct Q --base B --target T [--out report.json]
    python frankenstein2/lab/chat_vector.py merge --instruct Q --base B --target T --alpha 0.5 --out DIR

The merged folder takes the target's config, tokenizer and chat template. Weight files are read one tensor at a
time (safetensors), so the peak memory is a few tensors, not three models. CPU or GPU (--device).
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
from pathlib import Path


def tensor_index(folder: str) -> dict:
    """{tensor name: safetensors file} of a checkpoint folder."""
    from safetensors import safe_open
    out = {}
    for f in sorted(glob.glob(str(Path(folder) / "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def module_kind(name: str) -> str:
    """A short module type for a tensor name (pure Python)."""
    for pat, kind in ((r"embed_tokens", "embed"), (r"lm_head", "lm_head"), (r"linear_attn", "linear_attn"),
                      (r"self_attn", "self_attn"), (r"mlp\.", "mlp"), (r"layernorm|\.norm\.", "norm")):
        if re.search(pat, name):
            return kind
    return "other"


def layer_of(name: str) -> int:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def selected(name: str, only: str, skip: str) -> bool:
    """Whether a shared tensor gets the delta (pure Python): --only / --skip are comma-separated substrings."""
    if only and not any(x in name for x in only.split(",") if x):
        return False
    return not (skip and any(x in name for x in skip.split(",") if x))


def _get(idx, name, device):
    from safetensors import safe_open
    with safe_open(idx[name], "pt", device="cpu") as h:
        return h.get_tensor(name).to(device)


def analyze(a) -> None:  # pragma: no cover - model weights
    import torch
    qi, bi, ti = tensor_index(a.instruct), tensor_index(a.base), tensor_index(a.target)
    rows = []
    for k in sorted(set(qi) & set(bi) & set(ti)):
        q, b, t = (_get(x, k, a.device).float() for x in (qi, bi, ti))
        if q.shape != b.shape or b.shape != t.shape:
            continue
        d, c = q - b, t - b
        bn = float(b.norm()) or 1.0
        cos = float(torch.nn.functional.cosine_similarity(d.flatten(), c.flatten(), dim=0)) if d.norm() and c.norm() else 0.0
        rows.append({"name": k, "kind": module_kind(k), "layer": layer_of(k), "numel": b.numel(),
                     "delta_rel": float(d.norm()) / bn, "drift_rel": float(c.norm()) / bn, "cos": cos})
    def agg(key):
        out = {}
        for r in rows:
            g = out.setdefault(r[key], {"n": 0, "w": 0, "delta": 0.0, "drift": 0.0, "cos": 0.0})
            g["n"] += 1; g["w"] += r["numel"]
            for x, y in (("delta", "delta_rel"), ("drift", "drift_rel"), ("cos", "cos")):
                g[x] += r[y] * r["numel"]
        return {k: {"tensors": g["n"], "delta_rel": round(g["delta"] / g["w"], 4),
                    "drift_rel": round(g["drift"] / g["w"], 4), "cos": round(g["cos"] / g["w"], 4)}
                for k, g in sorted(out.items(), key=lambda kv: str(kv[0]))}
    rep = {"by_kind": agg("kind"), "by_layer": agg("layer"),
           "top_delta": sorted(rows, key=lambda r: -r["delta_rel"])[:15]}
    print("BY_KIND", json.dumps(rep["by_kind"]))
    for layer, g in rep["by_layer"].items():
        print("LAYER", layer, g)
    for r in rep["top_delta"]:
        print("TOP", r["name"], round(r["delta_rel"], 4), "drift", round(r["drift_rel"], 4), "cos", round(r["cos"], 3))
    if a.out:
        Path(a.out).write_text(json.dumps({**rep, "rows": rows}, indent=1))


def merge(a) -> None:  # pragma: no cover - model weights
    from safetensors.torch import save_file
    qi, bi, ti = tensor_index(a.instruct), tensor_index(a.base), tensor_index(a.target)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    for f in Path(a.target).iterdir():                  # config, tokenizer, chat template
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy(f, out / f.name)
    tensors, moved, kept = {}, 0, 0
    for k in sorted(ti):
        t = _get(ti, k, a.device)
        if k in qi and k in bi and selected(k, a.only, a.skip):
            q, b = _get(qi, k, a.device), _get(bi, k, a.device)
            if q.shape == t.shape == b.shape:
                t = (t.float() + a.alpha * (q.float() - b.float())).to(t.dtype)
                moved += 1
            else:
                kept += 1
        else:
            kept += 1
        tensors[k] = t.contiguous().cpu()
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "chat_vector.json").write_text(json.dumps({"instruct": a.instruct, "base": a.base, "target": a.target,
                                                      "alpha": a.alpha, "only": a.only, "skip": a.skip,
                                                      "moved": moved, "kept": kept}, indent=1))
    print("MERGED", out, "alpha", a.alpha, "moved", moved, "kept", kept, flush=True)


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["analyze", "merge"])
    ap.add_argument("--instruct", required=True); ap.add_argument("--base", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--only", default=""); ap.add_argument("--skip", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    (analyze if a.step == "analyze" else merge)(a)


if __name__ == "__main__":
    main()
