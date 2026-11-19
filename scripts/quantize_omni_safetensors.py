#!/usr/bin/env python3
"""Quantize an Omni safetensors master (bf16) to packed int8/int4 safetensors.

Only linear weights are quantized; convolutions/layer norms stay bf16. The packed
layout is the same `QLinear` layout used by the runtime (int8: q/s; int4: q/s/z).

  python scripts/quantize_omni_safetensors.py --in omni300_official.safetensors \
      --out omni300_int4.safetensors --precision int4
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--precision", choices=["int8", "int4"], required=True); ap.add_argument("--group", type=int, default=128)
    a = ap.parse_args()
    from frankenstein2.llm.qwen_own.quant import QLinear
    state = load_file(a.inp)
    # metadata via safe_open
    from safetensors import safe_open
    with safe_open(a.inp, framework="pt") as f:
        cfg = json.loads((f.metadata() or {}).get("config", "{}"))
    out = {}
    for k, v in state.items():
        if k.endswith(".weight") and v.ndim == 2:
            q = QLinear(v, mode=a.precision, group=a.group)
            out[k.replace(".weight", ".weight_q")] = q.q
            out[k.replace(".weight", ".weight_s")] = q.s
            if a.precision == "int4":
                out[k.replace(".weight", ".weight_z")] = q.z
                out[k.replace(".weight", ".weight_group")] = torch.tensor(q.group, dtype=torch.int64)
        else:
            out[k] = v
    cfg = dict(cfg); cfg["precision"] = a.precision; cfg["quant_group"] = a.group
    save_file(out, a.out, metadata={"config": json.dumps(cfg)})
    print(json.dumps({"out": a.out, "precision": a.precision, "tensors": len(out),
                      "bytes": sum(t.numel() * t.element_size() for t in out.values())}, indent=1))


if __name__ == "__main__": main()
