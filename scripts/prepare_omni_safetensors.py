#!/usr/bin/env python3
"""Official Meta OmniASR `.pt` -> our safetensors + token table (PyTorch only).

No ONNX and no onnxruntime are used. The checkpoints are the official ones, and the tokenizer must be the one of
the same release:
  v2 (Dec 2025, better CER): https://dl.fbaipublicfiles.com/mms/omniASR-CTC-{300M,1B,3B}-v2.pt
                             + omniASR_tokenizer_written_v2.model (10288 tokens)
  v1: facebook/omniASR-CTC-{300M,1B} on Hugging Face + omniASR_tokenizer.model (9812 tokens)

  python scripts/prepare_omni_safetensors.py \
    --checkpoint omniASR-CTC-1B-v2.pt --tokenizer omniASR_tokenizer_written_v2.model \
    --out omni1b_v2.safetensors --tokens-out omni_v2_tokens.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def load_official(path: str) -> dict:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    model = obj.get("model", obj)
    if not isinstance(model, dict):
        raise ValueError("checkpoint has no model state dict")
    return model


def make_state(m: dict) -> tuple[dict, dict]:
    s: dict = {}
    for i in range(7):
        p = f"encoder_frontend.feature_extractor.layers.{i}"
        s[f"fe.conv.{i}.weight"] = m[f"{p}.conv.weight"].to(torch.bfloat16)
        s[f"fe.conv.{i}.bias"] = m[f"{p}.conv.bias"].to(torch.bfloat16)
        s[f"fe.norm.{i}.weight"] = m[f"{p}.layer_norm.weight"].to(torch.bfloat16)
        s[f"fe.norm.{i}.bias"] = m[f"{p}.layer_norm.bias"].to(torch.bfloat16)
    s["post_ln.weight"] = m["encoder_frontend.post_extract_layer_norm.weight"].to(torch.bfloat16)
    s["post_ln.bias"] = m["encoder_frontend.post_extract_layer_norm.bias"].to(torch.bfloat16)
    s["model_dim_proj.weight"] = m["encoder_frontend.model_dim_proj.weight"].to(torch.bfloat16)
    s["model_dim_proj.bias"] = m["encoder_frontend.model_dim_proj.bias"].to(torch.bfloat16)
    # fairseq2 weight_norm: g [1,1,k], v [out, in/groups, k]; fold per kernel position
    g = m["encoder_frontend.pos_encoder.conv.weight_g"].float()
    v = m["encoder_frontend.pos_encoder.conv.weight_v"].float()
    s["pos_conv.weight"] = (g * v / v.norm(dim=(0, 1), keepdim=True)).to(torch.bfloat16)
    s["pos_conv.bias"] = m["encoder_frontend.pos_encoder.conv.bias"].to(torch.bfloat16)

    n_layers = 0
    while f"encoder.layers.{n_layers}.self_attn.q_proj.bias" in m:
        n_layers += 1
    hidden = int(m["encoder.layer_norm.weight"].shape[0])
    ffn = int(m["encoder.layers.0.ffn.inner_proj.bias"].shape[0])
    s["final_ln.weight"] = m["encoder.layer_norm.weight"].to(torch.bfloat16)
    s["final_ln.bias"] = m["encoder.layer_norm.bias"].to(torch.bfloat16)
    s["final_proj.weight"] = m["final_proj.weight"].to(torch.bfloat16)
    s["final_proj.bias"] = m["final_proj.bias"].to(torch.bfloat16)
    for i in range(n_layers):
        p = f"encoder.layers.{i}"
        s[f"layers.{i}.ln1.weight"] = m[f"{p}.self_attn_layer_norm.weight"].to(torch.bfloat16)
        s[f"layers.{i}.ln1.bias"] = m[f"{p}.self_attn_layer_norm.bias"].to(torch.bfloat16)
        s[f"layers.{i}.ln2.weight"] = m[f"{p}.ffn_layer_norm.weight"].to(torch.bfloat16)
        s[f"layers.{i}.ln2.bias"] = m[f"{p}.ffn_layer_norm.bias"].to(torch.bfloat16)
        for short, path in (("q_proj", "self_attn.q_proj"), ("k_proj", "self_attn.k_proj"),
                            ("v_proj", "self_attn.v_proj"), ("out_proj", "self_attn.output_proj"),
                            ("ffn1", "ffn.inner_proj"), ("ffn2", "ffn.output_proj")):
            s[f"layers.{i}.{short}.weight"] = m[f"{p}.{path}.weight"].to(torch.bfloat16)
            s[f"layers.{i}.{short}.bias"] = m[f"{p}.{path}.bias"].to(torch.bfloat16)
    cfg = {"format": "frankenstein2-omni-torch-v1", "layers": n_layers, "hidden": hidden, "ffn": ffn,
           # 16 heads in every size (300M, 1B, 3B, 7B: fairseq2's large_lv60k)
           "heads": 16, "feature": 512, "strides": [5, 2, 2, 2, 2, 2, 2],
           "vocab": int(m["final_proj.bias"].shape[0]), "sample_rate": 16000, "subsampling": 320,
           "source": "facebook/omniASR-CTC official .pt"}       # v1 (HF facebook/omniASR-CTC-*) or v2 (*-v2.pt)
    return s, cfg


def write_tokens(tokenizer: str, out: str) -> None:
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=tokenizer)
    lines = []
    for i in range(sp.get_piece_size()):
        p = sp.id_to_piece(i).replace("▁", " ")
        lines.append(f"{p} {i}")
    Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens-out", required=True)
    a = ap.parse_args()
    state, cfg = make_state(load_official(a.checkpoint))
    save_file(state, a.out, metadata={"config": json.dumps(cfg)})
    write_tokens(a.tokenizer, a.tokens_out)
    print(json.dumps({"out": a.out, "tokens": a.tokens_out, "config": cfg,
                      "params": sum(t.numel() for t in state.values())}, indent=1))


if __name__ == "__main__":
    main()
