"""Torch implementation of the OmniASR CTC 300M/1B encoder.

The runtime consumes only safetensors weights (produced once by prepare_omni_safetensors.py); no
onnxruntime/onnx is imported here.  The graph is a wav2vec2-style convolutional frontend,
a grouped convolutional positional encoder, pre-norm transformer layers and a CTC head.

Precision is weight-only:
  bf16  plain bf16 linears
  int8  per-output-channel symmetric int8 linears (dequantised before the matmul)
  int4  per-group asymmetric int4 linears, two nibbles per byte
Convolutions and layer norms stay bf16; they are a small fraction of the parameters.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class WLinear(nn.Module):
    """Linear with optional int8/int4 weight-only storage and a bias."""

    @classmethod
    def from_qlinear(cls, q, bias: torch.Tensor | None, precision: str):
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self.out_features, self.in_features = q.out_features, q.q.shape[-1] * (2 if precision == "int4" else 1)
        self.precision = precision
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None
        self.q = q
        return self

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, precision: str = "bf16", group: int = 128):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.precision = precision
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None
        if precision == "bf16":
            self.weight = nn.Parameter(weight.to(torch.bfloat16))
        else:
            from frankenstein2.llm.qwen_own.quant import QLinear
            self.q = QLinear(weight, mode=precision, group=group)

    def move_quant(self, device):
        if self.precision != "bf16":
            q = self.q
            for name in ("w", "q", "s", "z"):
                t = getattr(q, name, None)
                if torch.is_tensor(t):
                    setattr(q, name, t.to(device))
        return self

    def forward(self, x):
        if self.precision == "bf16":
            return F.linear(x, self.weight, self.bias)
        y = self.q(x.to(torch.bfloat16))
        return y + self.bias if self.bias is not None else y


def _make_linear(s: dict, name: str, bias_name: str, precision: str, group: int):
    """bf16 master tensor or prequantized q/s/z safetensors."""
    bias = s.get(bias_name)
    if f"{name}.weight_q" in s:
        from frankenstein2.llm.qwen_own.quant import QLinear
        q = QLinear.__new__(QLinear)
        q.mode = precision
        q.q = s[f"{name}.weight_q"]
        q.s = s[f"{name}.weight_s"]
        q.z = s.get(f"{name}.weight_z")
        q.group = int(s.get(f"{name}.weight_group", group))
        q.out_features = int(q.s.shape[0])
        return WLinear.from_qlinear(q, bias, precision)
    return WLinear(s[f"{name}.weight"], bias, precision, group)


class EncoderLayer(nn.Module):
    def __init__(self, s: dict, prefix: str, hidden: int, ffn: int, heads: int, precision: str, group: int):
        super().__init__()
        self.hidden, self.heads = hidden, heads
        self.head_dim = hidden // heads
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.q_proj = _make_linear(s, f"{prefix}.q_proj", f"{prefix}.q_proj.bias", precision, group)
        self.k_proj = _make_linear(s, f"{prefix}.k_proj", f"{prefix}.k_proj.bias", precision, group)
        self.v_proj = _make_linear(s, f"{prefix}.v_proj", f"{prefix}.v_proj.bias", precision, group)
        self.out_proj = _make_linear(s, f"{prefix}.out_proj", f"{prefix}.out_proj.bias", precision, group)
        self.ffn1 = _make_linear(s, f"{prefix}.ffn1", f"{prefix}.ffn1.bias", precision, group)
        self.ffn2 = _make_linear(s, f"{prefix}.ffn2", f"{prefix}.ffn2.bias", precision, group)

    def forward(self, x: torch.Tensor, attn_mask=None) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.ln1(x)
        q = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # [B,H,T,D], scale=1/sqrt(D)
        a = a.transpose(1, 2).reshape(b, t, self.hidden)
        x = x + self.out_proj(a)
        h = self.ln2(x)
        x = x + self.ffn2(F.gelu(self.ffn1(h)))
        return x


class OmniCTCModel(nn.Module):
    def __init__(self, state: dict, cfg: dict, precision: str = "bf16"):
        super().__init__()
        self.cfg = cfg
        self.hidden = int(cfg["hidden"])
        self.ffn = int(cfg["ffn"])
        self.heads = int(cfg["heads"])
        self.layers_n = int(cfg["layers"])
        self.feature = int(cfg.get("feature", 512))
        group = int(cfg.get("group", 128))
        s = state
        self.fe_convs = nn.ModuleList()
        self.fe_norms = nn.ModuleList()
        for i in range(7):
            self.fe_convs.append(nn.Conv1d(
                s[f"fe.conv.{i}.weight"].shape[1], s[f"fe.conv.{i}.weight"].shape[0],
                kernel_size=s[f"fe.conv.{i}.weight"].shape[2], stride=int(cfg["strides"][i]),
                bias=True))
            self.fe_norms.append(nn.LayerNorm(self.feature))
        self.post_ln = nn.LayerNorm(self.feature)
        self.model_dim_proj = _make_linear(s, "model_dim_proj", "model_dim_proj.bias", precision, group)
        # the positional conv is small and dtype-sensitive: keep bf16
        self.pos_conv = nn.Conv1d(self.hidden, self.hidden, kernel_size=128, padding=64, groups=16, bias=True)
        self.layers = nn.ModuleList([
            EncoderLayer(s, f"layers.{i}", self.hidden, self.ffn, self.heads, precision, group)
            for i in range(self.layers_n)
        ])
        self.final_ln = nn.LayerNorm(self.hidden)
        self.final_proj = _make_linear(s, "final_proj", "final_proj.bias", precision, group)
        # copy the non-quantised tensors; WLinear owns the linear weights
        for i in range(7):
            self.fe_convs[i].weight.data.copy_(s[f"fe.conv.{i}.weight"])
            self.fe_convs[i].bias.data.copy_(s[f"fe.conv.{i}.bias"])
            self.fe_norms[i].weight.data.copy_(s[f"fe.norm.{i}.weight"])
            self.fe_norms[i].bias.data.copy_(s[f"fe.norm.{i}.bias"])
        self.post_ln.weight.data.copy_(s["post_ln.weight"])
        self.post_ln.bias.data.copy_(s["post_ln.bias"])
        self.pos_conv.weight.data.copy_(s["pos_conv.weight"])
        self.pos_conv.bias.data.copy_(s["pos_conv.bias"])
        for i, layer in enumerate(self.layers):
            layer.ln1.weight.data.copy_(s[f"layers.{i}.ln1.weight"])
            layer.ln1.bias.data.copy_(s[f"layers.{i}.ln1.bias"])
            layer.ln2.weight.data.copy_(s[f"layers.{i}.ln2.weight"])
            layer.ln2.bias.data.copy_(s[f"layers.{i}.ln2.bias"])
        self.final_ln.weight.data.copy_(s["final_ln.weight"])
        self.final_ln.bias.data.copy_(s["final_ln.bias"])
        self.to(torch.bfloat16)

    def move_quant(self, device):
        for m in self.modules():
            if isinstance(m, WLinear):
                m.move_quant(device)
        return self

    def forward(self, audio: torch.Tensor, lengths=None) -> torch.Tensor:
        """audio [B, N] (padded) at 16 kHz -> logits [B, T, vocab].

        lengths (samples per row) adds a key-attention mask so a padded row cannot attend
        to another row's tail. Valid frames are computed from the convolution strides.
        """
        x = audio.to(torch.bfloat16)
        if x.dim() == 2:
            x = x[:, None, :]
        for conv, ln in zip(self.fe_convs, self.fe_norms):
            x = conv(x)
            x = ln(x.transpose(1, 2)).transpose(1, 2)
            x = F.gelu(x)
        x = x.transpose(1, 2)                      # [B,T,512]
        x = self.model_dim_proj(self.post_ln(x))
        # positional convolution: [B,H,T] -> T, then back to [B,T,H]
        pos = self.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        pos = pos[:, : x.shape[1]]
        x = x + F.gelu(pos)
        attn_mask = None
        if lengths is not None:
            import torch as _t
            L = _t.as_tensor(lengths, device=x.device, dtype=_t.long)
            for k, st in zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)):
                L = (L - k) // st + 1
            valid = _t.arange(x.shape[1], device=x.device)[None, :] < L[:, None]
            attn_mask = valid[:, None, None, :]
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return self.final_proj(self.final_ln(x))


def load_model(weights: str, precision: str = "bf16") -> OmniCTCModel:
    from safetensors import safe_open
    path = Path(weights)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        cfg = json.loads(meta.get("config", "{}"))
        state = {k: f.get_tensor(k) for k in f.keys()}
    if not cfg:
        raise ValueError("safetensors has no Omni config metadata")
    file_precision = cfg.get("precision")
    if file_precision in ("bf16", "int8", "int4"):
        precision = file_precision
    group = int(cfg.get("quant_group", 128))
    model = OmniCTCModel(state, cfg, precision=precision)
    model.eval()
    return model
