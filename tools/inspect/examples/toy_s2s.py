"""Tiny random-weight S2S-shaped model to demonstrate static + trace + timeline end to end (CPU, seconds).

  python examples/toy_s2s.py OUT_DIR

Writes OUT_DIR/ckpt/{model.safetensors,config.json} (a fixture, ~1 MB of random numbers) and OUT_DIR/trace.json.
Then:  mynah-inspect static OUT_DIR/ckpt --out OUT_DIR/report --name toy-s2s
       mynah-inspect merge-trace OUT_DIR/report/report.json OUT_DIR/trace.json --out OUT_DIR/report
The model is not any real architecture; it only has the same *shape* of problem: a streaming encoder, a bridge,
a hybrid LM stepping one frame at a time with a cache, a talker emitting codec frames, and an unused branch.
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys

import torch
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from mynah_inspect.trace import ModuleTracer, Timeline  # noqa: E402

D_ENC, D_LM, D_TTS, VOCAB, CODES = 32, 48, 24, 64, 16


class ConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(D_ENC)
        self.depthwise_conv = nn.Conv1d(D_ENC, D_ENC, 3, padding=2, groups=D_ENC)
        self.self_attn = nn.MultiheadAttention(D_ENC, 2, batch_first=True)
        self.feed_forward = nn.Sequential(nn.Linear(D_ENC, 2 * D_ENC), nn.SiLU(), nn.Linear(2 * D_ENC, D_ENC))

    def forward(self, x):
        h = self.norm(x)
        x = x + self.depthwise_conv(h.transpose(1, 2))[..., : h.shape[1]].transpose(1, 2)
        x = x + self.self_attn(x, x, x, need_weights=False)[0]
        return x + self.feed_forward(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_encode = nn.Conv1d(8, D_ENC, 4, stride=4)
        self.layers = nn.ModuleList([ConvBlock() for _ in range(2)])

    def forward(self, mel):
        x = self.pre_encode(mel).transpose(1, 2)
        for layer in self.layers:
            x = layer(x)
        return x


class SSMMixer(nn.Module):  # names only resemble Mamba; it is a gated recurrence
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(D_LM, 2 * D_LM)
        self.A_log = nn.Parameter(torch.zeros(D_LM))
        self.out_proj = nn.Linear(D_LM, D_LM)

    def forward(self, x, state):
        u, g = self.in_proj(x).chunk(2, -1)
        state = torch.exp(-torch.exp(self.A_log)) * state + u
        return self.out_proj(state * torch.sigmoid(g)), state


class AttnMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(D_LM, D_LM) for _ in range(4))

    def forward(self, x, cache):
        cache.append((self.k_proj(x), self.v_proj(x)))
        k = torch.cat([c[0] for c in cache], 1)
        v = torch.cat([c[1] for c in cache], 1)
        a = torch.softmax(self.q_proj(x) @ k.transpose(1, 2) / D_LM ** 0.5, -1)
        return self.o_proj(a @ v), cache


class Layer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.norm = nn.LayerNorm(D_LM)
        self.mixer = SSMMixer() if kind == "M" else AttnMixer()

    def forward(self, x, st):
        y, st = self.mixer(self.norm(x), st)
        return x + y, st


class ToyS2S(nn.Module):
    PATTERN = "MMAM"

    def __init__(self):
        super().__init__()
        self.perception = Encoder()
        self.proj = nn.Linear(D_ENC, D_LM)
        self.embed_tokens = nn.Embedding(VOCAB, D_LM)
        self.llm = nn.ModuleList([Layer(k) for k in self.PATTERN])
        self.lm_head = nn.Linear(D_LM, VOCAB, bias=False)
        self.function_head = nn.Linear(D_LM, VOCAB, bias=False)  # instantiated, unused below: shows "never run"
        self.talker = nn.ModuleDict({"text_proj": nn.Linear(D_LM, D_TTS), "backbone": nn.GRUCell(D_TTS, D_TTS),
                                     "code_head": nn.Linear(D_TTS, CODES)})


def write_safetensors(sd, path):
    header, blobs, off = {}, [], 0
    for k in sorted(sd):
        t = sd[k].detach().contiguous().to(torch.float32)
        b = t.numpy().tobytes()
        header[k] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def main(out):
    torch.manual_seed(0)
    out = pathlib.Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    m = ToyS2S().eval()
    write_safetensors(m.state_dict(), out / "ckpt" / "model.safetensors")
    (out / "ckpt" / "config.json").write_text(json.dumps({
        "model_type": "toy_s2s", "sample_rate": 16000, "frame_length": 0.08, "hidden_size": D_LM,
        "num_hidden_layers": len(ToyS2S.PATTERN), "hybrid_override_pattern": ToyS2S.PATTERN,
        "encoder": {"d_model": D_ENC, "n_layers": 2}, "num_codebooks": 1, "codebook_size": CODES}, indent=1))

    tl = Timeline()
    with torch.no_grad(), ModuleTracer(m, label="toy-s2s, 6 streaming frames, CPU") as tr:
        states = [torch.zeros(1, 1, D_LM) if k == "M" else [] for k in ToyS2S.PATTERN]
        tok, h_tts = torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, D_TTS)
        for step in range(6):
            tl.mark("audio_in", "chunk", dur_ms=80, frame=step)
            enc = m.perception(torch.randn(1, 8, 8))[:, -1:]
            x = m.proj(enc) + m.embed_tokens(tok)
            for i, layer in enumerate(m.llm):
                x, states[i] = layer(x, states[i])
            tok = m.lm_head(x).argmax(-1)
            kind = "pad" if step < 2 else ("eos" if step == 5 else "token")
            tl.mark("thinker", kind, token_id=int(tok))
            if step >= 2:
                h_tts = m.talker["backbone"](m.talker["text_proj"](x[:, 0]), h_tts)
                tl.mark("talker", "codec_frame", code=int(m.talker["code_head"](h_tts).argmax(-1)))
        tl.mark("control", "cache_reset", attn_cache_len=len(states[2]))
    (out / "trace.json").write_text(json.dumps(tr.to_json({"timeline": tl.to_json()}), indent=1, sort_keys=True))
    print(f"wrote {out}/ckpt and {out}/trace.json")


if __name__ == "__main__":
    main(sys.argv[1])
