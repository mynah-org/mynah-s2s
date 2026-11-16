"""Pure-python tests (no torch, no network): parsers, tree/pattern analysis, renderers, source map, local collect."""
import json
import os
import struct
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mynah_inspect import analyze, render  # noqa: E402
from mynah_inspect.collect import LocalFS, collect  # noqa: E402
from mynah_inspect.formats import read_gguf_header, read_safetensors_header  # noqa: E402

DT = {"F32": 4, "BF16": 2}


def st_bytes(tensors, meta=None):
    head, off = {}, 0
    for name, shape, dtype in tensors:
        n = DT[dtype]
        for d in shape:
            n *= d
        head[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    if meta:
        head["__metadata__"] = meta
    h = json.dumps(head).encode()
    return struct.pack("<Q", len(h)) + h + b"\0" * off


def hybrid_tensors():
    t = [("enc.layers.%d.self_attn.linear_q.weight" % i, [16, 16], "F32") for i in range(2)]
    t += [("enc.layers.%d.feed_forward.linear1.weight" % i, [64, 16], "F32") for i in range(2)]
    t += [("enc.layers.%d.conv.depthwise_conv.weight" % i, [16, 1, 3], "F32") for i in range(2)]
    t += [("proj.weight", [32, 16], "F32"), ("embed_tokens.weight", [100, 32], "BF16"),
          ("lm_head.weight", [100, 32], "BF16")]
    for i, k in enumerate("MAMM"):
        if k == "M":
            t += [(f"llm.layers.{i}.mixer.A_log", [8], "F32"), (f"llm.layers.{i}.mixer.in_proj.weight", [64, 32], "F32")]
        else:
            t += [(f"llm.layers.{i}.mixer.q_proj.weight", [32, 32], "F32"),
                  (f"llm.layers.{i}.mixer.k_proj.weight", [32, 32], "F32")]
        t += [(f"llm.layers.{i}.norm.weight", [32], "F32")]
    return t


def make_repo(tmp_path):
    snap = tmp_path / "models--acme--toy" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (tmp_path / "models--acme--toy" / "refs").mkdir()
    (tmp_path / "models--acme--toy" / "refs" / "main").write_text("abc123")
    (snap / "model.safetensors").write_bytes(st_bytes(hybrid_tensors(), {"format": "pt"}))
    (snap / "config.json").write_text(json.dumps({"hidden_size": 32, "num_hidden_layers": 4, "sample_rate": 16000,
                                                  "encoder": {"d_model": 16, "n_layers": 2}}))
    (snap / "README.md").write_text("---\nlicense: apache-2.0\nlanguage:\n- en\n- it\n---\n# toy\n")
    (snap / "modeling_toy.py").write_text("raise SystemExit('must never run')\n")
    (snap / "weights.bin").write_bytes(b"pickle")
    return tmp_path / "models--acme--toy"


def test_safetensors_header_only():
    raw = st_bytes([("a.weight", [2, 3], "F32")], {"k": "v"})
    reads = []

    def read_at(o, n):
        reads.append((o, n))
        return raw[o:o + n]
    tensors, meta, sha = read_safetensors_header(read_at)
    assert tensors == [{"name": "a.weight", "shape": [2, 3], "dtype": "F32", "nbytes": 24}]
    assert meta == {"k": "v"} and len(sha) == 64
    assert max(o + n for o, n in reads) <= len(raw) - 24  # never touched tensor bytes


def gguf_bytes():
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
    kv += s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + s("a") + s("b") + s("c")
    ti = s("blk.0.attn_q.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 64, 32) + struct.pack("<IQ", 8, 0)
    return b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + kv + ti


def test_gguf_header():
    raw = gguf_bytes()
    tensors, meta = read_gguf_header(lambda o, n: raw[o:o + n])
    assert meta["general.architecture"] == "llama"
    assert meta["tokenizer.ggml.tokens"] == ["a", "b", "c"]
    assert tensors[0]["shape"] == [32, 64] and tensors[0]["dtype"] == "Q8_0"
    assert tensors[0]["nbytes"] == 64 * 32 // 32 * 34


def test_collect_and_analyze(tmp_path):
    bundle = collect(LocalFS(str(make_repo(tmp_path))))
    assert bundle["source"] == {"kind": "local", "hf_repo": "acme/toy", "revision": "abc123"}
    assert "modeling_toy.py" in bundle["texts"] and bundle["texts"]["modeling_toy.py"] is None
    assert any(s["file"] == "weights.bin" for s in bundle["skipped"])
    r = analyze.analyze(bundle)
    u = r["units"][0]
    llm = next(c for c in u["components"] if c["path"] == "llm.layers")
    assert llm["repeated"]["pattern"] == "ABAA"
    labels = {t["type"]: t["label"] for t in llm["repeated"]["types"]}
    assert "ssm" in labels["A"] and "attention" in labels["B"]
    enc = next(c for c in u["components"] if c["path"] == "enc.layers")
    assert "conformer" in enc["repeated"]["types"][0]["label"]
    seams = [b["value"]["tensor"] for b in u["bridges"]]
    assert "proj.weight" in seams
    assert r["summary"]["requires_remote_code"]["value"] is True
    assert r["summary"]["languages"]["value"] == ["en", "it"]
    assert r["summary"]["audio_sample_rate"]["value"] == 16000
    checks = {c["value"]["config"]: c["value"] for c in r["cross_checks"]}
    assert checks["config.json:num_hidden_layers=4"]["matches_repeated_blocks"] == ["model:llm.layers"]
    assert checks["config.json:encoder.n_layers=2"]["matches_repeated_blocks"] == ["model:enc.layers"]
    assert r["summary"]["params_total"]["value"] == sum(
        __import__("math").prod(s) for _, s, _ in hybrid_tensors())


def test_render_deterministic(tmp_path):
    b = collect(LocalFS(str(make_repo(tmp_path))))
    r1, r2 = analyze.analyze(b), analyze.analyze(json.loads(json.dumps(b)))
    assert render.to_json(r1) == render.to_json(r2)
    md, mm, html = render.to_markdown(r1), render.to_mermaid(r1), render.to_html(r1)
    assert "ABAA" in md and mm.startswith("flowchart") and "</script>" in html
    assert str(tmp_path) not in render.to_json(r1)  # no local paths leak into outputs


def test_source_map(tmp_path):
    from mynah_inspect.source_map import source_map
    repo = tmp_path / "src"
    repo.mkdir()
    (repo / "m.py").write_text("class M:\n    def __init__(self):\n        self.proj = Linear()\n"
                               "        self.llm = Model()\n        if self.llm == 1: pass\n")
    for c in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@e", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), *c], check=True)
    b = collect(LocalFS(str(make_repo(tmp_path))))
    meta, rows = source_map(analyze.analyze(b), str(repo))
    by = {r["attribute"]: r for r in rows}
    assert by["llm"]["hits"] == ["m.py:4  self.llm = Model()"]  # the comparison on line 5 is not an assignment
    assert by["llm"]["evidence"] == "SOURCE_VERIFIED"
    assert len(meta["commit"]) == 40 and str(repo) not in json.dumps(meta)


def test_compare(tmp_path):
    from mynah_inspect.compare import compare_md
    r = analyze.analyze(collect(LocalFS(str(make_repo(tmp_path)))))
    md = compare_md([r, r])
    assert "| params_total |" in md and "[V]" in md and "llm.layers" in md


@pytest.mark.parametrize("ext", [".nemo", ".pt"])
def test_pickle_never_parsed(tmp_path, ext):
    (tmp_path / ("x" + ext)).write_bytes(b"\x80\x04 not loaded")
    b = collect(LocalFS(str(tmp_path)))
    assert b["checkpoints"] == [] and "not parsed" in b["skipped"][0]["reason"]


def test_many_small_checkpoints_are_sampled(tmp_path):
    d = tmp_path / "voices"
    d.mkdir()
    for i in range(12):
        (d / f"v{i:02d}.safetensors").write_bytes(st_bytes([("emb", [4, 8], "F32")]))
    b = collect(LocalFS(str(tmp_path)))
    assert len(b["checkpoints"]) == 2 and "10 more similar files" in b["skipped"][0]["reason"]


def test_identical_units_become_variants(tmp_path):
    for lang in ("it", "fr", "de"):
        (tmp_path / lang).mkdir()
        (tmp_path / lang / "model.safetensors").write_bytes(st_bytes(hybrid_tensors()))
    r = analyze.analyze(collect(LocalFS(str(tmp_path))))
    assert len(r["units"]) == 1 and r["units"][0]["variants"] == ["fr", "it"]
    assert r["summary"]["params_total"]["value"] == r["units"][0]["params"]["value"]


def test_shared_structure_found_across_models(tmp_path):
    from mynah_inspect.compare import compare_md
    a = make_repo(tmp_path / "a")
    big = [("codec.layers.%d.w" % i, [1000, 600], "F32") for i in range(3)]
    for root, extra in ((tmp_path / "b", [("lm.w", [700, 700], "F32")]), (tmp_path / "c", [("x.w", [900, 900], "F32")])):
        root.mkdir()
        (root / "model.safetensors").write_bytes(st_bytes(big + extra))
    reps = [analyze.analyze(collect(LocalFS(str(p))), name=n) for p, n in ((a, "a"), (tmp_path / "b", "b"),
                                                                           (tmp_path / "c", "c"))]
    md = compare_md(reps)
    shared = md.split("## Shared structures")[1].split("## Components")[0]
    assert "`b` · `model:codec`" in shared and "`c` · `model:codec`" in shared
    assert "model:codec.layers" not in shared  # implied by the shared parent
    assert "`a`" not in shared


def test_generic_role_inherits_modality_ancestor():
    assert analyze.role_hint("tts_model.tts_model.backbone")["value"].startswith("speech generator")
    assert analyze.role_hint("stt_model.llm")["value"] == "language model backbone"
    assert analyze.role_hint("thinker.audio_tower")["value"] == "audio encoder (perception)"
    assert analyze.role_hint("decoder", "speech_tokenizer")["value"].startswith("codec")
    assert analyze.role_hint("tts_model.audio_codec")["value"].startswith("codec")
    assert analyze.role_hint("talker.codec_head")["value"].startswith("speech generator")


def test_graph_view_lanes_stages_and_seam(tmp_path):
    from mynah_inspect.graph import graph_view
    r = analyze.analyze(collect(LocalFS(str(make_repo(tmp_path)))))
    g = graph_view(r)
    u = g["units"][0]
    ids = [l["id"] for l in u["lanes"]]
    assert all("stage" in l for l in u["lanes"])
    blocks = [n for l in u["lanes"] for n in l["nodes"] if n["type"] == "block"]
    assert {b["pattern"] for b in blocks} == {"ABAA", "AA"}
    assert all(t["ops"] for b in blocks for t in b["types"])
    assert any(e.get("from") == "proj" or e.get("to") == "proj" for e in u["edges"]), (ids, u["edges"])
    html = render.to_html(r)
    assert "__GRAPH__" not in html and "__DATA__" not in html and str(tmp_path) not in html
