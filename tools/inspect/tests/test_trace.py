"""Trace tests: need torch. Project rule: models (even tiny random ones) run only on the lab host, so these are
skipped unless MYNAH_INSPECT_TORCH=1 (set it there; CPU only: CUDA_VISIBLE_DEVICES="")."""
import json
import os
import sys

import pytest

if os.environ.get("MYNAH_INSPECT_TORCH") != "1":
    pytest.skip("torch tests run on the lab host only (MYNAH_INSPECT_TORCH=1)", allow_module_level=True)
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mynah_inspect import analyze  # noqa: E402
from mynah_inspect.trace import ModuleTracer, Timeline, merge_trace  # noqa: E402


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU())
        self.head = torch.nn.Linear(8, 2)
        self.unused = torch.nn.Linear(8, 3)

    def forward(self, x):
        return self.head(self.enc(x))


def bundle_for(model):
    tensors = [{"name": k, "shape": list(v.shape), "dtype": "F32", "nbytes": v.numel() * 4}
               for k, v in model.state_dict().items()]
    return {"source": {"kind": "local"}, "files": [], "texts": {}, "skipped": [],
            "checkpoints": [{"file": "model.safetensors", "format": "safetensors", "size": 0, "tensors": tensors}]}


def test_tracer_counts_shapes_and_unused():
    m = Net()
    with torch.no_grad(), ModuleTracer(m, label="t") as tr:
        m(torch.randn(3, 4))
        m(torch.randn(3, 4))
    t = tr.to_json()
    assert t["modules"]["enc.0"]["calls"] == 2
    assert t["modules"]["head"]["in"] == "(float32[3, 8]@cpu)"
    assert "unused" in t["instantiated"] and "unused" not in t["modules"]
    assert not m._forward_hooks and not m.head._forward_pre_hooks  # hooks removed
    merged = merge_trace(analyze.analyze(bundle_for(m)), json.loads(json.dumps(t)))
    assert merged["never_executed"] == ["unused"]
    assert "enc.0" in merged["executed"] and merged["name_mapping"] == "identity"


def test_merge_with_prefix():
    m = Net()
    wrapped = torch.nn.ModuleDict({"model": m})
    with torch.no_grad(), ModuleTracer(wrapped) as tr:
        wrapped["model"](torch.randn(1, 4))
    merged = merge_trace(analyze.analyze(bundle_for(m)), tr.to_json())
    assert merged["name_mapping"] == "-model." and merged["never_executed"] == ["unused"]


def test_container_not_reported_unused():
    m = torch.nn.ModuleDict({"blocks": torch.nn.ModuleList([torch.nn.Linear(2, 2)]), "dead": torch.nn.Linear(2, 2)})
    with torch.no_grad(), ModuleTracer(m) as tr:
        m["blocks"][0](torch.randn(1, 2))
    merged = merge_trace(analyze.analyze(bundle_for(m)), tr.to_json())
    assert merged["never_executed"] == ["dead"] and "blocks" in merged["executed"]


def test_event_cap():
    m = Net()
    with torch.no_grad(), ModuleTracer(m, max_events=5) as tr:
        for _ in range(4):
            m(torch.randn(1, 4))
    t = tr.to_json()
    assert len(t["events"]) == 5 and t["events_dropped"] > 0 and t["modules"]["head"]["calls"] == 4


def test_timeline_redacts_text():
    tl = Timeline()
    e = tl.mark("thinker", "token", text="secret words", token_id=3, obj=object())
    assert "text" not in e and e["text_len"] == 12 and e["token_id"] == 3 and "obj" not in e
    assert Timeline(keep_text=True).mark("x", "y", text="ok")["text"] == "ok"
