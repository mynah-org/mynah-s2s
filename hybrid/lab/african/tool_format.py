"""Tool schemas exactly as the server hands them to the chat template, for training and offline evaluation.

The server registers the tenant's tools (tenant_furniture.json by default) in its ToolRegistry and passes them to
the template in the OpenAI shape ``{"type": "function", "function": {name, description, parameters}}``, in the
tenant's order; the Qwen3.5 template prints each schema verbatim (``tool | tojson``) inside ``<tools>``. A LoRA
trained on another shape or order sees a different system prompt from the one it is served with.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TENANT = ROOT / "labs" / "multilingual" / "scripts" / "agentbench" / "tenant_furniture.json"


def openai_tools(schemas) -> list:
    """Any list of tool schemas (bare {name, description, parameters} or already wrapped) in the server's shape and
    key order, so the template renders the same text (pure)."""
    out = []
    for s in schemas:
        f = s.get("function", s)
        out.append({"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                                     "parameters": f.get("parameters", {})}})
    return out


def served_tools(tenant=None) -> list:
    """The tenant's tools as the server offers them (its order, its descriptions, the OpenAI shape)."""
    spec = json.loads(Path(tenant or TENANT).read_text())
    return openai_tools(spec["tools"])
