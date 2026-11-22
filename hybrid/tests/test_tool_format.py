"""The African tool LoRA trains and is evaluated on the tools exactly as the server offers them."""
import json

from hybrid.lab.african.tool_format import TENANT, openai_tools, served_tools


def test_bare_and_wrapped_schemas_render_alike():
    bare = [{"name": "f", "description": "d", "parameters": {"type": "object"}}]
    wrapped = openai_tools(bare)
    assert wrapped == [{"type": "function", "function": {"name": "f", "description": "d",
                                                         "parameters": {"type": "object"}}}]
    assert openai_tools(wrapped) == wrapped                  # idempotent
    assert json.dumps(openai_tools(bare)) == json.dumps(wrapped)


def test_served_tools_follow_the_tenant_and_the_registry_shape():
    spec = json.loads(TENANT.read_text())
    got = served_tools()
    assert [t["function"]["name"] for t in got] == [t["name"] for t in spec["tools"]]
    # the server: ToolRegistry.register -> {"function": {...}} -> e1.tools_bench.tool_schemas -> this shape
    reg = [{"function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
           for t in spec["tools"]]
    assert openai_tools(reg) == got
