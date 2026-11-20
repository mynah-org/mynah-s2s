from frankenstein2.lab import chat_vector as C

L = "model.language_model.layers.7."


def test_module_kinds_and_layers():
    assert C.module_kind(L + "linear_attn.in_proj_qkv.weight") == "linear_attn"
    assert C.module_kind(L + "self_attn.q_proj.weight") == "self_attn"
    assert C.module_kind(L + "mlp.down_proj.weight") == "mlp"
    assert C.module_kind(L + "input_layernorm.weight") == "norm"
    assert C.module_kind("model.language_model.embed_tokens.weight") == "embed"
    assert C.layer_of(L + "mlp.up_proj.weight") == 7 and C.layer_of("model.language_model.norm.weight") == -1


def test_only_and_skip_select_tensors():
    e, m, a = "model.language_model.embed_tokens.weight", L + "mlp.up_proj.weight", L + "self_attn.q_proj.weight"
    assert all(C.selected(x, "", "") for x in (e, m, a))
    assert not C.selected(e, "", "embed_tokens") and C.selected(m, "", "embed_tokens")
    assert C.selected(m, "mlp", "") and not C.selected(a, "mlp", "")
    assert C.selected(a, "mlp,attn", "") and not C.selected(e, "mlp,attn", "")
