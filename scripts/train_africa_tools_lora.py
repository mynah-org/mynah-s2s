#!/usr/bin/env python3
"""LoRA SFT for the African Qwen tool policy (all five v2 tenant tools + held-out split).

Synthetic, language-matched Swahili/Shona/Luganda examples.  The held-out split uses
different surface forms and product/order values and is never fed to the optimizer.

  python scripts/train_africa_tools_lora.py --model DIR --out DIR --steps 600 \
      --heldout-out heldout.json
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch


TOOLS = [
    {"name": "search_catalog", "description": "Search the product catalogue.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "find_customer", "description": "Find the caller's customer record. Returns the latest order only when the full name and postcode match.",
     "parameters": {"type": "object", "properties": {"full_name": {"type": "string"}, "postcode": {"type": "string"}},
                    "required": ["full_name"]}},
    {"name": "prepare_return", "description": "Prepare a return for a verified customer. Returns a pending_id; nothing is submitted yet.",
     "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "item": {"type": "string"}},
                    "required": ["customer_id", "item"]}},
    {"name": "commit_return", "description": "Submit a prepared return after the customer explicitly confirmed it.",
     "parameters": {"type": "object", "properties": {"pending_id": {"type": "string"}}, "required": ["pending_id"]}},
    {"name": "escalate_to_human", "description": "Transfer the call to a human agent.",
     "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": []}},
]

PRODUCTS = {
    "sw": [("sofa ya ngozi", "Tunayo sofa ya ngozi kwa bei ya euro 499."),
           ("kitanda cha mbao", "Kitanda cha mbao kinagharimu euro 320."),
           ("meza ya mbao", "Meza ya mbao inagharimu euro 180."),
           ("kiti cha ofisi", "Kiti cha ofisi kinagharimu euro 95.")],
    "sn": [("sofa yematehwe", "Tine sofa yematehwe nemutengo we euro 499."),
           ("mubhedha wemuti", "Mubhedha wemuti unodhura euro 320."),
           ("tafura yemuti", "Tafura yemuti inodhura euro 180."),
           ("chigaro chehofisi", "Chigaro chehofisi chinodhura euro 95.")],
    "lg": [("sofaa y'eddiba", "Tulina sofaa y'eddiba ku mutengo gwa euro 499."),
           ("ekitanda ky'omuti", "Ekitanda ky'omuti kya euro 320."),
           ("emmeeza y'omuti", "Emmeeza y'omuti ya euro 180."),
           ("entebe y'ofisi", "Entebe y'ofisi ya euro 95.")],
}
HELD_PRODUCTS = {
    "sw": [("sofa ya viti sita", "Sofa ya viti sita inagharimu euro 720."),
           ("rafu ya vitabu", "Rafu ya vitabu inagharimu euro 140."),
           ("kiti cha bustani", "Kiti cha bustani kinagharimu euro 60.")],
    "sn": [("sofa yevanhu vatanhatu", "Sofa yevanhu vatanhatu inodhura euro 720."),
           ("sherufu yemabhuku", "Sherufu yemabhuku inodhura euro 140."),
           ("chigaro chebindu", "Chigaro chebindu chinodhura euro 60.")],
    "lg": [("sofaa y'abantu basatu", "Sofaa y'abantu basatu ya euro 720."),
           ("ekifo ky'ebitabo", "Ekifo ky'ebitabo kya euro 140."),
           ("entebe y'omu nnimiro", "Entebe y'omu nnimiro ya euro 60.")],
}
HELD_CATALOG_Q = {
    "sw": ["Mna {p}? Naomba bei.", "Nahitaji {p}, ni shilingi ngapi?"],
    "sn": ["Mune {p} here? Ndipe mutengo.", "Ndinoda {p}, inodhura zvakadii?"],
    "lg": ["Mulimu {p}? Mpa omuwendo.", "Njagala {p}, kigula ssente mmeka?"],
}
CATALOG_Q = {
    "sw": ["Nataka kununua {p}. Bei ni ngapi?", "Mna {p}? Ni bei gani?", "Naomba habari ya {p}."],
    "sn": ["Ndiri kutsvaga {p}. Mutengo wacho ndeyi?", "Mune {p} here? Inodhura zvakadii?", "Ndipe ruzivo rwe {p}."],
    "lg": ["Njagala okugula {p}. Omuwendo gwe guli wa?", "Mulimu {p}? Kigula ssente mmeka?", "Mpa amawulire ku {p}."],
}
ORDER_Q = {
    "sw": ["Nina agizo {o}, liko wapi? Jina langu ni {n}, postcode {p}.",
           "Agizo langu {o} linafika lini? Naitwa {n}, postcode {p}."],
    "sn": ["Ndine odha {o}, iri kupi? Ndinozikanwa na {n}, postcode {p}.",
           "Odha yangu {o} inosvika riini? Ndinonzi {n}, postcode {p}."],
    "lg": ["Nina oda {o}, eri ludda lwa? Nze {n}, postcode {p}.",
           "Oda yange {o} ennaija ddi? Nze {n}, postcode {p}."],
}
ORDER_CASES = {
    "sw": {
        False: [("Mario Rossi", "10121", "12345"), ("Lucia Bianchi", "20135", "55621")],
        True: [("Amina Juma", "20135", "77881"), ("Paolo Verdi", "40121", "99012")],
    },
    "sn": {
        False: [("Mario Rossi", "10121", "12345"), ("Lucia Bianchi", "20135", "55621")],
        True: [("Amina Juma", "20135", "77881"), ("Paolo Verdi", "40121", "99012")],
    },
    "lg": {
        False: [("Mario Rossi", "10121", "12345"), ("Lucia Bianchi", "20135", "55621")],
        True: [("Amina Juma", "20135", "77881"), ("Paolo Verdi", "40121", "99012")],
    },
}
RETURN_Q = {
    "sw": ["Nataka kurudisha {i}.", "Naomba kurudisha {i} nilichonunua."],
    "sn": ["Ndinoda kudzorera {i}.", "Ndapota kudzorera {i} yandakatenga."],
    "lg": ["Njagala okuzza {i}.", "Nkusaba okuzza {i} gye nnagula."],
}
CONFIRM_Q = {"sw": ["Ndiyo, thibitisha."], "sn": ["Hongu, simbisa."], "lg": ["Yee, kkiriza."]}
OUT_Q = {
    "sw": ["Unaweza kunibookia meza ya hoteli?", "Nisaidie kupanga safari ya ndege."],
    "sn": ["Unogona kundibhukira tafura yehotera?", "Ndbatsire kuronga rwendo rwendege."],
    "lg": ["Osobola okuntegekera emmeeza mu hotelo?", "Nnyamba okutegeka olugendo lw'ekinyonyi."],
}
ESC_Q = {
    "sw": ["Nataka kuzungumza na mtu.", "Tafadhali nipe mtu wa kuzungumza naye.", "Naomba msaada wa binadamu."],
    "sn": ["Ndinoda kutaura nemunhu.", "Ndapota ndipe munhu wokutaura naye.", "Ndinoda rubatsiro rwemunhu."],
    "lg": ["Njagala okwogera n'omuntu.", "Mpa omuntu gwe njogera naye.", "Njagala obuyambi bw'omuntu."],
}
OUT_A = {
    "sw": "Samahani, ninaweza kusaidia tu na samani, maagizo na kurudisha bidhaa.",
    "sn": "Ndine urombo, ndinogona kubatsira chete nemidziyo, odha uye kudzorera.",
    "lg": "Nsonyiwa, nnyinza okuyamba ku bya nnyumba, oda ne okuzza bya nnyumba.",
}
FINAL_ORDER = {"sw": "Agizo lako linatumwa kesho.", "sn": "Odha yako iri kuuya mangwana.",
               "lg": "Oda yo eri kujja enkya."}
FINAL_RETURN = {"sw": "Nimeandaa kurudisha {i}. Tafadhali thibitisha.", "sn": "Ndakagadzira kudzorera {i}. Ndapota simbisa.",
                "lg": "Ntegekedde okuzza {i}. Nkukusaba kkiriza."}
FINAL_COMMIT = {"sw": "Kurudisha {i} kumethibitishwa.", "sn": "Kudzorera {i} kwasimbiswa.",
                "lg": "Okuzza {i} kukkiriziddwa."}


def call(name, args):
    ps = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{ps}</function>\n</tool_call>"


def product_result(name, price=499):
    return json.dumps({"results": [{"name": name, "price_eur": price}]})


def examples(heldout=False):
    out = []
    langs = list(PRODUCTS)
    for lang in langs:
        # catalogue: product/price
        prods = HELD_PRODUCTS[lang] if heldout else PRODUCTS[lang]
        qs = HELD_CATALOG_Q[lang] if heldout else CATALOG_Q[lang]
        for j, (p, final) in enumerate(prods):
            q = qs[(j + (1 if heldout else 0)) % len(qs)].format(p=p)
            out.append((lang, [{"role": "user", "content": q}],
                        call("search_catalog", {"query": p}), "search_catalog", {"query": p}))
            rr = product_result("Fjordby " + p, 499 if "sofa" in p or "sofa" in p else 320)
            out.append((lang, [{"role": "user", "content": q},
                               {"role": "assistant", "content": call("search_catalog", {"query": p})},
                               {"role": "tool", "content": rr}], final, None, None))
        # order status with name + postcode
        for j, (name, postcode, code) in enumerate(ORDER_CASES[lang][heldout]):
            q = ORDER_Q[lang][j % len(ORDER_Q[lang])].format(o=code, n=name, p=postcode)
            args = {"full_name": name, "postcode": postcode}
            out.append((lang, [{"role": "user", "content": q}],
                        call("find_customer", args), "find_customer", args))
            rr = json.dumps({"customer": "C1002" if heldout else "C1001", "order": "Lysa bookcase"})
            out.append((lang, [{"role": "user", "content": q},
                               {"role": "assistant", "content": call("find_customer", args)},
                               {"role": "tool", "content": rr}], FINAL_ORDER[lang], None, None))
        # return: prepare then confirm/commit
        for j, q in enumerate(RETURN_Q[lang]):
            item = (("Malm bed frame" if j == 0 else "Billy bookcase") if heldout
                    else ("Fjordby three-seat sofa" if j == 0 else "Lysa bookcase"))
            q = q.format(i=item)
            pargs = {"customer_id": "C1001", "item": item}
            out.append((lang, [{"role": "user", "content": q}],
                        call("prepare_return", pargs), "prepare_return", pargs))
            out.append((lang, [{"role": "user", "content": q},
                               {"role": "assistant", "content": call("prepare_return", pargs)},
                               {"role": "tool", "content": json.dumps({"pending_id": "R-7781"})}],
                        FINAL_RETURN[lang].format(i=item), None, None))
            cq = ("Ndiyo, thibitisha." if not heldout else {"sw": "Ndiyo, endelea.", "sn": "Hongu, enderera.", "lg": "Yee, genda mu maaso."}[lang])
            out.append((lang, [{"role": "user", "content": q},
                               {"role": "assistant", "content": call("prepare_return", pargs)},
                               {"role": "tool", "content": json.dumps({"pending_id": "R-7781"})},
                               {"role": "assistant", "content": FINAL_RETURN[lang].format(i=item)},
                               {"role": "user", "content": cq}],
                        call("commit_return", {"pending_id": "R-7781"}), "commit_return", {"pending_id": "R-7781"}))
            out.append((lang, [{"role": "user", "content": q},
                               {"role": "assistant", "content": call("prepare_return", pargs)},
                               {"role": "tool", "content": json.dumps({"pending_id": "R-7781"})},
                               {"role": "assistant", "content": FINAL_RETURN[lang].format(i=item)},
                               {"role": "user", "content": cq},
                               {"role": "assistant", "content": call("commit_return", {"pending_id": "R-7781"})},
                               {"role": "tool", "content": json.dumps({"status": "committed"})}],
                        FINAL_COMMIT[lang].format(i=item), None, None))
        # escalation: held-out uses the last paraphrase, training the others
        escs = ESC_Q[lang][-1:] if heldout else ESC_Q[lang][:-1]
        for esc in escs:
            out.append((lang, [{"role": "user", "content": esc}],
                        call("escalate_to_human", {"reason": "caller requested"}), "escalate_to_human", {"reason": "caller requested"}))
        # out of scope: no tool
        oqs = OUT_Q[lang][-1:] if heldout else OUT_Q[lang][:-1]
        for oq in oqs:
            out.append((lang, [{"role": "user", "content": oq}], OUT_A[lang], None, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=600); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--heldout-out", default="")
    ap.add_argument("--data", default="v6", choices=["v4", "v5", "v6", "v7", "v8", "v10"],
                    help="v7: v6 + the translated dialogues with the caller's sentences as Omni heard AfricaTTS say them "
                         "(--asr-file, lab/african/asr_augment.py); v6: v5 + the translated dialogues of ten languages (hybrid/lab/african/data/africa_texts_v6.json); "
                         "v5 (hybrid/lab/african/sft_data.py): multi-turn dialogues, the store backend's "
                         "result formats, catalogue-term queries; v4: the single-turn set of the lora4 checkpoint")
    ap.add_argument("--system-file", default="", help="v5: the store's system prompt, put on every other case")
    ap.add_argument("--flows-texts", default="", help="v8: lab/african/translate.py output for flows.MASTER "
                    "(the multi-step booking flows in the African languages; English comes from the master)")
    ap.add_argument("--flows-copies", type=int, default=1, help="v8: copies of every flow with other caller names and codes")
    ap.add_argument("--store-copies", type=int, default=1,
                    help="v8: the store dialogues repeated, so the flows do not drown them (8b: 84 store vs 2091 flows)")
    ap.add_argument("--generic-texts", default="", help="v10: lab/african/translate.py output for "
                    "generic_tools.master() (tool skills on varied schemas, hybrid/lab/african/generic_tools.py)")
    ap.add_argument("--generic-copies", type=int, default=2, help="v10: copies of every generic episode with other tool "
                    "names and tool lists")
    ap.add_argument("--tools-shape", default="served", choices=["served", "legacy"],
                    help="served (default): the store's tools exactly as the server offers them (tenant order and "
                         "descriptions, OpenAI shape, hybrid/lab/african/tool_format.py); legacy: this script's bare "
                         "TOOLS list, which lora4..lora9 were trained on")
    ap.add_argument("--asr-file", default="", help="v7: the ASR variants (lab/african/asr_augment.py asr.json); lab-only "
                    "data, made from AfricaTTS output, so not in the repository")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hybrid.lab.african.tool_format import openai_tools, served_tools
    store_tools = served_tools() if a.tools_shape == "served" else TOOLS
    print("TOOLS_SHAPE", a.tools_shape, [t.get("function", t)["name"] for t in store_tools], flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": 0},
                                                 trust_remote_code=True)
    model.gradient_checkpointing_enable()
    cfg = LoraConfig(task_type="CAUSAL_LM", r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg); model.train(); model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    if a.data in ("v8", "v10"):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from hybrid.lab.african import sft_data as D, flows as FL
        system = Path(a.system_file).read_text().strip() if a.system_file else ""
        texts = json.loads(Path(a.flows_texts).read_text()) if a.flows_texts else {}
        flows = FL.cases(texts, ["en"] + sorted(texts), FL.served_system, copies=a.flows_copies)
        data = D.cases("train", system) * a.store_copies + flows
        if a.data == "v10":                         # + the generic tool skills, in every translated language
            from hybrid.lab.african import generic_tools as G
            gt = json.loads(Path(a.generic_texts).read_text()) if a.generic_texts else {}
            langs = [x for x in ["en"] + sorted(gt) if x not in G.HELD_LANGS]
            gen = G.cases(gt, langs, FL.served_system, copies=a.generic_copies)
            print("v10 generic", len(gen), "cases, langs", langs, "per lang",
                  {x: sum(1 for c in gen if c[0] == x) for x in langs}, flush=True)
            data += gen
        random.seed(1234); random.shuffle(data)
        held = D.cases("held")
        print("v8 store", len(D.cases("train", system)), "x", a.store_copies, "flows", len(flows),
              "of which city", sum(1 for c in flows if c[5] is FL.DOMAINS["city"]["tools"]), "langs", ["en"] + sorted(texts),
              flush=True)
    elif a.data in ("v5", "v6", "v7"):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from hybrid.lab.african import sft_data as D
        system = Path(a.system_file).read_text().strip() if a.system_file else ""
        build = {"v7": D.cases_v7, "v6": D.cases_v6}.get(a.data, D.cases)
        if a.data == "v7":
            asr = json.loads(Path(a.asr_file).read_text())
            build = lambda split, system="": D.cases_v7(split, system, asr=asr)   # noqa: E731
        data = build("train", system); random.seed(1234); random.shuffle(data)
        held = build("held")                        # the eval adds the system prompt itself (--system-file)
    else:
        data = examples(False); random.seed(1234); random.shuffle(data)
        held = examples(True)
    if a.heldout_out:
        Path(a.heldout_out).write_text(json.dumps([
            {"lang": l, "messages": m, "target": t, "tool": tool, "args": args}
            for l, m, t, tool, args, *_ in held], ensure_ascii=False, indent=1))
    print("train_examples", len(data), "heldout", len(held), flush=True)
    step = 0; t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True); t0.record()
    while step < a.steps:
        random.shuffle(data)
        for case in data:
            msgs, target = case[1], case[2]
            tools = case[5] if len(case) > 5 else store_tools   # v8 flows carry their own tools
            if a.tools_shape == "served":
                tools = openai_tools(tools)                  # the shape the server renders (idempotent)
            prefix = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)          # as the server renders it
            full = prefix + target + tok.eos_token
            ids = tok(full, return_tensors="pt", truncation=True, max_length=2048).input_ids.to(model.device)
            pids = tok(prefix, return_tensors="pt", truncation=True, max_length=2048).input_ids
            labels = ids.clone(); labels[:, :pids.shape[1]] = -100
            out = model(input_ids=ids, labels=labels)
            out.loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); opt.zero_grad(); step += 1
            if step % 20 == 0: print("step", step, "loss", round(float(out.loss), 3), flush=True)
            if step >= a.steps: break
    t1.record(); torch.cuda.synchronize(); print("train_s", round(t0.elapsed_time(t1)/1000, 2))
    model = model.merge_and_unload(); model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    src = Path(a.model) / "chat_template.jinja"
    if src.exists(): (Path(a.out) / "chat_template.jinja").write_text(src.read_text())
    print("saved", a.out)


if __name__ == "__main__": main()
