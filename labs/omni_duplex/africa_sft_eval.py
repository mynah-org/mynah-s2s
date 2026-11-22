#!/usr/bin/env python3
"""Held-out tool evaluation of an African LLM (base, tool LoRA, instruct): tool choice, args, final."""
from __future__ import annotations
import argparse, json, re, string, sys
from pathlib import Path

LEX = {
    "sw": set("na ya kwa ni langu lako wewe nzuri samahani tafadhali bei agizo bidhaa".split()),
    "sn": set("ne ye kwa ndi wangu wako iwe unonzi ndapota mutengo odha zvinhu".split()),
    "lg": set("ku mu nze yo yange gwe nnyo nkukusaba omuwendo oda ebintu".split()),
}

def norm_tokens(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return s.split()

def f1(ref, hyp):
    a, b = norm_tokens(ref), norm_tokens(hyp)
    if not a or not b: return 0.0
    ca, cb = {}, {}
    for x in a: ca[x] = ca.get(x, 0) + 1
    for x in b: cb[x] = cb.get(x, 0) + 1
    hit = sum(min(ca.get(k,0), cb.get(k,0)) for k in ca)
    p, r = hit / len(b), hit / len(a)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def same_arg(got, want) -> bool:
    """An argument matches as text, or as a number when both are numbers ("100" == "100.0")."""
    g, w = str(got).strip(), str(want).strip()
    if g == w:
        return True
    try:
        return float(g) == float(w)
    except ValueError:
        return False


def parse(text):
    m = re.search(r"<function=([A-Za-z0-9_]+)>", text)
    if not m:
        return None, {}
    name = m.group(1)
    args = {k: v.strip() for k, v in re.findall(r"<parameter=([A-Za-z0-9_]+)>\s*(.*?)\s*</parameter>", text, re.S)}
    return name, args


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--heldout", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--system-file", default="", help="a system prompt put before every case (default none, as in "
                    "the LoRA training); the server's store prompt measures the served condition")
    ap.add_argument("--tools-file", default="", help="a JSON list of tool schemas offered instead of the store's "
                    "(e.g. hybrid/lab/african/unseen_tools.py: tools the LoRA never saw)")
    ap.add_argument("--tools-shape", default="served", choices=["served", "legacy"],
                    help="served (default): the tools in the shape and order the server offers them; legacy: the "
                         "training script's bare TOOLS list (how lora4..lora9 were measured)")
    a = ap.parse_args()
    system = Path(a.system_file).read_text().strip() if a.system_file else ""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from hybrid.lab.african.tool_format import openai_tools, served_tools
    from scripts.train_africa_tools_lora import TOOLS
    TOOLS = served_tools() if a.tools_shape == "served" else TOOLS
    if a.tools_file:
        TOOLS = json.loads(Path(a.tools_file).read_text())
    if a.tools_shape == "served":
        TOOLS = openai_tools(TOOLS)
    from hybrid.llm.qwen_own import QwenOwn
    rows = json.loads(Path(a.heldout).read_text())
    eng = QwenOwn(a.model, device="cuda", mode="int8", slots=1, max_len=4096)
    s = eng.open(); out = []
    for i, r in enumerate(rows):
        sysm = r.get("system") or system            # generic rows carry their own system prompt and tools
        msgs = ([{"role": "system", "content": sysm}] if sysm else []) + r["messages"]
        ids = eng.chat_ids(msgs, tools=r.get("tools") or TOOLS)
        # A final sentence is one line; a tool call necessarily contains newlines.
        stop = ("</tool_call>",) if r.get("tool") else ("\n", "</tool_call>")
        text = "".join(e.get("text", "") for e in eng.generate(s, ids, max_new=a.max_new, stop=stop))
        # The CPT model sometimes repeats the final sentence before max_new; collapse
        # an exact two-copy repetition for the language/quality measurement.
        for _ in range(3):
            n = len(text)
            if n >= 20 and text[:n//2] == text[n//2:]:
                text = text[:n//2]
        name, args = parse(text)
        expected = r.get("tool")
        if expected:
            ok_tool = name == expected
            ok_args = ok_tool and all(same_arg(args.get(k, ""), v) for k, v in (r.get("args") or {}).items())
        else:
            ok_tool = name is None and "<tool_call>" not in text
            ok_args = ok_tool
        nonempty = bool(text.strip())
        toks = norm_tokens(text)
        lang_hits = sum(1 for t in toks if t in LEX.get(r["lang"], set()))
        lang_ratio = lang_hits / max(1, len(toks))
        target = r.get("target") or ""
        target_tokens = set(norm_tokens(target))
        target_overlap = len(set(toks) & target_tokens) / max(1, len(target_tokens))
        final_f1 = f1(target, text) if (not expected and target) else None
        from hybrid.llm.qwen import grounded, result_numbers
        res_msgs = [m["content"] for m in r["messages"] if m.get("role") == "tool"]
        nums = result_numbers(res_msgs) if (not expected and res_msgs) else set()
        out.append({"i": i, "lang": r["lang"], "split": r.get("split", ""), "expected": expected,
                    "grounded": grounded(text, nums) if nums else None, "got": name, "ok_tool": ok_tool,
                    "ok_args": ok_args, "nonempty": nonempty, "final_f1": final_f1,
                    "lang_hit": (lang_hits > 0) or (target_overlap > 0),
                    "lang_ratio": round(lang_ratio, 3), "target_overlap": round(target_overlap, 3), "text": text[:300]})
        if i % 5 == 0: print(i, out[-1]["expected"], out[-1]["got"], ok_tool, ok_args, flush=True)
    eng.close(s)
    n = len(out); tool_rows = [x for x in out if x["expected"]]; final_rows = [x for x in out if not x["expected"]]
    summary = {"n": n, "tool_choice_acc": round(sum(x["ok_tool"] for x in tool_rows) / max(1, len(tool_rows)), 3),
               "tool_args_acc": round(sum(x["ok_args"] for x in tool_rows) / max(1, len(tool_rows)), 3),
               "no_tool_acc": round(sum(x["ok_tool"] for x in final_rows) / max(1, len(final_rows)), 3),
               "final_nonempty": round(sum(x["nonempty"] for x in final_rows) / max(1, len(final_rows)), 3),
               "final_f1": round(sum(x["final_f1"] or 0 for x in final_rows) / max(1, len(final_rows)), 3),
               "final_lang_hit": round(sum(x["lang_hit"] for x in final_rows) / max(1, len(final_rows)), 3),
               "tool_rows": len(tool_rows), "final_rows": len(final_rows),
               "grounded": (lambda g: round(sum(g) / len(g), 3) if g else None)(
                   [x["grounded"] for x in final_rows if x["grounded"] is not None]),
               "by_split": {sp: {"tool_choice": round(sum(x["ok_tool"] for x in tool_rows if x["split"] == sp)
                                                  / max(1, sum(1 for x in tool_rows if x["split"] == sp)), 3),
                                 "tool_args": round(sum(x["ok_args"] for x in tool_rows if x["split"] == sp)
                                                    / max(1, sum(1 for x in tool_rows if x["split"] == sp)), 3),
                                 "no_tool": round(sum(x["ok_tool"] for x in final_rows if x["split"] == sp)
                                                  / max(1, sum(1 for x in final_rows if x["split"] == sp)), 3),
                                 "n": sum(1 for x in out if x["split"] == sp)}
                            for sp in sorted({x["split"] for x in out if x["split"]})},
               "by_tool": {t: {"n": sum(x["expected"] == t for x in out),
                               "choice": sum(x["ok_tool"] and x["expected"] == t for x in out),
                               "args": sum(x["ok_args"] and x["expected"] == t for x in out)}
                           for t in sorted({x["expected"] for x in tool_rows})},
               "by_lang": {l: {"tool_choice": round(sum(x["ok_tool"] for x in tool_rows if x["lang"] == l)
                                                 / max(1, sum(1 for x in tool_rows if x["lang"] == l)), 3),
                               "no_tool": round(sum(x["ok_tool"] for x in final_rows if x["lang"] == l)
                                                / max(1, sum(1 for x in final_rows if x["lang"] == l)), 3),
                               "final_f1": round(sum(x["final_f1"] or 0 for x in final_rows if x["lang"] == l)
                                                 / max(1, sum(1 for x in final_rows if x["lang"] == l)), 3)}
                           for l in sorted({x["lang"] for x in out})}}
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": out}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__": main()
