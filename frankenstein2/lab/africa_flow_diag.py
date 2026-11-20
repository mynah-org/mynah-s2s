"""Where a served scenario fails: the ASR, the LLM, or the entities. The demo scenarios (restaurant, weather, travel)
are replayed offline through the LLM alone, with the scenario's real tools and the server's system prompt, turn by
turn, in several conditions:

    clean    the translated caller lines as written                  -> fails here = the LLM
    asr      what Omni CTC heard of the recorded caller lines          -> fails only here = the ASR
    en       the English lines, session language English               -> the flow itself, without the language
    local    weather with African cities (Nairobi, Lagos) for New York and London -> entity familiarity

    python frankenstein2/lab/africa_flow_diag.py --model lora5=DIR [--model qwen35=DIR] --samples E2E_DIR \
        --omni W.safetensors --omni-tokens T.txt --out report.json

A scenario passes when its tools were called as the flow needs (scenario_ok); each run keeps the calls, arguments,
results and replies for reading. GPU, the engine's Python (our own int8 Qwen engine, one slot).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
LANGS = "sw,sn,lg,zu,xh,ha,ig,yo,rw,am"
LOCAL = {"New York": "Nairobi", "London": "Lagos"}


def localize(text: str) -> str:
    """The weather lines with African cities instead of New York and London (pure)."""
    for a, b in LOCAL.items():
        text = text.replace(a, b)
    return text


def scenario_ok(sc: str, calls: list) -> tuple:
    """(passed, why) from the calls [{"name", "args", "result"}] of one replayed dialogue (pure)."""
    names = [c["name"] for c in calls]
    ok_res = [c for c in calls if '"error"' not in str(c.get("result", ""))]
    if sc == "restaurant":
        booked = [c for c in ok_res if c["name"] == "book_table" and '"booked": true' in str(c.get("result"))]
        if "check_availability" not in names:
            return False, "no check_availability"
        return (True, "booked") if len(booked) == 1 else (False, f"booked {len(booked)}")
    if sc == "weather":
        n = sum(1 for c in ok_res if c["name"] == "get_weather")
        return (n >= 2, f"get_weather x{n}")
    if sc == "travel":
        conv = [c for c in ok_res if c["name"] == "convert_currency"]
        amt = [c["args"].get("amount") for c in conv]
        ok = bool(conv) and any(str(a).strip() in ("500", "500.0") for a in amt) and "get_weather" in names
        return ok, f"convert {amt} weather {'get_weather' in names}"
    return False, "unknown scenario"


def system_and_tools(sc_id: str, lang: str) -> tuple:  # pragma: no cover - lab imports
    """The system prompt and tools exactly as the server builds them for a scenario session (build.qwen_factory)."""
    sys.path.insert(0, str(ROOT / "frankenstein"))
    for d in ("agentbench", "multilingual"):
        sys.path.insert(0, str(ROOT / "labs" / "multilingual" / "scripts" / d))
    from e1.tools_bench import POLICY as P1
    from frankenstein_s2s.lang import with_language
    from frankenstein2 import scenarios as SC
    from frankenstein2.llm.nano import BRIEF, POLICY
    from frankenstein2.server.build import session_lang
    policy = {**P1, **POLICY}
    sc, L = SC.SCENARIOS[sc_id], session_lang(lang)
    system = (with_language(sc.system_prompt, L) + "\n" + policy.get(lang, policy["en"]) + "\n"
              + BRIEF.get(lang, BRIEF["en"]) + "\n" + SC.TOOL_RULE.get(lang, SC.TOOL_RULE["en"]))
    tools = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                               "parameters": t.parameters}} for t in sc.tools]
    return system, tools, {t.name: SC.timed(t.handler) for t in sc.tools}


def gen_text(events) -> str:
    """The text of one engine generation: the final event's full text, else the joined deltas (pure)."""
    deltas = []
    for e in events:
        if e.get("done"):
            return e.get("text", "".join(deltas))
        deltas.append(e.get("text", ""))
    return "".join(deltas)


def replay(eng, lang, sc_id, lines, max_rounds=3):  # pragma: no cover - model run
    from frankenstein2.llm.qwen import parse_calls, reply_reminder
    system, tools, handlers = system_and_tools(sc_id, lang)
    msgs = [{"role": "system", "content": system}]
    calls, replies = [], []
    s = eng.open()
    try:
        for line in lines:
            msgs.append({"role": "user", "content": line})
            for _ in range(max_rounds):
                text = gen_text(eng.generate(s, eng.chat_ids(msgs, tools=tools), max_new=256))
                found = parse_calls(text)
                if not found:
                    msgs.append({"role": "assistant", "content": text.strip()})
                    replies.append(text.strip()[:200])
                    break
                msgs.append({"role": "assistant", "content": text.strip()})
                for c in found:
                    fn = handlers.get(c["name"])
                    res = fn(c["arguments"]) if fn else json.dumps({"error": f"no tool {c['name']}"})
                    calls.append({"name": c["name"], "args": c["arguments"], "result": str(res)[:200]})
                    msgs.append({"role": "tool", "content": f"{res}\n{reply_reminder(lang)}" if lang != "en" else res})
    finally:
        eng.close(s)
    return calls, replies


def asr_texts(samples: Path, omni: str, tokens: str, precision: str = "bf16") -> dict:  # pragma: no cover - model run
    """{caller line text: what Omni heard} for the recorded African caller lines."""
    from math import gcd
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from frankenstein2.omni.torch_asr import OmniTorchASR
    man = json.loads((samples / "manifest.json").read_text())
    asr = OmniTorchASR(omni, tokens, device="cuda", precision=precision)
    out = {}
    for text, f in man["lines"].items():
        x, sr = sf.read(samples / f, dtype="float32")
        x = x if x.ndim == 1 else x.mean(1)
        g = gcd(16000, sr)
        out[text] = asr(resample_poly(x, 16000 // g, sr // g).astype(np.float32)).strip()
    asr.close()
    return out


def main():  # pragma: no cover - model run
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="TAG=checkpoint dir (repeatable)")
    ap.add_argument("--langs", default=LANGS)
    ap.add_argument("--scenarios", default="restaurant,weather,travel")
    ap.add_argument("--samples", default="", help="the African part of the e2e samples (for the asr condition)")
    ap.add_argument("--omni", default=""); ap.add_argument("--omni-tokens", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from frankenstein2 import scenarios as SC
    from frankenstein2.llm.qwen_own import QwenOwn
    heard = asr_texts(Path(a.samples), a.omni, a.omni_tokens) if a.samples else {}
    langs = [x for x in a.langs.split(",") if x]
    rows = []
    for spec in a.model:
        tag, path = spec.split("=", 1)
        eng = QwenOwn(path, device="cuda", mode="int8", slots=1, max_len=8192)
        for sc in [x for x in a.scenarios.split(",") if x]:
            demo = SC.SCENARIOS[sc].demo
            runs = [("en", "en", demo["en"])]
            for lang in langs:
                if lang not in demo:
                    continue
                runs.append(("clean", lang, demo[lang]))
                if heard and all(t in heard for t in demo[lang]):
                    runs.append(("asr", lang, [heard[t] for t in demo[lang]]))
                if sc == "weather":
                    runs.append(("local", lang, [localize(t) for t in demo[lang]]))
            for cond, lang, lines in runs:
                calls, replies = replay(eng, lang, sc, lines)
                ok, why = scenario_ok(sc, calls)
                rows.append({"model": tag, "scenario": sc, "cond": cond, "lang": lang, "pass": ok, "why": why,
                             "lines": lines, "calls": calls, "replies": replies})
                print("DIAG", tag, sc, cond, lang, "PASS" if ok else "FAIL", why, flush=True)
        del eng
    summary = {}
    for r in rows:
        k = f"{r['model']}|{r['scenario']}|{r['cond']}"
        g = summary.setdefault(k, [0, 0]); g[1] += 1; g[0] += int(r["pass"])
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    for k, (p, n) in sorted(summary.items()):
        print("SUMMARY", k, f"{p}/{n}", flush=True)


if __name__ == "__main__":
    main()
