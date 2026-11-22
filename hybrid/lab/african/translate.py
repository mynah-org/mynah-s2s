"""Translate the African profile's English master (lab/african/text_master.py) into each target language with an African
instruction model, translate every result back to English, and keep what passes text_master.accept().

    python hybrid/lab/african/translate.py --model DIR [--langs sw,zu,...] [--samples 2] [--master m.json] --out texts.json

--samples N draws N translations per string (the first greedy, the others sampled) and keeps the accepted one whose
back translation is closest to the master. Output: {lang: {key: {"text", "back", "ok", "why", "chrf"}}}; a summary
line per language (ACCEPTED lang n/total). GPU, transformers (offline data generation, not the engine).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

TO = ("Translate the following English sentence into {lang}. Keep names, product names, numbers, dates and codes "
      "exactly as written. Reply with the {lang} translation only, nothing else.\n\n{text}")
BACK = ("Translate the following {lang} sentence into English. Reply with the English translation only, nothing "
        "else.\n\n{text}")


def main():  # pragma: no cover - model run
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from hybrid.lab.african import text_master as M
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--langs", default=",".join(M.LANGS))
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", default="", help="a previous output: its accepted translations are kept, only the rest "
                    "is translated again (e.g. with more --samples)")
    ap.add_argument("--master", default="", help="a JSON {key: English text} to translate instead of the profile's "
                    "master (e.g. lab/african/unseen_tools.py --write-master)")
    a = ap.parse_args()
    master = json.loads(Path(a.master).read_text()) if a.master else M.MASTER
    # a master value is the English text, or {"text", "keep": [tokens the translation must write verbatim]}
    keep = {k: (v.get("keep") or []) if isinstance(v, dict) else [] for k, v in master.items()}
    master = {k: v["text"] if isinstance(v, dict) else v for k, v in master.items()}
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to("cuda")   # no accelerate needed
    model.eval()

    def gen(prompts, sample):
        out = []
        for i in range(0, len(prompts), a.batch):
            chunk = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
                     for p in prompts[i:i + a.batch]]
            enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                ids = model.generate(**enc, max_new_tokens=a.max_new, do_sample=sample, temperature=0.7 if sample
                                     else None, top_p=0.9 if sample else None, pad_token_id=tok.pad_token_id)
            for row in ids[:, enc["input_ids"].shape[1]:]:
                t = tok.decode(row, skip_special_tokens=True).strip()
                out.append(t.split("\n")[0].strip().strip('"'))
        return out

    prev = json.loads(Path(a.keep).read_text()) if a.keep else {}
    result = {}
    t0 = time.monotonic()
    for lang in [x for x in a.langs.split(",") if x]:
        name = M.lang_name(lang)
        done = {k: v for k, v in (prev.get(lang) or {}).items() if v.get("ok") and k in master}
        keys = [k for k in master if k not in done]
        cands = {k: [] for k in keys}
        for s in range(a.samples):
            fwd = gen([TO.format(lang=name, text=master[k]) for k in keys], sample=s > 0)
            back = gen([BACK.format(lang=name, text=t) for t in fwd], sample=False)
            for k, t, b in zip(keys, fwd, back):
                ok, why = M.accept_kept(master[k], t, b, keep[k])
                cands[k].append({"text": t, "back": b, "ok": ok, "why": why, "chrf": M.chrf(master[k], b)})
        result[lang] = dict(done)
        for k in keys:
            good = [c for c in cands[k] if c["ok"]]
            result[lang][k] = max(good or cands[k], key=lambda c: c["chrf"])
        n = sum(1 for v in result[lang].values() if v["ok"])
        print("ACCEPTED", lang, f"{n}/{len(master)}", f"(kept {len(done)})", f"{time.monotonic() - t0:.0f}s", flush=True)
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print("TRANSLATE_DONE", flush=True)


if __name__ == "__main__":
    main()
