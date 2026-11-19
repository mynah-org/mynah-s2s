#!/usr/bin/env python3
"""Probe AfriqueQwen3.5-4B-50Langs with OmniASR CTC transcripts + European controls."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

AFR = [
    # language, code, question, source
    ("Swahili", "swh_Latn", "Maandishi haya yanazungumzia nini? Jibu kwa Kiswahili.", "3b"),
    ("Shona", "sna_Latn", "Chinyorwa ichi chiri kutaura nezvei? Pindura nechiShona.", "3b"),
    ("Luganda", "lug_Latn", "Ekiwandiiko kino kyogera ku ki? Ddamu mu Luganda.", "3b"),
    ("Nigerian Pidgin", "pcm", "Wetin dis text dey talk about? Answer for Nigerian Pidgin.", "1b"),
]
EUR = [
    ("Italian", "ita_Latn", "Di cosa parla questo testo? Rispondi in italiano.",
     "Il negozio apre alle nove e vende divani, poltrone e tavolini."),
    ("English", "eng_Latn", "What is this text about? Answer in English.",
     "The store opens at nine and sells sofas, armchairs and small tables."),
    ("French", "fra_Latn", "De quoi parle ce texte ? Réponds en français.",
     "Le magasin ouvre à neuf heures et vend des canapés, des fauteuils et des petites tables."),
]


def prompt(language, code, question, text):
    return f"""You are a multilingual assistant. The text below is a speech-recognition transcript in {language} ({code}). It may contain recognition errors. Read it, infer the intended meaning, and answer briefly.
Text: {text}
Question: {question}
Answer:"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--asr300", default="")
    ap.add_argument("--asr1b", required=True)
    ap.add_argument("--asr3b", required=True)
    ap.add_argument("--european-only", action="store_true")
    ap.add_argument("--clean-controls", action="store_true")
    ap.add_argument("--asr-euro", default="")
    ap.add_argument("--max-new", type=int, default=80)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
        low_cpu_mem_usage=True)
    model.eval()
    rows = []
    def gen(p):
        ids = tok(p, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        with torch.inference_mode():
            out = model.generate(**ids, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return text
    results = {}
    for name in ("asr1b", "asr3b"):
        path = getattr(a, name)
        if path:
            results[name] = json.loads(Path(path).read_text())["rows"]
    if a.clean_controls:
        for lang, code, question, src in AFR:
            rr = results.get("asr" + src, [])
            key = {"Swahili":"swa","Shona":"sna","Luganda":"lug","Nigerian Pidgin":"pcm"}[lang]
            picked = [r for r in rr if r["lang"] == key][:1]
            for r in picked:
                p = prompt(lang, code, question, r["ref"])
                out = gen(p)
                rows.append({"kind":"african_clean","language":lang,"code":code,"asr":src.upper(),"asr_id":r.get("id"),
                             "reference":r.get("ref"),"prompt":p,"output":out})
                print(f"[{lang} clean] {out[:300]}\n", flush=True)
    elif not a.european_only:
        for lang, code, question, src in AFR:
            rr = results.get("asr" + src, [])
            key = {"Swahili":"swa","Shona":"sna","Luganda":"lug","Nigerian Pidgin":"pcm"}[lang]
            picked = [r for r in rr if r["lang"] == key]
            for r in picked[:2]:
                p = prompt(lang, code, question, r["hyp"])
                out = gen(p)
                rows.append({"kind":"african","language":lang,"code":code,"asr":src.upper(),"asr_id":r.get("id"),
                             "asr_wer":r.get("wer"),"asr_hyp":r["hyp"],"reference":r.get("ref"),
                             "prompt":p,"output":out})
                print(f"[{lang} {src}] {out[:300]}\n", flush=True)
    if not a.asr_euro:
        for lang, code, question, text in EUR:
            p = prompt(lang, code, question, text)
            out = gen(p)
            rows.append({"kind":"european_clean","language":lang,"code":code,"text":text,"prompt":p,"output":out})
            print(f"[{lang} clean] {out[:300]}\n", flush=True)
    if a.asr_euro:
        euro_rows = json.loads(Path(a.asr_euro).read_text())["rows"]
        for lang, code, question, _ in EUR:
            key = {"Italian":"ita","English":"eng","French":"fra"}[lang]
            for r in [x for x in euro_rows if x["lang"] == key and x["hyp"].strip()][:2]:
                p = prompt(lang, code, question, r["hyp"])
                out = gen(p)
                rows.append({"kind":"european_asr","language":lang,"code":code,"asr_id":r.get("id"),
                             "asr_wer":r.get("wer"),"asr_hyp":r["hyp"],"reference":r.get("ref"),
                             "prompt":p,"output":out})
                print(f"[{lang} ASR] {out[:300]}\n", flush=True)
    Path(a.out).write_text(json.dumps({"model":a.model,"rows":rows}, ensure_ascii=False, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
