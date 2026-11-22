"""Nemotron Nano 9B v2 (text mode) as an LLM plugin: Frankenstein v1's worker (frankenstein/e1/nano_worker.py,
imported read-only) with its tool step, schema-constrained calls and brief replies, behind the plugin interface.

``NanoShared`` = the loaded model (one per process) + precision profile:
    "bf16"          bf16 weights only
    "int4-decode"   bf16 weights for prefill + INT4 copies for the one-row decode steps (v1 G6/G8: the tool suite
                    identical to bf16); memory = bf16 + INT4
  and a lock that serialises requests across sessions (the INT4 prefill path shares a dequant scratch buffer per
  weight shape; no cross-session batching yet).
``NanoLLM`` = one session: its system prompt (tenant prompt + language policy + brief-reply rule), its tools (V2
ToolRegistry/Ledger bound handlers, wrapped by the spoken-numbers -> digits step in the session language), its own
worker thread and request queue. Text is streamed as deltas of the detokenised reply.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

from .base import wrap_tools

V1 = Path(__file__).resolve().parents[2] / "frankenstein"

# Prices and numbers in digits: the engine's text normaliser speaks them (499 -> "quattrocentonovantanove"); asked to
# write them in words, the 4B garbled some ("quarantanoncento novantanove", f2c_033).
BRIEF = {
    "it": ("Rispondi come in una telefonata: al massimo due frasi brevi, senza elenchi puntati, senza markdown e "
           "senza simboli; scrivi prezzi e numeri in cifre."),
    "fr": ("Réponds comme au téléphone : deux phrases courtes au maximum, sans listes, sans markdown ni symboles ; "
           "écris les prix et les nombres en chiffres."),
    "en": "Answer as on a phone call: at most two short sentences, no lists, no markdown, no symbols.",
}
POLICY = {
    "fr": ("Réponds toujours en français, avec des phrases courtes. N'invente jamais de noms, codes postaux, numéros "
           "de commande, dates ou statuts : utilise seulement ce que dit le client et les résultats des outils. S'il "
           "manque une information, demande-la. Avant une action qui change quelque chose, demande confirmation."),
}

# The f2 runs: asked for a product, the model said "I'm searching the catalogue, one moment" and never called the
# search tool. A tool rule in the system prompt and the decision question in the session language (both tenant-agnostic).
TOOL_RULE = {
    "it": ("Quando la risposta richiede dati che non hai (prodotti, disponibilità, prezzi, ordini, clienti), chiama "
           "prima lo strumento adatto. Non dire mai che stai cercando o controllando senza chiamare uno strumento."
           " Se il cliente chiede più prodotti, luoghi o cose, chiama lo strumento una volta per ciascuno, con le "
           "sue parole. Se uno strumento fallisce o rifiuta, dillo: non inventare mai il risultato."),
    "fr": ("Quand la réponse demande des données que tu n'as pas (produits, disponibilité, prix, commandes, clients), "
           "appelle d'abord l'outil adapté. Ne dis jamais que tu cherches ou vérifies sans appeler un outil."
           " Si le client demande plusieurs produits, lieux ou choses, appelle l'outil une fois pour chacun, avec "
           "ses mots. Si un outil échoue ou refuse, dis-le : n'invente jamais son résultat."),
    "en": ("When the answer needs data you do not have (products, availability, prices, orders, customers), call the "
           "right tool first. Never say you are searching or checking without calling a tool."
           " If the caller asks about several products, places or things, call the tool once for each, in their "
           "words. If a tool fails or refuses, say so: never invent its result."),
}
STEP_Q = ("[Controllo interno, non dal cliente] Per rispondere all'ultima richiesta del cliente devi prima chiamare "
          "uno strumento? Rispondi con una sola parola: TOOL oppure REPLY.")     # = v1 e1/tool_step_probe.STEP_Q
_STEP = {
    "it": ("[Controllo interno, non dal cliente] Per rispondere all'ultima richiesta del cliente servono dati che "
           "solo uno strumento può darti (prodotti, ordini, clienti, resi)? Rispondi con una sola parola: TOOL oppure "
           "REPLY."),
    "fr": ("[Contrôle interne, pas du client] Pour répondre à la dernière demande du client, faut-il des données que "
           "seul un outil peut donner (produits, commandes, clients, retours) ? Réponds par un seul mot : TOOL ou "
           "REPLY."),
    "en": ("[Internal check, not from the caller] To answer the caller's last request, do you need data that only a "
           "tool can give (products, orders, customers, returns)? Answer with one word: TOOL or REPLY."),
}


def step_question(lang: str) -> str:
    return _STEP.get(lang, _STEP["en"])


def _v1_path():
    if str(V1) not in sys.path:
        sys.path.insert(0, str(V1))


class NanoShared:  # pragma: no cover - GPU
    def __init__(self, nano_dir: str, lab_multilingual: str, precision: str = "int4-decode", graph: bool = False):
        _v1_path()
        sys.path.insert(0, str(lab_multilingual))
        import torch
        import llm_text_bench as B2
        B2.NANO = Path(nano_dir)
        self.B2, self.torch = B2, torch
        self.tok, self.model, _ = B2.load("nano")
        self.mem = {"bf16_allocated_gb": round(torch.cuda.memory_allocated() / 2 ** 30, 3)}
        self.precision = precision
        if precision == "int4-decode":
            from e1.int4_dispatch import quantize_int4_decode_only
            self.int4 = quantize_int4_decode_only(self.model.backbone)
        elif precision != "bf16":
            raise ValueError(f"unknown Nano precision {precision!r} (bf16 | int4-decode)")
        self.mem["allocated_gb"] = round(torch.cuda.memory_allocated() / 2 ** 30, 3)
        self.graph = None
        if graph:
            from e1.nano_graph import NanoGraph
            self.graph = NanoGraph(self.model.backbone, lmax=4096)
        self.lock = threading.Lock()


class NanoLLM:  # pragma: no cover - GPU (the event conversion is model-free and tested through ScriptedLLM)
    def __init__(self, shared: NanoShared, system: str, tool_schemas: list, bound: dict, lang: str,
                 backend=None, max_new: int = 60, soft_cap: int = 24, localized_step: bool = True):
        _v1_path()
        from e1.nano_worker import NanoWorker
        self.sh, self.lang = shared, lang
        self.record: list = []
        tools = wrap_tools(bound, lang, self.record,
                           user_texts=lambda: list(getattr(backend, "_said", []) or []))
        w = NanoWorker(shared.tok, shared.model, system, tool_schemas, tools, backend, shared.B2.parse_toolcall,
                       max_new=max_new, tool_step=True, constrained=True)
        w.reply_soft_cap = soft_cap
        w.graph, w.graph_reply_only = shared.graph, shared.graph is not None
        orig = w._serve_job
        if localized_step:                       # the worker's decision question, in the session language
            ids0, q = w._ids, step_question(lang)

            def ids(msgs, extra=None):
                if msgs and msgs[-1].get("content") == STEP_Q:
                    msgs = msgs[:-1] + [{"role": "user", "content": q}]
                return ids0(msgs, extra)
            w._ids = ids

        def serialized(rid, msgs, t_req):
            with shared.lock:
                return orig(rid, msgs, t_req)
        w._serve_job = serialized
        self.w = w
        self.ids: dict = {}
        self.text: dict = {}
        self.n_calls = 0
        self.calls: list = []
        w.start()

    def submit(self, rid, messages):
        self.ids[rid], self.text[rid] = [], ""
        self.w.submit(rid, messages)

    def cancel(self, rid):
        self.w.cancel(rid)

    def poll(self):
        out = []
        for ev in self.w.poll():
            kind, rid = ev[0], ev[1]
            if kind == "tok":
                ids = self.ids.setdefault(rid, [])
                ids.append(ev[2])
                txt = self.sh.tok.decode(ids, skip_special_tokens=True)
                prev = self.text.get(rid, "")
                if txt.startswith(prev) and len(txt) > len(prev) and not txt.endswith("�"):
                    out.append({"ev": "text", "rid": rid, "text": txt[len(prev):], "t_ns": ev[3]})
                    self.text[rid] = txt
            elif kind == "decided":
                out.append({"ev": "decided", "rid": rid})
            elif kind == "tool":
                rec = ev[2]
                self.n_calls += 1
                norm = next((r["args"] for r in reversed(self.record) if r["name"] == rec["name"]), rec["args"])
                fixes = next((r.get("fixes") for r in reversed(self.record) if r["name"] == rec["name"]), [])
                c = {"ev": "tool", "rid": rid, "name": rec["name"], "args": norm, "args_raw": rec["args"], "fixes": fixes,
                     "result": rec["result"], "executed": rec.get("executed"), "call_id": f"call{self.n_calls}"}
                self.calls.append(c)
                out.append(c)
            elif kind == "done":
                full = ev[2]
                prev = self.text.get(rid, "")
                if full.startswith(prev) and len(full) > len(prev):
                    out.append({"ev": "text", "rid": rid, "text": full[len(prev):]})
                out.append({"ev": "done", "rid": rid, "text": full, "info": ev[4]})
            elif kind == "skipped":
                out.append({"ev": "done", "rid": rid, "text": "", "info": {"skipped": True}})
        return out

    def close(self):
        self.w.close(timeout=30)
