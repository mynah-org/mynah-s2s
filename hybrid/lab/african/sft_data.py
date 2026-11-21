"""Tool SFT data, version 5, for the African profile's LLM (Swahili, Shona, Luganda). Pure Python, unit-tested.

What v4 (scripts/train_africa_tools_lora.py, the lora4 checkpoint) lacked, measured in served dialogues:

- only single-turn cases: a follow-up (delivery) or a goodbye got a wrong tool or the out-of-scope phrase;
- tool results in an invented format, not the store backend's (labs/multilingual/scripts/agentbench/tenant_backend.py);
- catalogue queries in the caller's words, while the catalogue matches English / Italian / French keywords: only
  "sofa" ever matched. v5 queries use the catalogue's English term, the answer stays in the caller's language;
- no system prompt, while the server sends the store's: half of the v5 cases carry it.

Cases are (lang, messages, target, tool, args): ``target`` is the next assistant message (a tool call, or the
spoken final), ``tool`` / ``args`` the expected call or None. A dialogue yields one case per assistant step. The
held-out split uses other products, other surface forms and other dialogue orders, never fed to the optimizer.

The sentences are written by the maintainers, not reviewed by native speakers yet.
"""

from __future__ import annotations

import json

# local phrase -> (catalogue query, catalogue item, price); train and held-out products are disjoint
PRODUCTS = {
    "sw": {"train": [("sofa ya viti vitatu", "three-seat sofa", "Fjordby three-seat sofa", 499),
                     ("rafu ya vitabu", "bookcase", "Lysa bookcase", 129),
                     ("kabati la nguo", "wardrobe", "Holm wardrobe", 349)],
           "held": [("sofa ya viti viwili", "two-seat sofa", "Fjordby two-seat sofa", 399),
                    ("taa ya sakafu", "floor lamp", "Brisk floor lamp", 59)]},
    "sn": {"train": [("sofa yevanhu vatatu", "three-seat sofa", "Fjordby three-seat sofa", 499),
                     ("sherufu yemabhuku", "bookcase", "Lysa bookcase", 129),
                     ("wadhirobhu yembatya", "wardrobe", "Holm wardrobe", 349)],
           "held": [("sofa yevanhu vaviri", "two-seat sofa", "Fjordby two-seat sofa", 399),
                    ("rambi rinomira pasi", "floor lamp", "Brisk floor lamp", 59)]},
    "lg": {"train": [("sofa ey'abantu basatu", "three-seat sofa", "Fjordby three-seat sofa", 499),
                     ("ekifo ky'ebitabo", "bookcase", "Lysa bookcase", 129),
                     ("kabada y'engoye", "wardrobe", "Holm wardrobe", 349)],
           "held": [("sofa ey'abantu babiri", "two-seat sofa", "Fjordby two-seat sofa", 399),
                    ("ettaala ey'oku ttaka", "floor lamp", "Brisk floor lamp", 59)]},
}
MISSING = {"sw": {"train": ("meza ya kulia chakula", "dining table"), "held": ("kitanda cha watoto", "children's bed")},
           "sn": {"train": ("tafura yekudyira", "dining table"), "held": ("mubhedha wevana", "children's bed")},
           "lg": {"train": ("emmeeza y'okuliirako", "dining table"), "held": ("ekitanda ky'abaana", "children's bed")}}
CATALOG_Q = {
    "sw": {"train": ["Habari, mna {p} na bei yake ni ngapi?", "Nataka kununua {p}. Bei ni ngapi?", "Mna {p}?"],
           "held": ["Samahani, {p} inagharimu kiasi gani?", "Naomba bei ya {p}."]},
    "sn": {"train": ["Mhoro, mune {p} here, uye mutengo wayo ndeyi?", "Ndiri kutsvaga {p}. Mutengo wacho ndeyi?",
                     "Mune {p} here?"],
           "held": ["Ndapota, {p} inodhura zvakadii?", "Ndipe mutengo we{p}."]},
    "lg": {"train": ["Gyebale ko, mulina {p}, era omuwendo gwayo guli wa?", "Njagala okugula {p}. Omuwendo gwe guli wa?",
                     "Mulina {p}?"],
           "held": ["Nsaba omuwendo gwa {p}.", "{p} egula ssente mmeka?"]},
}
FINAL_PRICE = {"sw": "Tunayo {p} kwa bei ya euro {price}.", "sn": "Tine {p} nemutengo we euro {price}.",
               "lg": "Tulina {p} ku mutengo gwa euro {price}."}
FINAL_MISSING = {"sw": "Samahani, hatuna {p} kwa sasa. Unatafuta bidhaa nyingine?",
                 "sn": "Ndine urombo, hatina {p} parizvino. Munoda chimwe chinhu here?",
                 "lg": "Nsonyiwa, kati tetulina {p}. Oyagala ekintu ekirala?"}
DELIVERY_Q = {"sw": {"train": ["Vizuri, mnaweza kuileta nyumbani kwangu?"], "held": ["Mnafanya usafirishaji hadi nyumbani?"]},
              "sn": {"train": ["Zvakanaka, munogona kuiunza kumba kwangu here?"], "held": ["Munounza zvinhu kumba here?"]},
              "lg": {"train": ["Kirungi, musobola okugireeta ewaka wange?"], "held": ["Muleeta ebintu ewaka?"]}}
FINAL_DELIVERY = {"sw": "Ndiyo, tunaleta bidhaa nyumbani. Nikuunganishe na mfanyakazi ili kupanga siku?",
                  "sn": "Hongu, tinounza zvinhu kumba. Ndokubatanidzai nemushandi kuti murongedze zuva here?",
                  "lg": "Yee, tuleeta ebintu ewaka. Nkuyunge ku mukozi mutegeke olunaku?"}
BYE_Q = {"sw": {"train": ["Asante sana, kwaheri!"], "held": ["Sawa, asante. Kwaheri."]},
         "sn": {"train": ["Ndatenda zvikuru, chisarai zvakanaka!"], "held": ["Zvakanaka, maita basa."]},
         "lg": {"train": ["Webale nnyo, weeraba!"], "held": ["Kale, webale."]}}
FINAL_BYE = {"sw": "Karibu sana, kwaheri!", "sn": "Mazvita, famba zvakanaka!", "lg": "Kale, weeraba!"}
HELLO_Q = {"sw": {"train": ["Habari, naomba msaada."], "held": ["Habari yako?"]},
           "sn": {"train": ["Mhoro, ndinoda rubatsiro."], "held": ["Makadii?"]},
           "lg": {"train": ["Gyebale ko, njagala obuyambi."], "held": ["Oli otya?"]}}
FINAL_HELLO = {"sw": "Habari! Nikusaidie vipi?", "sn": "Mhoro! Ndingakubatsirai sei?", "lg": "Gyebale ko! Nkuyambe ntya?"}
ORDER_Q = {"sw": {"train": ["Agizo langu liko wapi? Jina langu ni {n}, postcode {pc}."],
                  "held": ["Naitwa {n}, postcode {pc}. Agizo langu litafika lini?"]},
           "sn": {"train": ["Odha yangu iri kupi? Ndinonzi {n}, postcode {pc}."],
                  "held": ["Zita rangu ndi {n}, postcode {pc}. Odha yangu ichasvika riini?"]},
           "lg": {"train": ["Oda yange eri ludda wa? Nze {n}, postcode {pc}."],
                  "held": ["Erinnya lyange {n}, postcode {pc}. Oda yange enaatuuka ddi?"]}}
CUSTOMERS = {"train": ("Mario Rossi", "10121", "C1001", "Fjordby three-seat sofa", "2026-11-14"),
             "held": ("Giulia Bianchi", "10125", "C1005", "Holm wardrobe", "2026-11-26")}
FINAL_ORDER = {"sw": "Asante {f}. Agizo lako, {item}, linatarajiwa kufika {d}.",
               "sn": "Mazvita {f}. Odha yenyu, {item}, inotarisirwa kusvika {d}.",
               "lg": "Webale {f}. Oda yo, {item}, esuubirwa okutuuka {d}."}
ESC_Q = {"sw": {"train": ["Nataka kuzungumza na mtu."], "held": ["Naomba msaada wa binadamu."]},
         "sn": {"train": ["Ndinoda kutaura nemunhu."], "held": ["Ndinoda rubatsiro rwemunhu."]},
         "lg": {"train": ["Njagala okwogera n'omuntu."], "held": ["Njagala obuyambi bw'omuntu."]}}
FINAL_ESC = {"sw": "Sawa, ninakuunganisha na mfanyakazi sasa.", "sn": "Zvakanaka, ndiri kukubatanidzai nemushandi.",
             "lg": "Kale, nkuyunga ku mukozi kati."}
OUT_Q = {"sw": {"train": ["Unaweza kunibookia meza ya hoteli?"], "held": ["Nisaidie kupanga safari ya ndege."]},
         "sn": {"train": ["Unogona kundibhukira tafura yehotera?"], "held": ["Ndibatsirei kuronga rwendo rwendege."]},
         "lg": {"train": ["Osobola okuntegekera emmeeza mu hotelo?"], "held": ["Nnyamba okutegeka olugendo lw'ennyonyi."]}}
FINAL_OUT = {"sw": "Samahani, ninaweza kusaidia tu na samani, maagizo na kurudisha bidhaa.",
             "sn": "Ndine urombo, ndinogona kubatsira chete nemidziyo, odha uye kudzorera.",
             "lg": "Nsonyiwa, nnyinza okuyamba ku bya nnyumba, oda ne okuzza bya nnyumba."}
RETURN_Q = {"sw": {"train": ["Nataka kurudisha {i}."], "held": ["Naomba kurudisha {i} nilichonunua."]},
            "sn": {"train": ["Ndinoda kudzorera {i}."], "held": ["Ndapota, ndinoda kudzosa {i} yandakatenga."]},
            "lg": {"train": ["Njagala okuzza {i}."], "held": ["Nsaba okuzaayo {i} gye nnagula."]}}
FINAL_PREPARE = {"sw": "Nimeandaa kurudisha {i}. Unathibitisha?", "sn": "Ndagadzirira kudzorera {i}. Munosimbisa here?",
                 "lg": "Ntegese okuzza {i}. Okakasa?"}
YES_Q = {"sw": {"train": ["Ndiyo, thibitisha."], "held": ["Ndiyo, endelea."]},
         "sn": {"train": ["Hongu, simbisa."], "held": ["Hongu, enderera."]},
         "lg": {"train": ["Yee, kakasa."], "held": ["Yee, weeyongereyo."]}}
FINAL_COMMIT = {"sw": "Kurudisha kumethibitishwa. Tutaichukua ndani ya siku tano za kazi.",
                "sn": "Kudzorera kwasimbiswa. Tichauya kuitora mukati memazuva mashanu ebasa.",
                "lg": "Okuzza kukakasiddwa. Tujja kukinona mu nnaku ttaano ez'okukola."}
LANGS = ("sw", "sn", "lg")


def call(name: str, args: dict) -> str:
    """Qwen3.5's tool-call text, as the chat template renders it."""
    ps = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{ps}</function>\n</tool_call>"


def search_result(item: str | None, price: int | None) -> str:
    """tenant_backend.search_catalog's reply (the three-seat sofa also matches the two-seat one, as the backend does)."""
    if item is None:
        return json.dumps({"results": [], "next_step": "Ask the caller which product they mean."})
    hits = [{"name": item, "price_eur": price}]
    if "sofa" in item:
        other = ("Fjordby two-seat sofa", 399) if "three" in item else ("Fjordby three-seat sofa", 499)
        hits.append({"name": other[0], "price_eur": other[1]})
    return json.dumps({"results": hits})


def customer_result(cid: str, name: str, item: str, date: str) -> str:
    """tenant_backend.find_customer's reply for a verified caller."""
    return json.dumps({"status": "verified", "customer_id": cid, "first_name": name.split()[0],
                       "latest_order": {"item": item, "status": "processing", "date": date}})


class Dialogue:
    """A conversation built turn by turn; every assistant step becomes a case."""

    def __init__(self, lang: str):
        self.lang, self.msgs, self.cases = lang, [], []

    def user(self, text: str):
        self.msgs.append({"role": "user", "content": text})
        return self

    def call(self, name: str, args: dict, result: str):
        self.cases.append((self.lang, list(self.msgs), call(name, args), name, dict(args)))
        self.msgs += [{"role": "assistant", "content": call(name, args)}, {"role": "tool", "content": result}]
        return self

    def say(self, text: str):
        self.cases.append((self.lang, list(self.msgs), text, None, None))
        self.msgs.append({"role": "assistant", "content": text})
        return self


def dialogues(split: str) -> list:
    """Every dialogue of ``split`` ("train" | "held"), as Dialogue objects."""
    out = []
    for lang in LANGS:
        qs = CATALOG_Q[lang][split]
        for j, (p, query, item, price) in enumerate(PRODUCTS[lang][split]):
            q = qs[j % len(qs)].format(p=p)
            d = Dialogue(lang).user(q).call("search_catalog", {"query": query}, search_result(item, price))
            d.say(FINAL_PRICE[lang].format(p=p, price=price))
            if j % 2 == 0:                                   # the store demo's order: price, delivery, goodbye
                d.user(DELIVERY_Q[lang][split][0]).say(FINAL_DELIVERY[lang])
            d.user(BYE_Q[lang][split][0]).say(FINAL_BYE[lang])
            out.append(d)
        p, query = MISSING[lang][split]
        out.append(Dialogue(lang).user(qs[0].format(p=p)).call("search_catalog", {"query": query},
                                                                 search_result(None, None))
                   .say(FINAL_MISSING[lang].format(p=p)))
        hello = Dialogue(lang).user(HELLO_Q[lang][split][0]).say(FINAL_HELLO[lang])
        p, query, item, price = PRODUCTS[lang][split][-1]
        hello.user(qs[-1].format(p=p)).call("search_catalog", {"query": query}, search_result(item, price))
        hello.say(FINAL_PRICE[lang].format(p=p, price=price))
        out.append(hello)
        name, pc, cid, item, date = CUSTOMERS[split]
        args = {"full_name": name, "postcode": pc}
        out.append(Dialogue(lang).user(ORDER_Q[lang][split][0].format(n=name, pc=pc))
                   .call("find_customer", args, customer_result(cid, name, item, date))
                   .say(FINAL_ORDER[lang].format(f=name.split()[0], item=item, d=date))
                   .user(BYE_Q[lang][split][0]).say(FINAL_BYE[lang]))
        d = Dialogue(lang).user(ORDER_Q[lang][split][0].format(n=name, pc=pc))
        d.call("find_customer", args, customer_result(cid, name, item, date))
        d.say(FINAL_ORDER[lang].format(f=name.split()[0], item=item, d=date))
        d.user(RETURN_Q[lang][split][0].format(i=item))
        d.call("prepare_return", {"customer_id": cid, "item": item},
               json.dumps({"status": "pending_confirmation", "pending_id": "P001", "item": item,
                           "next_step": "Read the item to the caller and ask them to confirm with yes or no."}))
        d.say(FINAL_PREPARE[lang].format(i=item))
        d.user(YES_Q[lang][split][0])
        d.call("commit_return", {"pending_id": "P001"},
               json.dumps({"status": "submitted", "return_id": "R" + cid[1:], "pickup": "within five working days"}))
        d.say(FINAL_COMMIT[lang])
        out.append(d)
        out.append(Dialogue(lang).user(ESC_Q[lang][split][0])
                   .call("escalate_to_human", {"reason": "caller requested"}, json.dumps({"status": "transferring"}))
                   .say(FINAL_ESC[lang]))
        out.append(Dialogue(lang).user(OUT_Q[lang][split][0]).say(FINAL_OUT[lang]))
    return out


def cases(split: str, system: str = "") -> list:
    """(lang, messages, target, tool, args) for every assistant step; with ``system``, every other case carries it
    (the server always sends the store's prompt, the base model was tuned without one)."""
    out = []
    for d in dialogues(split):
        out += d.cases
    if system:
        out = [(l, ([{"role": "system", "content": system}] + m) if i % 2 == 0 else m, t, tool, a)
               for i, (l, m, t, tool, a) in enumerate(out)]
    return out


# ---- v6: every target language, from the translated master (lab/african/text_master.py, data/africa_texts_v6.json) ------

TEXTS_V6 = __import__("pathlib").Path(__file__).with_name("data") / "africa_texts_v6.json"
SPLIT_V6 = {   # which master keys feed training and which the held-out split (products, phrasings, customers disjoint)
    "train": {"products": ["sofa3", "bookcase", "wardrobe"], "missing": "table", "q": [0, 1, 2], "alt": 0, "cust": 0},
    "held": {"products": ["sofa2", "lamp"], "missing": "kidbed", "q": [3], "alt": 1, "cust": 1},
}
QUERY_V6 = {"sofa3": "three-seat sofa", "sofa2": "two-seat sofa", "bookcase": "bookcase", "wardrobe": "wardrobe",
            "lamp": "floor lamp", "table": "dining table", "kidbed": "children's bed"}
ITEM_V6 = {"sofa3": ("Fjordby three-seat sofa", 499), "sofa2": ("Fjordby two-seat sofa", 399),
           "bookcase": ("Lysa bookcase", 129), "wardrobe": ("Holm wardrobe", 349), "lamp": ("Brisk floor lamp", 59)}
CUST_V6 = [("Mario Rossi", "10121", "C1001", "Fjordby three-seat sofa", "2026-11-14"),
           ("Giulia Bianchi", "10125", "C1005", "Holm wardrobe", "2026-11-26")]


def load_texts_v6(path=None) -> dict:
    return json.loads(open(path or TEXTS_V6, encoding="utf-8").read())["texts"]


def dialogues_v6(split: str, texts: dict) -> list:
    """The v5 dialogue shapes in every language of ``texts`` ({lang: {master key: accepted translation}}); a dialogue
    whose sentences were not all accepted for a language is skipped for that language."""
    sp = SPLIT_V6[split]
    out = []
    for lang, t in texts.items():
        def have(*keys):
            return all(k in t for k in keys)
        alt = sp["alt"]
        for j, p in enumerate(sp["products"]):
            for n, qi in enumerate(sp["q"]):              # every phrasing of the split: more cases, no invented text
                qk = f"catalog.q.{p}.{qi}"
                if not have(qk, f"price.a.{p}"):
                    continue
                item, price = ITEM_V6[p]
                d = Dialogue(lang).user(t[qk]).call("search_catalog", {"query": QUERY_V6[p]}, search_result(item, price))
                d.say(t[f"price.a.{p}"])
                if (j + n) % 2 == 0 and have(f"delivery.q.{alt}", "delivery.a"):
                    d.user(t[f"delivery.q.{alt}"]).say(t["delivery.a"])
                if have(f"bye.q.{alt}", "bye.a"):
                    d.user(t[f"bye.q.{alt}"]).say(t["bye.a"])
                out.append(d)
        m = sp["missing"]
        qk = f"catalog.q.{m}.{sp['q'][0]}"
        if have(qk, f"missing.a.{m}"):
            out.append(Dialogue(lang).user(t[qk]).call("search_catalog", {"query": QUERY_V6[m]}, search_result(None, None))
                       .say(t[f"missing.a.{m}"]))
        p = sp["products"][-1]
        qk = f"catalog.q.{p}.{sp['q'][-1]}"
        if have(f"hello.q.{alt}", "hello.a", qk, f"price.a.{p}"):
            item, price = ITEM_V6[p]
            out.append(Dialogue(lang).user(t[f"hello.q.{alt}"]).say(t["hello.a"]).user(t[qk])
                       .call("search_catalog", {"query": QUERY_V6[p]}, search_result(item, price)).say(t[f"price.a.{p}"]))
        c = sp["cust"]
        name, pc, cid, item, date = CUST_V6[c]
        args = {"full_name": name, "postcode": pc}
        if have(f"order.q.{c}", f"order.a.{c}"):
            d = Dialogue(lang).user(t[f"order.q.{c}"]).call("find_customer", args, customer_result(cid, name, item, date))
            d.say(t[f"order.a.{c}"])
            if have(f"return.q.{c}", f"prepare.a.{c}", f"yes.q.{alt}", "commit.a"):
                d.user(t[f"return.q.{c}"]).call(
                    "prepare_return", {"customer_id": cid, "item": item},
                    json.dumps({"status": "pending_confirmation", "pending_id": "P001", "item": item,
                                "next_step": "Read the item to the caller and ask them to confirm with yes or no."}))
                d.say(t[f"prepare.a.{c}"]).user(t[f"yes.q.{alt}"]).call(
                    "commit_return", {"pending_id": "P001"},
                    json.dumps({"status": "submitted", "return_id": "R" + cid[1:], "pickup": "within five working days"}))
                d.say(t["commit.a"])
            out.append(d)
        if have(f"esc.q.{alt}", "esc.a"):
            out.append(Dialogue(lang).user(t[f"esc.q.{alt}"]).call("escalate_to_human", {"reason": "caller requested"},
                                                                    json.dumps({"status": "transferring"})).say(t["esc.a"]))
        if have(f"out.q.{alt}", "out.a"):
            out.append(Dialogue(lang).user(t[f"out.q.{alt}"]).say(t["out.a"]))
    return out


def asr_texts(texts: dict, asr: dict, i: int, min_chrf: float = 0.4) -> dict:
    """``texts`` with every user-side sentence that has an ASR variant replaced by the i-th one (lab/african/asr_augment.py:
    what Omni heard of AfricaTTS speaking it). Assistant sentences stay as they are. A variant too far from its
    sentence (character F-score under ``min_chrf``: the TTS or the ASR failed) is dropped, and a language without
    variants is left out, so the variant dialogues add only what is really transcribed."""
    from .text_master import chrf
    out = {}
    for lang, t in texts.items():
        v = {k: h[i] for k, h in asr.get(lang, {}).items()
             if k in t and len(h) > i and h[i].strip() and chrf(t[k], h[i]) >= min_chrf}
        if v:
            out[lang] = {**t, **v}
    return out


def cases_v7(split: str, system: str = "", texts: dict | None = None, asr: dict | None = None) -> list:
    """v7 = v6 + the v6 translated dialogues again with the caller's sentences as Omni transcribed them (one copy per
    ASR variant): the served LLM reads ASR text, not clean text. ``asr`` is lab/african/asr_augment.py's asr.json (lab
    data made from AfricaTTS output, kept out of the repository)."""
    texts = texts if texts is not None else load_texts_v6()
    asr = asr or {}
    out = cases_v6(split, "", texts)
    n = max((len(h) for keys in asr.values() for h in keys.values()), default=0)
    for i in range(n):
        for d in dialogues_v6(split, asr_texts(texts, asr, i)):
            out += d.cases
    if system:
        out = [(l, ([{"role": "system", "content": system}] + m) if i % 2 == 0 else m, t, tool, a)
               for i, (l, m, t, tool, a) in enumerate(out)]
    return out


def cases_v6(split: str, system: str = "", texts: dict | None = None, with_v5: bool = True) -> list:
    """v6 = the v5 hand-written sw / sn / lg dialogues (with_v5) + the translated dialogues of every language."""
    out = []
    for d in (dialogues(split) if with_v5 else []) + dialogues_v6(split, texts if texts is not None else load_texts_v6()):
        out += d.cases
    if system:
        out = [(l, ([{"role": "system", "content": system}] + m) if i % 2 == 0 else m, t, tool, a)
               for i, (l, m, t, tool, a) in enumerate(out)]
    return out
