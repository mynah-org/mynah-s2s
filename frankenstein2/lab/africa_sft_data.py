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
