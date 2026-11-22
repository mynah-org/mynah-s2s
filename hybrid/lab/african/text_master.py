"""The English master of every language-specific text of the African profile, to be translated per language.

One key per string: the fixed phrases (langs.py), the web UI's demo lines (webui/server.py DEMO_SCRIPT), and the
sentences of the tool SFT data (lab/african/sft_data.py). hybrid/lab/african/translate.py translates them with
an African instruction model, translates them back to English and keeps a translation only when the back
translation still says the same thing and the protected tokens (names, numbers, codes) are intact. Pure Python.
"""

from __future__ import annotations

import re

# the target languages: session code -> (name used in the prompt, AfricaTTS code)
LANGS = {
    "sw": ("Swahili", "swh"), "sn": ("Shona", "sna"), "lg": ("Luganda", "lug"), "zu": ("Zulu", "zul"),
    "xh": ("Xhosa", "xho"), "ha": ("Hausa", "hau"), "ig": ("Igbo", "ibo"), "yo": ("Yoruba", "yor"),
    "rw": ("Kinyarwanda", "kin"), "am": ("Amharic", "amh"),
}

# More languages of AfriqueQwen3.5-50Langs, for training data only (the engine does not serve them): more surface
# variety for the same tool skills, and languages held out to measure whether a LoRA carries to an unseen language.
EXTRA_LANGS = {
    "af": ("Afrikaans", "afr"), "so": ("Somali", "som"), "om": ("Oromo", "gaz"), "ny": ("Nyanja", "nya"),
    "st": ("Southern Sotho", "sot"), "tn": ("Tswana", "tsn"), "ti": ("Tigrinya", "tir"), "rn": ("Rundi", "run"),
    "ln": ("Lingala", "lin"), "wo": ("Wolof", "wol"), "ts": ("Tsonga", "tso"), "tw": ("Twi", "twi"),
    "ee": ("Ewe", "ewe"), "nso": ("Northern Sotho", "nso"), "ss": ("Swati", "ssw"), "ki": ("Kikuyu", "kik"),
    "luo": ("Luo", "luo"), "bem": ("Bemba", "bem"), "mg": ("Malagasy", "plt"),
}


def lang_name(code: str) -> str:
    """The English name of a served or extra language (pure)."""
    return (LANGS.get(code) or EXTRA_LANGS[code])[0]


PRODUCTS = {      # key -> English product phrase (the catalogue's own term is the tool query, kept in English)
    "sofa3": "three-seat sofa", "sofa2": "two-seat sofa", "bookcase": "bookcase", "wardrobe": "wardrobe",
    "lamp": "floor lamp", "table": "dining table", "kidbed": "children's bed",
}
PRICES = {"sofa3": 499, "sofa2": 399, "bookcase": 129, "wardrobe": 349, "lamp": 59}

MASTER: dict = {
    # fixed phrases
    "phrase.holding": "One moment, let me check.",
    "phrase.reminder": "Almost there, just a moment more.",
    "phrase.apology": "I'm sorry, I couldn't get that information in time. Could you try again in a moment?",
    "phrase.backchannel": "Mm-hmm.",
    "phrase.out_of_scope": "Sorry, I can only help with furniture, orders and returns.",
    # the web UI's demo dialogue (one sentence per line)
    "demo.0": "Hello, do you have a three-seat sofa and how much is it?",
    "demo.1": "Great, can you deliver it to my home?",
    "demo.2": "Thank you very much, goodbye!",
    # SFT: no-tool turns and finals
    "delivery.q.0": "Great, can you deliver it to my home?",
    "delivery.q.1": "Do you deliver to people's homes?",
    "delivery.a": "Yes, we deliver to your home. Shall I connect you with a colleague to arrange the day?",
    "bye.q.0": "Thank you very much, goodbye!",
    "bye.q.1": "Okay, thanks. Bye.",
    "bye.a": "You're welcome, goodbye!",
    "hello.q.0": "Hello, I need some help.",
    "hello.q.1": "Hi, how are you?",
    "hello.a": "Hello! How can I help you?",
    "esc.q.0": "I want to speak to a person.",
    "esc.q.1": "Please put me through to a human.",
    "esc.a": "Okay, I am transferring you to a colleague now.",
    "out.q.0": "Can you book me a table at a hotel?",
    "out.q.1": "Help me plan a flight.",
    "out.a": "Sorry, I can only help with furniture, orders and returns.",
    "yes.q.0": "Yes, please confirm.",
    "yes.q.1": "Yes, go ahead.",
    "order.q.0": "Where is my order? My name is Mario Rossi, postcode 10121.",
    "order.q.1": "My name is Giulia Bianchi, postcode 10125. When will my order arrive?",
    "order.a.0": "Thank you Mario. Your order, Fjordby three-seat sofa, is expected on 2026-11-14.",
    "order.a.1": "Thank you Giulia. Your order, Holm wardrobe, is expected on 2026-11-26.",
    "return.q.0": "I want to return the Fjordby three-seat sofa.",
    "return.q.1": "I would like to return the Holm wardrobe I bought.",
    "prepare.a.0": "I have prepared the return of the Fjordby three-seat sofa. Do you confirm?",
    "prepare.a.1": "I have prepared the return of the Holm wardrobe. Do you confirm?",
    "commit.a": "Your return is confirmed. We will pick it up within five working days.",
}
CATALOG_Q = ["Hello, do you have a {p} and how much is it?", "I want to buy a {p}. How much is it?",
             "Do you have a {p}?", "Excuse me, how much does the {p} cost?"]
for _k, _p in PRODUCTS.items():
    for _i, _t in enumerate(CATALOG_Q):
        MASTER[f"catalog.q.{_k}.{_i}"] = _t.format(p=_p)
    if _k in PRICES:
        MASTER[f"price.a.{_k}"] = f"We have the {_p} for {PRICES[_k]} euros."
    else:
        MASTER[f"missing.a.{_k}"] = f"Sorry, we don't have a {_p} right now. Are you looking for something else?"

PROTECTED = re.compile(r"\d[\d\-]*|Fjordby|Holm|Mario Rossi|Giulia Bianchi|Mario|Giulia")


def protected(text: str) -> list:
    """The tokens a translation must keep verbatim (names, product names, numbers, dates, postcodes)."""
    return sorted(PROTECTED.findall(text))


def chrf(ref: str, hyp: str, n: int = 4) -> float:
    """A small character n-gram F-score (chrF-like, 0..1) between two English strings, to compare a back translation
    with the master."""
    def grams(s, k):
        s = " ".join(re.findall(r"\w+", s.lower()))
        return [s[i:i + k] for i in range(max(0, len(s) - k + 1))]
    scores = []
    for k in range(1, n + 1):
        a, b = grams(ref, k), grams(hyp, k)
        if not a or not b:
            continue
        ca: dict = {}
        for g in a:
            ca[g] = ca.get(g, 0) + 1
        hit = 0
        for g in b:
            if ca.get(g, 0) > 0:
                hit += 1
                ca[g] -= 1
        p, r = hit / len(b), hit / len(a)
        scores.append(0.0 if p + r == 0 else 2 * p * r / (p + r))
    return round(sum(scores) / len(scores), 3) if scores else 0.0


def accept(master: str, translation: str, back: str, min_chrf: float = 0.45) -> tuple:
    """(ok, why): a translation is kept when it is not empty, is not the English left untouched, keeps the protected
    tokens and translates back to something close to the master."""
    t = (translation or "").strip()
    if not t:
        return False, "empty"
    if t.lower() == master.lower() and protected(master) != [master]:
        return False, "untranslated"
    if protected(t) != protected(master):
        return False, "protected tokens changed"
    c = chrf(master, back or "")
    if c < min_chrf:
        return False, f"back translation chrF {c}"
    return True, f"chrF {c}"


def accept_kept(master: str, translation: str, back: str, keep=()) -> tuple:
    """accept(), and every token of ``keep`` (the values a tool call takes from the sentence: cities, names, codes)
    written verbatim in the translation (pure)."""
    ok, why = accept(master, translation, back)
    if ok:
        lost = [k for k in keep if k not in (translation or "")]
        if lost:
            return False, f"kept tokens changed: {lost}"
    return ok, why
