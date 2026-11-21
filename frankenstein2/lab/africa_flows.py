#!/usr/bin/env python3
"""v8 training data for the African tool LoRA: multi-step booking flows in five domains that are NOT the restaurant
(the restaurant scenario stays held out for the evaluation).

Every flow has the shape the restaurant needs and LoRA v5 did not learn in the African languages: check availability
first (with "today" / "tomorrow" or a date, counts as integers), ask what is missing one thing at a time (the name,
the number of nights...), repeat the details and ask for confirmation, book only after "yes", exactly once, with the
resolved date (YYYY-MM-DD) and the time as HH:MM, then read the code. Variants: everything said at once, the asked
time taken (offer the free ones), a detail missing (ask for it, no tool yet). Times and counts are said in words by
the caller and by the agent, the tool arguments are digits.

    python frankenstein2/lab/africa_flows.py --write-master master_v8.json     # then africa_translate.py --master

``dialogues(texts)`` builds the dialogues in every language whose sentences were all accepted by the translation
(africa_translate.py output: {lang: {key: {"text", "ok"}}}); English comes from MASTER itself. ``cases(...)`` gives
(lang, messages, target, tool, args, tools) for the trainer, the system prompt built as the server builds it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TODAY, TOMORROW = "2026-11-20", "2026-11-21"
S = {"type": "string"}
I = {"type": "integer"}


def tool(name: str, desc: str, props: dict, required: list | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required or list(props)}}}


RULES = ("ask for what is missing, one thing at a time, and never make up a name the caller did not say. Check "
         "availability first. When you have everything, repeat it and ask for confirmation; book only after the "
         "caller says yes, exactly once, then give the booking code. Dates for the tools: YYYY-MM-DD, or today / "
         "tomorrow; times as HH:MM.")

DOMAINS = {
    "clinic": {
        "prompt": "You are the voice assistant of Mynah Clinic, a family doctor's practice open from 08:00 to 17:00. "
                  "To book an appointment, you need the date, the time and the caller's name: " + RULES,
        "tools": [tool("check_slots", "Free appointment times on a date.", {"date": S}),
                  tool("book_appointment", "Book an appointment (only after the caller confirmed the details).",
                       {"name": S, "date": S, "time": S})],
    },
    "hotel": {
        "prompt": "You are the voice assistant of Hotel Mynah. To book a room, you need the arrival date, the number "
                  "of nights, the number of guests and the caller's name: " + RULES,
        "tools": [tool("check_rooms", "Whether a room is free from a date for some nights and guests, and its price.",
                       {"date": S, "nights": I, "guests": I}),
                  tool("book_room", "Book a room (only after the caller confirmed the details).",
                       {"name": S, "date": S, "nights": I, "guests": I})],
    },
    "salon": {
        "prompt": "You are the voice assistant of Mynah Hair Salon, open from 09:00 to 18:00. To book, you need the "
                  "service, the date, the time and the caller's name: " + RULES,
        "tools": [tool("check_times", "Free times for a service on a date.", {"date": S, "service": S}),
                  tool("book_service", "Book a service (only after the caller confirmed the details).",
                       {"name": S, "date": S, "time": S, "service": S})],
    },
    "cars": {
        "prompt": "You are the voice assistant of Mynah Car Rental. To reserve a car, you need the start date, the "
                  "number of days, the kind of car and the caller's name: " + RULES,
        "tools": [tool("check_cars", "Cars free from a date for some days, with prices.", {"date": S, "days": I}),
                  tool("reserve_car", "Reserve a car (only after the caller confirmed the details).",
                       {"name": S, "date": S, "days": I, "car": S})],
    },
    "boat": {
        "prompt": "You are the voice assistant of Mynah Boat Trips, trips from 09:00 to 17:00. To book, you need the "
                  "date, the time, the number of people and the caller's name: " + RULES,
        "tools": [tool("check_trips", "Free trip times on a date for a number of people.", {"date": S, "people": I}),
                  tool("book_trip", "Book a boat trip (only after the caller confirmed the details).",
                       {"name": S, "date": S, "time": S, "people": I})],
    },
}

NAMES = ["Amina Juma", "Kofi Mensah", "Grace Okafor", "Samuel Phiri", "Joseph Banda", "Fatima Bello", "Daniel Mwangi",
         "Esther Wanjiru", "Ibrahim Musa", "Chipo Moyo", "Nkosana Dlamini", "Ngozi Eze", "Aisha Bello", "Peter Otieno"]
WORD_TIME = {"nine": "09:00", "ten": "10:00", "eleven": "11:00", "half past ten": "10:30", "two in the afternoon": "14:00",
             "three in the afternoon": "15:00", "half past three": "15:30", "four in the afternoon": "16:00",
             "six in the evening": "18:00", "eight in the evening": "20:00", "half past eight": "20:30"}

DOMAINS.update({
    "cinema": {
        "prompt": "You are the voice assistant of Cinema Mynah, shows from 14:00 to 22:00. To sell tickets, you need "
                  "the date, the show time, the number of tickets and the caller's name: " + RULES,
        "tools": [tool("check_shows", "Show times with free seats on a date for a number of people.",
                       {"date": S, "people": I}),
                  tool("buy_tickets", "Buy tickets (only after the caller confirmed the details).",
                       {"name": S, "date": S, "time": S, "people": I})],
    },
    "gym": {
        "prompt": "You are the voice assistant of Mynah Gym, classes from 07:00 to 20:00. To book a class, you need "
                  "the class, the date, the time and the caller's name: " + RULES,
        "tools": [tool("check_classes", "Free places in a class on a date, by time.", {"date": S, "class": S}),
                  tool("book_class", "Book a place in a class (only after the caller confirmed the details).",
                       {"name": S, "date": S, "time": S, "class": S})],
    },
})

# Time-based domains: (what the caller asks for, the request's extra tool arguments, the noun the agent repeats,
# check tool, book tool, code prefix, the times: asked / free alternatives / the slots of the "which time" variant).
TIMED = {
    "clinic": ("an appointment with the doctor", {}, "an appointment", "check_slots", "book_appointment", "CL",
               ("ten", ["half past ten", "eleven"], ["nine", "eleven", "two in the afternoon"])),
    "salon": ("a haircut", {"service": "haircut"}, "a haircut", "check_times", "book_service", "SL",
              ("eleven", ["two in the afternoon", "four in the afternoon"], ["ten", "eleven", "three in the afternoon"])),
    "boat": ("a boat trip for three people", {"people": 3}, "a boat trip for three people", "check_trips", "book_trip",
             "BT", ("nine", ["ten", "two in the afternoon"], ["ten", "two in the afternoon", "four in the afternoon"])),
    "cinema": ("two tickets for the film", {"people": 2}, "two tickets", "check_shows", "buy_tickets", "CI",
               ("six in the evening", ["eight in the evening", "half past eight"],
                ["four in the afternoon", "six in the evening", "eight in the evening"])),
    "gym": ("a place in the yoga class", {"class": "yoga"}, "a place in the yoga class", "check_classes", "book_class",
            "GY", ("ten", ["eleven", "six in the evening"], ["nine", "ten", "six in the evening"])),
}


def _times(*ts, date=TOMORROW) -> str:
    return json.dumps({"date": date, "free_times": list(ts)})


def _booked(code: str) -> str:
    return json.dumps({"booked": True, "code": code})


def _cap(t: str) -> str:
    return t[0].upper() + t[1:]


def timed_flows() -> tuple:
    """(master, flows) of the time-based domains: per domain a = all said at once, b = the asked time taken (offer
    the free ones), c = no time said (check the day, offer its times, the caller picks)."""
    master, flows, k = {}, [], 0
    for dom, (what, extra, noun, check, book, pre, (asked, alts, slots)) in TIMED.items():
        for var in ("a", "b", "c"):
            name = NAMES[k % len(NAMES)]; code = f"{pre}-{4100 + 37 * k}"; k += 1
            day, date = ("tomorrow", TOMORROW) if var != "b" else ("today", TODAY)
            key = f"{dom}.{var}."
            cargs = {"date": day, **extra} if dom != "boat" and dom != "cinema" else {"date": day, "people": extra["people"]}
            if var == "a":
                t = asked
                master.update({key + "u1": f"Hello, I would like {what} {day} at {asked}.",
                               key + "a1": f"{_cap(asked)} {day} is free. What is your name, please?",
                               key + "u2": f"My name is {name}.",
                               key + "a2": f"{_cap(noun)} {day} at {asked}, for {name}. Shall I book it?",
                               key + "u3": "Yes, please.", key + "a3": f"Booked. Your code is {code}."})
                free = sorted({asked, *alts}, key=lambda w: WORD_TIME[w])
                steps = [("u", 1), ("call", check, cargs, _times(*[WORD_TIME[w] for w in free], date=date)), ("a", 1),
                         ("u", 2), ("a", 2), ("u", 3)]
                n_ok = 3
            elif var == "b":
                t = alts[0]
                master.update({key + "u1": f"Good morning, can I have {what} {day} at {asked}?",
                               key + "a1": f"{_cap(asked)} is taken. I have {alts[0]} or {alts[1]}. Which do you prefer?",
                               key + "u2": f"{_cap(alts[0])} is fine.",
                               key + "a2": "What is your name, please?", key + "u3": name + ".",
                               key + "a3": f"{_cap(noun)} {day} at {alts[0]}, for {name}. Shall I confirm?",
                               key + "u4": "Yes, confirm.", key + "a4": f"Done. Your code is {code}."})
                steps = [("u", 1), ("call", check, cargs, _times(*[WORD_TIME[w] for w in alts], date=date)), ("a", 1),
                         ("u", 2), ("a", 2), ("u", 3), ("a", 3), ("u", 4)]
                n_ok = 4
            else:
                t = slots[1]
                master.update({key + "u1": f"Hi, I need {what} {day}.",
                               key + "a1": f"{_cap(day)} I have {slots[0]}, {slots[1]} or {slots[2]}. Which time would "
                                           "you like?",
                               key + "u2": f"{_cap(slots[1])}, please.",
                               key + "a2": "Fine. What is your name?", key + "u3": f"It's {name}.",
                               key + "a3": f"{_cap(noun)} {day} at {slots[1]}, for {name}. Is that right?",
                               key + "u4": "Yes, that's right.", key + "a4": f"Your booking is done. The code is {code}."})
                steps = [("u", 1), ("call", check, cargs, _times(*[WORD_TIME[w] for w in slots], date=date)), ("a", 1),
                         ("u", 2), ("a", 2), ("u", 3), ("a", 3), ("u", 4)]
                n_ok = 4
            bargs = {"name": name, "date": date, "time": WORD_TIME[t], **extra}
            steps += [("call", book, bargs, _booked(code)), ("a", n_ok)]
            flows.append((dom, var, steps))
    return master, flows


# The hand-written flows of the domains without times (hotel, car rental). Names and codes stay as written.
MASTER = {
    "hotel.a.u1": "Good evening, I need a room for two people for three nights from tomorrow.",
    "hotel.a.a1": "A room for two is free for three nights from tomorrow, at eighty euros a night. What name should "
                  "I put the booking under?",
    "hotel.a.u2": "Under the name Grace Okafor.",
    "hotel.a.a2": "A room for two, three nights from tomorrow, for Grace Okafor. Shall I book it?",
    "hotel.a.u3": "Yes, book it.",
    "hotel.a.a3": "Your room is booked. The code is HT-5512.",
    "hotel.c.u1": "Hello, do you have a room for tomorrow?",
    "hotel.c.a1": "I can check that. For how many people, and for how many nights?",
    "hotel.c.u2": "Two people, two nights.",
    "hotel.c.a2": "A room for two is free for two nights from tomorrow, at eighty euros a night. What is your name, "
                  "please?",
    "hotel.c.u3": "Samuel Phiri.",
    "hotel.c.a3": "A room for two, two nights from tomorrow, for Samuel Phiri. Shall I book it?",
    "hotel.c.u4": "Yes, please.",
    "hotel.c.a4": "Your room is booked. The code is HT-2045.",
    "cars.a.u1": "Hello, I want to rent a small car for four days from tomorrow.",
    "cars.a.a1": "A small car is free for four days from tomorrow, at thirty-five euros a day. What is your name?",
    "cars.a.u2": "Fatima Bello.",
    "cars.a.a2": "A small car for four days from tomorrow, for Fatima Bello. Shall I reserve it?",
    "cars.a.u3": "Yes, please.",
    "cars.a.a3": "Reserved. Your code is CR-7741.",
    "cars.c.u1": "Good morning, can I rent a car from tomorrow?",
    "cars.c.a1": "Of course. For how many days?",
    "cars.c.u2": "For five days.",
    "cars.c.a2": "For five days from tomorrow I have a small car at thirty-five euros a day, or a family car at "
                 "fifty-five. Which one would you like?",
    "cars.c.u3": "The family car.",
    "cars.c.a3": "What is your name, please?",
    "cars.c.u4": "Esther Wanjiru.",
    "cars.c.a4": "A family car for five days from tomorrow, for Esther Wanjiru. Shall I reserve it?",
    "cars.c.u5": "Yes, reserve it.",
    "cars.c.a5": "Reserved. Your code is CR-3390.",
}

_CARS = json.dumps({"date": TOMORROW, "cars": [{"car": "small", "price_per_day_eur": 35},
                                               {"car": "family", "price_per_day_eur": 55}]})
FLOWS = [
    ("hotel", "a", [("u", 1), ("call", "check_rooms", {"date": "tomorrow", "nights": 3, "guests": 2},
                                json.dumps({"date": TOMORROW, "available": True, "price_per_night_eur": 80})),
                    ("a", 1), ("u", 2), ("a", 2), ("u", 3),
                    ("call", "book_room", {"name": "Grace Okafor", "date": TOMORROW, "nights": 3, "guests": 2},
                     _booked("HT-5512")), ("a", 3)]),
    ("hotel", "c", [("u", 1), ("a", 1), ("u", 2),
                    ("call", "check_rooms", {"date": "tomorrow", "nights": 2, "guests": 2},
                     json.dumps({"date": TOMORROW, "available": True, "price_per_night_eur": 80})),
                    ("a", 2), ("u", 3), ("a", 3), ("u", 4),
                    ("call", "book_room", {"name": "Samuel Phiri", "date": TOMORROW, "nights": 2, "guests": 2},
                     _booked("HT-2045")), ("a", 4)]),
    ("cars", "a", [("u", 1), ("call", "check_cars", {"date": "tomorrow", "days": 4}, _CARS),
                   ("a", 1), ("u", 2), ("a", 2), ("u", 3),
                   ("call", "reserve_car", {"name": "Fatima Bello", "date": TOMORROW, "days": 4, "car": "small"},
                    _booked("CR-7741")), ("a", 3)]),
    ("cars", "c", [("u", 1), ("a", 1), ("u", 2), ("call", "check_cars", {"date": "tomorrow", "days": 5}, _CARS),
                   ("a", 2), ("u", 3), ("a", 3), ("u", 4), ("a", 4), ("u", 5),
                   ("call", "reserve_car", {"name": "Esther Wanjiru", "date": TOMORROW, "days": 5, "car": "family"},
                    _booked("CR-3390")), ("a", 5)]),
]
_tm, _tf = timed_flows()
MASTER.update(_tm)
FLOWS += _tf

# v9: the behaviours LoRA 8 lacked in the served scenarios (f3e-013): a place heard the way the ASR writes it is
# passed to the tools by its standard English name; a tool that does not know a place is called once more with the
# standard spelling, else the caller is asked to repeat it; one tool chosen among several close ones. African cities
# and currencies, what a caller of these languages asks about (owner); other tools than
# the evaluation's (weather, local time, currency are the unseen-tools test), so that test stays unseen.
DOMAINS["city"] = {
    "prompt": "You are the voice assistant of Mynah City Info. You answer questions about museums, pharmacies, trains "
              "and exchange rates with the tools. Use the standard English name of a city in the tools, even when the "
              "caller says it another way. If a tool does not know a place, call it once more with the standard "
              "spelling; if it still fails, ask the caller to repeat the name. Use only the tool the question needs. "
              "Dates for the tools: YYYY-MM-DD, or today / tomorrow; currencies as ISO codes (USD, EUR, KES, NGN).",
    "tools": [tool("museum_hours", "Opening hours of a city's main museum on a date.", {"city": S, "date": S}),
              tool("pharmacy_hours", "Until when a pharmacy is open in a city on a date.", {"city": S, "date": S}),
              tool("train_times", "Train departures between two cities on a date.",
                   {"from_city": S, "to_city": S, "date": S}),
              tool("exchange_rate", "The exchange rate between two currencies today.", {"base": S, "quote": S})],
}


def _nowhere(place: str) -> str:
    return json.dumps({"error": f"no place called '{place}'"})


MASTER.update({
    "city.a.u1": "When does the main museum in Mombaza open tomorrow?",
    "city.a.a1": "Tomorrow the main museum in Mombasa opens at ten in the morning and closes at six in the evening.",
    "city.b.u1": "Is there a pharmacy open in Kigari tonight?",
    "city.b.a1": "Yes, in Kigali a pharmacy is open tonight until ten.",
    "city.c.u1": "What time are the trains from Nairobi to Kizu tomorrow?",
    "city.c.a1": "Sorry, I did not catch the city you are going to. Could you say it again?",
    "city.c.u2": "Kisumu.",
    "city.c.a2": "Tomorrow the trains from Nairobi to Kisumu leave at seven in the morning and at two in the afternoon.",
    "city.d.u1": "What is the exchange rate from dollars to shillings today?",
    "city.d.a1": "Today one US dollar is worth one hundred and twenty-nine Kenyan shillings.",
    "city.e.u1": "Is the museum in Lagoz open tomorrow?",
    "city.e.a1": "Yes, tomorrow the main museum in Lagos is open from ten in the morning to five in the afternoon.",
    "city.f.u1": "Until when is a pharmacy open in Kampla today?",
    "city.f.a1": "Today a pharmacy in Kampala is open until eight in the evening.",
    "city.g.u1": "Are there trains from Adis Abeba to Djibouti tomorrow?",
    "city.g.a1": "Yes, tomorrow a train leaves Addis Ababa for Djibouti at eight in the morning.",
    "city.h.u1": "How many naira is one euro today?",
    "city.h.a1": "Today one euro is worth one thousand six hundred naira.",
})
FLOWS += [
    ("city", "a", [("u", 1), ("call", "museum_hours", {"city": "Mombasa", "date": "tomorrow"},
                                json.dumps({"city": "Mombasa", "date": TOMORROW, "opens": "10:00", "closes": "18:00"})),
                   ("a", 1)]),
    ("city", "b", [("u", 1), ("call", "pharmacy_hours", {"city": "Kigari", "date": "today"}, _nowhere("Kigari")),
                   ("call", "pharmacy_hours", {"city": "Kigali", "date": "today"},
                    json.dumps({"city": "Kigali", "date": TODAY, "open_until": "22:00"})), ("a", 1)]),
    ("city", "c", [("u", 1), ("call", "train_times", {"from_city": "Nairobi", "to_city": "Kizu", "date": "tomorrow"},
                               _nowhere("Kizu")), ("a", 1), ("u", 2),
                   ("call", "train_times", {"from_city": "Nairobi", "to_city": "Kisumu", "date": "tomorrow"},
                    json.dumps({"date": TOMORROW, "departures": ["07:00", "14:00"]})), ("a", 2)]),
    ("city", "d", [("u", 1), ("call", "exchange_rate", {"base": "USD", "quote": "KES"},
                               json.dumps({"base": "USD", "quote": "KES", "rate": 129.0})), ("a", 1)]),
    ("city", "e", [("u", 1), ("call", "museum_hours", {"city": "Lagos", "date": "tomorrow"},
                               json.dumps({"city": "Lagos", "date": TOMORROW, "opens": "10:00", "closes": "17:00"})),
                   ("a", 1)]),
    ("city", "f", [("u", 1), ("call", "pharmacy_hours", {"city": "Kampala", "date": "today"},
                               json.dumps({"city": "Kampala", "date": TODAY, "open_until": "20:00"})), ("a", 1)]),
    ("city", "g", [("u", 1), ("call", "train_times", {"from_city": "Addis Ababa", "to_city": "Djibouti",
                                                       "date": "tomorrow"},
                               json.dumps({"date": TOMORROW, "departures": ["08:00"]})), ("a", 1)]),
    ("city", "h", [("u", 1), ("call", "exchange_rate", {"base": "EUR", "quote": "NGN"},
                               json.dumps({"base": "EUR", "quote": "NGN", "rate": 1600.0})), ("a", 1)]),
]


def keys_of(domain: str, variant: str, steps: list) -> list:
    """The MASTER keys a flow needs (pure)."""
    return [f"{domain}.{variant}.{'u' if s[0] == 'u' else 'a'}{s[1]}" for s in steps if s[0] in ("u", "a")]


def accepted(texts: dict, lang: str) -> dict:
    """{key: text} of a language: English from MASTER, else the accepted translations; a line that is only a name
    ("Kofi Mensah.") is the same in every language, so it is taken as written (pure)."""
    if lang == "en":
        return dict(MASTER)
    out = {k: v["text"] for k, v in (texts.get(lang) or {}).items() if v.get("ok")}
    for k, m in MASTER.items():
        if m.rstrip(".") in NAMES:
            out[k] = m
    return out


def renamed(seq: list, i: int) -> list:
    """Copy i of a flow with another caller name and booking code (i = 0: unchanged): the names stay as written in
    every translation, so one translated flow gives several cases (pure)."""
    if i == 0:
        return seq
    old = next((s[2]["name"] for s in seq if s[0] == "call" and "name" in s[2]), None)
    if old is None:                            # no caller name (city questions): one copy only
        return None
    new = NAMES[(NAMES.index(old) + 5 * i) % len(NAMES)] if old in NAMES else old
    codes = [json.loads(s[3]).get("code") for s in seq if s[0] == "call" and '"code"' in s[3]]
    rep = [(old, new)] + [(c, f"{c.split('-')[0]}-{(int(c.split('-')[1]) + 911 * i) % 9000 + 1000}") for c in codes if c]

    def sub(x):
        if isinstance(x, str):
            for a, b in rep:
                x = x.replace(a, b)
            return x
        if isinstance(x, dict):
            return {k: sub(v) for k, v in x.items()}
        return x
    return [tuple(sub(v) for v in s) for s in seq]


def dialogues(texts: dict, langs, copies: int = 1) -> list:
    """[(lang, domain, messages-with-targets)] for every flow whose sentences all exist in the language. Each item is
    a list of steps: ("user", text) / ("call", tool, args, result) / ("say", text)."""
    out = []
    for lang in langs:
        t = accepted(texts, lang)
        for dom, var, steps in FLOWS:
            if not all(k in t for k in keys_of(dom, var, steps)):
                continue
            seq = []
            for s in steps:
                if s[0] == "call":
                    seq.append(("call", s[1], s[2], s[3]))
                else:
                    seq.append(("user" if s[0] == "u" else "say", t[f"{dom}.{var}.{s[0]}{s[1]}"]))
            for i in range(copies):
                r = renamed(seq, i)
                if r is not None:
                    out.append((lang, dom, r))
    return out


def cases(texts: dict, langs, system_for, copies: int = 1) -> list:
    """(lang, messages, target, tool, args, tools) for every assistant step of every flow; ``system_for(prompt, lang)``
    builds the system prompt as the server does (africa_flow_diag style), so training sees what serving sends."""
    from frankenstein2.lab.africa_sft_data import call as render_call
    out = []
    for lang, dom, seq in dialogues(texts, langs, copies):
        tools = DOMAINS[dom]["tools"]
        msgs = [{"role": "system", "content": system_for(DOMAINS[dom]["prompt"], lang)}]
        for s in seq:
            if s[0] == "user":
                msgs.append({"role": "user", "content": s[1]})
            elif s[0] == "call":
                text = render_call(s[1], s[2])
                out.append((lang, list(msgs), text, s[1], dict(s[2]), tools))
                msgs += [{"role": "assistant", "content": text}, {"role": "tool", "content": s[3]}]
            else:
                out.append((lang, list(msgs), s[1], None, None, tools))
                msgs.append({"role": "assistant", "content": s[1]})
    return out


def served_system(prompt: str, lang: str) -> str:  # pragma: no cover - lab imports (GPU machine)
    """The system prompt as build.qwen_factory composes it for a scenario session (see africa_flow_diag)."""
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "frankenstein"))
    for d in ("agentbench", "multilingual"):
        sys.path.insert(0, str(root / "labs" / "multilingual" / "scripts" / d))
    from e1.tools_bench import POLICY as P1
    from frankenstein_s2s.lang import with_language
    from frankenstein2 import scenarios as SC
    from frankenstein2.llm.nano import BRIEF, POLICY
    from frankenstein2.server.build import session_lang
    policy = {**P1, **POLICY}
    return (with_language(prompt, session_lang(lang)) + "\n" + policy.get(lang, policy["en"]) + "\n"
            + BRIEF.get(lang, BRIEF["en"]) + "\n" + SC.TOOL_RULE.get(lang, SC.TOOL_RULE["en"]))


def main() -> None:  # pragma: no cover - files
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-master", required=True, help="write MASTER as JSON for africa_translate.py --master")
    a = ap.parse_args()
    Path(a.write_master).write_text(json.dumps(MASTER, ensure_ascii=False, indent=1))
    print("MASTER", len(MASTER), "sentences", len(FLOWS), "flows")


if __name__ == "__main__":
    main()
