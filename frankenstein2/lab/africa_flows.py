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

# The English master: every sentence a caller or the agent says, by key. Names and codes stay as written.
MASTER = {
    "clinic.a.u1": "Good morning, I would like an appointment with the doctor tomorrow at ten.",
    "clinic.a.a1": "Ten o'clock tomorrow is free. What is your name, please?",
    "clinic.a.u2": "My name is Amina Juma.",
    "clinic.a.a2": "An appointment for Amina Juma tomorrow at ten. Shall I book it?",
    "clinic.a.u3": "Yes, please book it.",
    "clinic.a.a3": "Your appointment is booked. Your code is CL-4821.",
    "clinic.b.u1": "Hello, is there a free appointment today at three in the afternoon?",
    "clinic.b.a1": "Three o'clock is taken. I have half past three or four o'clock. Which do you prefer?",
    "clinic.b.u2": "Half past three is fine.",
    "clinic.b.a2": "What is your name, please?",
    "clinic.b.u3": "Kofi Mensah.",
    "clinic.b.a3": "Kofi Mensah, today at half past three. Shall I confirm?",
    "clinic.b.u4": "Yes, confirm.",
    "clinic.b.a4": "Done. Your code is CL-3307.",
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
    "salon.a.u1": "Hi, I want a haircut tomorrow at eleven in the morning.",
    "salon.a.a1": "Eleven tomorrow is free for a haircut. Your name, please?",
    "salon.a.u2": "Joseph Banda.",
    "salon.a.a2": "A haircut tomorrow at eleven for Joseph Banda. Shall I book it?",
    "salon.a.u3": "Yes.",
    "salon.a.a3": "Booked. Your code is SL-2290.",
    "cars.a.u1": "Hello, I want to rent a small car for four days from tomorrow.",
    "cars.a.a1": "A small car is free for four days from tomorrow, at thirty-five euros a day. What is your name?",
    "cars.a.u2": "Fatima Bello.",
    "cars.a.a2": "A small car for four days from tomorrow, for Fatima Bello. Shall I reserve it?",
    "cars.a.u3": "Yes, please.",
    "cars.a.a3": "Reserved. Your code is CR-7741.",
    "boat.b.u1": "Good morning, a boat trip for three people tomorrow at nine, please.",
    "boat.b.a1": "Nine o'clock is full. There are trips at ten and at two in the afternoon. Which one would you like?",
    "boat.b.u2": "Ten o'clock.",
    "boat.b.a2": "Your name, please?",
    "boat.b.u3": "Daniel Mwangi.",
    "boat.b.a3": "Three people, tomorrow at ten, for Daniel Mwangi. Shall I book it?",
    "boat.b.u4": "Yes, that's right.",
    "boat.b.a4": "Booked. Your code is BT-6630.",
}


def _times(*ts, date=TOMORROW) -> str:
    return json.dumps({"date": date, "free_times": list(ts)})


def _booked(code: str) -> str:
    return json.dumps({"booked": True, "code": code})


# Each flow: (domain, variant, steps); a step is ("u", n) / ("a", n) for MASTER[f"{domain}.{variant}.{u|a}{n}"] or
# ("call", tool, args, result).
FLOWS = [
    ("clinic", "a", [("u", 1), ("call", "check_slots", {"date": "tomorrow"}, _times("09:30", "10:00", "11:30")),
                     ("a", 1), ("u", 2), ("a", 2), ("u", 3),
                     ("call", "book_appointment", {"name": "Amina Juma", "date": TOMORROW, "time": "10:00"},
                      _booked("CL-4821")), ("a", 3)]),
    ("clinic", "b", [("u", 1), ("call", "check_slots", {"date": "today"}, _times("15:30", "16:00", date=TODAY)),
                     ("a", 1), ("u", 2), ("a", 2), ("u", 3), ("a", 3), ("u", 4),
                     ("call", "book_appointment", {"name": "Kofi Mensah", "date": TODAY, "time": "15:30"},
                      _booked("CL-3307")), ("a", 4)]),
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
    ("salon", "a", [("u", 1), ("call", "check_times", {"date": "tomorrow", "service": "haircut"},
                                _times("10:00", "11:00", "14:00")),
                    ("a", 1), ("u", 2), ("a", 2), ("u", 3),
                    ("call", "book_service", {"name": "Joseph Banda", "date": TOMORROW, "time": "11:00",
                                              "service": "haircut"}, _booked("SL-2290")), ("a", 3)]),
    ("cars", "a", [("u", 1), ("call", "check_cars", {"date": "tomorrow", "days": 4},
                               json.dumps({"date": TOMORROW, "cars": [{"car": "small", "price_per_day_eur": 35},
                                                                      {"car": "family", "price_per_day_eur": 55}]})),
                   ("a", 1), ("u", 2), ("a", 2), ("u", 3),
                   ("call", "reserve_car", {"name": "Fatima Bello", "date": TOMORROW, "days": 4, "car": "small"},
                    _booked("CR-7741")), ("a", 3)]),
    ("boat", "b", [("u", 1), ("call", "check_trips", {"date": "tomorrow", "people": 3}, _times("10:00", "14:00")),
                   ("a", 1), ("u", 2), ("a", 2), ("u", 3), ("a", 3), ("u", 4),
                   ("call", "book_trip", {"name": "Daniel Mwangi", "date": TOMORROW, "time": "10:00", "people": 3},
                    _booked("BT-6630")), ("a", 4)]),
]


def keys_of(domain: str, variant: str, steps: list) -> list:
    """The MASTER keys a flow needs (pure)."""
    return [f"{domain}.{variant}.{'u' if s[0] == 'u' else 'a'}{s[1]}" for s in steps if s[0] in ("u", "a")]


def accepted(texts: dict, lang: str) -> dict:
    """{key: text} of a language: English from MASTER, else the accepted translations (pure)."""
    if lang == "en":
        return dict(MASTER)
    return {k: v["text"] for k, v in (texts.get(lang) or {}).items() if v.get("ok")}


def dialogues(texts: dict, langs) -> list:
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
            out.append((lang, dom, seq))
    return out


def cases(texts: dict, langs, system_for) -> list:
    """(lang, messages, target, tool, args, tools) for every assistant step of every flow; ``system_for(prompt, lang)``
    builds the system prompt as the server does (africa_flow_diag style), so training sees what serving sends."""
    from frankenstein2.lab.africa_sft_data import call as render_call
    out = []
    for lang, dom, seq in dialogues(texts, langs):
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


def served_system(prompt: str, lang: str) -> str:  # pragma: no cover - lab imports (DGX)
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
