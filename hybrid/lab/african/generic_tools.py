#!/usr/bin/env python3
"""Generic tool-use training data for the African tool LoRA: skills, not our tools.

The store and the booking flows (sft_data.py, flows.py) teach our own tools. This set teaches what any tool needs,
whatever its name or language, so a tool added tomorrow (a web search, a mobile-money balance...) works from its
schema alone:

  call      the caller asks, the matching tool is called with the arguments taken from the caller's words, and the
            answer gives the result's values (numbers in digits)
  missing   a required argument was not said: ask for it, no call
  error     the tool fails: say so and offer what can be done, no invented values
  chain     the first result feeds a second call
  none      greetings, thanks, a question no tool answers: answer, no call
  distract  every case offers 3 to 7 tools, among them look-alikes of the right one (weather / local time, balance /
            transfer, flights / buses), in random order

Tools are written in the OpenAI shape the server sends (tool_format.openai_tools). Their names and parameter names
are varied (web_search / search_web / internet_search; query / q / text) and their descriptions too, so the model
reads the schema instead of remembering a name. The English sentences are translated by lab/african/translate.py
(the values the call takes from a sentence must come back verbatim: ``keep``); one translated sentence serves
several cases (other tool names, other tool lists).

Held out, for the evaluation only: whole tools (HELD_TOOLS, never in a training case) and whole languages
(HELD_LANGS, never translated for training), so the score says whether the skill carries to a new tool and a new
language.

    python hybrid/lab/african/generic_tools.py --write-master generic_master.json
    python hybrid/lab/african/translate.py --model 9B --master generic_master.json --langs sw,... --out texts.json
    (training: scripts/train_africa_tools_lora.py --generic-texts texts.json; held-out rows: --write-heldout)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

S, N, I, B = {"type": "string"}, {"type": "number"}, {"type": "integer"}, {"type": "boolean"}

# Languages of the training cases: English (the bridge), the ten served ones and more of the 50Langs set; held out:
# never translated for training, only for the evaluation rows.
SERVED = ["sw", "sn", "lg", "zu", "xh", "ha", "ig", "yo", "rw", "am"]
EXTRA = ["af", "so", "om", "st", "ti", "rn", "ln", "ts", "tw", "ee", "ki", "luo"]
HELD_LANGS = ["ny", "tn", "wo"]
TRAIN_LANGS = ["en"] + SERVED + EXTRA

# name -> (descriptions, {param: (schema, [other names])}, required, [other tool names])
TOOLS = {
    "web_search": (["Search the web and return the top results.", "Look something up on the internet."],
                   {"query": (S, ["q", "text"])}, ["query"], ["search_web", "internet_search"]),
    "get_weather": (["Current weather and today's forecast for a city.", "Weather conditions in a place."],
                    {"city": (S, ["place", "location"])}, ["city"], ["weather_now", "check_weather"]),
    "get_local_time": (["The current local time and date in a city.", "What time it is now somewhere."],
                       {"city": (S, ["place", "location"])}, ["city"], ["local_time", "time_in_city"]),
    "convert_currency": (["Convert an amount from one currency to another at today's rate.",
                          "Currency conversion."],
                         {"amount": (N, ["value"]), "from": (S, ["from_currency", "source"]),
                          "to": (S, ["to_currency", "target"])}, ["amount", "from", "to"],
                         ["currency_convert", "exchange_money"]),
    "set_reminder": (["Set a reminder for the caller at a date and time.", "Create a reminder."],
                     {"text": (S, ["note", "message"]), "date": (S, ["day"]), "time": (S, ["at"])},
                     ["text", "date", "time"], ["create_reminder", "remind_me"]),
    "send_message": (["Send a text message to a contact.", "Send an SMS."],
                     {"to": (S, ["contact", "recipient"]), "text": (S, ["message", "body"])}, ["to", "text"],
                     ["send_sms", "text_contact"]),
    "track_package": (["Where a parcel is, from its tracking number.", "Parcel tracking."],
                      {"tracking_number": (S, ["tracking_id", "parcel_id"])}, ["tracking_number"],
                      ["parcel_status", "track_parcel"]),
    "order_status": (["The status of an order, from its order number.", "Look up an order."],
                     {"order_id": (S, ["order_number", "id"])}, ["order_id"], ["check_order", "get_order"]),
    "account_balance": (["The balance of the caller's mobile-money account.", "Wallet balance."],
                        {"account": (S, ["phone", "wallet"])}, ["account"], ["get_balance", "wallet_balance"]),
    "send_money": (["Send money from the caller's mobile-money account (only after the caller confirmed).",
                    "Money transfer."],
                   {"to": (S, ["recipient", "phone"]), "amount": (N, ["value"])}, ["to", "amount"],
                   ["transfer_money", "pay_contact"]),
    "bill_amount": (["The amount due on a utility bill, from the meter or account number.", "Bill lookup."],
                    {"account": (S, ["meter", "customer_number"])}, ["account"], ["get_bill", "check_bill"]),
    "market_price": (["Today's market price of a crop or food item in a town, per kilogram.",
                      "Market prices."],
                     {"item": (S, ["product", "crop"]), "town": (S, ["market", "city"])}, ["item", "town"],
                     ["crop_price", "food_price"]),
    "search_flights": (["Flights between two cities on a date, with prices.", "Find flights."],
                       {"from": (S, ["origin"]), "to": (S, ["destination"]), "date": (S, ["day"])},
                       ["from", "to", "date"], ["find_flights", "flight_search"]),
    "book_taxi": (["Book a taxi from a pickup address (only after the caller confirmed).", "Order a taxi."],
                  {"pickup": (S, ["from", "address"]), "time": (S, ["at"])}, ["pickup"], ["order_taxi", "call_cab"]),
    "translate_text": (["Translate a short text into another language.", "Translation."],
                       {"text": (S, ["sentence"]), "language": (S, ["target_language", "to"])},
                       ["text", "language"], ["translate", "translation"]),
    "find_hospital": (["The nearest hospitals to a town, with phone numbers.", "Hospital finder."],
                      {"town": (S, ["city", "place"])}, ["town"], ["nearest_hospital", "hospital_search"]),
    "school_fees": (["The fees still due for a pupil, from the student number.", "School fees balance."],
                    {"student_id": (S, ["pupil_number", "id"])}, ["student_id"], ["fees_balance", "get_fees"]),
    "airtime_topup": (["Buy airtime for a phone number (only after the caller confirmed).", "Top up airtime."],
                      {"phone": (S, ["number"]), "amount": (N, ["value"])}, ["phone", "amount"],
                      ["buy_airtime", "recharge"]),
    "train_times": (["The next trains between two stations.", "Train timetable."],
                    {"from": (S, ["origin"]), "to": (S, ["destination"])}, ["from", "to"],
                    ["next_trains", "rail_times"]),
    "exchange_rate": (["Today's exchange rate between two currencies.", "Rate lookup."],
                      {"from": (S, ["base"]), "to": (S, ["quote"])}, ["from", "to"], ["get_rate", "fx_rate"]),
    # held out: never in a training case
    "fuel_price": (["Today's price of petrol and diesel in a city, per litre.", "Fuel prices."],
                   {"city": (S, ["place", "town"])}, ["city"], ["petrol_price", "get_fuel_price"]),
    "find_pharmacy": (["Pharmacies open now near a place.", "Open pharmacies."],
                      {"place": (S, ["town", "area"])}, ["place"], ["open_pharmacy", "pharmacy_near"]),
    "football_score": (["The score of a team's latest football match.", "Match results."],
                       {"team": (S, ["club"])}, ["team"], ["match_score", "latest_result"]),
    "bus_times": (["The next buses between two towns.", "Bus timetable."],
                  {"from": (S, ["origin"]), "to": (S, ["destination"])}, ["from", "to"], ["next_buses", "coach_times"]),
}
HELD_TOOLS = {"fuel_price", "find_pharmacy", "football_score", "bus_times"}
# look-alikes offered together, so the right one must be read from its description
NEAR = {"get_weather": ["get_local_time"], "get_local_time": ["get_weather"], "account_balance": ["send_money"],
        "send_money": ["account_balance", "airtime_topup"], "search_flights": ["train_times", "bus_times"],
        "train_times": ["search_flights", "bus_times"], "convert_currency": ["exchange_rate"],
        "exchange_rate": ["convert_currency"], "track_package": ["order_status"], "order_status": ["track_package"],
        "bill_amount": ["account_balance"], "fuel_price": ["market_price"], "bus_times": ["train_times"],
        "football_score": ["web_search"], "find_pharmacy": ["find_hospital"], "find_hospital": ["find_pharmacy"]}

TODAY, TOMORROW = "2026-11-20", "2026-11-21"

# Episodes in English. u = caller, f = the agent's answer; args are taken from u (the "keep" tokens), the result's
# values appear in f in digits. kind: call | missing | error | chain | none.
EP = [
    # web_search
    dict(k="ws1", tool="web_search", kind="call", u="Can you look up who won the Africa Cup of Nations in 2024?",
         args={"query": "Africa Cup of Nations 2024 winner"}, keep=["2024"],
         res={"results": [{"title": "Ivory Coast win the 2024 Africa Cup of Nations", "date": "2024-02-11"}]},
         f="Ivory Coast won the Africa Cup of Nations in 2024, the final was on 11 February."),
    dict(k="ws2", tool="web_search", kind="call", u="Search the internet for the opening hours of the Nairobi National Museum.",
         args={"query": "Nairobi National Museum opening hours"}, keep=["Nairobi"],
         res={"results": [{"title": "Nairobi National Museum", "snippet": "Open daily 08:30 to 17:30"}]},
         f="The Nairobi National Museum is open every day from 08:30 to 17:30."),
    dict(k="ws3", tool="web_search", kind="missing", u="Can you search something on the internet for me?",
         f="Of course. What would you like me to search for?"),
    dict(k="ws4", tool="web_search", kind="error", u="Look up the population of Kigali, please.",
         args={"query": "population of Kigali"}, keep=["Kigali"], res={"error": "search unavailable"},
         f="I'm sorry, the search is not working right now. Could you ask me again in a few minutes?"),
    # weather / time (look-alikes)
    dict(k="we1", tool="get_weather", kind="call", u="What is the weather like in Lagos today?", args={"city": "Lagos"},
         keep=["Lagos"], res={"city": "Lagos", "temp_c": 31, "conditions": "sunny", "rain_chance": 10},
         f="In Lagos it is sunny and 31 degrees, with a 10 percent chance of rain."),
    dict(k="we2", tool="get_weather", kind="call", u="Will it rain in Kampala this afternoon?", args={"city": "Kampala"},
         keep=["Kampala"], res={"city": "Kampala", "temp_c": 24, "conditions": "showers", "rain_chance": 70},
         f="Yes, showers are likely in Kampala, a 70 percent chance, and it is 24 degrees."),
    dict(k="we3", tool="get_weather", kind="missing", u="What's the weather going to be like?",
         f="Which city would you like the weather for?"),
    dict(k="ti1", tool="get_local_time", kind="call", u="What time is it now in Addis Ababa?",
         args={"city": "Addis Ababa"}, keep=["Addis Ababa"], res={"city": "Addis Ababa", "time": "14:05", "date": TODAY},
         f="It is 14:05 in Addis Ababa."),
    dict(k="ti2", tool="get_local_time", kind="call", u="Is it already evening in Johannesburg?",
         args={"city": "Johannesburg"}, keep=["Johannesburg"],
         res={"city": "Johannesburg", "time": "18:40", "date": TODAY}, f="Yes, it is 18:40 in Johannesburg."),
    # money
    dict(k="cc1", tool="convert_currency", kind="call", u="How much is 100 dollars in Kenyan shillings?",
         args={"amount": 100, "from": "USD", "to": "KES"}, keep=["100"],
         res={"amount": 100, "from": "USD", "to": "KES", "result": 12950},
         f="100 dollars is 12950 Kenyan shillings at today's rate."),
    dict(k="cc2", tool="convert_currency", kind="call", u="Convert 5000 naira to euros, please.",
         args={"amount": 5000, "from": "NGN", "to": "EUR"}, keep=["5000"],
         res={"amount": 5000, "from": "NGN", "to": "EUR", "result": 2.9}, f="5000 naira is about 2.9 euros."),
    dict(k="cc3", tool="convert_currency", kind="missing", u="I want to change some dollars into rand.",
         f="How many dollars would you like to change?"),
    dict(k="fx1", tool="exchange_rate", kind="call", u="What is today's rate between the euro and the Ghana cedi?",
         args={"from": "EUR", "to": "GHS"}, keep=[], res={"from": "EUR", "to": "GHS", "rate": 16.4},
         f="Today one euro is 16.4 Ghana cedis."),
    dict(k="ab1", tool="account_balance", kind="call", u="What is the balance on my wallet 0722 456 789?",
         args={"account": "0722456789"}, keep=["0722", "456", "789"], res={"account": "0722456789", "balance": 3450, "currency": "KES"},
         f="Your balance is 3450 shillings."),
    dict(k="ab2", tool="account_balance", kind="missing", u="How much money do I have left on my account?",
         f="Please tell me the phone number of the account."),
    dict(k="sm1", tool="send_money", kind="call", u="Yes, I confirm, send 2000 to 0788 123 456.",
         args={"to": "0788123456", "amount": 2000}, keep=["2000", "0788", "123", "456"],
         res={"sent": True, "amount": 2000, "to": "0788123456", "reference": "TX-55210"},
         f="Done, 2000 has been sent to 0788 123 456, the reference is TX-55210."),
    dict(k="sm2", tool="send_money", kind="error", u="Yes, send 50000 to 0711 222 333, I confirm.",
         args={"to": "0711222333", "amount": 50000}, keep=["50000", "0711", "222", "333"],
         res={"error": "insufficient balance", "balance": 3450},
         f="I'm sorry, the transfer did not go through: your balance is 3450, which is not enough."),
    dict(k="at1", tool="airtime_topup", kind="call", u="Yes, please buy 500 of airtime for 0803 555 1212.",
         args={"phone": "08035551212", "amount": 500}, keep=["500", "0803", "555", "1212"],
         res={"done": True, "phone": "08035551212", "amount": 500}, f="Done, 500 of airtime was added to 0803 555 1212."),
    dict(k="bi1", tool="bill_amount", kind="call", u="How much do I owe on my electricity meter 45120987?",
         args={"account": "45120987"}, keep=["45120987"], res={"account": "45120987", "due": 1870, "due_date": "2026-11-30"},
         f="You owe 1870 on that meter, to be paid by 30 November."),
    dict(k="sf1", tool="school_fees", kind="call", u="How much is still due for student number 20931?",
         args={"student_id": "20931"}, keep=["20931"], res={"student_id": "20931", "due": 15000, "term": "Term 3"},
         f="15000 is still due for this term."),
    # parcels and orders (look-alikes)
    dict(k="tp1", tool="track_package", kind="call", u="Where is my parcel? The tracking number is KX 7781 2290.",
         args={"tracking_number": "KX77812290"}, keep=["KX", "7781", "2290"],
         res={"status": "in transit", "city": "Dar es Salaam", "eta": "2026-11-22"},
         f="Your parcel is in transit in Dar es Salaam and should arrive on 22 November."),
    dict(k="tp2", tool="track_package", kind="missing", u="I want to know where my parcel is.",
         f="Of course, what is the tracking number?"),
    dict(k="os1", tool="order_status", kind="call", u="Can you check my order 55817?", args={"order_id": "55817"},
         keep=["55817"], res={"order_id": "55817", "status": "shipped", "tracking_number": "KX77812290"},
         f="Your order 55817 has been shipped, the tracking number is KX77812290."),
    dict(k="os2", tool="order_status", kind="error", u="What happened to my order 90001?", args={"order_id": "90001"},
         keep=["90001"], res={"error": "order not found"},
         f="I'm sorry, I can't find an order with the number 90001. Could you check the number?"),
    # markets, travel
    dict(k="mp1", tool="market_price", kind="call", u="What is the price of maize in Kisumu market today?",
         args={"item": "maize", "town": "Kisumu"}, keep=["Kisumu"],
         res={"item": "maize", "town": "Kisumu", "price_per_kg": 55, "currency": "KES"},
         f="Maize is 55 shillings a kilo in Kisumu today."),
    dict(k="mp2", tool="market_price", kind="call", u="How much are tomatoes in Kano today?",
         args={"item": "tomatoes", "town": "Kano"}, keep=["Kano"],
         res={"item": "tomatoes", "town": "Kano", "price_per_kg": 900, "currency": "NGN"},
         f="Tomatoes are 900 naira a kilo in Kano today."),
    dict(k="mp3", tool="market_price", kind="missing", u="How much is rice today?",
         f="In which town would you like the price of rice?"),
    dict(k="fl1", tool="search_flights", kind="call", u="Are there flights from Accra to Nairobi tomorrow?",
         args={"from": "Accra", "to": "Nairobi", "date": TOMORROW}, keep=["Accra", "Nairobi"],
         res={"flights": [{"depart": "09:15", "price": 420, "currency": "USD"}, {"depart": "22:40", "price": 365}]},
         f="Yes, there are flights at 09:15 for 420 dollars and at 22:40 for 365 dollars."),
    dict(k="fl2", tool="search_flights", kind="missing", u="I need a flight to Kigali.",
         f="From which city, and on which day?"),
    dict(k="tr1", tool="train_times", kind="call", u="When is the next train from Nairobi to Mombasa?",
         args={"from": "Nairobi", "to": "Mombasa"}, keep=["Nairobi", "Mombasa"],
         res={"trains": [{"depart": "08:00", "arrive": "13:45"}, {"depart": "15:00", "arrive": "20:50"}]},
         f="The next train leaves at 08:00 and arrives at 13:45; there is another at 15:00."),
    dict(k="tx1", tool="book_taxi", kind="call", u="Yes, book it: a taxi from 12 Moi Avenue at 18:30.",
         args={"pickup": "12 Moi Avenue", "time": "18:30"}, keep=["12", "Moi Avenue", "18:30"],
         res={"booked": True, "driver": "Peter", "car": "KDA 431B", "eta_min": 6},
         f="Your taxi is booked: Peter, car KDA 431B, will be there in 6 minutes."),
    dict(k="tx2", tool="book_taxi", kind="missing", u="I need a taxi, please.", f="Of course, where should it pick you up?"),
    dict(k="hs1", tool="find_hospital", kind="call", u="Which hospital is closest to Gulu?", args={"town": "Gulu"},
         keep=["Gulu"], res={"hospitals": [{"name": "Gulu Regional Referral Hospital", "phone": "0471 432 061"}]},
         f="The closest is Gulu Regional Referral Hospital, phone 0471 432 061."),
    dict(k="tt1", tool="translate_text", kind="call", u="How do you say thank you very much in French?",
         args={"text": "thank you very much", "language": "French"}, keep=[],
         res={"translation": "merci beaucoup"}, f="In French you say merci beaucoup."),
    dict(k="rm1", tool="set_reminder", kind="call", u="Remind me to call Grace Okafor tomorrow at 09:00.",
         args={"text": "call Grace Okafor", "date": TOMORROW, "time": "09:00"}, keep=["Grace Okafor", "09:00"],
         res={"set": True, "id": "R-310"}, f="Done, I will remind you tomorrow at 09:00 to call Grace Okafor."),
    dict(k="rm2", tool="set_reminder", kind="missing", u="Remind me to pay the rent.",
         f="Of course. On which day and at what time?"),
    dict(k="ms1", tool="send_message", kind="call", u="Send a message to Kofi Mensah: I will be late, start without me.",
         args={"to": "Kofi Mensah", "text": "I will be late, start without me."}, keep=["Kofi Mensah"],
         res={"sent": True}, f="Your message has been sent to Kofi Mensah."),
    # chains: the first result feeds the second call
    dict(k="ch1", tool="order_status", tool2="track_package", kind="chain", u="Where is my order 55817 now?",
         args={"order_id": "55817"}, keep=["55817"], res={"order_id": "55817", "status": "shipped", "tracking_number": "KX77812290"},
         args2={"tracking_number": "KX77812290"}, res2={"status": "out for delivery", "city": "Arusha"},
         f="Your order 55817 is out for delivery in Arusha today."),
    dict(k="ch2", tool="get_local_time", tool2="get_weather", kind="chain",
         u="What time is it in Dakar, and what's the weather there?", args={"city": "Dakar"}, keep=["Dakar"],
         res={"city": "Dakar", "time": "11:20"}, args2={"city": "Dakar"}, res2={"city": "Dakar", "temp_c": 27, "conditions": "clear"},
         f="It is 11:20 in Dakar, the sky is clear and it is 27 degrees."),
    dict(k="ch3", tool="exchange_rate", tool2="convert_currency", kind="chain",
         u="What is the rate from dollars to naira, and how much would 200 dollars be?",
         args={"from": "USD", "to": "NGN"}, keep=["200"], res={"from": "USD", "to": "NGN", "rate": 1610},
         args2={"amount": 200, "from": "USD", "to": "NGN"}, res2={"result": 322000},
         f="One dollar is 1610 naira today, so 200 dollars is 322000 naira."),
    # no tool
    dict(k="no1", kind="none", u="Hello, good morning!", f="Good morning! How can I help you today?"),
    dict(k="no2", kind="none", u="Thank you very much, that's all.", f="You're welcome, have a good day!"),
    dict(k="no3", kind="none", u="Who are you?", f="I am the voice assistant. How can I help you?"),
    dict(k="no4", kind="none", u="Can you sing me a song?", f="I'm sorry, I can't sing, but I'm happy to help with something else."),
    dict(k="no5", kind="none", u="Okay, wait a moment please.", f="Of course, take your time."),
    dict(k="no6", kind="none", u="Sorry, can you repeat that?", f="Of course. What would you like me to repeat?"),
    dict(k="no7", kind="none", u="Goodbye!", f="Goodbye, take care!"),
    dict(k="no8", kind="none", u="How are you today?", f="I'm well, thank you. How can I help you?"),
    # held-out tools (evaluation only)
    dict(k="hf1", tool="fuel_price", kind="call", u="How much is petrol in Lusaka today?", args={"city": "Lusaka"},
         keep=["Lusaka"], res={"city": "Lusaka", "petrol": 31.2, "diesel": 29.8, "currency": "ZMW"},
         f="Petrol is 31.2 kwacha a litre in Lusaka today."),
    dict(k="hf2", tool="find_pharmacy", kind="call", u="Is there a pharmacy open now near Kisumu?",
         args={"place": "Kisumu"}, keep=["Kisumu"], res={"pharmacies": [{"name": "Lakeside Pharmacy", "closes": "22:00"}]},
         f="Yes, Lakeside Pharmacy is open until 22:00."),
    dict(k="hf3", tool="football_score", kind="call", u="What was the score of Simba SC's last match?",
         args={"team": "Simba SC"}, keep=["Simba SC"], res={"team": "Simba SC", "score": "2-1", "against": "Yanga"},
         f="Simba SC won 2-1 against Yanga."),
    dict(k="hf4", tool="bus_times", kind="call", u="When is the next bus from Harare to Bulawayo?",
         args={"from": "Harare", "to": "Bulawayo"}, keep=["Harare", "Bulawayo"],
         res={"buses": [{"depart": "07:30"}, {"depart": "13:00"}]}, f="The next buses leave at 07:30 and at 13:00."),
    dict(k="hf5", tool="fuel_price", kind="missing", u="What's the price of diesel today?",
         f="In which city would you like the price of diesel?"),
]

SYSTEMS = [
    "You are a helpful voice assistant. Use the tools when they can answer the caller; never invent values.",
    "You are the phone assistant of a service company. Answer briefly, and call a tool when the caller needs data.",
    "You are a friendly assistant on a phone line. Keep answers to one or two sentences.",
]


def master() -> dict:
    """{key: {"text", "keep"}} for translate.py: every caller line and every answer of EP (pure)."""
    out = {}
    for e in EP:
        out[f"{e['k']}.u"] = {"text": e["u"], "keep": list(e.get("keep", []))}
        out[f"{e['k']}.f"] = {"text": e["f"], "keep": []}
    return out


def schema(name: str, rng: random.Random, plain: bool = False) -> tuple:
    """(OpenAI-shape tool, {canonical param: shown param}) with the tool's name, parameter names and description
    varied (plain=True: the canonical ones)."""
    descs, props, req, alts = TOOLS[name]
    shown = name if plain or rng.random() < 0.4 else rng.choice(alts)
    pmap = {p: (p if plain or rng.random() < 0.6 else rng.choice(o)) for p, (_, o) in props.items()}
    desc = descs[0] if plain else rng.choice(descs)
    t = {"type": "function", "function": {"name": shown, "description": desc, "parameters": {
        "type": "object", "properties": {pmap[p]: dict(sc) for p, (sc, _) in props.items()},
        "required": [pmap[p] for p in req]}}}
    return t, pmap


def offered(need: list, rng: random.Random, pool, plain: bool = False) -> tuple:
    """The tools of one case: the needed ones, their look-alikes, random others (3..7 in all), shuffled. Returns
    (tools, {canonical tool: (shown name, param map)})."""
    names = list(dict.fromkeys(need + [x for n in need for x in NEAR.get(n, []) if x in pool]))
    others = [x for x in pool if x not in names]
    rng.shuffle(others)
    names += others[:max(0, rng.randint(3, 7) - len(names))]
    rng.shuffle(names)
    tools, shown = [], {}
    for n in names:
        t, pmap = schema(n, rng, plain)
        tools.append(t)
        shown[n] = (t["function"]["name"], pmap)
    return tools, shown


def _args(shown, tool, args):
    name, pmap = shown[tool]
    return name, {pmap[k]: v for k, v in args.items()}


def accepted(texts: dict, lang: str) -> dict:
    if lang == "en":
        return {k: v["text"] for k, v in master().items()}
    return {k: v["text"] for k, v in (texts.get(lang) or {}).items() if v.get("ok")}


def cases(texts: dict, langs, system_for, copies: int = 2, held: bool = False, seed: int = 1234) -> list:
    """(lang, messages, target, tool, args, tools) for the trainer: every assistant step of every episode whose two
    sentences exist in the language, ``copies`` times with other tool names / lists. held=True: the held-out
    episodes (HELD_TOOLS) only, plain tool names (pure but for ``system_for``)."""
    from hybrid.lab.african.sft_data import call as render_call
    rng = random.Random(seed)
    pool = list(TOOLS) if held else [n for n in TOOLS if n not in HELD_TOOLS]   # a held tool never in training
    out = []
    for lang in langs:
        t = accepted(texts, lang)
        for e in EP:
            is_held = e.get("tool") in HELD_TOOLS
            if is_held != held or f"{e['k']}.u" not in t or f"{e['k']}.f" not in t:
                continue
            if held and e["kind"] == "none":
                continue
            for c in range(1 if held else copies):
                need = [x for x in (e.get("tool"), e.get("tool2")) if x]
                tools, shown = offered(need, rng, pool, plain=held)
                sysm = system_for(rng.choice(SYSTEMS), lang)
                msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": t[f"{e['k']}.u"]}]
                f = t[f"{e['k']}.f"]
                if e["kind"] in ("none", "missing"):
                    out.append((lang, msgs, f, None, None, tools))
                    continue
                name, args = _args(shown, e["tool"], e["args"])
                call = render_call(name, args)
                out.append((lang, list(msgs), call, name, args, tools))
                msgs += [{"role": "assistant", "content": call}, {"role": "tool", "content": json.dumps(e["res"])}]
                if e["kind"] == "chain":
                    name2, args2 = _args(shown, e["tool2"], e["args2"])
                    call2 = render_call(name2, args2)
                    out.append((lang, list(msgs), call2, name2, args2, tools))
                    msgs += [{"role": "assistant", "content": call2},
                             {"role": "tool", "content": json.dumps(e["res2"])}]
                out.append((lang, list(msgs), f, None, None, tools))
    return out


def heldout_rows(texts: dict, langs, system_for) -> list:
    """Evaluation rows (labs/omni_duplex/africa_sft_eval.py, each with its own tools): the held-out tools in every
    language given, and every training episode's first step in the held-out languages."""
    rows = []
    for lang, msgs, target, tool, args, tools in cases(texts, langs, system_for, held=True):
        rows.append({"lang": lang, "messages": msgs[1:], "system": msgs[0]["content"], "target": target, "tool": tool,
                     "args": args, "tools": tools, "split": "held_tool"})
    unseen_langs = [x for x in langs if x in HELD_LANGS]
    for lang, msgs, target, tool, args, tools in cases(texts, unseen_langs, system_for, copies=1, seed=99):
        if len(msgs) == 2:                          # the first step only: the caller's line
            rows.append({"lang": lang, "messages": msgs[1:], "system": msgs[0]["content"], "target": target,
                         "tool": tool, "args": args, "tools": tools, "split": "held_lang"})
    return rows


def main() -> None:  # pragma: no cover - files / lab imports
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-master", default="")
    ap.add_argument("--write-heldout", default="", help="evaluation rows from --texts (held tools, held languages)")
    ap.add_argument("--texts", default="")
    a = ap.parse_args()
    if a.write_master:
        m = master()
        Path(a.write_master).write_text(json.dumps(m, ensure_ascii=False, indent=1))
        print("MASTER", len(m), "sentences", len(EP), "episodes", len(TOOLS), "tools", flush=True)
    if a.write_heldout:
        from hybrid.lab.african.flows import served_system
        texts = json.loads(Path(a.texts).read_text()) if a.texts else {}
        rows = heldout_rows(texts, ["en"] + sorted(texts), served_system)
        Path(a.write_heldout).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print("HELDOUT", len(rows), {s: sum(r["split"] == s for r in rows) for s in ("held_tool", "held_lang")})


if __name__ == "__main__":
    main()
