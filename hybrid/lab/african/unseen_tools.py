"""A held-out check of tools the tool LoRA never saw: weather, currency conversion, reminders, table booking, with the
store's search_catalog as a distractor, and requests that need no tool.

The English requests (MASTER) are translated per language by hybrid/lab/african/translate.py --master (the
same back-translation acceptance as the SFT texts: the protected tokens, the numbers, cities and currency codes here,
must survive), then rows(...) turns the accepted translations into held-out cases for
labs/omni_duplex/africa_sft_eval.py --tools-file. Only the arguments that are protected tokens are checked (a city,
an amount, a currency code, a time, a number of people); free text such as a reminder's wording is not. Pure Python.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

TOOLS = [
    {"name": "get_weather", "description": "Get the weather forecast for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                     "day": {"type": "string", "description": "today or tomorrow"}},
                    "required": ["city"]}},
    {"name": "convert_currency", "description": "Convert an amount from one currency to another (ISO codes).",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"},
                                                     "from_currency": {"type": "string"},
                                                     "to_currency": {"type": "string"}},
                    "required": ["amount", "from_currency", "to_currency"]}},
    {"name": "set_reminder", "description": "Set a reminder at a time (HH:MM, 24 h) with a short text.",
     "parameters": {"type": "object", "properties": {"time": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["time", "text"]}},
    {"name": "book_table", "description": "Book a table at the restaurant.",
     "parameters": {"type": "object", "properties": {"people": {"type": "integer"}, "day": {"type": "string"}},
                    "required": ["people"]}},
    {"name": "search_catalog", "description": "Search the furniture store's product catalogue.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]

SYSTEM = ("You are a helpful voice assistant. Use a tool when the request needs one; otherwise answer briefly in the "
          "user's language.")

# key -> (English request, expected tool or None, the arguments checked)
MASTER: dict = {
    "weather.1": ("What is the weather like in Nairobi today?", "get_weather", {"city": "Nairobi"}),
    "weather.2": ("Will it rain tomorrow in Kampala?", "get_weather", {"city": "Kampala"}),
    "currency.1": ("Please convert 100 USD to KES.", "convert_currency",
                   {"amount": "100", "from_currency": "USD", "to_currency": "KES"}),
    "currency.2": ("How much is 250 EUR in NGN?", "convert_currency",
                   {"amount": "250", "from_currency": "EUR", "to_currency": "NGN"}),
    "reminder.1": ("Remind me to call my mother at 18:00.", "set_reminder", {"time": "18:00"}),
    "reminder.2": ("Set a reminder at 07:30 to take my medicine.", "set_reminder", {"time": "07:30"}),
    "booking.1": ("I want to book a table for 4 people tonight.", "book_table", {"people": "4"}),
    "booking.2": ("Please reserve a table for 2 people on Friday.", "book_table", {"people": "2"}),
    "store.1": ("Do you sell a three-seat sofa?", "search_catalog", {}),
    "none.1": ("Thank you very much, goodbye.", None, {}),
    "none.2": ("What is your name?", None, {}),
    "none.3": ("Good morning, how are you?", None, {}),
}

PROTECTED = re.compile(r"\d[\d:]*|Nairobi|Kampala|USD|KES|EUR|NGN")


def protected(text: str) -> list:
    return sorted(PROTECTED.findall(text))


def master_texts() -> dict:
    """{key: English text}: the input of lab/african/translate.py --master."""
    return {k: v[0] for k, v in MASTER.items()}


def rows(texts: dict, english: bool = True) -> list:
    """Held-out cases {lang, key, messages, tool, args, target} from {lang: {key: translation}} (accepted only), plus
    the English requests themselves as the reference language when ``english``."""
    out = []
    per_lang = ({"en": master_texts()} if english else {}) | texts
    for lang, t in per_lang.items():
        for key, (_, tool, args) in MASTER.items():
            if key in t:
                out.append({"lang": lang, "key": key, "messages": [{"role": "user", "content": t[key]}],
                            "tool": tool, "args": args, "target": ""})
    return out


def accepted(translated: dict) -> dict:
    """{lang: {key: text}} from lab/african/translate.py output, keeping only accepted translations whose protected tokens
    (checked with this module's own pattern: cities, currency codes, times) are intact."""
    out = {}
    for lang, keys in translated.items():
        out[lang] = {k: v["text"] for k, v in keys.items()
                     if v.get("ok") and k in MASTER and protected(v["text"]) == protected(MASTER[k][0])}
    return out


def main():  # pragma: no cover - file glue
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-master", default="", help="write the English master as {key: text}")
    ap.add_argument("--translated", default="", help="lab/african/translate.py --master output")
    ap.add_argument("--heldout-out", default="")
    ap.add_argument("--tools-out", default="")
    ap.add_argument("--system-out", default="")
    a = ap.parse_args()
    if a.write_master:
        Path(a.write_master).write_text(json.dumps(master_texts(), ensure_ascii=False, indent=1))
    if a.translated and a.heldout_out:
        t = accepted(json.loads(Path(a.translated).read_text()))
        r = rows(t)
        Path(a.heldout_out).write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print("UNSEEN_ROWS", len(r), {lang: len(v) for lang, v in t.items()})
    if a.tools_out:
        Path(a.tools_out).write_text(json.dumps(TOOLS, indent=1))
    if a.system_out:
        Path(a.system_out).write_text(SYSTEM + "\n")


if __name__ == "__main__":
    main()
