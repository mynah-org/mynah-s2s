"""Qwen3.5 (2B / 4B, Apache-2.0) as an LLM plugin, for A/B against Nano (the small-LLM tool benchmark found Qwen3.5-4B
on par with Nano 9B on our suites at ~8 GiB bf16, Qwen3.5-2B the light option).

The model needs a newer transformers than the engine's environment, so it runs in its own process
(``qwen_server.py``, JSON lines), like the ears and the talker. This module holds the model-free parts (the
Qwen3.5 XML tool-call parser, the streaming splitter that hides call markup from speech, the round logic) and the
client plugin. Tool calls are executed engine-side through the session's bound handlers (spoken numbers -> digits
and code grounding first), then the results go back for the next round (at most ``max_rounds``).

Qwen3.5 call format: <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>...</function>\n</tool_call>
Tool calls run asynchronously on a thread pool (see ``QwenLLM``).
"""

from __future__ import annotations

import json
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor

from .base import wrap_tools

# Tool backends run here, never on the engine's scheduler thread (which drives the ears, the talker and the LLM of
# every session): a slow backend only delays its own session's reply. Shared by all sessions of the process.
_POOL = None


def tool_pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=32, thread_name_prefix="f2-tool")
    return _POOL


# Reference shapes (VoiceChat engine, mynah_v2.agent.tools): a call still running at the deadline gets this error.
TIMEOUT_PAYLOAD = json.dumps({"error": "timeout", "message": "I'm sorry, that's taking longer than expected."})

# Said to the caller when every call of a round timed out (timeout_reply="canned", the default): the language's
# "apology" phrase (langs.py; a package folder's language.json can define it for a new language).
from .. import langs as _langs  # noqa: E402

TOOL_FAILED = {c: x.phrases["apology"] for c, x in _langs.BUILTIN.items()}


def _is_timeout(res) -> bool:
    try:
        return isinstance(res, str) and json.loads(res).get("error") == "timeout"
    except (ValueError, AttributeError):
        return False

TAG = "<tool_call>"
FN = re.compile(r"<function=([\w.\-]+)>(.*?)</function>", re.S)
PAR = re.compile(r"<parameter=([\w.\-]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_calls(raw: str) -> list:
    out = []
    for m in FN.finditer(raw):
        args = {}
        for k, v in PAR.findall(m.group(2)):
            v = v.strip()
            try:
                # numerals stay strings (postcodes, ids): the backends and the digit grounding work on strings
                args[k] = json.loads(v) if re.fullmatch(r"true|false|null|[\[{].*", v, re.S) else v
            except ValueError:
                args[k] = v
            if isinstance(args[k], (int, float)) and not isinstance(args[k], bool) and re.fullmatch(r"0\d+", v):
                args[k] = v                       # a leading zero is a code, not a number
        out.append({"name": m.group(1), "arguments": args})
    return out


def _schema_function(schemas: list, name: str) -> dict | None:
    for schema in schemas or []:
        fn = schema.get("function", schema)
        if fn.get("name") == name:
            return fn
    return None


def _compact_key(value: str) -> str:
    """Key used only to repair casing/separator drift from a speech model."""
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def normalize_tool_call(call: dict, schemas: list) -> tuple[dict, list[str]]:
    """Repair unique schema-name drift without guessing semantic parameters."""
    original_name = str(call.get("name", ""))
    functions = [_schema_function(schemas, str((s.get("function", s)).get("name", ""))) for s in schemas or []]
    functions = [f for f in functions if f and f.get("name")]
    matches = [f for f in functions if _compact_key(f["name"]) == _compact_key(original_name)]
    fn = matches[0] if len(matches) == 1 else _schema_function(schemas, original_name)
    name = fn["name"] if fn is not None else original_name
    fixes = []
    if name != original_name:
        fixes.append(f"tool name {original_name!r}->{name!r}")
    args = call.get("arguments")
    if not isinstance(args, dict):
        return {"name": name, "arguments": args, "arguments_raw": args, "fixes": fixes}, fixes
    props = (fn or {}).get("parameters", {}).get("properties", {}) or {}
    out = {}
    for key, value in args.items():
        key_matches = [p for p in props if _compact_key(p) == _compact_key(key)]
        canonical = key_matches[0] if len(key_matches) == 1 else key
        if canonical != key:
            fixes.append(f"parameter {key!r}->{canonical!r}")
        spec = props.get(canonical) or {}
        enum = spec.get("enum") or []
        if isinstance(value, str) and enum:
            enum_matches = [x for x in enum if str(x).casefold().strip() == value.casefold().strip()]
            if len(enum_matches) == 1 and enum_matches[0] != value:
                fixes.append(f"value {canonical!r} normalised")
                value = enum_matches[0]
        if spec.get("type") == "boolean" and isinstance(value, str) and value.casefold() in ("true", "false"):
            value = value.casefold() == "true"
            fixes.append(f"boolean {canonical!r} parsed")
        out[key if canonical in out else canonical] = value
    return {"name": name, "arguments": out, "arguments_raw": args, "fixes": fixes}, fixes


def side_effects_from_schemas(schemas: list) -> dict:
    """Read the optional public schema extension: ``x-side-effect`` and ``x-idempotency-key``."""
    out = {}
    for schema in schemas or []:
        fn = schema.get("function", schema)
        if fn.get("x-side-effect") or fn.get("side_effect"):
            out[fn["name"]] = fn.get("x-idempotency-key", fn.get("idempotency_key"))
    return out


def confirmations_from_schemas(schemas: list) -> set[str]:
    """Return tool names whose schema opts into an explicit user confirmation."""
    out = set()
    for schema in schemas or []:
        fn = schema.get("function", schema)
        if fn.get("x-confirmation") or fn.get("confirmation"):
            out.add(fn["name"])
    return out


def confirmation_summary(name: str, args: dict, limit: int = 240) -> str:
    """A short UI-safe preview; the structured args remain available in the trace."""
    values = ", ".join(f"{k}={str(v).replace(chr(10), ' ')[:80]}" for k, v in (args or {}).items())
    text = f"{name}: {values}" if values else name
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _result_status(result: str) -> str | None:
    try:
        status = json.loads(result).get("status")
    except (TypeError, ValueError, AttributeError):
        return None
    return status if status in {"completed", "already_done", "unknown", "timed_out", "failed",
                                "confirmation_required"} else None


# Tool-call forcing: a turn that ends saying it is searching / checking, without a call, is continued in the same
# assistant turn with "<tool_call>" already written, so the model has to complete the call it announced (the MoE
# narrated "Cerco il divano ..." and stopped in the f2c_025 gate, despite the tool rule in the system prompt).
NARRATES = {
    "it": re.compile(r"\b(cerco|controllo|verifico|sto cercando|sto controllando|vado a (cercare|controllare|vedere)|"
                     r"lasci[ao] che (controlli|verifichi|cerchi)|un (attimo|momento)|attend[ai])\b", re.I),
    "fr": re.compile(r"\b(je (vais )?(vérifie|vérifier|cherche|chercher|regarde|regarder|consulte)|un instant|"
                     r"un moment|je recherche)\b", re.I),
    "en": re.compile(r"\b(let me (check|look|search|find)|one moment|i('ll| will) (check|look|search)|i'm (checking|"
                     r"searching|looking)|checking|searching|looking (it |that )?up)\b", re.I),
}
FORCE_PREFIX = "\n<tool_call>\n"


def reply_reminder(lang: str) -> str:
    """Appended to the last tool result of a round (non-English sessions)."""
    return f"(Answer the caller in {_langs.get(lang).name}.)"


def narrates_lookup(text: str, lang: str) -> bool:
    return bool(NARRATES.get(lang, NARRATES["en"]).search(text or ""))


# ---- tool-call retries and result grounding (language-agnostic) ----
MALFORMED = json.dumps({"error": "malformed tool call", "message": (
    "Call a function exactly as: <tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n"
    "</tool_call>, with NAME one of the listed functions, or answer the caller without a call.")})
GROUND_REMINDER = "(Tell the caller the values of the tool result above, numbers in digits.)"
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
ERROR_RESULT_REMINDER = "(The tool result is authoritative: if it says error or not found, tell the caller that; do not claim success.)"


def result_has_error(result: str) -> bool:
    """Whether a JSON tool result explicitly says that the lookup failed or found nothing."""
    try:
        value = json.loads(result)
    except (TypeError, ValueError):
        return False
    if not isinstance(value, dict):
        return False
    if value.get("error") or value.get("found") is False:
        return True
    return str(value.get("status", "")).lower() in {"error", "failed", "not_found", "missing"}


def missing_required(schemas: list, name: str, args: dict) -> list:
    """The required parameters of tool ``name`` that a call left out or empty (pure; [] for an unknown tool)."""
    f = _schema_function(schemas, name)
    if f is not None:
        req = (f.get("parameters") or {}).get("required") or []
        return [k for k in req if k not in (args or {}) or args[k] in ("", None)]
    return []


def validate_tool_args(schemas: list, name: str, args: dict, lang: str | None = None) -> list:
    """Return cheap JSON-schema violations without calling a tool backend.

    This deliberately covers the common object/property subset. Numeric
    strings remain valid because spoken-number normalisation happens in
    ``wrap_tools`` immediately before execution.
    """
    # Some lightweight callers bind tools directly and intentionally omit
    # schemas; preserve that legacy path and let the handler decide.
    if not schemas:
        return []
    fn = _schema_function(schemas, name)
    if fn is None:
        return [f"unknown tool: {name}"]
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    return _schema_errors(args, fn.get("parameters") or {}, "")


def _schema_errors(value, schema: dict, path: str) -> list[str]:
    """Validate the JSON-Schema subset useful at a voice/tool boundary, recursively.

    Numeric strings remain accepted because spoken-number normalisation runs immediately before handlers.
    """
    if not isinstance(schema, dict):
        return []
    label = path or "arguments"
    errors = []
    expected = schema.get("type")
    number_like = (not isinstance(value, bool) and
                   (isinstance(value, (int, float)) or
                    isinstance(value, str) and bool(re.fullmatch(r"[-+]?\d+(?:[.,]\d+)?", value.strip()))))
    integer_like = number_like and (isinstance(value, int) or
                                    isinstance(value, str) and bool(re.fullmatch(r"[-+]?\d+", value.strip())))
    valid = {"object": isinstance(value, dict), "array": isinstance(value, list), "string": isinstance(value, str),
             "number": number_like, "integer": integer_like, "boolean": isinstance(value, bool),
             "null": value is None}.get(expected, True)
    if not valid:
        return [f"{label} must be {expected}, got {type(value).__name__}"]
    enum = schema.get("enum")
    if enum and value not in enum and str(value) not in {str(x) for x in enum}:
        errors.append(f"{label} must be one of {enum}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]): errors.append(f"{label} is too short")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]): errors.append(f"{label} is too long")
        if schema.get("pattern"):
            try:
                if not re.search(str(schema["pattern"]), value): errors.append(f"{label} has invalid format")
            except re.error:
                errors.append(f"{label} schema has invalid pattern")
    if number_like and not isinstance(value, str):
        if "minimum" in schema and value < schema["minimum"]: errors.append(f"{label} is below minimum")
        if "maximum" in schema and value > schema["maximum"]: errors.append(f"{label} is above maximum")
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        errors.extend(f"missing required parameter: {path + '.' if path else ''}{key}"
                      for key in (schema.get("required") or []) if key not in value or value[key] in ("", None))
        if schema.get("additionalProperties") is False:
            errors.extend(f"unexpected parameter: {path + '.' if path else ''}{key}" for key in value if key not in props)
        for key, child in props.items():
            if key in value and value[key] not in ("", None):
                errors.extend(_schema_errors(value[key], child, f"{path}.{key}" if path else key))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]): errors.append(f"{label} has too few items")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]): errors.append(f"{label} has too many items")
        if isinstance(schema.get("items"), dict):
            for i, child in enumerate(value): errors.extend(_schema_errors(child, schema["items"], f"{label}[{i}]"))
    return errors


def result_numbers(results: list) -> set:
    """The numbers a round's tool results carry (error results excluded), as text (pure)."""
    out = set()
    for r in results:
        try:
            if isinstance(json.loads(r), dict) and json.loads(r).get("error"):
                continue
        except (ValueError, TypeError):
            pass
        out.update(_NUM.findall(str(r)))
    return out


def grounded(reply: str, numbers: set) -> bool:
    """Whether a reply says at least one of the tool results' numbers (pure). No numbers in the results: always.
    "4,55" and "4.55" match, as does an integer part ("499" for "499.0")."""
    if not numbers:
        return True
    norm = lambda x: x.replace(",", ".")                  # noqa: E731
    want = {norm(n) for n in numbers} | {norm(n).split(".")[0] for n in numbers}
    return any(norm(n) in want for n in _NUM.findall(reply or ""))


def note_caller_turn(backend, messages) -> None:
    """Tell the store backend a caller turn arrived (pure but for the backend's list): its per-turn budget of
    unproductive tool calls resets on new caller input, counted by its user_activity (the length of ``_said``).
    Nothing appended it in the hybrid engine, so two empty searches early in a call denied every later tool call."""
    said = getattr(backend, "_said", None)
    if said is None or not messages or messages[-1].get("role") != "user":
        return
    said.append(str(messages[-1].get("content") or ""))


def tool_retry_for(a) -> int:
    """--tool-retry auto|N -> one repair round for Qwen, two for the African profile."""
    v = str(getattr(a, "tool_retry", "auto"))
    return (2 if getattr(a, "talker", "") == "africa" else 1) if v == "auto" else max(0, int(v))


def grounding_for(a) -> bool:
    """--tool-grounding auto|on|off -> on by default for every Qwen profile."""
    v = getattr(a, "tool_grounding", "auto")
    return True if v == "auto" else v == "on"


class SpeechSplitter:
    """Streaming text -> (speakable deltas, call markup). Text after ``<tool_call>`` is never spoken; a partial tag
    at the end is held back until it is decided."""

    def __init__(self):
        self.buf, self.in_call, self.call = "", False, ""

    def feed(self, delta: str) -> tuple:
        if self.in_call:
            self.call += delta
            return "", True
        self.buf += delta
        i = self.buf.find(TAG)
        if i >= 0:
            say, self.call, self.in_call, self.buf = self.buf[:i], self.buf[i:], True, ""
            return say, True
        keep = 0
        for n in range(1, len(TAG)):
            if self.buf.endswith(TAG[:n]):
                keep = n
        say = self.buf[:len(self.buf) - keep]
        self.buf = self.buf[len(self.buf) - keep:]
        return say, False

    def flush(self) -> str:
        s, self.buf = ("" if self.in_call else self.buf), ""
        return s


class CompletionFilter:
    """The African base model's completion prompt ("Text: ... Question: ... Answer:"): what to speak of its streamed
    deltas. Drops think tags and "Answer:", stops at the model's next "Question:" / "Text:", keeps the spaces between
    deltas (only the answer's very start is stripped) and holds back a tail that may be the start of a marker."""
    STOP = ("Question:", "Text:")
    DROP = ("<think>", "</think>", "Answer:")

    def __init__(self):
        self.raw, self.sent, self.done = "", 0, False

    def _clean(self, final: bool) -> str:
        t = self.raw
        for d in self.DROP:
            t = t.replace(d, "")
        cut = min((t.find(x) for x in self.STOP if x in t), default=-1)
        if cut >= 0:
            t, self.done = t[:cut], True
        elif not final:                                  # a marker may be split across deltas
            for x in self.STOP + self.DROP:
                for k in range(len(x) - 1, 0, -1):
                    if t.endswith(x[:k]):
                        t = t[:-k]
                        break
        return t.strip()                                 # trailing space waits for the next word

    def feed(self, delta: str) -> str:
        if self.done:
            return ""
        self.raw += delta
        t = self._clean(False)
        out, self.sent = t[self.sent:], max(self.sent, len(t))
        return out

    def flush(self) -> str:
        if self.done and self.sent:
            return ""
        t = self._clean(True)
        out, self.sent = t[self.sent:], max(self.sent, len(t))
        return out


class QwenLLM:
    """Client plugin. ``proc`` speaks: {"op": "gen", "ss", "rid", "messages", "tools"} -> {"ev": "delta", "ss", "rid",
    "text"}* then {"ev": "end", "ss", "rid"}; {"op": "cancel", "ss", "rid"}.

    Tool calls are asynchronous (as in the VoiceChat engine): the calls of a round start together on the tool pool
    (``tool_start`` event, with the call id) and ``poll()`` never waits for them; nothing sleeps. While they run the
    request is parked: from ``first_wait_s`` a ``waiting`` event goes out every ``wait_tick_s``, and the controller
    decides whether the silence deserves an on-hold reminder (it also keeps the reply timer alive). At
    ``tool_timeout_s`` a call still running gets the reference timeout error (its later result is counted as late,
    never used). If every call of the round timed out, ``timeout_reply="canned"`` (default) ends the reply with
    ``TOOL_FAILED`` in the session language, without another LLM round; ``"model"`` lets the model answer from the
    timeout error. A cancelled request (barge-in) drops its pending results. Tool messages go back in call order."""

    def __init__(self, proc, ss: str, system: str, tool_schemas: list, bound: dict, lang: str, max_rounds: int = 3,
                 user_texts=None, tool_timeout_s: float = 10.0, first_wait_s: float = 1.5, wait_tick_s: float = 1.0,
                 timeout_reply: str = "canned", pool=None, clock=time.monotonic, max_tool_calls: int = 8,
                 max_tool_arg_chars: int = 4000, side_effects: dict | None = None, confirmations: set[str] | None = None,
                 confirmation_ttl_s: float = 30.0):
        self.p, self.ss, self.system, self.schemas, self.lang = proc, ss, system, tool_schemas, lang
        self.record: list = []
        self.last_msgs: list = []
        self.tools = wrap_tools(bound, lang, self.record, user_texts=user_texts or (
            lambda: [m["content"] for m in self.last_msgs if m.get("role") == "user"]))
        self.max_rounds = max_rounds
        self.force_calls = True
        self.forced = 0
        self.jobs: dict = {}
        self.out: list = []
        self.calls: list = []
        self.tool_timeout_s, self.first_wait_s, self.wait_tick_s = tool_timeout_s, first_wait_s, wait_tick_s
        if timeout_reply not in ("canned", "model"):
            raise ValueError(f"timeout_reply must be canned | model, not {timeout_reply!r}")
        self.timeout_reply = timeout_reply
        self.max_tool_calls = max(1, int(max_tool_calls))
        self.max_tool_arg_chars = max(256, int(max_tool_arg_chars))
        self.side_effects = dict(side_effects or side_effects_from_schemas(tool_schemas))
        self.confirmations = set(confirmations or confirmations_from_schemas(tool_schemas))
        self.pending_confirmations: dict[str, tuple[str, int, float]] = {}
        self.confirmed: dict[str, tuple[int, float]] = {}
        self.confirmation_ttl_s = max(1.0, float(confirmation_ttl_s))
        self.side_effect_ledger: dict[tuple[str, str], str] = {}
        self.n_started = 0
        self.timeouts = 0                      # requests closed with the canned "could not retrieve" reply
        self.pool, self.clock = pool, clock
        self.ledger = None                     # the session's ToolLedger when bound (open calls cancelled on close)
        self.late = 0                          # results that arrived after their deadline or their request's cancel
        self.dropped = 0                       # calls whose request was cancelled while they ran
        self.strip_think = False               # African base model: drop literal think tags before TTS
        self.raw_prompt = None                 # African base model: completion prompt instead of chat template
        self.stops = None                      # optional model-process stop strings (African completion prompt)
        self.tool_retry = 0                    # malformed calls answered with MALFORMED and retried, per request
        self.ground = False                    # hold a post-tool reply until it is checked against the results
        self.retries = 0                       # malformed-call retries done (all requests)
        self.regrounds = 0                     # post-tool replies regenerated because they said none of the values

    def _gen(self, rid, msgs, assistant_prefix=None):
        if self.raw_prompt is not None and not assistant_prefix:
            m = {"op": "gen", "ss": self.ss, "rid": rid, "tools": [],
                 "raw": self.raw_prompt([{"role": "system", "content": self.system}] + msgs)}
            if self.stops:
                m["stop"] = list(self.stops)
            self.p.send(m)
            return
        m = {"op": "gen", "ss": self.ss, "rid": rid, "tools": self.schemas,
             "messages": [{"role": "system", "content": self.system}] + msgs}
        if assistant_prefix:
            m["assistant_prefix"] = assistant_prefix
        self.p.send(m)

    @staticmethod
    def call_markup(name: str, args: dict) -> str:
        """A tool call in the history, in Qwen3.5's own format."""
        ps = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
                     for k, v in (args or {}).items())
        return f"<tool_call>\n<function={name}>\n{ps}</function>\n</tool_call>"

    def submit(self, rid, messages):
        note_caller_turn(getattr(self, "backend", None), messages)
        self.last_msgs = list(messages)
        # A browser confirmation is allowed to bridge the confirmation-only model
        # round, but becomes owned by exactly the next request so cancellation
        # cannot leave an approval armed for a later turn.
        now = self.clock()
        self.confirmed = {key: (rid, created) for key, (old_rid, created) in self.confirmed.items()
                          if now - created <= self.confirmation_ttl_s}
        self.jobs[rid] = {"msgs": list(messages), "round": 0, "split": SpeechSplitter(), "text": "", "decided": False,
                          "call_keys": set(), "tool_calls": 0}
        self._gen(rid, self.jobs[rid]["msgs"])

    def cancel(self, rid):
        j = self.jobs.pop(rid, None)
        if j is None:
            return
        self.pending_confirmations = {cid: item for cid, item in self.pending_confirmations.items() if item[1] != rid}
        self.confirmed = {key: item for key, item in self.confirmed.items() if item[0] != rid}
        w = j.get("wait")
        if w is not None:                       # parked on tools: nothing is generating, the results are dropped
            for c in w["calls"]:
                side_key = c.get("side_key")
                if not c["fut"].done():
                    if side_key is not None:
                        self.side_effect_ledger[(c["c"]["name"], side_key)] = "unknown"
                    self.dropped += 1
                    c["fut"].add_done_callback(lambda f: self._count_late())
                elif side_key is not None:
                    status = _result_status(c["fut"].result()) or "completed"
                    self.side_effect_ledger[(c["c"]["name"], side_key)] = "completed" if status in ("completed", "already_done") else "unknown"
        else:
            self.p.send({"op": "cancel", "ss": self.ss, "rid": rid})

    def _count_late(self):
        self.late += 1

    def _side_effect_key(self, name: str, args: dict) -> str | None:
        if name not in self.side_effects:
            return None
        param = self.side_effects[name]
        if param:
            value = (args or {}).get(param)
            if value in (None, ""):
                return None
            return str(value)
        raw = json.dumps(args or {}, sort_keys=True, ensure_ascii=False, default=str).encode()
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _confirmation_key(name: str, side_key: str | None, args: dict) -> str:
        if side_key is not None:
            return f"{name}:{side_key}"
        raw = json.dumps([name, args or {}], sort_keys=True, ensure_ascii=False, default=str).encode()
        return f"{name}:{hashlib.sha256(raw).hexdigest()}"

    def confirm(self, confirmation_id: str) -> bool:
        """Authorize one previously blocked call; the idempotency ledger still prevents repeats."""
        item = self.pending_confirmations.pop(str(confirmation_id), None)
        if item is None:
            return False
        key, rid, created = item
        # The browser may click after the model has finished its confirmation-only round;
        # the next user turn is allowed to consume the same short-lived approval.
        if self.clock() - created > self.confirmation_ttl_s:
            return False
        self.confirmed[key] = (rid, self.clock())
        return True

    def _start_tools(self, rid, j, calls, out):
        pool = self.pool or tool_pool()
        w = {"t0": self.clock(), "calls": [], "next_wait": self.first_wait_s}
        for c in calls:
            box: list = []
            x = {"c": c, "rec": box, "call_id": f"call{self.n_started + 1}", "t_done": None}
            self.n_started += 1
            key = json.dumps([c["name"], c.get("arguments") or {}], sort_keys=True, ensure_ascii=False)
            duplicate = key in j["call_keys"]
            j["call_keys"].add(key)
            j["tool_calls"] += 1
            arg_size = len(json.dumps(c.get("arguments") or {}, ensure_ascii=False, default=str))
            miss = missing_required(self.schemas, c["name"], c["arguments"]) if c["name"] in self.tools else []
            invalid = validate_tool_args(self.schemas, c["name"], c["arguments"], self.lang) \
                if c["name"] in self.tools and not miss else []
            side_key = self._side_effect_key(c["name"], c["arguments"])
            x["side_key"] = side_key
            prior = self.side_effect_ledger.get((c["name"], side_key)) if side_key is not None else None
            confirmation_key = self._confirmation_key(c["name"], side_key, c["arguments"])
            confirmation_id = hashlib.sha256(confirmation_key.encode()).hexdigest()[:16]
            x["confirmation_key"] = confirmation_key
            approved = self.confirmed.get(confirmation_key)
            if approved is not None and (approved[0] != rid or self.clock() - approved[1] > self.confirmation_ttl_s):
                self.confirmed.pop(confirmation_key, None)
                approved = None
            if j["tool_calls"] > self.max_tool_calls:
                fut = pool.submit(lambda: json.dumps({"error": "tool call limit", "message": "too many tool calls in one turn"}))
                out.append({"ev": "validation_error", "rid": rid, "name": c["name"],
                            "args": c["arguments"], "errors": ["tool call limit exceeded"]})
            elif arg_size > self.max_tool_arg_chars:
                fut = pool.submit(lambda: json.dumps({"error": "tool arguments too large",
                                                       "message": f"maximum is {self.max_tool_arg_chars} characters"}))
                out.append({"ev": "validation_error", "rid": rid, "name": c["name"],
                            "args": c["arguments"], "errors": ["tool arguments too large"]})
            elif duplicate:
                fut = pool.submit(lambda: json.dumps({"error": "duplicate tool call",
                                                       "message": "this exact call was already executed in this turn"}))
            elif c["name"] in self.side_effects and side_key is None:
                fut = pool.submit(lambda: json.dumps({"status": "unknown", "error": "side effect requires idempotency key",
                                                       "message": "do not retry this state-changing call automatically"}))
            elif prior == "completed":
                fut = pool.submit(lambda: json.dumps({"status": "already_done", "message": "this request was already completed"}))
            elif prior == "unknown":
                fut = pool.submit(lambda: json.dumps({"status": "unknown", "message": "the previous request outcome is unknown; do not repeat it"}))
            elif miss:
                fut = pool.submit(lambda m=miss: json.dumps({"error": "missing required parameter",
                                                             "missing": m}))
                out.append({"ev": "validation_error", "rid": rid, "name": c["name"],
                            "args": c["arguments"], "errors": [f"missing required parameter: {x}" for x in miss]})
            elif invalid:
                out.append({"ev": "validation_error", "rid": rid, "name": c["name"],
                            "args": c["arguments"], "errors": invalid})
                fut = pool.submit(lambda e=invalid: json.dumps({"error": "invalid tool arguments",
                                                                 "message": "; ".join(e)}))
            elif c["name"] in self.confirmations and approved is None:
                self.pending_confirmations[confirmation_id] = (confirmation_key, rid, self.clock())
                fut = pool.submit(lambda cid=confirmation_id: json.dumps({"status": "confirmation_required",
                                                       "confirmation_id": cid, "message": "user confirmation required"}))
                out.append({"ev": "confirmation_required", "rid": rid, "name": c["name"],
                            "args": c["arguments"], "confirmation_id": confirmation_id,
                            "confirmation_summary": confirmation_summary(c["name"], c["arguments"])})
            elif c["name"] in self.tools:
                self.confirmed.pop(confirmation_key, None)
                if side_key is not None:
                    self.side_effect_ledger[(c["name"], side_key)] = "in_flight"
                fut = pool.submit(self.tools[c["name"]], c["arguments"], box)
            else:
                fut = pool.submit(lambda n=c["name"]: json.dumps({"error": f"unknown tool {n}"}))
            fut.add_done_callback(lambda f, x=x: x.__setitem__("t_done", self.clock()))
            x["fut"] = fut
            w["calls"].append(x)
            out.append({"ev": "tool_start", "rid": rid, "name": c["name"], "args": c["arguments"],
                        "args_raw": c.get("arguments_raw", c["arguments"]), "fixes": c.get("fixes") or None,
                        "call_id": x["call_id"]})
        j["wait"] = w

    def _check_tools(self, rid, j, out):
        w = j["wait"]
        el = self.clock() - w["t0"]
        if not all(c["fut"].done() for c in w["calls"]) and el < self.tool_timeout_s:
            if self.first_wait_s and el >= w["next_wait"]:          # the controller decides whether to speak
                w["next_wait"] = el + self.wait_tick_s
                out.append({"ev": "waiting", "rid": rid, "s": round(el, 2),
                            "names": [c["c"]["name"] for c in w["calls"] if not c["fut"].done()]})
            return
        del j["wait"]
        statuses, results = [], []
        for x in w["calls"]:
            c, fut = x["c"], x["fut"]
            if not fut.done():
                res, status = TIMEOUT_PAYLOAD, "timed_out"
                fut.add_done_callback(lambda f: self._count_late())
            elif fut.exception() is not None:
                res, status = json.dumps({"error": str(fut.exception())}), "failed"
            else:
                res = fut.result()
                status = _result_status(res) or ("timed_out" if _is_timeout(res) else "completed")
                if x.get("confirmation_key") in self.confirmed and status == "completed":
                    self.confirmed.pop(x["confirmation_key"], None)
                if x.get("side_key") is not None:
                    if status in ("completed", "already_done"):
                        self.side_effect_ledger[(c["name"], x["side_key"])] = "completed"
                    elif status != "confirmation_required":
                        self.side_effect_ledger[(c["name"], x["side_key"])] = "unknown"
            statuses.append(status)
            rec = x["rec"][0] if x["rec"] else {"args": c["arguments"], "fixes": []}
            fixes = list(c.get("fixes") or []) + list(rec.get("fixes") or [])
            t_end = x["t_done"] if (x["t_done"] is not None and status != "timed_out") else self.clock()
            ev = {"ev": "tool", "rid": rid, "name": c["name"], "args": rec["args"],
                  "args_raw": c.get("arguments_raw", c["arguments"]), "fixes": fixes or None,
                  "result": res, "status": status,
                  "ms": round((t_end - w["t0"]) * 1000, 1), "call_id": x["call_id"]}
            self.calls.append(ev)
            out.append(ev)
            j["msgs"].append({"role": "tool", "content": res})
            results.append(res)
        if self.lang != "en" and j["msgs"] and j["msgs"][-1]["role"] == "tool":
            # tool results are English JSON: without a reminder the reply after them can drift into English
            # (seen in Russian), which the session's talker cannot speak
            j["msgs"][-1] = dict(j["msgs"][-1], content=f"{j['msgs'][-1]['content']}\n{reply_reminder(self.lang)}")
        if any(result_has_error(x) for x in results) and j["msgs"] and j["msgs"][-1]["role"] == "tool":
            j["msgs"][-1] = dict(j["msgs"][-1], content=f"{j['msgs'][-1]['content']}\n{ERROR_RESULT_REMINDER}")
        if self.timeout_reply == "canned" and all(st == "timed_out" for st in statuses):
            # nothing came back in time: say so directly, no extra LLM round (it would only add latency)
            msg = _langs.phrase(self.lang, "apology")
            j["text"] += msg
            self.timeouts += 1
            out.append({"ev": "text", "rid": rid, "text": msg})
            out.append({"ev": "done", "rid": rid, "text": j["text"],
                        "info": {"rounds": j["round"] + 1, "tool_timeout": True}})
            self.jobs.pop(rid, None)
            return
        j["round"] += 1
        j["split"] = SpeechSplitter()
        nums = result_numbers(results) if self.ground else set()
        j["hold"], j["nums"], j["held"] = bool(nums), nums, ""   # the reply is spoken once it says a value
        self._gen(rid, j["msgs"])

    def _say(self, rid, j, text, out):
        """Speak ``text`` now, or keep it while the reply is held for the grounding check."""
        if not text:
            return
        if j.get("hold"):
            j["held"] += text
            return
        j["text"] += text
        out.append({"ev": "text", "rid": rid, "text": text})

    def _release(self, rid, j, out):
        held, j["hold"], j["held"] = j.get("held", ""), False, ""
        self._say(rid, j, held, out)

    def poll(self):
        out = []
        for rid, j in list(self.jobs.items()):
            if "wait" in j:
                self._check_tools(rid, j, out)
        for m in self.p.poll(self.ss):
            j = self.jobs.get(m.get("rid"))
            if j is None:
                continue
            rid = m["rid"]
            if m["ev"] == "delta":
                txt = m["text"]
                if getattr(self, "strip_think", False):
                    txt = j.setdefault("cf", CompletionFilter()).feed(txt)
                say, in_call = j["split"].feed(txt)
                self._say(rid, j, say, out)
                if in_call and not j["decided"]:
                    j["decided"] = True
                    out.append({"ev": "decided", "rid": rid})
            elif m["ev"] == "end":
                sp = j["split"]
                calls = [normalize_tool_call(c, self.schemas)[0] for c in parse_calls(sp.call)] if sp.in_call else []
                if (not calls and self.force_calls and not j.get("forced") and j["round"] < self.max_rounds
                        and not m.get("cancelled") and narrates_lookup(j["text"] + j.get("held", "") + sp.buf, self.lang)):
                    j["forced"] = True                  # once per request: continue the turn with the call opened
                    self.forced += 1
                    self._say(rid, j, sp.flush(), out)
                    if j.get("hold"):
                        self._release(rid, j, out)
                    j["said_before_call"] = j["text"]
                    sp2 = SpeechSplitter()
                    sp2.in_call, sp2.call = True, FORCE_PREFIX.lstrip("\n")
                    j["split"] = sp2
                    if not j["decided"]:
                        j["decided"] = True
                        out.append({"ev": "decided", "rid": rid})
                    self._gen(rid, j["msgs"] + [], assistant_prefix=j["text"] + FORCE_PREFIX)
                    continue
                if (not calls and sp.in_call and j.get("retries", 0) < self.tool_retry
                        and not m.get("cancelled")):
                    # a call was opened but cannot be read: say so to the model and let it try again
                    j["retries"] = j.get("retries", 0) + 1
                    self.retries += 1
                    out.append({"ev": "retry", "rid": rid, "attempt": j["retries"], "reason": "malformed_tool_call"})
                    j["msgs"] += [{"role": "assistant", "content": sp.call},
                                  {"role": "tool", "content": MALFORMED}]
                    j["split"] = SpeechSplitter()
                    self._gen(rid, j["msgs"])
                    continue
                if calls and j.get("hold"):
                    self._release(rid, j, out)          # what it said before its next call
                if calls and j["round"] < self.max_rounds:
                    j["msgs"].append({"role": "assistant", "content": (j.pop("said_before_call", "") + "\n" + sp.call)
                                      .lstrip("\n")})
                    self._start_tools(rid, j, calls, out)
                    self._check_tools(rid, j, out)      # fast backends: the round goes on in this same poll
                else:
                    if "cf" in j:                       # the completion filter's held-back tail
                        say, _ = sp.feed(j["cf"].flush())
                        self._say(rid, j, say, out)
                    rest = sp.flush()
                    if j.get("hold"):
                        reply = j["held"] + rest
                        if (not grounded(reply, j["nums"]) and not j.get("regrounded")
                                and not m.get("cancelled") and j["msgs"] and j["msgs"][-1]["role"] == "tool"):
                            # the reply says none of the results' values (it ignored or garbled them): once more,
                            # with a reminder; nothing of the first reply was spoken
                            j["regrounded"] = True
                            self.regrounds += 1
                            out.append({"ev": "reground", "rid": rid, "reason": "tool_values_missing"})
                            j["msgs"][-1] = dict(j["msgs"][-1],
                                                 content=f"{j['msgs'][-1]['content']}\n{GROUND_REMINDER}")
                            j["split"], j["held"] = SpeechSplitter(), ""
                            self._gen(rid, j["msgs"])
                            continue
                        self._release(rid, j, out)
                    if rest:
                        j["text"] += rest
                        out.append({"ev": "text", "rid": rid, "text": rest})
                    if not calls and sp.in_call and not j["text"].strip():
                        # The CPT model occasionally opens <tool_call> but emits no <function>.
                        # Never leave the turn with an empty spoken answer: use the fixed
                        # out-of-scope redirect for the session language.
                        msg = _langs.phrase(self.lang, "out_of_scope")
                        j["text"] = msg
                        out.append({"ev": "text", "rid": rid, "text": msg})
                    out.append({"ev": "done", "rid": rid, "text": j["text"], "info": {"rounds": j["round"]}})
                    self.jobs.pop(rid, None)
        return out

    def close(self):
        for rid in list(self.jobs):
            self.cancel(rid)
        if self.ledger is not None:             # open calls -> cancelled; a later result is recorded as late
            self.ledger.cancel_open("session_closed")
        if getattr(self.p, "releases_slots", False):       # the in-process engine frees the session's slot
            self.p.send({"op": "close", "ss": self.ss})
