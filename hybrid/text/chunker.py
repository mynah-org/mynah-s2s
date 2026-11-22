"""Reply text -> talker segments, per talker policy, normalised for speech.

  "sentence"     each complete sentence is a segment (a sentence ends at . ! ? … followed by a space, at 。！？ । ። ؟
                 of other scripts, or at the end of the reply; "3.5", "49,90", "Dr.", "z.B.", "am 22. November" and
                 list numbers never end one); a sentence longer than ``max_chars`` is cut at the last clause mark
                 (, ; : 、 ፣ ...) or space before it, never inside a number or a price, and in scripts without spaces at a
                 character boundary. Whole-text talkers (Pocket, VoxCPM2).
  "whole"        the whole reply is one segment, at the end (best prosody, slowest first audio).
  "progressive"  text is committed as it grows, up to ``split_safe`` (never inside a number / price / time / code),
                 in pieces of at least ``min_piece`` characters (Flash / Qwen3-TTS streaming text input).
Every segment is normalised (numbers, prices, times, dates, codes as words in the session language) BEFORE any
other text clean-up, then stripped of markdown symbols. Model-free; unit-tested.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .normalize import normalize, resolve, split_safe

_END = re.compile(r"[.!?…]+[\"')\]»”’]*\s|[。！？।॥።፧؟]+[\"')\]»”’」』]*\s*")
_CLAUSE = ",;:、，；،፣፤"
# a period that does not end a sentence: after an abbreviation, an initial, a list number or a day ("am 22. November")
_ABBR = set("mr mrs ms dr prof st sr jr vs etc ca nr no sig sigg dott ing avv geom rag pag tel hr fr frau herr bzw usw "
            "z.b d.h u.a evtl ggf inkl max min sra sr dña dra av pç ул г им т.е т.д др стр sv. tj. np. ok. tzn".split())
_ORD_DOT = ("de", "cs", "pl", "et", "tr", "hu", "fi", "da", "no", "sk", "sl", "hr", "sr", "lv", "lt")


def _false_end(buf: str, m: re.Match, lang: str) -> bool:
    """True when the period matched at ``m`` closes an abbreviation, an initial or an ordinal, not a sentence."""
    if buf[m.start()] != "." or m.group(0).strip(".") .strip():
        return False
    head = buf[:m.start()]
    tok = head.rsplit(None, 1)[-1] if head.split() else ""
    nxt = buf[m.end():m.end() + 1]
    if tok.lower().strip("(\"'") in _ABBR or (len(tok) == 1 and tok.isalpha() and tok.isupper()):
        return True
    if tok.isdigit() and len(tok) <= 2 and nxt and (lang in _ORD_DOT or nxt.islower()):
        return True                                        # "am 22. November", "1. Punkt", list items
    if re.fullmatch(r"(?:\w\.)+\w", tok):                 # "z.B", "d.h", "e.g", "i.e"
        return True
    return False


def _cut_ok(buf: str, i: int) -> bool:
    """A cut after buf[i] does not split a number, time, price or code ("1499,|90", "10 |000", "49,90 |€")."""
    left, right = buf[max(0, i - 1):i + 1], buf[i + 1:i + 3]
    if buf[i] in ",.:" and left[:1].isdigit() and right[:1].isdigit():
        return False
    if buf[i] == " " and re.search(r"\d$", buf[:i]) and re.match(r"\s*(?:\d{3}\b|[€$£%°₦]|[A-Z]{3}\b)", buf[i + 1:]):
        return False
    return True


def clean_for_speech(text: str) -> str:
    t = re.sub(r"[*_#`>|]+", " ", text)
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)
    return re.sub(r"\s{2,}", " ", t).strip()


def speech_text(text: str, lang: str) -> str:
    t = normalize(text, lang) if resolve(lang) else text
    return clean_for_speech(t)


@dataclass
class Chunker:
    lang: str
    mode: str = "sentence"
    max_chars: int = 220
    min_piece: int = 12
    buf: str = ""
    out: list = field(default_factory=list)          # (original text, speech text)

    def __post_init__(self):
        if self.mode not in ("sentence", "whole", "progressive"):
            raise ValueError(self.mode)

    def _emit(self, raw: str) -> list:
        raw = raw.strip()
        if not raw:
            return []
        seg = (raw, speech_text(raw, self.lang))
        self.out.append(seg)
        return [seg]

    def feed(self, delta: str) -> list:
        """More reply text -> the segments now complete."""
        self.buf += delta
        if self.mode == "whole":
            return []
        res = []
        if self.mode == "sentence":
            while True:
                m, pos = None, 0
                while True:
                    m = _END.search(self.buf, pos)
                    if m is None or not _false_end(self.buf, m, self.lang):
                        break
                    pos = m.end()
                if m and m.end() <= self.max_chars:
                    res += self._emit(self.buf[:m.end()])
                    self.buf = self.buf[m.end():]
                    continue
                if len(self.buf) > self.max_chars:
                    cut = self._cut()
                    if cut > 0:
                        res += self._emit(self.buf[:cut + 1])
                        self.buf = self.buf[cut + 1:]
                        continue
                break
            return res
        i = split_safe(self.buf)                           # progressive
        if i >= self.min_piece:
            res += self._emit(self.buf[:i])
            self.buf = self.buf[i:]
        return res

    def _cut(self) -> int:
        """Where to cut a sentence longer than max_chars: the last clause mark, else the last space, else (scripts
        without spaces) the last character boundary before max_chars; never inside a number or a price."""
        lim = self.max_chars
        for marks in (_CLAUSE, " "):
            i = lim - 1
            while i > 0:
                i = max(self.buf.rfind(c, 0, i + 1) for c in marks)
                if i <= 0:
                    break
                if _cut_ok(self.buf, i):
                    return i
                i -= 1
        i = lim - 1                                        # no space at all (ja, zh): a character boundary
        while i > 0 and (unicodedata.combining(self.buf[i + 1]) if i + 1 < len(self.buf) else False):
            i -= 1
        return i

    def flush(self) -> list:
        raw, self.buf = self.buf, ""
        return self._emit(raw)
