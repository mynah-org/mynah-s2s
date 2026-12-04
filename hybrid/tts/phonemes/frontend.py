"""Text -> IPA for the phoneme-input Pocket TTS talkers, exactly as their training data was made.

The phoneme models (labs/phoneme_tts) were trained on manifests written by ``labs/phoneme_tts/ipa_words.py``: every
word phonemized on its own (espeak-ng through phonemizer's EspeakBackend, ``with_stress=True``, or our rule tables), then
``clean()``: stress marks removed (kept for models trained with them, ``keep_stress``), tie-bar affricates, liaison hyphens and inner spaces dropped; punctuation stripped from
both ends of each word; words joined by one space. The trainer tokenizes that string as is (no capital, no terminal
period, no leading spaces). This module calls the same functions of ``ipa_words`` (imported, never copied), so serving
cannot drift from training; it only adds what a server needs on top:

  * one cached backend per (language, G2P) instead of a new one per sentence;
  * a pluggable G2P registry (``register_backend``): "espeak", "rules" (our tables, labs/phoneme_tts/g2p) and
    "africa-g2p" are built in; another backend can be added under a new name and selected per language;
  * the rule-table version of the model (``g2p_tables``: its manifest.json "g2p_tables", default v1 = the tables of
    every released model; ``backends_for``): a model is always served with the tables it was trained on;
  * espeak-ng selection and version check: the models were trained with libespeak-ng 1.51. ``espeak_library`` honours
    PHONEMIZER_ESPEAK_LIBRARY, else finds a libespeak-ng (never the old libespeak 1.48, whose IPA differs), and
    ``check_espeak_version`` warns (or refuses, ``require=True``) when another version is loaded.

Pure Python at import (no phonemizer, no espeak, no torch): the backends load lazily, tests pass fakes.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LAB = ROOT / "labs" / "phoneme_tts"

# The two models' languages and G2P per language (= labs/phoneme_tts/profiles/{eu,africa}.json "g2p").
PROFILES: dict = {
    "eu": {lang: "espeak" for lang in ("it", "es", "fr", "de", "en", "nl", "pt", "pl", "cs", "ru", "tr", "et", "hi",
                                       "ko")},
    "africa": {"sw": "espeak", "am": "espeak", "zu": "rules", "yo": "rules", "ha": "rules",
               "lg": "rules", "rw": "rules"},
}
TRAINED_ESPEAK = (1, 51)          # libespeak-ng of the training manifests

# Rule-table versions under labs/phoneme_tts/g2p/ (= ipa_words.G2P_TABLES). A model without "g2p_tables" in its
# manifest.json was trained on v1 (every released model); v2 only when the model declares it.
G2P_TABLES = ("v1", "v2")
DEFAULT_G2P_TABLES = "v1"


def g2p_tables_of(manifest: dict | None) -> str:
    """A model manifest's rule-table version: its "g2p_tables", default v1; an unknown one is an error, never a
    silent fallback to other tables (pure)."""
    v = (manifest or {}).get("g2p_tables") or DEFAULT_G2P_TABLES
    if v not in G2P_TABLES:
        raise ValueError(f"the phoneme model declares G2P tables {v!r}; this engine knows {list(G2P_TABLES)}")
    return v


def rule_tables_dir(g2p_tables: str | None = None) -> Path:
    """labs/phoneme_tts/g2p/<version> (pure)."""
    return LAB / "g2p" / g2p_tables_of({"g2p_tables": g2p_tables})

# Where a libespeak-ng usually is (system library dirs only; PHONEMIZER_ESPEAK_LIBRARY wins).
ESPEAK_NG_CANDIDATES = (
    "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1", "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
    "/usr/lib64/libespeak-ng.so.1", "/usr/lib/libespeak-ng.so.1", "/usr/local/lib/libespeak-ng.so.1",
    "/opt/homebrew/lib/libespeak-ng.dylib", "/usr/local/lib/libespeak-ng.dylib",
)


def parse_g2p(spec: str, profile: str) -> dict:
    """``"yo=espeak,sw=africa-g2p"`` on top of the profile's map -> {lang: g2p} (pure). An unknown language is added
    (a model trained on more languages than this table knows); an empty spec = the profile's map."""
    if profile not in PROFILES:
        raise ValueError(f"unknown phoneme profile {profile!r} (known: {sorted(PROFILES)})")
    out = dict(PROFILES[profile])
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        lang, sep, g2p = part.partition("=")
        if not sep or not lang.strip() or not g2p.strip():
            raise ValueError(f"bad G2P entry {part!r}: expected LANG=BACKEND")
        out[lang.strip()] = g2p.strip()
    return out


def served(langs: str, g2p: dict) -> tuple:
    """``"it,es"`` (or empty = every language of the map) -> the served codes, each with a G2P (pure)."""
    codes = tuple(x.strip() for x in (langs or "").split(",") if x.strip()) or tuple(g2p)
    missing = [c for c in codes if c not in g2p]
    if missing:
        raise ValueError(f"no G2P for {missing}: add LANG=espeak|rules to the G2P map")
    return codes


def espeak_library(environ=None, exists=None, find_library=None) -> str:
    """The libespeak-ng to load: PHONEMIZER_ESPEAK_LIBRARY if set, else the first libespeak-ng found; "" if none.
    A plain libespeak (1.48 era) is never picked: its IPA is not the training IPA (pure with the given lookups)."""
    env = os.environ if environ is None else environ
    exists = exists or os.path.exists
    lib = env.get("PHONEMIZER_ESPEAK_LIBRARY", "")
    if lib:
        return lib
    for p in ESPEAK_NG_CANDIDATES:
        if exists(p):
            return p
    if find_library is None:
        from ctypes.util import find_library
    found = find_library("espeak-ng") or ""
    return found if "espeak-ng" in found else ""


def check_espeak_version(version, want=TRAINED_ESPEAK, require: bool = False) -> str:
    """-> "" when ``version`` (a tuple from EspeakBackend.version()) starts with ``want``, else a warning text;
    ``require`` raises instead (pure)."""
    v = tuple(int(x) for x in (version or ())[:len(want)])
    if v == tuple(want):
        return ""
    msg = (f"WARNING: espeak-ng {'.'.join(map(str, version or ())) or 'unknown'} loaded, the phoneme models were "
           f"trained with {'.'.join(map(str, want))}: its IPA may differ (worse pronunciation). Set "
           f"PHONEMIZER_ESPEAK_LIBRARY to a libespeak-ng {'.'.join(map(str, want))}.")
    if require:
        raise RuntimeError(msg)
    return msg


def _ipa_words():
    """labs/phoneme_tts/ipa_words.py, the training-time conversion (imported by path: labs is not a package)."""
    if str(LAB) not in sys.path:
        sys.path.insert(0, str(LAB))
    import ipa_words
    return ipa_words


class _LabBackend:  # pragma: no cover - espeak / africa-g2p
    """A G2P of ipa_words.py: ``phonemize(words) -> [ipa per word]`` with ipa_words.phonemize_words (= training)."""

    def __init__(self, lang: str, g2p: str, keep_stress: bool = False, g2p_tables: str | None = None):
        self.I = _ipa_words()
        self.be = self.I.backend(lang, g2p, *([g2p_tables] if g2p_tables else []))   # = main's call for v1
        self.keep_stress = keep_stress

    def phonemize(self, words: list) -> list:
        return self.I.phonemize_words(self.be, words, self.keep_stress)


def _espeak_factory(lang, keep_stress=False):  # pragma: no cover - espeak
    return _LabBackend(lang, "espeak", keep_stress)


def _africa_g2p_factory(lang, keep_stress=False):  # pragma: no cover - africa-g2p
    return _LabBackend(lang, "africa-g2p", keep_stress)


def _rules_factory(lang, keep_stress=False, g2p_tables=None):  # pragma: no cover - files
    return _LabBackend(lang, "rules", keep_stress, g2p_tables)


STRESS_MARKS = ("ˈ", "ˌ")


def read_lexicon(path) -> dict:
    """A lexicon TSV (labs/phoneme_tts/build_lexicon.py: ``word<TAB>ipa``, IPA with stress) -> {word: ipa} (pure)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            w, sep, ipa = line.rstrip("\n").partition("\t")
            if sep and w and ipa:
                out[w] = ipa
    return out


class LexiconG2P:
    """Word -> IPA from a precomputed table (the training G2P's output for each word, so the same IPA): no G2P
    program at serving time, pure Python. A word not in the table goes to ``fallback`` (another word G2P) when
    given, else it is dropped; ``oov`` counts them and ``oov_words`` keeps the last ones (for the traces)."""

    def __init__(self, table: dict, keep_stress: bool = True, fallback=None, keep_oov: int = 50):
        self.t, self.keep_stress, self.fallback = table, keep_stress, fallback
        self.oov, self.hits, self.oov_words, self.keep_oov = 0, 0, [], keep_oov

    def lookup(self, w: str):
        t = self.t
        p = t.get(w) or t.get(w.lower()) or t.get(w.capitalize())
        if p is None and w[:1].isdigit() and all(c.isdigit() or c in ".,:" for c in w):
            import re                                      # numbers: 10.000 / 10,000 as 10000; 22:00, 3,5 by groups
            if re.fullmatch(r"\d{1,3}([.,]\d{3})+", w) and t.get(re.sub(r"[.,]", "", w)):
                return t.get(re.sub(r"[.,]", "", w))
            groups = [g.lstrip("0") or "0" for g in re.split(r"[.,:]", w) if g]
            parts = [t.get(g) for g in groups]
            return "".join(parts) if parts and all(parts) else None
        if p is None and any(c in w.strip(".,;:!?-/") for c in ".,;:!?-/"):   # "three-seater", "euro.Le": its parts
            import re
            parts = [self.lookup(x) for x in re.split(r"[.,;:!?/-]+", w) if x]
            if parts and all(parts):
                p = "".join(parts)
        if p is None and len(w) >= 6 and w.isalpha():     # a compound the table lacks: its table words
            p = self.compound(w)
        if p is None and w.isalnum() and w.upper() == w and any(c.isalpha() for c in w) and len(w) <= 12:
            import re                                      # a code / acronym (MH, MH2002): letters spelled, numbers read
            parts = [t.get(x) if x.isdigit() else "".join(t.get(c) or "" for c in x)
                     for x in re.findall(r"\d+|[^\W\d_]+", w)]
            if parts and all(parts):
                p = "".join(parts)
        return p

    def compound(self, w: str, min_part: int = 2):
        """A word the table lacks read as the fewest table words it is made of ("cinquecentoventiseimila",
        "Donaudampfschiff", number words of the normaliser), each at least ``min_part`` letters; None when the word
        cannot be covered."""
        t, low = self.t, w.lower()
        n = len(low)
        best = [None] * (n + 1)                            # best[i]: fewest parts covering low[:i]
        best[0] = []
        for i in range(n):
            if best[i] is None:
                continue
            for j in range(n, i + min_part - 1, -1):
                piece = low[i:j]
                ipa = t.get(piece)
                if ipa is None and i == 0:
                    ipa = t.get(w[:j]) or t.get(piece.capitalize())
                if ipa is not None and (best[j] is None or len(best[i]) + 1 < len(best[j])):
                    best[j] = best[i] + [ipa]
        return "".join(best[n]) if best[n] and len(best[n]) > 1 else None

    def phonemize(self, words: list) -> list:
        out, miss = [], []
        for i, w in enumerate(words):
            p = self.lookup(w)
            if p is None:
                miss.append(i)
                out.append("")
            else:
                self.hits += 1
                out.append(p)
        if miss:
            self.oov += len(miss)
            self.oov_words = (self.oov_words + [words[i] for i in miss])[-self.keep_oov:]
            if self.fallback is not None:
                for i, p in zip(miss, self.fallback.phonemize([words[i] for i in miss])):
                    out[i] = p or ""
        if not self.keep_stress:
            out = ["".join(ch for ch in p if ch not in STRESS_MARKS) for p in out]
        return out


class SpellFallback:
    """For the words a table lacks (names, brands, new words): the English table (another espeak reading, usually
    right for names), else the word spelled with the language's own letter names. Never silence."""

    def __init__(self, own: dict, english: dict | None):
        self.en = LexiconG2P(english, keep_stress=True) if english else None
        self.letters = {c: own.get(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}

    def phonemize(self, words: list) -> list:
        out = self.en.phonemize(words) if self.en else [""] * len(words)
        return [p or "".join(self.letters.get(c.upper()) or "" for c in w if c.isalpha()) for w, p in zip(words, out)]


class ChainFallback:
    """The words a table lacks, through backends in order: a word the first cannot read goes to the next."""

    def __init__(self, backends: list):
        self.backends = [b for b in backends if b is not None]

    def phonemize(self, words: list) -> list:
        out = [""] * len(words)
        todo = list(range(len(words)))
        for be in self.backends:
            if not todo:
                break
            got = be.phonemize([words[i] for i in todo])
            left = []
            for i, p in zip(todo, got):
                if p:
                    out[i] = p
                else:
                    left.append(i)
            todo = left
        return out


def rules_path(root, lang: str):
    """The learned letter-to-sound rules of a language next to its table: <model>/rules/<lang>.json (or in the
    lexicon folder itself); None when there are none."""
    for d in (Path(root).parent / "rules", Path(root)):
        p = d / f"{lang}.json"
        if p.is_file():
            return p
    return None


def lexicon_factory(root, fallback=None, g2p_tables=None):
    """A backend factory over ``root/<lang>.tsv`` (the model folder's lexicon/); ``fallback``: a backend name used for
    the words a table lacks (e.g. "rules" for the African languages, read from the model's ``g2p_tables`` version),
    "spell", or None. "spell": the language's own
    learned rules (``rules/<lang>.json``, hybrid/tts/phonemes/context_g2p.py) first, then the English table for a
    word they cannot read (another script, a name), then the word's letters (SpellFallback)."""
    def make(lang, keep_stress=False):
        table = read_lexicon(Path(root) / f"{lang}.tsv")
        if fallback == "spell":
            en = Path(root) / "en.tsv"
            rp = rules_path(root, lang)
            own = None
            if rp is not None:
                from hybrid.tts.phonemes.context_g2p import ContextG2P
                own = ContextG2P.load(rp, keep_stress=True)
            fb = ChainFallback([own, SpellFallback(table, read_lexicon(en) if en.exists() and lang != "en" else None)])
        else:
            fb = backends_for(g2p_tables)[fallback](lang, keep_stress) if fallback else None
        return LexiconG2P(table, keep_stress, fb)
    return make


# name -> factory(lang, keep_stress) -> object with .phonemize(words) -> list of IPA strings (one per word, "" = none)
BACKENDS: dict = {"espeak": _espeak_factory, "africa-g2p": _africa_g2p_factory, "rules": _rules_factory}


def backends_for(g2p_tables: str | None = None) -> dict:
    """The registry for a model's rule-table version: BACKENDS itself for v1 (the released models), else a copy whose
    "rules" reads that version; every other backend is the same object (pure)."""
    v = g2p_tables_of({"g2p_tables": g2p_tables})
    if v == DEFAULT_G2P_TABLES:
        return BACKENDS
    import functools
    return {**BACKENDS, "rules": functools.partial(_rules_factory, g2p_tables=v)}


def register_backend(name: str, factory) -> None:
    """Add a G2P (e.g. our own rule tables) selectable as LANG=name in the G2P map."""
    BACKENDS[name] = factory


def words_of(text: str, lang: str | None = None, g2p_tables: str | None = None) -> list:
    """ipa_words.words_of (the training word split; with v2 tables, the language's kept leading marks: Hausa 'y); a
    copy without them only when labs is absent (an installed package)."""
    try:
        return _ipa_words().words_of(text, lang, g2p_tables)
    except ImportError:  # pragma: no cover - labs always ships with the repo
        import unicodedata
        out = []
        for w in text.split():
            while w and unicodedata.category(w[0]).startswith(("P", "S")):
                w = w[1:]
            while w and unicodedata.category(w[-1]).startswith(("P", "S")):
                w = w[:-1]
            if w:
                out.append(w)
        return out


def setup_espeak(require: bool = False, environ=None, version_fn=None, set_library=None) -> dict:
    """Point phonemizer at libespeak-ng and check its version -> {"library", "version", "warning"}.
    ``version_fn`` / ``set_library`` default to phonemizer's EspeakBackend (fakes in tests)."""
    env = os.environ if environ is None else environ
    lib = espeak_library(env)
    if lib:
        env["PHONEMIZER_ESPEAK_LIBRARY"] = lib       # phonemizer reads it; set before the first backend
    if version_fn is None or set_library is None:  # pragma: no cover - phonemizer
        from phonemizer.backend import EspeakBackend
        version_fn = version_fn or EspeakBackend.version
        set_library = set_library or EspeakBackend.set_library
    if lib:
        set_library(lib)
    version = tuple(version_fn())
    warning = check_espeak_version(version, require=require)
    if warning:
        print(warning, file=sys.stderr, flush=True)
    return {"library": lib, "version": ".".join(map(str, version)), "warning": warning}


class PhonemeFrontend:
    """Session text (already normalised by the engine) -> the IPA string the model was trained on.

    ``g2p``: {lang: backend name}; ``backends``: the registry (default ``backends_for(g2p_tables)``);
    ``g2p_tables``: the model's rule-table version (default v1). Thread-safe: backends are created once per (lang,
    backend) under a lock; the conversion itself runs on the caller's thread."""

    def __init__(self, g2p: dict, backends: dict | None = None, keep_stress: bool = False,
                 g2p_tables: str | None = None):
        self.g2p = dict(g2p)
        self.g2p_tables = g2p_tables_of({"g2p_tables": g2p_tables})
        self.backends = backends_for(self.g2p_tables) if backends is None else backends
        self.keep_stress = keep_stress
        self._cache: dict = {}
        self._lock = threading.Lock()

    def backend(self, lang: str):
        name = self.g2p.get(lang)
        if name is None:
            raise ValueError(f"language {lang!r} is not served by this phoneme model (served: {sorted(self.g2p)})")
        key = (lang, name)
        with self._lock:
            if key not in self._cache:
                if name not in self.backends:
                    raise ValueError(f"unknown G2P backend {name!r} for {lang!r} (known: {sorted(self.backends)})")
                self._cache[key] = self.backends[name](lang, self.keep_stress)
            return self._cache[key]

    def ipa(self, text: str, lang: str) -> str:
        """= ipa_words.to_ipa(text, lang, g2p=...) with a cached backend: words phonemized one by one, words the
        G2P cannot read dropped, joined by single spaces; "" when nothing is left (punctuation only)."""
        be = self.backend(lang)
        words = words_of(text or "", lang, self.g2p_tables)
        if not words:
            return ""
        return " ".join(x for x in be.phonemize(words) if x)
