"""AfricaTTS inside the single runtime: its model driven by the continuous sampler of the phoneme talker.

AfricaTTS is a Pocket TTS model (pocket-tts ``TTSModel``, FlowLM with the voice-start token before the voice, per-row
padding in the attention state), so the continuous batch of ``hybrid.tts.phonemes.batch`` (slots, rows joining
between steps, CUDA graph, int4 weights) runs it as it runs our phoneme models: ``AfricaPocket`` gives that sampler
AfricaTTS's own text prompt (pocket-tts's ``prepare_text_prompt`` over the IPA of AfricaTTS's frontend), EOS
threshold, frames after EOS, decoding steps and noise clamp; ``AfricaFront`` is AfricaTTS's G2P (``to_ipa``) per
session language. The talker is ``hybrid.tts.phonemes.inproc.InProcPhonemeTalker``. AfricaTTS's weights are
CC-BY-NC-4.0 (non-commercial)."""

from __future__ import annotations

import sys

from hybrid.tts.africatts.langs import lang3

try:                                                       # the sampler class needs torch only when built
    from hybrid.tts.phonemes.batch import DEFAULTS, PhonemeBatchTTS
except Exception:  # pragma: no cover
    PhonemeBatchTTS, DEFAULTS = object, {}


class AfricaFront:
    """AfricaTTS's text -> IPA for a session language (the engine's ``PhonemeFrontend`` interface)."""

    def __init__(self, to_ipa, codeswitch: bool = True):
        self.to_ipa, self.codeswitch, self.oov, self.oov_words = to_ipa, codeswitch, 0, []

    def backend(self, lang):
        return self

    def ipa(self, text: str, lang: str) -> str:
        return self.to_ipa(text or "", lang3(lang), codeswitch=self.codeswitch) if (text or "").strip() else ""


class TableEnglish:
    """africa-g2p's English backend (phonemizer + espeak-ng, GPL-3.0) replaced by a word table made with the same
    espeak-ng (the EU phoneme model's ``lexicon/en.tsv``): ``phonemize([text]) -> [IPA]`` per word, stress kept
    (africa-g2p removes it), words joined by spaces; a word the table lacks is spelled from its letters."""

    def __init__(self, table: dict):
        from hybrid.tts.phonemes.frontend import LexiconG2P
        self.lex = LexiconG2P(table, keep_stress=True)
        self.letters = {c: table.get(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}

    def phonemize(self, texts, strip=True, njobs=1, **kw):
        import re
        out = []
        for text in texts:
            ws = [w for w in re.split(r"\s+", re.sub(r"[^\w'’-]+", " ", text or "")) if w]
            ipa = self.lex.phonemize(ws)
            ipa = [p or "".join(self.letters.get(c.upper()) or "" for c in w if c.isalpha())
                   for w, p in zip(ws, ipa)]
            out.append(" ".join(x for x in ipa if x))
        return out


def use_english_table(path) -> bool:
    """Point africa-g2p's English (code-switched words) at our word table instead of espeak-ng (pure Python)."""
    from pathlib import Path
    if not path or not Path(path).is_file():
        return False
    from africa_g2p import english
    from hybrid.tts.phonemes.frontend import read_lexicon
    backend = TableEnglish(read_lexicon(path))
    english._backend.cache_clear()
    english._backend = lambda voice: backend
    return True


class AfricaPocket(PhonemeBatchTTS):  # pragma: no cover - torch / weights
    @classmethod
    def from_africa(cls, name: str, device: str = "cuda", temp: float = 0.3, emit_frames: int = 2,
                    max_frames: int = 512):
        from africa_tts import AfricaTTS
        at = AfricaTTS.load(name=name, device=device, download=False, temperature=temp)
        m = at.engine.model
        self = cls(m, temp=temp, cfg=1.0, eos_threshold=float(m.eos_threshold),
                   eos_countdown=max(1, int(getattr(m, "model_recommended_frames_after_eos", None) or 2)),
                   n_steps=int(getattr(m, "sampler_decode_steps", None) or DEFAULTS["n_steps"]),
                   max_frames=max_frames, emit_frames=emit_frames)
        self.africa, self.noise_clamp = at, getattr(m, "noise_clamp", None)
        self.min_frames_before_eos = int(getattr(m, "_MIN_FRAMES_BEFORE_EOS", 0) or 0)   # as AfricaTTS generates
        self.info = {"model": "africa-tts", "folder": str(at.folder), "n_steps": self.n_steps,
                     "eos_threshold": self.eos_threshold, "frames_after_eos": self.eos_countdown,
                     "noise_clamp": self.noise_clamp}
        return self

    def tokens(self, ipa: str):
        """AfricaTTS's own text prompt (capitalisation, terminal punctuation, short-input padding) -> token ids."""
        from pocket_tts.models.text_chunking import prepare_text_prompt
        m = self.model
        p, _ = prepare_text_prompt(ipa, m.pad_with_spaces_for_short_inputs, m.remove_semicolons,
                                   m.append_terminal_punctuation, m.capitalize_first_letter, m.replace_characters)
        return self.flow.conditioner.prepare(p)[0].cpu()

    def default_voice(self, lang: str) -> str:
        return str(self.africa.default_voice(lang3(lang)))


def start_africa_talker(a, sched):  # pragma: no cover - torch / weights
    """The AfricaTTS talker of the single runtime, from the server's --africa-* / --phoneme-* flags."""
    import os
    from africa_tts.frontend import to_ipa
    from hybrid.tts.africatts.langs import session_codes
    from hybrid.tts.phonemes.inproc import InProcPhonemeTalker
    from hybrid.tts.phonemes.server import resolve_voice
    from pathlib import Path
    langs = tuple(session_codes(a.africa_langs))
    emit_frames = max(1, int(round(a.africa_emit_ms / 1000 * 12.5)))
    name = a.africa_model
    hf_home = getattr(a, "africa_hf_home", "") or getattr(a, "pocket_hf_home", "")
    if not Path(name).is_dir() and hf_home:                # the setup's download, offline (never a new download)
        from huggingface_hub import snapshot_download
        from africa_tts.tts import FILES, MODELS
        name = snapshot_download(MODELS.get(name, name), allow_patterns=FILES, cache_dir=str(Path(hf_home) / "hub"),
                                 local_files_only=True)
    tts = AfricaPocket.from_africa(name, device=a.africa_device, temp=a.africa_temperature, emit_frames=emit_frames)
    voices = {c: tts.default_voice(c) for c in langs}
    folder = os.environ.get("HYBRID_AGENT_VOICES", "")     # the setup's per-language agent voices, if any
    codeswitch = a.africa_codeswitch == "on"
    english = getattr(a, "africa_english_lexicon", "") or os.environ.get("HYBRID_ENGLISH_LEXICON", "")
    table = use_english_table(english)
    if codeswitch and not table:                           # never espeak-ng in this process: no English words then
        print("AfricaTTS: no English word table (HYBRID_ENGLISH_LEXICON): code-switched English words are read "
              "with the language's own rules", file=sys.stderr, flush=True)
        codeswitch = False
    front = AfricaFront(to_ipa, codeswitch=codeswitch)
    t = InProcPhonemeTalker(sched, tts, front, langs, voices, resolve_voice,
                            slots=int(getattr(a, "phoneme_batch_size", 8) or 8),
                            capacity=max(1024, int(getattr(a, "phoneme_kv_capacity", 768))),   # 512 frames + prompt
                            graphs=getattr(a, "phoneme_graphs", "on") == "on",
                            precision=getattr(a, "phoneme_precision", "w4"),
                            ahead_s=float(getattr(a, "phoneme_ahead_s", 1.5)))
    for c in langs:
        t.preload(c)
    t.ready.update({"backend": "africa-tts-inproc", "agent_voices": folder, "codeswitch": codeswitch,
                    "english_table": bool(table), **tts.info})
    return t
