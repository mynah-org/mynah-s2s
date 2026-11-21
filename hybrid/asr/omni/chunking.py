"""Chunking + word-overlap dedup for a non-streaming CTC (Omni)."""
from __future__ import annotations
import unicodedata

import numpy as np


def _key(tok: str) -> str:
    """A whitespace token as compared across chunks: NFC, lower case, punctuation and symbols stripped, combining
    marks kept (Yoruba tones, Ge'ez script and any other writing system count as letters)."""
    t = unicodedata.normalize("NFC", tok).lower()
    return "".join(c for c in t if c == "'" or unicodedata.category(c)[0] not in "PSZ")


def words(s: str) -> list[str]:
    return [k for k in (_key(t) for t in s.split()) if k]


def merge_overlap(prev: str, new: str, max_words: int = 12) -> str:
    """Append the non-overlapping tail of `new`, removing a suffix/prefix overlap (compared word by word on
    whitespace tokens, so the words counted are the words cut)."""
    pw, nw = words(prev), words(new)
    if not pw or not nw:
        return (prev + " " + new).strip() if prev else new
    best = 0
    for k in range(1, min(len(pw), len(nw), max_words) + 1):
        if pw[-k:] == nw[:k]:
            best = k
    if not best:
        return (prev + " " + new).strip()
    toks, count, i = new.split(), 0, 0
    while i < len(toks) and count < best:
        count += bool(_key(toks[i]))
        i += 1
    tail = " ".join(toks[i:]).strip()
    return (prev + " " + tail).strip() if tail else prev


def transcribe_turn(asr, audio, max_chunk_s: float = 8.0, overlap_s: float = 1.0,
                    sample_rate: int = 16000) -> str:
    """Call a non-streaming ASR over chunks; commit only the non-overlapping text."""
    if max_chunk_s is not None and max_chunk_s <= 0:
        return asr(np.asarray(audio, np.float32)).strip()
    n = len(audio)
    if n == 0:
        return ""
    step = max(1, int(max_chunk_s * sample_rate))
    ov = max(0, int(overlap_s * sample_rate))
    text = ""
    start = 0
    while start < n:
        end = min(n, start + step)
        chunk = audio[max(0, start - ov):end] if text else audio[start:end]
        piece = asr(chunk)
        text = merge_overlap(text, piece) if text else piece
        if end >= n:
            break
        start = end
    return text.strip()
