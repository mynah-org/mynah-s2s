"""Latency and memory of a running hybrid server under repeated concurrent load (opt-in, GPU; `make soak`).

For each case "C sessions over K languages" (the web UI's store dialogues, the languages cycled from the first K of
--langs), ROUNDS rounds run back to back. Per round: the dialogues fully answered, the end-of-turn -> first-audio
latency of every turn (p50 / p95 / max, from the server's trace store), the GPU memory in use, the server's RSS, and
the talker language cache from GET /health (loads, evictions, the longest queue wait). A latency, memory or RSS that
keeps growing over the rounds of a case is a leak or a slowdown; a latency that only grows with K is the language
loader.

    python hybrid/lab/soak.py --url ws://127.0.0.1:8772/v1/session --trace-db DIR/f2_traces.sqlite \
        --langs it,en,fr,de,es,pt,... --cases 4x3,8x3,16x3,16x15 --rounds 3 --tag delta-cap3 --out soak.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def pct(xs, p):
    """The p-quantile of a list (pure; None for an empty one)."""
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(p * len(xs)))]) if xs else None


def parse_cases(spec: str) -> list:
    """"4x3,16x15" -> [(4, 3), (16, 15)] (pure)."""
    out = []
    for part in [x for x in spec.split(",") if x]:
        c, _, k = part.partition("x")
        out.append((int(c), int(k or 1)))
    return out


def first_audio_ms(db: str, t0: float, t1: float) -> list:
    """End of turn -> first agent audio, per turn started between two wall times (the server's trace store)."""
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = con.execute("SELECT dur_ms FROM spans WHERE kind='first_audio' AND status IS NOT 'no_audio' AND "
                           "dur_ms IS NOT NULL AND start_wall BETWEEN ? AND ?", (t0, t1)).fetchall()
        return [r[0] for r in rows]
    except sqlite3.Error:
        return []


def breakdown(events) -> list:
    """Per turn, where the time to the first audio goes (pure): events = [(session, wall, ev)] in time order ->
    [{"asr", "llm", "tts", "total"} in ms]: asr = end of speech (the ears' last event) -> the final transcript
    (asr.turn, second pass included); llm = request -> its first text or tool decision; tts = the first segment sent
    to the talker -> its first audio; total = end of speech -> first audio."""
    out, st = [], {}
    for sid, wall, ev in events:
        s = st.setdefault(sid, {})
        if ev == "ears.event":
            s["ep"] = wall
        elif ev == "asr.turn":
            st[sid] = s = {"ep": s.get("ep"), "asr": wall}
        elif ev == "llm.request" and "asr" in s and "req" not in s:
            s["req"] = wall
        elif ev in ("llm.text", "llm.decided") and "req" in s and "llm" not in s:
            s["llm"] = wall
        elif ev == "tts.segment" and "req" in s and "seg" not in s:
            s["seg"] = wall
        elif ev == "tts.first_audio" and "seg" in s and "done" not in s:
            s["done"] = True
            ms = lambda a, b: round((b - a) * 1000, 1) if a is not None and b is not None else None  # noqa: E731
            out.append({"asr": ms(s.get("ep"), s.get("asr")), "llm": ms(s.get("req"), s.get("llm")),
                        "tts": ms(s.get("seg"), wall), "total": ms(s.get("ep"), wall)})
    return out


def stream_gaps(rows) -> dict:
    """How smoothly the replies streamed (pure): rows = [(session, ev)] -> per session on average the output-buffer
    underruns (the talker slower than real time: choppy audio) and the cancelled replies (a caller talking over one,
    which a choppy reply invites)."""
    sess = {sid for sid, _ in rows}
    n = max(1, len(sess))
    return {"underruns_per_session": round(sum(1 for _, ev in rows if ev == "audio.underrun") / n, 1),
            "cancels": sum(1 for _, ev in rows if ev == "tts.cancel"), "sessions": len(sess)}


def gap_events(db: str, t0: float, t1: float) -> list:
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        return con.execute("SELECT session_id, ev FROM events WHERE wall BETWEEN ? AND ? AND ev IN "
                           "('engine.session','audio.underrun','tts.cancel')", (t0, t1)).fetchall()
    except sqlite3.Error:
        return []


def turn_events(db: str, t0: float, t1: float) -> list:
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        return con.execute("SELECT session_id, wall, ev FROM events WHERE wall BETWEEN ? AND ? AND ev IN "
                           "('ears.event','asr.turn','llm.request','llm.text','llm.decided','tts.segment',"
                           "'tts.first_audio') ORDER BY t_ns", (t0, t1)).fetchall()
    except sqlite3.Error:
        return []


def health(url: str) -> dict:
    base = url.replace("ws://", "http://").split("/v1/")[0]
    try:
        with urllib.request.urlopen(base + "/health", timeout=5) as r:
            return json.loads(r.read())
    except Exception as e:  # noqa: BLE001 - a 503 is an answer too
        try:
            return json.loads(e.read())                     # HTTPError carries the JSON body
        except Exception:  # noqa: BLE001
            return {"status": f"unreachable: {type(e).__name__}"}


def gpu_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return int(out.split()[0])
    except Exception:  # noqa: BLE001
        return None


def rss_mib(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def main() -> None:  # pragma: no cover - needs a running server
    from hybrid.lab.demo_dialogue_check import run_many
    from hybrid.lab.vram_load import jobs_for
    from server import DEMO_SCRIPT                      # webui/server.py (path set by demo_dialogue_check)
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--trace-db", required=True)
    ap.add_argument("--langs", required=True, help="languages in the order the cases take them (K = the first K)")
    ap.add_argument("--cases", default="4x3,8x3,16x3,8x8,16x15")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--pid", type=int, default=0, help="the server's pid (RSS)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    langs = [x for x in a.langs.split(",") if x]
    res = {"tag": a.tag, "cases": []}
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="soak-"))
    for c, k in parse_cases(a.cases):
        for r in range(a.rounds):
            t0 = time.time()
            d = tmp / f"c{c}k{k}r{r}"
            d.mkdir(parents=True, exist_ok=True)          # run_lang saves each dialogue's audio there
            out = asyncio.run(run_many(a.url, jobs_for(c, langs[:k], DEMO_SCRIPT), d, parallel=c))
            t1 = time.time()
            ok = sum(1 for v in out.values() if not v.get("errors") and all(x.get("answered") for x in v.get("lines", [])))
            lat = first_audio_ms(a.trace_db, t0 - 1, t1 + 1)
            parts = breakdown(turn_events(a.trace_db, t0 - 1, t1 + 1))
            split = {k: (pct([p[k] for p in parts], .5), pct([p[k] for p in parts], .95)) for k in ("asr", "llm", "tts")}
            gaps = stream_gaps(gap_events(a.trace_db, t0 - 1, t1 + 1))
            h = health(a.url)
            tk = h.get("talker") or {}
            row = {"c": c, "k": k, "round": r, "answered": ok, "of": c, "wall_s": round(t1 - t0, 1), "turns": len(lat),
                   "p50_ms": pct(lat, .5), "p95_ms": pct(lat, .95), "max_ms": pct(lat, 1.0),
                   **{f"{k}_p50_ms": v[0] for k, v in split.items()}, **{f"{k}_p95_ms": v[1] for k, v in split.items()},
                   "underruns_per_session": gaps["underruns_per_session"], "cancels": gaps["cancels"],
                   "gpu_mib": gpu_used_mib(), "rss_mib": rss_mib(a.pid) if a.pid else None,
                   "health": h.get("status"), "loads": tk.get("loads"), "evictions": tk.get("evictions"),
                   "queue_wait_ms_max": tk.get("queue_wait_ms_max"), "resident": tk.get("resident")}
            res["cases"].append(row)
            print("SOAK", a.tag, f"C={c} K={k} r={r}", f"answered {ok}/{c}", f"first_audio p50 {row['p50_ms']} "
                  f"p95 {row['p95_ms']} max {row['max_ms']} ms ({len(lat)} turns)",
                  "split p50/p95 ms: " + " ".join(f"{k} {v[0]}/{v[1]}" for k, v in split.items()), f"underruns/session {gaps['underruns_per_session']} cancels {gaps['cancels']}", f"gpu {row['gpu_mib']} MiB",
                  f"rss {row['rss_mib']} MiB", f"health {row['health']}", f"loads {row['loads']}",
                  f"evictions {row['evictions']}", f"queue_wait_max {row['queue_wait_ms_max']}", flush=True)
            Path(a.out).write_text(json.dumps(res, indent=1))
            if not h.get("status") or str(h.get("status")).startswith("unreachable"):
                print("SOAK_SERVER_GONE", flush=True)
                return


if __name__ == "__main__":
    main()
