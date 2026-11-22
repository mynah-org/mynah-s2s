"""Talker language cache: concurrent loads (the caller never waits), LRU tiers, never evicting a language in use."""

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hybrid.tts.pocket.lang_cache import TalkerLangs  # noqa: E402


class Obj:
    def __init__(self, name):
        self.name, self.closed = name, False

    def close(self):
        self.closed = True


def make(gates=None, vram=2, host=3, fail=(), hard=False, room=None):
    fetched, built = [], []

    def fetch(name):
        if gates and name in gates:
            gates[name].wait(5)
        if name in fail:
            raise OSError("no such package")
        fetched.append(name)
        return f"host:{name}"

    def build(name, h):
        built.append((name, h))
        return Obj(name)
    return TalkerLangs(fetch, build, vram_langs=vram, host_langs=host, hard=hard, room=room), fetched, built


def settle(c, names, in_use=lambda n: False, limit=3.0):
    t_end = time.monotonic() + limit
    while time.monotonic() < t_end:
        c.poll(in_use)
        if all(n in c.resident for n in names):
            return
        time.sleep(0.002)
    raise AssertionError(f"not resident: {names}, {c.stats()}")


def test_a_slow_load_never_blocks_the_caller_and_other_languages_stay_usable():
    gate = threading.Event()
    c, _, _ = make({"fr": gate})
    c.ensure("it")
    t0 = time.monotonic()
    assert c.want("fr") == "loading"                 # fr is stuck on the disk ...
    for _ in range(50):
        c.poll()
        assert c.get("it") is not None               # ... and it keeps serving
    assert time.monotonic() - t0 < 0.5
    gate.set()
    settle(c, ["fr"])
    assert c.stats()["loads"] == 2 and c.loads[-1]["wait_ms"] is not None


def test_lru_eviction_skips_languages_in_use_and_soft_caps():
    c, _, _ = make(vram=2)
    for n in ("it", "fr"):
        c.want(n)
    settle(c, ["it", "fr"])
    c.get("it")                                      # it is now most recent
    c.want("en")
    settle(c, ["en"], in_use=lambda n: n == "it")
    assert list(c.resident) == ["it", "en"] and c.evictions == 1     # fr: least recent and unused
    busy = {"it", "en"}
    c.want("de")
    settle(c, ["de"], in_use=lambda n: n in busy)
    assert len(c.resident) == 3                      # everything in use: over the cap rather than evict a live one
    busy.clear()
    c.poll(lambda n: False)
    assert len(c.resident) == 2


def test_reload_after_eviction_comes_from_the_host_tier():
    c, fetched, built = make(vram=1, host=2)
    for n in ("it", "fr", "it"):
        c.want(n)
        settle(c, [n])
    assert fetched == ["it", "fr"]                   # the second "it" did not touch the disk
    tiers = [x["tier"] for x in c.loads]
    assert tiers == ["disk", "disk", "host"] and c.stats()["by_tier"]["host"]["n"] == 1


def test_host_tier_is_bounded():
    c, fetched, _ = make(vram=1, host=1)
    for n in ("it", "fr", "it"):
        c.want(n)
        settle(c, [n])
    assert fetched == ["it", "fr", "it"] and c.host_evictions == 2


def test_a_broken_language_fails_alone():
    c, _, _ = make(fail={"xx"})
    c.want("xx")
    c.want("it")
    settle(c, ["it"])
    for _ in range(100):
        c.poll()
        if "xx" in c.failed:
            break
        time.sleep(0.002)
    assert c.want("xx").startswith("failed") and c.get("it") is not None


def test_talker_counts_an_open_sessions_language_as_in_use_between_replies():
    from types import SimpleNamespace
    from hybrid.runtime import InProcTalker
    t = SimpleNamespace(name_of={"s1": "it@03"}, cur={}, jobs={})
    assert InProcTalker._in_use(t, "it@03")          # no reply running or queued: still the session's language
    assert not InProcTalker._in_use(t, "fr")
    t.name_of.clear()
    assert not InProcTalker._in_use(t, "it@03")      # closed: evictable


def test_hard_cap_never_exceeds_the_vram_languages_and_queues_the_rest():
    c, _, _ = make(vram=2, hard=True)
    speaking = {"it", "fr"}
    for n in ("it", "fr"):
        c.want(n)
    settle(c, ["it", "fr"], in_use=lambda n: n in speaking)
    assert c.want("en") == "queued"                  # both slots speaking: en waits, nothing over the cap
    for _ in range(20):
        c.poll(lambda n: n in speaking)
        assert len(c.resident) + len(c.loading) <= 2
    speaking.discard("fr")                           # fr stops speaking: en takes its slot
    settle(c, ["en"], in_use=lambda n: n in speaking)
    assert set(c.resident) == {"it", "en"} and not c.queued and c.evictions == 1
    assert c.stats()["cap"] == "hard" and c.stats()["queue_wait_ms_max"] is not None


def test_hard_cap_takes_the_slot_of_an_idle_open_language_not_a_speaking_one():
    c, _, _ = make(vram=2, hard=True)
    for n in ("it", "fr"):
        c.want(n)
    settle(c, ["it", "fr"])
    c.get("fr")                                      # it: least recent
    c.poll(in_use=lambda n: n in ("it", "fr"), busy=lambda n: n == "fr")   # it open but idle, fr speaking
    assert c.want("en") == "loading"                 # a slot at once: it evicted (its session reloads later)
    settle(c, ["en"], in_use=lambda n: n in ("it", "fr"))
    assert set(c.resident) == {"fr", "en"}


def test_soft_cap_stays_the_default():
    c, _, _ = make(vram=1)
    busy = {"it"}
    c.want("it")
    settle(c, ["it"], in_use=lambda n: n in busy)
    assert c.want("fr") == "loading"                 # over the cap while it speaks (the old behaviour)
    settle(c, ["fr"], in_use=lambda n: n in busy)
    assert len(c.resident) == 2 and c.stats()["cap"] == "soft"


def test_no_memory_margin_queues_the_load_after_freeing_an_idle_language():
    mem = {"ok": False}
    c, _, _ = make(vram=4, room=lambda: mem["ok"] or len(c.resident) < 1)
    c.want("it")
    settle(c, ["it"])
    assert c.want("fr") == "loading"                 # no margin, but "it" was idle: freed, then room
    settle(c, ["fr"])
    assert list(c.resident) == ["fr"]
    speaking = {"fr"}
    c.poll(lambda n: n in speaking)
    assert c.want("en") == "queued"                  # no margin and nothing idle: wait, never OOM
    for _ in range(10):
        c.poll(lambda n: n in speaking)
    assert "en" not in c.resident and not c.loading
    mem["ok"] = True                                 # memory came back
    settle(c, ["en"], in_use=lambda n: n in speaking)


def test_talker_captures_its_graphs_at_start_for_every_resident_family(monkeypatch):
    import types
    from types import SimpleNamespace as NS
    from hybrid.runtime import InProcTalker
    made = []

    class FakeCross:
        def __init__(self, pool, m):
            made.append(m)
            self.frozen, self.slots = False, []

        def fits(self, m):
            return True

        def slot(self, m):
            self.slots.append(m)

        def capture_all(self):
            assert self.slots                        # weights in the table before the capture
            self.frozen = True
            return 4
    monkeypatch.setitem(sys.modules, "hybrid.tts.pocket.cross_step", types.SimpleNamespace(CrossStep=FakeCross))
    pool = NS(cross=None)
    m = NS(base=object())
    res = {"it": NS(batch=NS(pool=pool, m=m)), "fr": NS(batch=NS(pool=pool, m=m)),
           "xx": NS(batch=NS(pool=None, m=m))}
    t = NS(step_mode="cross", langs=NS(resident=res))
    assert InProcTalker.warm_graphs(t) == 4 and len(made) == 1     # one table per shared pool, captured once
    t.step_mode = "own"
    assert InProcTalker.warm_graphs(t) == 0


def test_preload_keeps_the_first_listed_languages_resident():
    from hybrid.runtime import preload_order
    assert preload_order("it,en,fr") == ["fr", "en", "it"]
    order = preload_order("it,en,fr,de,es,pt")
    c, _, _ = make(vram=4, host=8, hard=True)
    for n in order:
        c.want(n)
        settle(c, [n])
    assert set(c.resident) == {"it", "en", "fr", "de"}       # the first four listed, not the last four
    assert preload_order("") == [] and preload_order("it,") == ["it"]
