"""Talker languages: which are resident on the GPU, and loading the others CONCURRENTLY (never on the scheduler).

Three tiers, each an LRU:
  VRAM   ``vram_langs`` ready models. Soft cap (default): a language in use is never evicted; when every resident
         language is in use, a new one is loaded anyway and the cache shrinks back once they are free. Hard cap
         (``hard=True``): never more than ``vram_langs`` resident or loading; a new language takes the slot of the
         least recently used one that is not speaking (its idle sessions reload it on their next reply), else it
         waits ("queued") until one stops speaking. GPU memory then stays bounded whatever the callers ask.
  host   ``host_langs`` packages kept in (pinned) host RAM, so a re-load skips the disk
  disk   the package directory (or a checkpoint)

The scheduler thread only calls ``want`` / ``get`` / ``poll``; they never block and never touch the disk.
A loader thread does ``fetch(name)`` (disk -> host) and ``build(name, host_obj)`` (host -> GPU, on its own CUDA
stream, plus the default voice state). ``poll`` publishes finished loads and evicts least-recently-used languages
that nothing uses. Every load is timed per tier; ``stats()`` reports them with the evictions.

Model-free (the loaders are injected), so the policy is unit-tested on fakes.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import OrderedDict


class TalkerLangs:
    def __init__(self, fetch, build, vram_langs: int = 4, host_langs: int = 8, clock=time.monotonic,
                 on_event=None, hard: bool = False, room=None):
        """fetch(name) -> host object (package in RAM); build(name, host_obj) -> resident object (model + voices).
        on_event(dict): optional listener for load / evict events (tracing)."""
        self.fetch, self.build = fetch, build
        self.vram_langs, self.host_langs = max(1, vram_langs), max(0, host_langs)
        self.clock, self.on_event = clock, on_event
        self.resident: OrderedDict = OrderedDict()        # name -> built object (LRU order: oldest first)
        self.host: OrderedDict = OrderedDict()            # name -> host object (loader thread only)
        self.loading: dict = {}                           # name -> t_requested
        self.hard = bool(hard)
        self.room = room                                  # callable -> bool: memory margin left for one more load
        self.queued: OrderedDict = OrderedDict()          # hard cap: name -> t_requested, waiting for a VRAM slot
        self._in_use = lambda name: False                 # the last predicates poll() got
        self._busy = lambda name: False
        self.queue_waits: list = []                       # hard cap: ms a language waited for its slot
        self.failed: dict = {}                            # name -> error text (last failure)
        self._q: queue.Queue = queue.Queue()
        self._done: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self.loads: list = []                             # per finished load: name, tier, fetch_ms, build_ms, wait_ms
        self.evictions = 0
        self.host_evictions = 0
        self._stop = False
        self._t = threading.Thread(target=self._run, name="f2-talker-loader", daemon=True)
        self._t.start()

    # ---------------------------------------------------------------- scheduler side (non-blocking)
    def get(self, name):
        """The resident object, or None (does not request a load)."""
        obj = self.resident.get(name)
        if obj is not None:
            self.resident.move_to_end(name)
        return obj

    def want(self, name) -> str:
        """'ready' | 'loading' (a load is queued or running) | 'failed: ...'."""
        if name in self.resident:
            self.resident.move_to_end(name)
            return "ready"
        if name in self.failed:
            return f"failed: {self.failed[name]}"
        if name in self.loading:
            return "loading"
        if name in self.queued:
            return "queued"
        if not self._admit():
            self.queued[name] = self.clock()
            self._emit({"ev": "queued", "name": name})
            return "queued"
        self.loading[name] = self.clock()
        self._q.put(name)
        return "loading"

    def _admit(self) -> bool:
        """Is there room for one more language? Hard cap: a VRAM slot (evicting the least recently used language that
        is not speaking if needed). Either cap: the memory margin (``room``), freeing an idle language first; without
        it the load waits ("queued") instead of running the GPU or the host out of memory."""
        if self.room is not None and not self._has_room():
            victim = next((n for n in self.resident if not self._busy(n)), None)
            if victim is None:
                return False
            self._drop(victim)
            if not self._has_room():
                return False
        if not self.hard or len(self.resident) + len(self.loading) < self.vram_langs:
            return True
        victim = next((n for n in self.resident if not self._busy(n)), None)
        if victim is None:
            return False
        self._drop(victim)
        return True

    def _has_room(self) -> bool:
        try:
            return bool(self.room())
        except Exception:  # noqa: BLE001 - a failed measurement never blocks a load
            return True

    def _drop(self, victim):
        obj = self.resident.pop(victim)
        self.evictions += 1
        self._emit({"ev": "evicted", "name": victim})
        close = getattr(obj, "close", None)
        if close is not None:
            close()

    def poll(self, in_use=lambda name: False, busy=None) -> list:
        """Publish finished loads, evict down to ``vram_langs`` and (hard cap) start the queued loads that now have a
        slot; -> the names that became ready. in_use(name): an open session speaks it (never evicted by the soft
        cap); busy(name): it is speaking right now (never evicted by the hard cap; default: in_use)."""
        self._in_use, self._busy = in_use, busy or in_use
        ready = []
        while True:
            try:
                name, obj, info = self._done.get_nowait()
            except queue.Empty:
                break
            t_req = self.loading.pop(name, None)
            if obj is None:
                self.failed[name] = info.get("error", "error")
                self._emit({"ev": "load_failed", "name": name, **info})
                continue
            self.resident[name] = obj
            info["wait_ms"] = round((self.clock() - t_req) * 1000, 1) if t_req is not None else None
            self.loads.append(dict(info, name=name))
            self._emit({"ev": "loaded", "name": name, **info})
            ready.append(name)
        self._evict(in_use, keep=set(ready))
        for name in list(self.queued):                    # hard cap: oldest request first
            if not self._admit():
                break
            t_req = self.queued.pop(name)
            self.queue_waits.append(round((self.clock() - t_req) * 1000, 1))
            self.loading[name] = t_req                    # its wait_ms counts the queue too
            self._q.put(name)
        return ready

    def _evict(self, in_use, keep=()):
        while len(self.resident) > self.vram_langs:
            victim = next((n for n in self.resident if n not in keep and not in_use(n)), None)
            if victim is None:
                return                                    # everything resident is in use: soft cap
            self._drop(victim)

    def ensure(self, name, timeout: float = 300.0, in_use=lambda name: False):
        """Blocking load (server start / preload only, never from a running session)."""
        t_end = self.clock() + timeout
        while True:
            st = self.want(name)
            if st == "ready":
                return self.resident[name]
            if st.startswith("failed"):
                raise RuntimeError(f"talker language {name}: {st}")
            if self.clock() > t_end:
                raise TimeoutError(f"talker language {name} not loaded in {timeout} s")
            self.poll(in_use)
            time.sleep(0.01)

    def stats(self) -> dict:
        def pct(xs, p):
            xs = sorted(x for x in xs if x is not None)
            return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
        by = {}
        for tier in ("host", "disk"):
            ls = [x for x in self.loads if x.get("tier") == tier]
            by[tier] = {"n": len(ls), "build_ms_p50": pct([x["build_ms"] for x in ls], .5),
                        "total_ms_p50": pct([x["fetch_ms"] + x["build_ms"] for x in ls], .5),
                        "total_ms_max": max([x["fetch_ms"] + x["build_ms"] for x in ls], default=None)}
        return {"cap": "hard" if self.hard else "soft", "vram_langs": self.vram_langs, "queued": list(self.queued),
                "queue_wait_ms_max": max(self.queue_waits, default=None),
                "resident": list(self.resident), "host": len(self.host), "loading": list(self.loading),
                "loads": len(self.loads), "evictions": self.evictions, "host_evictions": self.host_evictions,
                "failed": dict(self.failed), "by_tier": by,
                "wait_ms_p50": pct([x.get("wait_ms") for x in self.loads], .5),
                "wait_ms_max": max([x.get("wait_ms") or 0 for x in self.loads], default=None)}

    def close(self):
        self._stop = True
        self._q.put(None)

    # ---------------------------------------------------------------- loader thread
    def _emit(self, ev):
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:  # noqa: BLE001
                pass

    def _run(self):
        while not self._stop:
            name = self._q.get()
            if name is None:
                return
            info = {"tier": "host"}
            try:
                t0 = self.clock()
                h = self.host.get(name)
                if h is None:
                    info["tier"] = "disk"
                    h = self.fetch(name)
                    if self.host_langs:
                        self.host[name] = h
                        while len(self.host) > self.host_langs:
                            self.host.popitem(last=False)
                            self.host_evictions += 1
                else:
                    self.host.move_to_end(name)
                t1 = self.clock()
                obj = self.build(name, h)
                t2 = self.clock()
                info.update(fetch_ms=round((t1 - t0) * 1000, 1), build_ms=round((t2 - t1) * 1000, 1))
                info.update(getattr(obj, "timing", None) or {})
                self._done.put((name, obj, info))
            except Exception as e:  # noqa: BLE001 - a broken package fails that language only
                info["error"] = f"{type(e).__name__}: {e}"
                self._done.put((name, None, info))
