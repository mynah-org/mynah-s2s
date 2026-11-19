#!/usr/bin/env python3
"""Two concurrent QwenOwn JSON-lines requests: verifies continuous batching + rid routing."""
from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path


def main():
    q = Path(sys.argv[1])
    py = sys.argv[2] if len(sys.argv) > 2 else sys.executable
    p = subprocess.Popen([py, "-m", "frankenstein2.llm.qwen_own.server", "--model", str(q),
                          "--mode", "int8", "--slots", "4"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    ready = None
    for line in p.stdout:
        d = json.loads(line); print("OUT", d)
        if d.get("ev") == "ready": ready = d; break
    assert ready and ready.get("batching")
    for i in range(2):
        p.stdin.write(json.dumps({"op": "gen", "ss": f"s{i}", "rid": i,
                                  "messages": [{"role": "user", "content": f"Habari? Jibu kwa Kiswahili. {i}"}],
                                  "max_new": 8}) + "\n")
    p.stdin.flush()
    ends = []; t0 = time.time()
    while len(ends) < 2 and time.time() - t0 < 60:
        line = p.stdout.readline()
        if not line: break
        d = json.loads(line); print("OUT", d)
        if d.get("ev") == "end": ends.append(d)
    p.stdin.write('{"op":"quit"}\n'); p.stdin.flush(); p.wait(timeout=30)
    assert len(ends) == 2, ends
    assert {x["ss"] for x in ends} == {"s0", "s1"}
    print("BATCH_OK", ends)


if __name__ == "__main__": main()
