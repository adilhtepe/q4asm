"""Run against an isolated, freshly started chat server: python3 tests/prefix_latency.py PORT OUT_PREFIX.
Compare generated UTF-8 files with a reference run using the same model, LoRA and draft options.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

tasks = [
    "Implement iterative merge sort in Python with type hints and tests.",
    "Write Python code for a binary search tree with insert, search, traversal, and tests.",
    "Implement a Python LRU cache using a dictionary and doubly linked list, with tests.",
]
system = "You are a Python engineer. Output only code.\n" + "# Prefer readable, simple code and clear names.\n" * 65
for i, task in enumerate(tasks):
    payload = dict(model="qwen4-35b-a3b", messages=[
        dict(role="system", content=system), dict(role="user", content=task)],
        stream=True, stream_options=dict(include_usage=True), temperature=0,
        max_tokens=256, reasoning_effort="none")
    req = urllib.request.Request("http://127.0.0.1:" + sys.argv[1] + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    first, output, usage = None, "", {}
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=500) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                part = choice["delta"].get("content") or ""
                if part and first is None:
                    first = time.monotonic() - start
                output += part
    elapsed = time.monotonic() - start
    if not output or not usage:
        raise RuntimeError("missing streamed text or usage")
    Path(sys.argv[2] + str(i) + ".txt").write_text(output, encoding="utf-8")
    print(i, round(first, 3), round(elapsed, 3), hashlib.sha256(output.encode()).hexdigest()[:12], usage, flush=True)
    if i and usage["prompt_tokens_details"]["cached_tokens"] < 740:
        raise RuntimeError("shared system prefix was recomputed")
