#!/usr/bin/env python3
"""Requests saved by the server (-L) sent again to a test server, for timings.

    replay.py prep   <port> [<directory> [<count> [<list>]]]  each chosen request with
                                                     max_tokens 1
    replay.py run    <port> [<directory> [<count> [<list>]]]  the same with temperature 0
                                                     and 200 new tokens
    replay.py sample <port> [<directory> [<count> [<list>]]]  with the sampling the request
                                                     asks for (the server's defaults when it
                                                     names none), 200 new tokens, once for
                                                     each of the seeds 1 to 4
    replay.py prompt <port> [<directory> [<count> [<list>]]]  a new message of 5,000
                                                     characters (from docs/architecture.md)
                                                     at the end of each conversation, one
                                                     new token: a long prompt in a long
                                                     context

Chosen are the ends of the conversations in the directory (requests that no later request
continues), the <count> shortest (default 3).  A server that still saves requests to the
directory changes that choice, and the state file then holds other conversations than the
ones asked for: name a <list> file, which "prep" writes (the names of the chosen requests)
and the other modes read in place of choosing.  Start a test server with -k <file>, run
"prep" once and end the server: the file then holds the state of the conversations, and
any build started with the same -k file answers the other modes from the cache, in a
minute.  Kill that server instead of ending it, so that the file stays as it is.  Prints
the token counts and the time of every request, and for "sample" a hash of the answer
(content, tool calls, reason of the end), which must be the same on every build; the
server prints its own figures.
"""
import glob
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request

mode, port = sys.argv[1], sys.argv[2]
where = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/.local/state/q4asm/requests")
count = int(sys.argv[4]) if len(sys.argv) > 4 else 3
files = sorted(glob.glob(where + "/*.ids"))
ids = [struct.unpack("<%dI" % (os.path.getsize(f) // 4), open(f, "rb").read()) for f in files]
ends = [i for i, p in enumerate(ids)
        if not any(len(q) > len(p) and q[:len(p) - 8] == p[:len(p) - 8] for q in ids[i + 1:])]
chosen = sorted(ends, key=lambda i: len(ids[i]))[:count]
listed = sys.argv[5] if len(sys.argv) > 5 else None
if listed and mode != "prep":
    names = open(listed).read().split()
    chosen = [files.index(os.path.join(where, name)) for name in names]
elif listed:
    with open(listed, "w") as f:
        f.write("".join(os.path.basename(files[i]) + "\n" for i in chosen))
text = ""
if mode == "prompt":
    here = os.path.dirname(os.path.abspath(__file__))
    text = open(os.path.join(here, "..", "docs", "architecture.md")).read()
for seed in ((1, 2, 3, 4) if mode == "sample" else (None,)):
    for n, i in enumerate(chosen):
        req = json.load(open(files[i][:-4] + ".json"))
        req.pop("max_completion_tokens", None)
        req.pop("stream_options", None)
        req["stream"] = False
        req["max_tokens"] = 1 if mode in ("prep", "prompt") else 200
        if mode == "sample":
            req["seed"] = seed
        else:
            for key in ("seed", "top_p", "top_k"):
                req.pop(key, None)
            req["temperature"] = 0
        if mode == "prompt":
            req["messages"].append({"role": "user", "content":
                                    "Read this and say OK.\n\n" + text[3000 * n:3000 * n + 5000]})
        t0 = time.time()
        r = urllib.request.urlopen(urllib.request.Request(
            "http://127.0.0.1:%s/v1/chat/completions" % port, json.dumps(req).encode(),
            {"Content-Type": "application/json"}), timeout=7200)
        doc = json.loads(r.read())
        u = doc["usage"]
        more = ""
        if mode == "sample":
            m = doc["choices"][0]["message"]
            core = [m.get("content"), m.get("reasoning_content"),
                    [(c.get("function", {}).get("name"), c.get("function", {}).get("arguments"))
                     for c in (m.get("tool_calls") or [])], doc["choices"][0].get("finish_reason")]
            more = ", seed %d, answer %s" % (
                seed, hashlib.sha1(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12])
        print("request %d: prompt %d tokens, %d from the cache, %d new%s, %.1f s" % (
            i, u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"],
            u["completion_tokens"], more, time.time() - t0), flush=True)
