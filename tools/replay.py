#!/usr/bin/env python3
"""Requests saved by the server (-L) sent again to a test server, for timings.

    replay.py prep <port> [<directory> [<count>]]   each chosen request with max_tokens 1
    replay.py run  <port> [<directory> [<count>]]   the same with temperature 0 and 200
                                                    new tokens

Chosen are the ends of the conversations in the directory (requests that no later request
continues), the <count> shortest (default 3).  Start a test server with -k <file>, run
"prep" once and end the server: the file then holds the state of the conversations, and
any build started with the same -k file answers "run" from the cache, in a minute.  Kill
that server instead of ending it, so that the file stays as it is.  Prints the token
counts and the time of every request; the server prints its own figures.
"""
import glob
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
for i in sorted(ends, key=lambda i: len(ids[i]))[:count]:
    req = json.load(open(files[i][:-4] + ".json"))
    for key in ("seed", "top_p", "top_k", "max_completion_tokens"):
        req.pop(key, None)
    req["temperature"] = 0
    req["stream"] = False
    req["max_tokens"] = 1 if mode == "prep" else 200
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:%s/v1/chat/completions" % port, json.dumps(req).encode(),
        {"Content-Type": "application/json"}), timeout=7200)
    u = json.loads(r.read())["usage"]
    print("request %d: prompt %d tokens, %d from the cache, %d new, %.1f s" % (
        i, u["prompt_tokens"], u["prompt_tokens_details"]["cached_tokens"],
        u["completion_tokens"], time.time() - t0), flush=True)
