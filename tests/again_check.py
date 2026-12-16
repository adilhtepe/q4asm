#!/usr/bin/env python3
"""T-AGAIN: a request asked again is answered as the first time, with every draft option.

    again_check.py <port> <q4asm> <split 1> <split 2> -M <draft head> [-F <draft ids>]

The second time the answer is in what the server generated before (the corpus), and the
rounds copy from there; `gen` cannot reach that, so T-SPEC does not cover it.  For each of
-s 0, -s 3, -s auto and -s gain a server of its own gets every request twice at temperature
0: the two answers must be the same, they must be those of -s 0, and with the draft options
the second time at least half of the tokens must have been accepted drafts (the copy was
used).  About a minute a server.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

port, exe, files, head = sys.argv[1], sys.argv[2], sys.argv[3:5], sys.argv[5:]
if "-M" not in head:
    print("T-AGAIN: skipped, no draft head (make check MTP=<file>)")
    sys.exit(0)
here = os.path.dirname(os.path.abspath(__file__))
logname = os.path.join(here, "..", "build", "check-again.log")
N = 120
PROMPTS = [
    "Write a Python function that returns the n-th prime number, with a short docstring.",
    "Bir limon ağacının bir yılını dört mevsime bölerek kısaca anlat.",
]


def ask(text):
    body = json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": N, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"]


def accepted(n):
    """The count of accepted drafts after the n-th request.  The server writes that line
    when it has sent the answer, so it may not be there yet when the answer has come."""
    for _ in range(100):
        with open(logname) as f:
            counts = re.findall(r"drafts accepted so far: (\d+) of", f.read())
        if len(counts) >= n:
            return int(counts[n - 1])
        time.sleep(0.1)
    raise SystemExit("no line of request %d in build/check-again.log" % n)


def run(option):
    log = open(logname, "wb")
    server = subprocess.Popen([exe, "-s", option] + head + ["serve", port] + files, stdout=log, stderr=log)
    try:
        for _ in range(120):
            if server.poll() is not None:
                raise SystemExit("the server did not start, see build/check-again.log")
            try:
                urllib.request.urlopen("http://127.0.0.1:%s/health" % port, timeout=2).read()
                break
            except OSError:
                time.sleep(1)
        else:
            raise SystemExit("the server did not answer /health within two minutes")
        out = []
        for k, text in enumerate(PROMPTS):
            first = ask(text)
            before = accepted(2 * k + 1)
            second = ask(text)
            out.append((first, second, accepted(2 * k + 2) - before))
        return out
    finally:
        server.terminate()
        server.wait()
        log.close()


failed = 0
plain = run("0")
for option in ("0", "3", "auto", "gain"):
    got = plain if option == "0" else run(option)
    for text, ref, (first, second, drafts) in zip(PROMPTS, plain, got):
        ok = first == second == ref[0] and len(first) > 0 and (option == "0" or drafts >= N // 2)
        print(("PASS " if ok else "FAIL ") + "-s %s, asked again, %r: the same answer%s, %d drafts accepted the second time"
              % (option, text[:28], "" if first == second == ref[0] else " NOT", drafts), flush=True)
        failed += not ok
print("T-AGAIN: %d failed" % failed)
sys.exit(1 if failed else 0)
