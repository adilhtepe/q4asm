#!/usr/bin/env python3
"""T-CTX: a conversation longer than 98,304 tokens, the limit before D82.

    ctx_check.py <port> <q4asm> <split 1> <split 2> [server options ...]

Starts a server of its own (-k build/check-ctx.bin) and sends one request: the project's
documents, about 111,000 tokens, with a code word in the first lines and another behind
position 98,304, and the question for both.  The answer (temperature 0) must name both.
The server is then ended with SIGTERM, which writes the conversation to the file, and
started again without drafts (-s 0): the same request must take its prompt from the file
and give the same answer, token for token.  Last, a prompt beyond the limit of the build
must be refused with status 400 by a server that goes on answering.

Every case prints PASS or FAIL; the exit status is 1 when a case failed.  The first prompt
takes about 20 minutes on the server the engine was written for, so `make check` does not
run this test; `make check-ctx` does.
"""
import glob
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

port, exe, files, more = sys.argv[1], sys.argv[2], sys.argv[3:5], sys.argv[5:]
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..")
build = os.path.join(root, "build")
log = open(os.path.join(build, "check-ctx.log"), "wb")
kept = os.path.join(build, "check-ctx.bin")
OLD_LIMIT = 98304
CHARS = 356000          # about 111,000 tokens of these documents
WORD1, WORD2 = "ALBATROSS-7391", "HERON-2864"
failed = []


def case(name, ok, note=""):
    print(("PASS " if ok else "FAIL ") + name + (" : " + note if note else ""), flush=True)
    if not ok:
        failed.append(name)


def start(options):
    server = subprocess.Popen([exe] + list(options) + ["-k", kept] + more + ["serve", port] + files,
                              stdout=log, stderr=log)
    for _ in range(600):
        if server.poll() is not None:
            raise SystemExit("the server did not start, see build/check-ctx.log")
        try:
            urllib.request.urlopen("http://127.0.0.1:%s/health" % port, timeout=2).read()
            return server
        except OSError:
            time.sleep(1)
    server.kill()
    raise SystemExit("the server did not answer /health within ten minutes")


def stop(server):
    server.send_signal(signal.SIGTERM)      # it writes the conversations it keeps
    try:
        server.wait(600)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def ask(content, n, timeout=7200):
    req = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": n}
    r = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
                               json.dumps(req).encode(), {"Content-Type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e:
        return e.code, "", {}
    return 200, d["choices"][0]["message"]["content"], d["usage"]


def document():
    names = [os.path.join(root, "SPEC.md"), os.path.join(root, "README.md")]
    names += sorted(glob.glob(os.path.join(root, "docs", "*.md")))
    return "".join(open(n).read() for n in names)


text = document()
if len(text) < CHARS:
    raise SystemExit("the documents hold %d characters, the test wants %d" % (len(text), CHARS))
text = text[:CHARS]
cut = text.rfind("\n\n", 0, int(CHARS * 0.975))       # the second word: behind the old limit
body = ("Note 1: the first code word of this test is %s.\n\n" % WORD1 + text[:cut] +
        "\n\nNote 2: the second code word of this test is %s." % WORD2 + text[cut:])
question = ("Here are the notes of a project:\n\n" + body + "\n\nTwo notes in the text above each give a "
            "code word of this test. Write the two code words, then say in two sentences what the "
            "project is.")

for f in (kept, kept + ".tmp"):
    if os.path.exists(f):
        os.remove(f)
server = start([])
try:
    t0 = time.time()
    status, first, usage = ask(question, 120)
    took = time.time() - t0
    n = usage.get("prompt_tokens", 0)
    case("a prompt beyond the old limit is answered", status == 200 and n > OLD_LIMIT + 1000,
         "status %d, %d prompt tokens in %.0f s" % (status, n, took))
    case("the answer names the word of the first lines", WORD1 in first)
    case("and the word behind position %d" % OLD_LIMIT, WORD2 in first)
    case("the server is alive", server.poll() is None)
finally:
    stop(server)
case("the conversation was written", os.path.exists(kept) and os.path.getsize(kept) > n * 20000,
     "%d bytes" % (os.path.getsize(kept) if os.path.exists(kept) else 0))

server = start(["-s", "0"])
try:
    t0 = time.time()
    status, again, usage = ask(question, 120)
    took = time.time() - t0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    case("the prompt comes from the kept conversation", status == 200 and cached > OLD_LIMIT,
         "%d of %d tokens cached, %.0f s" % (cached, usage.get("prompt_tokens", 0), took))
    case("plain decoding gives the answer of the drafted run", again == first and len(first) > 0,
         "" if again == first else "%r against %r" % (again[:80], first[:80]))
    status, _, _ = ask("Here are notes:\n\n" + (document() * 2)[:520000] + "\n\nSummarize them.", 20)
    case("a prompt beyond the limit of the build is refused", status == 400, "status %d" % status)
    ok = False
    try:
        ok = b"ok" in urllib.request.urlopen("http://127.0.0.1:%s/health" % port, timeout=10).read()
    except OSError:
        pass
    case("and the server goes on answering", ok and server.poll() is None)
finally:
    stop(server)
for f in (kept, kept + ".tmp"):
    if os.path.exists(f):
        os.remove(f)
print("T-CTX: %d failed" % len(failed))
sys.exit(1 if failed else 0)
