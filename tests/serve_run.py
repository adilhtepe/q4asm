#!/usr/bin/env python3
"""Starts a q4asm server of its own, runs T-SRV (serve_check.py --hostile) against it, then
kills it once it has been idle long enough to have written its conversations (-K), starts it
again and checks that a conversation came back from the file of kept conversations (-k);
then the same with SIGTERM, which makes the server write the file itself.

    serve_run.py <port> <q4asm> <split 1> <split 2>
"""
import os
import subprocess
import sys
import time
import urllib.request

port, exe, files = sys.argv[1], sys.argv[2], sys.argv[3:5]
here = os.path.dirname(os.path.abspath(__file__))
build = os.path.join(here, "..", "build")
log = open(os.path.join(build, "check-srv.log"), "wb")
kept = os.path.join(build, "check-kept.bin")
note = os.path.join(build, "check-kept.json")
check = [sys.executable, os.path.join(here, "serve_check.py"), port]


def start():
    server = subprocess.Popen([exe, "-k", kept, "-K", "5", "serve", port] + files, stdout=log, stderr=log)
    for _ in range(120):
        if server.poll() is not None:
            raise SystemExit("the server did not start, see build/check-srv.log")
        try:
            urllib.request.urlopen("http://127.0.0.1:%s/health" % port, timeout=2).read()
            return server
        except OSError:
            time.sleep(1)
    server.kill()
    raise SystemExit("the server did not answer /health within two minutes")


for f in (kept, kept + ".tmp", note):
    if os.path.exists(f):
        os.remove(f)
server = start()
try:
    status = subprocess.call(check + ["--hostile"])
    if server.poll() is not None:
        print("FAIL the server ended during the test (status %s)" % server.returncode)
        status = 1
    else:
        status |= subprocess.call(check + ["--keep-before", note])
        t0 = time.time()                    # idle for five seconds: the file is written
        ok = False
        for _ in range(120):
            if os.path.exists(kept) and os.path.getmtime(kept) > t0 and not os.path.exists(kept + ".tmp"):
                ok = True
                break
            time.sleep(1)
        print(("PASS " if ok else "FAIL ") + "an idle server writes the file : %s bytes"
              % (os.path.getsize(kept) if ok else "no"), flush=True)
        server.kill()                       # SIGKILL: nothing is written now
        server.wait()
        if not ok:
            status = 1
        else:
            server = start()
            status |= subprocess.call(check + ["--keep-after", note])
        server.terminate()                  # SIGTERM: the server writes its conversations and ends
        try:
            code = server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            code = None
        ok = code == 0 and os.path.exists(kept)
        print(("PASS " if ok else "FAIL ") + "SIGTERM ends the server and leaves the file : status %s, %s bytes"
              % (code, os.path.getsize(kept) if os.path.exists(kept) else "no"), flush=True)
        if not ok:
            status = 1
        else:
            server = start()
            status |= subprocess.call(check + ["--keep-after", note])
finally:
    if server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
    for f in (kept, kept + ".tmp"):
        if os.path.exists(f):
            os.remove(f)
sys.exit(status)
