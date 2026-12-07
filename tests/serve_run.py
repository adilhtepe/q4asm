#!/usr/bin/env python3
"""Starts a q4asm server of its own, runs T-SRV (serve_check.py --hostile) against it and
stops it.

    serve_run.py <port> <q4asm> <split 1> <split 2>
"""
import os
import subprocess
import sys
import time
import urllib.request

port, exe, files = sys.argv[1], sys.argv[2], sys.argv[3:5]
here = os.path.dirname(os.path.abspath(__file__))
log = open(os.path.join(here, "..", "build", "check-srv.log"), "wb")
server = subprocess.Popen([exe, "serve", port] + files, stdout=log, stderr=log)
try:
    for _ in range(120):
        if server.poll() is not None:
            raise SystemExit("the server did not start, see build/check-srv.log")
        try:
            urllib.request.urlopen("http://127.0.0.1:%s/health" % port, timeout=2).read()
            break
        except OSError:
            time.sleep(1)
    else:
        raise SystemExit("the server did not answer /health within two minutes")
    status = subprocess.call([sys.executable, os.path.join(here, "serve_check.py"), port, "--hostile"])
    if server.poll() is not None:
        print("FAIL the server ended during the test (status %s)" % server.returncode)
        status = 1
finally:
    if server.poll() is None:
        server.terminate()
        server.wait()
sys.exit(status)
