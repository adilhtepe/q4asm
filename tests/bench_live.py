#!/usr/bin/env python3
"""Requests that arrive while others run, through the server, timed at the client.

tests/bench_requests.py sends one request after another.  This sends many: all waiting
at the start (burst), or arriving at random moments at a given rate (live), and reports
what a client of a busy server sees: the time to the first piece of the answer and the
gaps between the pieces, as medians and 99th percentiles, beside the tokens per second
of the whole run.  The way of measuring is that of mini-vllm's benchmarks
(https://github.com/kishorhange111/mini-vllm, MIT): a seeded workload, Poisson arrivals,
a rate given as a multiple of what the same machine completes when every request waits,
every request's timings kept in a file of rows, and tables made from that file alone.

    bench_live.py burst <port> [options]        every request waits at the start
    bench_live.py live <port> --load 0.75       arrivals at 0.75 of the bursts' requests/s
    bench_live.py live <port> --rate 0.05       arrivals at 0.05 requests/s
    bench_live.py report [--out <file>]         the tables, from the rows
    bench_live.py selftest                      this file against itself, no q4asm

    --n 16            requests of a run
    --seed 0          the workload and the arrivals; several seeds make a mean and its range
    --name <text>     what is measured (a build, an option of the server); part of a row's key
    --shared 0        sentences of a system prompt that every request begins with
    --out build/bench-live.jsonl
    --timeout 3600    seconds the client waits for the next bytes of an answer
    --again           run although the file has a good row with this key

A run whose row is in the file, with no failed request, is not run again, so an
interrupted series goes on where it stopped; the key of a row is the run, the name, the
seed, the number of requests, the shared sentences and the load (or the rate, where the
rate was given).  Of several rows with one key the last counts.  A run with a failed
request is written, is run again when asked for, and is left out of the table but for
its line in the column of failed runs.

Temperature 0.  Start the server anew for every run: a server that has seen the requests
of a seed keeps their beginnings (the table says how much of the prompts came from its
cache).  A piece is one server-sent event with text, reasoning or a tool call; it holds
several tokens where drafts were accepted, so the gaps are those a reader of the stream
sees and not the time of a token.  The 99th percentile of few values is nearly the
largest of them (of 16: 0.85 of the largest and 0.15 of the next): run several seeds,
whose requests the table pools.
"""
import http.client
import json
import math
import os
import random
import sys
import threading
import time

TOPICS = ["the sea in winter", "a night train", "bread and its crust", "the first snow of a year",
          "a market at noon", "an old bridge", "the sound of rain on a roof", "a lighthouse keeper",
          "tea and those who drink it", "a harbour at dawn", "the map of a small town", "a kite"]
# Student's t, two-sided 95%, by degrees of freedom 1 .. 30; 1.96 beyond.
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def workload(n, seed, shared=0):
    """n requests: half ask about a document of their own, half ask for a text (the same
    share for every seed; the seed gives their order, lengths and subjects)."""
    rng = random.Random(seed)
    kinds = [k % 2 for k in range(n)]
    rng.shuffle(kinds)
    system = " ".join("Rule %d: a crate of class %d goes to shelf %d." % (i, 2 * i + 3, 5 * i % 31)
                      for i in range(shared))
    out = []
    for kind in kinds:
        if kind:
            rows = rng.randint(8, 60)
            base = rng.randint(1, 900)
            doc = " ".join("Record %d: the depot at mile %d holds %d crates." % (i, base + 3 * i, (7 * i + base) % 23)
                           for i in range(rows))
            text = doc + "\n\nHow many crates does the depot of record %d hold? Answer with the number." % rng.randrange(rows)
            limit = 12
        else:
            text = "Write %d sentences about %s." % (rng.randint(2, 6), rng.choice(TOPICS))
            limit = rng.randint(40, 160)
        messages = ([{"role": "system", "content": system}] if shared else []) + [{"role": "user", "content": text}]
        out.append({"messages": messages, "temperature": 0, "max_tokens": limit,
                    "stream": True, "stream_options": {"include_usage": True}})
    return out


def poisson_arrivals(n, rate, seed):
    rng = random.Random(10000 + seed)
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def percentile(values, p):
    """Linear between the two nearest ranks; None for no values."""
    if not values:
        return None
    v = sorted(values)
    x = (len(v) - 1) * p / 100.0
    lo = int(math.floor(x))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (x - lo)


def mean_ci(values):
    """The mean and half the width of its 95% interval (0 for one value)."""
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))
    df = len(values) - 1
    return m, (T95[df - 1] if df <= len(T95) else 1.96) * sd / math.sqrt(len(values))


def event(line):
    """What one line of the stream is: (it carries a piece of the answer, its usage or None)."""
    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
        return False, None
    d = json.loads(line[6:])
    delta = (d["choices"][0].get("delta") or {}) if d.get("choices") else {}
    piece = bool(delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"))
    u = d.get("usage")
    if u:
        u = {"prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
             "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)}
    return piece, u


def one(port, req, start, arrival, timeout, res):
    """Sends one request at its moment and notes when each piece of the answer came.
    Whatever goes wrong is the request's error: its thread always leaves its seconds."""
    time.sleep(max(0.0, start + arrival - time.monotonic()))
    t0 = time.monotonic()
    res.update(arrival=round(t0 - start, 4), pieces=[], error=None)
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        c.request("POST", "/v1/chat/completions", json.dumps(req).encode(), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            res["error"] = "status %d" % r.status
            r.read()
        for line in r:
            piece, usage = event(line)
            if piece:
                res["pieces"].append(round(time.monotonic() - t0, 4))
            if usage:
                res.update(usage)
        c.close()
    except Exception as e:                      # a refused connection, a timeout, a line that is not the format
        res["error"] = "%s: %s" % (type(e).__name__, e)
    res["seconds"] = round(time.monotonic() - t0, 4)
    if res["error"] is None and "completion_tokens" not in res:
        res["error"] = "no usage in the stream"


def run(port, reqs, arrivals, timeout):
    start = time.monotonic() + 0.2
    results = [{} for _ in reqs]
    threads = [threading.Thread(target=one, args=(port, q, start, a, timeout, r))
               for q, a, r in zip(reqs, arrivals, results)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def summary(results):
    """The figures of a run from its requests."""
    good = [r for r in results if r["error"] is None]
    end = max(r["arrival"] + r["seconds"] for r in results)
    gen = sum(r["completion_tokens"] for r in good)
    return {"errors": len(results) - len(good), "seconds": round(end, 3),
            "gen_tokens": gen, "prompt_tokens": sum(r["prompt_tokens"] for r in good),
            "cached_tokens": sum(r["cached_tokens"] for r in good),
            "tok_per_s": gen / end, "req_per_s": len(good) / end,
            "latency_mean": sum(r["seconds"] for r in good) / max(1, len(good)),
            "ttft": [r["pieces"][0] for r in good if r["pieces"]],
            "gaps_ms": [round(1000 * (b - a), 1) for r in good for a, b in zip(r["pieces"], r["pieces"][1:])]}


def key(row):
    """What a run is.  With a load the rate follows from the bursts in the file and is not
    part of the key: the same run is the same run when more bursts have been added."""
    return (row["mode"], row["name"], row["seed"], row["n"], row["shared"], row["load"],
            None if row["load"] is not None else row["rate"])


def read_rows(path):
    """The rows of the file; a line that is not a row (a run that was cut off) is left out."""
    rows = []
    if os.path.exists(path):
        for line in open(path):
            try:
                row = json.loads(line)
                key(row)
                rows.append(row)
            except (ValueError, KeyError, TypeError):
                pass
    return rows


def latest(rows):
    """One row a key, the last written."""
    return list({key(r): r for r in rows}.values())


def done(rows, row):
    """The file has this run, and no request of it failed."""
    return any(key(r) == key(row) and not r["errors"] for r in latest(rows))


def capacity(rows, name, n, shared):
    """Requests a second the server completes when all of them wait: the mean of the bursts."""
    got = [r["req_per_s"] for r in latest(rows)
           if (r["mode"], r["name"], r["n"], r["shared"]) == ("burst", name, n, shared) and not r["errors"]]
    if not got:
        raise SystemExit("run 'burst' with the same --name, --n and --shared first: --load is a multiple of its requests/s")
    return sum(got) / len(got)


def fmt(x, digits=2):
    return "-" if x is None else "%.*f" % (digits, x)


def order(item):
    """Sorts the groups of the table: by run, name, requests, shared, load, rate; none first."""
    return tuple((1, x) if isinstance(x, str) else (0, -1.0 if x is None else float(x)) for x in item[0])


def report(rows):
    groups = {}
    for r in latest(rows):
        k = key(r)
        groups.setdefault(k[:2] + k[3:], []).append(r)                  # a key without its seed
    lines = ["| run | name | requests | shared | load | requests/s offered | runs | first piece p50 (s) | p99 (s) | gap p50 (ms) | p99 (ms) | tokens/s | mean latency (s) | prompt from the cache | failed runs |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (mode, name, n, shared, load, _), all_runs in sorted(groups.items(), key=order):
        g = [r for r in all_runs if not r["errors"]]
        failed = len(all_runs) - len(g)
        head = "| %s | %s | %d | %d | %s |" % (mode, name, n, shared, fmt(load) if load is not None else "-")
        if not g:
            lines.append(head + " - | 0 | - | - | - | - | - | - | - | %d |" % failed)
            continue
        ttft = [x for r in g for x in r["ttft"]]
        gaps = [x for r in g for x in r["gaps_ms"]]
        m, ci = mean_ci([r["tok_per_s"] for r in g])
        offered = [r["rate"] for r in g if r["rate"]]
        lines.append(head + " %s | %d | %s | %s | %s | %s | %s | %s | %s | %d |" % (
            fmt(sum(offered) / len(offered), 3) if offered else "-", len(g),
            fmt(percentile(ttft, 50)), fmt(percentile(ttft, 99)),
            fmt(percentile(gaps, 50), 0), fmt(percentile(gaps, 99), 0),
            fmt(m, 1) + (" ± " + fmt(ci, 1) if len(g) > 1 else ""),
            fmt(sum(r["latency_mean"] for r in g) / len(g)),
            "%.0f%%" % (100.0 * sum(r["cached_tokens"] for r in g) / max(1, sum(r["prompt_tokens"] for r in g))),
            failed))
    return "\n".join(lines)


def options(args):
    """The words after the command: (port or None, the options, --again)."""
    opt = {"--n": "16", "--seed": "0", "--name": "default", "--shared": "0", "--out": "build/bench-live.jsonl",
           "--timeout": "3600", "--load": None, "--rate": None}
    again = "--again" in args
    rest = [a for a in args if a != "--again"]
    port = None
    while rest:
        a = rest.pop(0)
        if a in opt:
            if not rest:
                raise SystemExit(a + " needs a value")
            opt[a] = rest.pop(0)
        elif port is None and a.isdigit():
            port = int(a)
        else:
            raise SystemExit("unknown argument " + a)
    return port, opt, again


def plan(mode, opt, rows):
    """The row of a run before it is run; ends the program on values that make no run."""
    try:
        n, seed, shared = int(opt["--n"]), int(opt["--seed"]), int(opt["--shared"])
        load = float(opt["--load"]) if opt["--load"] is not None else None
        rate = float(opt["--rate"]) if opt["--rate"] is not None else None
        timeout = float(opt["--timeout"])
    except ValueError as e:
        raise SystemExit("not a number: %s" % e)
    if n < 1 or shared < 0 or timeout <= 0:
        raise SystemExit("--n is 1 or more, --shared 0 or more, --timeout more than 0")
    if mode == "burst":
        if load is not None or rate is not None:
            raise SystemExit("burst takes no --load and no --rate: every request waits at the start")
    else:
        if (load is None) == (rate is None):
            raise SystemExit("live needs one of --load and --rate")
        if (load if load is not None else rate) <= 0:
            raise SystemExit("--load and --rate are more than 0")
        if load is not None:
            rate = load * capacity(rows, opt["--name"], n, shared)
    return {"mode": mode, "name": opt["--name"], "seed": seed, "n": n, "shared": shared, "load": load, "rate": rate}


def refused(f, *args):
    try:
        f(*args)
    except SystemExit:
        return True
    return False


def selftest():
    # arrivals: the same for a seed, others for another, exponential gaps at the rate
    a = poisson_arrivals(4000, 2.0, 3)
    assert a == poisson_arrivals(4000, 2.0, 3) and a[:9] != poisson_arrivals(9, 2.0, 4)
    gaps = [y - x for x, y in zip([0.0] + a, a)]
    mean = sum(gaps) / len(gaps)
    sd = math.sqrt(sum((g - mean) ** 2 for g in gaps) / len(gaps))
    assert min(gaps) > 0 and 0.47 < mean < 0.53 and 0.9 < sd / mean < 1.1, (mean, sd)
    assert 0.34 < sum(g > mean for g in gaps) / len(gaps) < 0.40                # e^-1 of them are longer than the mean
    # percentiles and the interval of a mean
    assert percentile([4, 1, 3, 2], 50) == 2.5 and percentile([1, 2, 3, 4, 5], 99) == 4.96
    assert percentile([7], 99) == 7 and percentile([], 50) is None
    m, ci = mean_ci([10.0, 12.0, 14.0])
    assert m == 12.0 and abs(ci - 4.303 * 2.0 / math.sqrt(3)) < 1e-9 and mean_ci([5.0]) == (5.0, 0.0)
    assert abs(mean_ci([float(x) for x in range(11)])[1] - 2.228) < 1e-9                    # 10 degrees of freedom
    assert abs(mean_ci([float(x % 2) for x in range(40)])[1] - 1.96 * math.sqrt(10.0 / 39) / math.sqrt(40)) < 1e-9
    assert len(T95) == 30 and all(x > y for x, y in zip(T95, T95[1:])) and T95[-1] > 1.96
    # the workload
    w = workload(40, 1, shared=3)
    assert w == workload(40, 1, shared=3) and w != workload(40, 2, shared=3)
    assert all(q["messages"][0]["role"] == "system" and q["temperature"] == 0 and q["stream"]
               and q["stream_options"] == {"include_usage": True} for q in w)
    assert w[0]["messages"][0]["content"].count("Rule ") == 3
    assert len({q["messages"][1]["content"] for q in w}) > 30 and workload(2, 1)[0]["messages"][0]["role"] == "user"
    for seed in range(6):       # the same share of the two kinds whatever the seed
        assert sum(q["max_tokens"] == 12 for q in workload(9, seed)) == 4
    # the lines of a stream
    assert event(b": comment\n") == (False, None) and event(b"data: [DONE]\n") == (False, None)
    assert event(b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n') == (False, None)
    assert event(b'data: {"choices":[{"delta":{"content":"a"}}]}\n') == (True, None)
    assert event(b'data: {"choices":[{"delta":{"reasoning_content":"a"}}]}\n') == (True, None)
    assert event(b'data: {"choices":[{"delta":{"tool_calls":[{"index":0}]}}]}\n') == (True, None)
    assert event(b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":5}}}\n') \
        == (False, {"prompt_tokens": 7, "completion_tokens": 2, "cached_tokens": 5})
    assert event(b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n')[1]["cached_tokens"] == 0
    # a request that cannot be sent leaves its error and its seconds
    res = {}
    one(1, {}, time.monotonic(), 0.0, 2.0, res)
    assert res["error"] and res["pieces"] == [] and res["seconds"] >= 0 and "completion_tokens" not in res
    # requests against a stand-in for the server: a good stream, a refusal, a line that is
    # not the format, a stream without usage; each at its moment
    import http.server

    class Stub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            case = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["max_tokens"]
            self.send_response(400 if case == 2 else 200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if case == 2:
                return
            say = lambda text: (self.wfile.write(b"data: " + text + b"\n\n"), self.wfile.flush())
            say(b'{"choices":[{"delta":{"role":"assistant"}}]}')
            say(b'{"choices":[{"delta":{"content":"a"}}]}')
            if case == 3:
                say(b"[1, 2]")
            time.sleep(0.08)
            say(b'{"choices":[{"delta":{"content":"b"}}]}')
            if case == 1:
                say(b'{"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":2}}')
            say(b"[DONE]")
    stub = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    stub.handle_error = lambda *args: None      # the client hangs up on the line it cannot read
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    try:
        got = run(stub.server_address[1], [{"max_tokens": c} for c in (1, 2, 3, 4)], [0.0, 0.1, 0.2, 0.3], 5.0)
    finally:
        stub.shutdown()
        stub.server_close()
    assert [abs(r["arrival"] - t) < 0.08 for r, t in zip(got, (0.0, 0.1, 0.2, 0.3))] == [True] * 4, got
    assert got[0]["error"] is None and len(got[0]["pieces"]) == 2 and 0.07 < got[0]["pieces"][1] - got[0]["pieces"][0] < 0.5
    assert (got[0]["prompt_tokens"], got[0]["completion_tokens"], got[0]["cached_tokens"]) == (9, 2, 0)
    assert got[1]["error"] == "status 400" and got[2]["error"].startswith("AttributeError") and len(got[2]["pieces"]) == 1
    assert got[3]["error"] == "no usage in the stream" and all("seconds" in r for r in got)
    live = summary(got)
    assert live["errors"] == 3 and live["gen_tokens"] == 2 and len(live["ttft"]) == 1 and len(live["gaps_ms"]) == 1
    # the figures of a run
    res = [{"arrival": 0.0, "seconds": 4.0, "pieces": [1.0, 1.5, 3.5], "error": None,
            "prompt_tokens": 100, "completion_tokens": 30, "cached_tokens": 16},
           {"arrival": 2.0, "seconds": 8.0, "pieces": [6.0, 7.0], "error": None,
            "prompt_tokens": 50, "completion_tokens": 10, "cached_tokens": 0},
           {"arrival": 3.0, "seconds": 1.0, "pieces": [], "error": "status 400"}]
    s = summary(res)
    assert s["errors"] == 1 and s["seconds"] == 10.0 and s["gen_tokens"] == 40 and s["tok_per_s"] == 4.0
    assert s["req_per_s"] == 0.2 and s["latency_mean"] == 6.0 and s["cached_tokens"] == 16 and s["prompt_tokens"] == 150
    assert s["ttft"] == [1.0, 6.0] and s["gaps_ms"] == [500.0, 2000.0, 1000.0]
    assert summary([res[2]])["tok_per_s"] == 0 and summary([res[2]])["errors"] == 1        # every request failed
    # keys, the rows that count, capacity
    ok = dict(s, errors=0)

    def row(mode, seed, load=None, rate=None, name="x", n=3, shared=0, **more):
        return dict(dict(ok, **more), mode=mode, name=name, seed=seed, n=n, shared=shared, load=load, rate=rate)
    rows = [row("burst", 0), row("burst", 1, tok_per_s=6.0, req_per_s=0.4),
            row("burst", 2, errors=1, req_per_s=9.0),                           # a run with a failed request
            row("burst", 0, name="y", req_per_s=7.0), row("burst", 0, n=4, req_per_s=7.0),
            row("burst", 0, shared=2, req_per_s=7.0), row("live", 0, load=0.5, rate=0.15, req_per_s=7.0)]
    assert len({key(r) for r in rows}) == 7 and abs(capacity(rows, "x", 3, 0) - 0.3) < 1e-12
    assert key(row("live", 0, load=0.5, rate=0.15)) == key(row("live", 0, load=0.5, rate=0.19))    # the rate follows the load
    assert key(row("live", 0, rate=0.15)) != key(row("live", 0, rate=0.19))
    assert key(row("live", 0, rate=0.19)) != key(row("live", 0, load=0.19, rate=0.19))
    assert done(rows, row("burst", 1)) and not done(rows, row("burst", 2)) and not done(rows, row("burst", 3))
    assert not done(rows, row("live", 0, load=0.75, rate=0.15)) and done(rows, row("live", 0, load=0.5, rate=0.9))
    again = rows + [row("burst", 1, tok_per_s=8.0, req_per_s=0.6)]             # the same run once more: the last counts
    assert len(latest(again)) == 7 and abs(capacity(again, "x", 3, 0) - 0.4) < 1e-12
    # the options
    assert options(["8198", "--n", "5", "--again"])[0] == 8198 and options(["--n", "5"])[1]["--n"] == "5"
    assert options(["--again"])[2] and not options(["8198"])[2]
    assert refused(options, ["--n"]) and refused(options, ["--bogus"]) and refused(options, ["8198", "8199"])
    base = options([])[1]
    assert plan("burst", base, []) == {"mode": "burst", "name": "default", "seed": 0, "n": 16, "shared": 0, "load": None, "rate": None}
    p = plan("live", dict(base, **{"--load": "0.5", "--name": "x", "--n": "3"}), rows)
    assert p["load"] == 0.5 and abs(p["rate"] - 0.15) < 1e-12 and plan("live", dict(base, **{"--rate": "2"}), [])["rate"] == 2.0
    for bad in ({"--n": "0"}, {"--load": "1"}, {"--rate": "1"}, {"--n": "x"}, {"--timeout": "0"}, {"--shared": "-1"}):
        assert refused(plan, "burst", dict(base, **bad), rows), bad
    for bad in ({}, {"--load": "0"}, {"--rate": "-1"}, {"--rate": "0"}, {"--load": "1", "--rate": "1"},
                {"--load": "1", "--name": "none"}):
        assert refused(plan, "live", dict(base, **bad), rows), bad
    # the table: seeds pooled, failed runs counted and left out, one line a kind of run
    text = report(again).split("\n")
    assert len(text) == 2 + 5, text
    assert text[2] == "| burst | x | 3 | 0 | - | - | 2 | 3.50 | 6.00 | 1000 | 2000 | 6.0 ± 25.4 | 6.00 | 11% | 1 |", text[2]
    assert text[3].startswith("| burst | x | 3 | 2 |") and text[4].startswith("| burst | x | 4 | 0 |"), text[3:5]
    assert text[5].startswith("| burst | y | 3 | 0 |")
    assert text[6] == "| live | x | 3 | 0 | 0.50 | 0.150 | 1 | 3.50 | 5.95 | 1000 | 1980 | 4.0 | 6.00 | 11% | 0 |", text[6]
    two_rates = report([row("live", 0, rate=0.1), row("live", 0, rate=0.2), row("live", 1, rate=0.2)]).split("\n")
    assert len(two_rates) == 4 and "| 0.100 | 1 |" in two_rates[2] and "| 0.200 | 2 |" in two_rates[3], two_rates
    assert report([row("burst", 2, errors=3)]).split("\n")[2] == "| burst | x | 3 | 0 | - | - | 0 | - | - | - | - | - | - | - | 1 |"
    assert report([]).count("\n") == 1
    # the file: a line that was cut off is left out
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "bench-live-selftest-%d.jsonl" % os.getpid())
    try:
        with open(path, "w") as f:
            f.write(json.dumps(rows[0]) + "\n\n" + json.dumps(rows[1])[:40] + "\n[1, 2]\n" + json.dumps(rows[1]) + "\n")
        assert read_rows(path) == rows[:2] and read_rows(path + ".none") == []
    finally:
        os.remove(path)
    print("bench_live selftest: passes")


def main():
    args = sys.argv[1:]
    if not args or args[0] not in ("burst", "live", "report", "selftest"):
        raise SystemExit(__doc__)
    mode = args[0]
    if mode == "selftest":
        return selftest()
    port, opt, again = options(args[1:])
    rows = read_rows(opt["--out"])
    if mode == "report":
        if port is not None:
            raise SystemExit("report takes no port")
        return print(report(rows))
    if port is None:
        raise SystemExit("which port?")
    row = plan(mode, opt, rows)
    if not again and done(rows, row):
        return print("in the file already (--again runs it anew): %s" % (key(row),))
    arrivals = poisson_arrivals(row["n"], row["rate"], row["seed"]) if mode == "live" else [0.0] * row["n"]
    results = run(port, workload(row["n"], row["seed"], row["shared"]), arrivals, float(opt["--timeout"]))
    row.update(summary(results), time=time.strftime("%Y-%m-%d %H:%M:%S"), requests=results)
    os.makedirs(os.path.dirname(opt["--out"]) or ".", exist_ok=True)
    with open(opt["--out"], "a") as f:
        f.write(json.dumps(row) + "\n")
    print(report([row]))
    if row["errors"]:
        print("%d of %d requests failed, the first: %s" % (row["errors"], row["n"], next(r["error"] for r in results if r["error"])))
        sys.exit(1)


if __name__ == "__main__":
    main()
