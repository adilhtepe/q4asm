#!/usr/bin/env python3
"""How many prompt tokens a server would have read with another rule or another number of
kept conversations (src/zpark.s, option -c), from the token ids that it saved with -L.

Reads <directory>/*.ids (one file of u32 a request, its name the time in milliseconds) in
the order of their names and plays the requests through a model of park_switch: a prompt
goes on from the current or a kept conversation where they part, and the conversation that
is left is kept.  Prints numbers of tokens only, never ids or text.

What the model leaves out: the answers (a conversation is taken to end where its prompt
ends), requests that ran at the same time, restarts, and which checkpoints a conversation
has: they are taken to lie every sixteenth of its length, 256 tokens apart at least.  So
compare the rules with each other, not a number with what a server has read.

The rules:
  before   the engine before -c: the oldest gives way, also when a kept one comes back
  oldest   the oldest gives way; a kept one that comes back changes places with the current
  short    the engine: the oldest below --limit tokens gives way first, then the oldest
  drop     as short, but a current one below --limit is not kept when that would cost a
           longer one its place (not in the engine)
"""
import argparse
import os
import sys

import numpy as np

PARK_MIN = 256                      # gen.s: a conversation that would lose fewer tokens is not kept
CK_STEP = 256


def common(a, b):
    """length of the common beginning; most differ early"""
    n, at = min(len(a), len(b)), 0
    for stop in (64, 4096, n):
        stop = min(stop, n)
        differ = np.nonzero(a[at:stop] != b[at:stop])[0]
        if len(differ):
            return at + int(differ[0])
        at = stop
    return n


def reused(shared, kept, prompt):
    """tokens a prompt need not read that shares so many with a conversation of kept tokens"""
    if shared < kept:
        step = max(CK_STEP, kept // 16)
        shared = shared // step * step
    return min(shared, prompt - 1)


def play(requests, rule, places, limit):
    kept, current, read = [], requests[0][:0], 0        # kept: the oldest first

    def keep(sequence, coming):
        if len(kept) + (coming and rule == "before") >= places:
            short = [i for i, k in enumerate(kept) if len(k) < limit] if rule in ("short", "drop") else []
            if rule == "drop" and not short and len(sequence) < limit:
                return
            if kept:
                kept.pop(short[0] if short else 0)
        kept.append(sequence)

    for prompt in requests:
        while True:
            here, best = common(current, prompt), None
            most = here
            for i, k in enumerate(kept):
                shared = common(k, prompt)
                if shared > most and (shared >= 1024 or reused(shared, len(k), len(prompt))):
                    most, best = shared, i
            back = kept.pop(best) if best is not None else None
            if len(current) - here >= PARK_MIN:
                keep(current, back is not None)
            if back is None:
                break
            current = back                              # and once more, as chat.s does: the part
        read += len(prompt) - reused(here, len(current), len(prompt))   # behind is kept too
        current = prompt
    return read


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("directory", help="the directory of -L")
    p.add_argument("--places", default="4,8,16", help="numbers of kept conversations (default %(default)s)")
    p.add_argument("--rules", default="before,oldest,short,drop", help="(default %(default)s)")
    p.add_argument("--limit", type=int, default=4096, help="tokens below which one is short (default %(default)s)")
    p.add_argument("--last", type=int, default=0, help="the newest so many requests only")
    a = p.parse_args()
    names = sorted((f for f in os.listdir(a.directory) if f.endswith(".ids")), key=lambda f: (len(f), f))
    requests = [np.fromfile(os.path.join(a.directory, f), "<u4") for f in names[-a.last:]]
    requests = [r for r in requests if len(r)]
    if not requests:
        sys.exit("no request with ids there")
    rules, places = a.rules.split(","), [int(n) for n in a.places.split(",")]
    if min(places) < 1 or set(rules) - {"before", "oldest", "short", "drop"}:
        p.error("places from 1; rules: before, oldest, short, drop")
    print(f"{len(requests)} requests, {sum(map(len, requests))} tokens; tokens read with so many places:")
    print(f"{'rule':8}" + "".join(f"{n:>12}" for n in places))
    for rule in rules:
        print(f"{rule:8}" + "".join(f"{play(requests, rule, n, a.limit):12}" for n in places), flush=True)


if __name__ == "__main__":
    main()
