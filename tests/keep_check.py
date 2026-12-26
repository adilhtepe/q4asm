#!/usr/bin/env python3
"""T-KEEP: the kept conversations and their file, against a model of the rules in Python.

The check links the objects of the engine with tests/keep_driver.s, which stands in for the
model (a state and caches of one number each) and drives the engine's own park_switch,
gen_park, keep_write and keep_read (src/gen.s, src/zpark.s) with conversations written here.
No model needed. It asks:

- which conversation gives way: named cases with the expected result written out, and
  random orders of requests with 1, 2, 4 (no -c) and 16 places, after each of which the
  places and the current conversation (ids, prompt end, state, caches, logits, checkpoints
  and their ages) must be those of the model below;
- the file: its bytes are those that the description of the format in src/gen.s gives; files
  with fewer and with more conversations than places, with and without the n-gram tokens at
  the end; damaged ones (cut at every border of a part and at random places, a wrong header,
  lengths and counts that no file has) leave no conversation and do not stop the program;
- that the end of the server leaves a current file alone, that -q changes the id of the
  weights, and that state_save and state_restore copy every byte.

usage: keep_check.py <directory of the objects>
"""
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

N_CK, STATE, N_PARK, PARK_MIN, KEEP_SHORT, MAX_CTX = 16, 4096, 16, 256, 4096, 131072
NONE = 2 ** 64 - 1
STAND_INS = ("state_save", "state_restore", "ctx_save", "ctx_load", "model_reset")
failures = cases = 0


def case(name, ok, detail=""):
    global failures, cases
    cases += 1
    if not ok:
        failures += 1
        print(f"T-KEEP: {name}: {detail}")


def build(objects, tmp):
    def sh(*command):
        subprocess.run([str(c) for c in command], check=True)
    sh("as", "--64", "-I", "src", "-o", tmp / "driver.o", "tests/keep_driver.s")
    sh("objcopy", *(f"--redefine-sym={n}=kt_{n}" for n in STAND_INS),
       *(f"--globalize-symbol={n}" for n in ("ck_pos", "ck_age", "ck_mem")), objects / "gen.o", tmp / "gen.o")
    sh("objcopy", *(f"--globalize-symbol={n}" for n in ("sets", "st_r", "mtp_h", "prev1", "prev2")),
       objects / "model.o", tmp / "model.o")
    sh("objcopy", "--redefine-sym", "expf=keep_test", objects / "main.o", tmp / "main.o")
    own = ("gen.o", "model.o", "main.o")
    rest = [o for o in sorted(objects.glob("*.o")) if o.name not in own]
    sh("ld", "-static", "-e", "env_start", "-o", tmp / "keep", *(tmp / n for n in own), *rest, tmp / "driver.o")
    return tmp / "keep"


class Conversation:
    count = 0

    def __init__(self, ids, rng, end=None):
        Conversation.count += 1
        self.tag = Conversation.count
        self.ids = np.asarray(ids, dtype="<u4")
        self.n = len(self.ids)
        self.end = rng.choice([0, self.n, max(1, self.n - 7)]) if end is None else end
        used = rng.sample(range(N_CK), rng.randrange(N_CK + 1))
        self.ck = [rng.randrange(1, self.n + 1) if i in used else NONE for i in range(N_CK)]
        self.age = [rng.randrange(1, 1000) | rng.choice([0, 1 << 61, 1 << 62]) for _ in range(N_CK)]
        self.kept = 0

    def order(self):
        return struct.pack("<36Q", 1, self.n, self.tag, self.end, *self.ck, *self.age) + pad(self.ids)

    def stored(self):
        """as it lies in the file"""
        caches = bytearray(11 * (2048 * self.n + (self.n + 3) // 4 * 512))
        caches[:8] = caches[-8:] = struct.pack("<Q", self.tag + 1000000)
        return b"".join([struct.pack("<Q", self.n), pad(self.ids), struct.pack("<32Q", *self.ck, *self.age),
                         struct.pack("<Q", self.tag) * (STATE // 8),
                         *(struct.pack("<Q", self.tag + i + 2000000) * (STATE // 8)
                           for i in range(N_CK) if self.ck[i] != NONE), caches])


def pad(ids):
    return ids.tobytes() + bytes(4 * (len(ids) & 1))


def common(a, b):
    n = min(len(a), len(b))
    differ = np.nonzero(a[:n] != b[:n])[0]
    return int(differ[0]) if len(differ) else n


class Places:
    """The rules, written again: what src/zpark.s and park_switch have to do."""

    def __init__(self, places):
        self.places, self.kept, self.current = places, [], None      # kept: the oldest first
        self.back, self.resumed = 0, 0

    def keep(self):
        c = self.current
        if len(self.kept) == self.places:
            short = [k for k in self.kept if k.n < KEEP_SHORT]
            self.kept.remove((short or self.kept)[0])
        self.kept.append(c)

    def shared(self, prompt):
        return common(self.current.ids, prompt) if self.current else 0

    def switch(self, prompt):
        here, best, most = self.shared(prompt), None, 0
        for k in self.kept:
            l = common(k.ids, prompt)
            if l > most and (l >= 1024 or l in (k.n, k.end) or any(p < len(prompt) and p <= l for p in k.ck)):
                best, most = k, l
        if most <= here:
            best = None
        # (of two that share the same number of tokens the engine takes the first place, so
        # the random orders below give no two conversations the same prefix with a prompt)
        if best:
            self.kept.remove(best)
        if self.current and self.current.n - here >= PARK_MIN:
            self.keep()
        self.back, self.resumed = int(best is not None), best.n if best else 0
        if best:
            self.current = best

    def park(self):
        if self.current and self.current.n >= PARK_MIN:
            self.keep()
        self.current = None


def switch_order(places, prompt):
    prompt = np.asarray(prompt, dtype="<u4")
    return struct.pack("<3Q", 2, len(prompt), places.shared(prompt)) + pad(prompt)


def run(binary, options, orders):
    return subprocess.run([binary, "-t", "2", *map(str, options), "test-exp"], input=b"".join(orders),
                          capture_output=True, timeout=100)


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def words(self, n):
        self.at += 8 * n
        if self.at > len(self.data):
            raise ValueError("the driver wrote too little")
        return struct.unpack_from(f"<{n}Q", self.data, self.at - 8 * n)

    def dump(self):
        d = {"places": self.words(1)[0]}
        m = N_PARK + 1
        n, age, end, first, logits = (self.words(m) for _ in range(5))
        kept = sorted((age[i], i) for i in range(N_PARK) if n[i])
        d["kept"] = [(n[i], first[i] & 0xffffffff, end[i], logits[i] if end[i] else 0) for _, i in kept]
        d["beyond"] = [i for _, i in kept if i >= d["places"]]
        d["n"], d["end"], d["resumed"], d["state"], d["ctx"], d["logits"], d["back"], d["ok"] = self.words(8)
        d["ck"], d["age"], d["states"] = (list(self.words(N_CK)) for _ in range(3))
        d["ids"] = np.frombuffer(self.data, "<u4", d["n"], self.at)
        self.at += (d["n"] + 1) // 2 * 8
        return d


def kept_of(conversations):
    return [(k.n, int(k.ids[0]), k.end, k.tag if k.end else 0) for k in conversations]


def compare(name, d, places, ends=True):
    """The places and the current sequence against the model; ends: the prompt ends too
    (a file does not have them)."""
    want, got = kept_of(places.kept), d["kept"]
    if not ends:
        want, got = [w[:2] + (0, 0) for w in want], got
    case(name, got == want and not d["beyond"], f"kept are {got}, expected {want}")
    c = places.current
    if c is None:
        case(name, (d["n"], d["end"], d["state"]) == (0, 0, 0) and set(d["ck"]) == {NONE}, "the current sequence is not empty")
        return
    right = (d["n"] == c.n and np.array_equal(d["ids"], c.ids) and d["state"] == c.tag and d["ctx"] == c.tag + 1000000
             and d["end"] == (c.end if ends else 0) and (not d["end"] or d["logits"] == c.tag)
             and d["ck"] == c.ck and d["age"] == c.age
             and all(d["states"][i] == c.tag + i + 2000000 for i in range(N_CK) if c.ck[i] != NONE))
    case(name, right, f"the current sequence has {d['n']} tokens, prompt end {d['end']}, state {d['state']}; "
                      f"expected {c.n}, {c.end}, {c.tag}, or its ids or checkpoints differ")


def named(binary, rng):
    """Sequences of new conversations of the given lengths, each a request; "=k": the k-th
    comes back.  The lengths that are kept afterwards, the oldest first; the last request is
    the current conversation and not among them."""
    long, short = [5000 + i for i in range(40)], [300 + i for i in range(40)]
    table = [
        ("a free place", None, [5000, 300, 6000], [5000, 300]),
        ("the oldest short one before an older long one", None, [5000, 300, 5001, 301, 5002, 5003], [5000, 5001, 301, 5002]),
        ("a short one that is the newest", None, [5000, 5001, 5002, 300, 5003, 5004], [5000, 5001, 5002, 5003]),
        ("no short one: the oldest", None, [5000, 5001, 5002, 5003, 5004, 5005], [5001, 5002, 5003, 5004]),
        ("only short ones: the oldest", None, [300, 301, 302, 303, 304, 305], [301, 302, 303, 304]),
        ("4,095 tokens are short, 4,096 are not", None, [4096, 4095, 4097, 4098, 4099, 4100], [4096, 4097, 4098, 4099]),
        ("fewer than 256 tokens are not kept", None, [255, 256, 300], [256]),
        ("one place", 1, [5000, 300, 5001, 5002], [5001]),
        ("one place, coming back", 1, [5000, 5001, "=0", "=1", "=0"], [5001]),
        ("all places taken, one comes back: nobody gives way", None,
         [5000, 300, 5001, 5002, 5003, "=0"], [300, 5001, 5002, 5003]),
        ("16 places, a short one", 16, long[:15] + short[:3], long[:15] + short[1:2]),
        ("16 places, the oldest", 16, long[:18], long[1:17]),
    ]
    for name, count, requests, expected in table:
        orders, seen = [], []
        for r in requests:
            c = seen[int(r[1:])] if isinstance(r, str) else Conversation([100000 + len(seen)] * r, rng)
            if not isinstance(r, str):
                seen.append(c)
            orders.append(struct.pack("<3Q", 2, c.n, 0) + pad(c.ids))
            if not isinstance(r, str):
                orders.append(c.order())
        done = run(binary, [] if count is None else ["-c", count], orders + [struct.pack("<Q", 6)])
        if done.returncode:
            case(name, False, f"status {done.returncode}")
            continue
        d = Reader(done.stderr).dump()
        case(name, [k[0] for k in d["kept"]] == expected and d["places"] == (count or 4),
             f"kept are {[k[0] for k in d['kept']]}, expected {expected}")


def orders_at_random(binary, rng, count, steps):
    """Requests as a server gets them: new conversations, the next turn of an earlier one,
    a prompt that leaves an earlier one in its middle, the end of one on the second fiber."""
    places, all_, orders, models = Places(count or 4), [], [], []
    for step in range(steps):
        kind = rng.random()
        if kind < 0.12:
            places.park()
            orders.append(struct.pack("<Q", 3))
        else:
            if kind < 0.45 or not all_:
                n = rng.choice([rng.randrange(1, 256), 255, 256, rng.randrange(256, 4096), 4095, 4096,
                                rng.randrange(4097, 9000), rng.randrange(4097, 9000)])
                prompt = np.array([200000 + step] + [rng.randrange(1000) for _ in range(n - 1)], "<u4")
            else:
                old = rng.choice(all_[-3 * places.places - 4:])
                stay = old.n if kind < 0.8 else rng.randrange(1, old.n + 1)
                prompt = np.concatenate([old.ids[:stay], np.full(rng.randrange(1, 300), 300000 + step, "<u4")])[:12000]
            orders.append(switch_order(places, prompt))
            lengths = [common(k.ids, prompt) for k in places.kept]
            if lengths and lengths.count(max(lengths)) > 1 and max(lengths) > 0:
                orders.pop()                    # two kept ones share the same: not decided here
                continue
            places.switch(prompt)
            orders.append(struct.pack("<Q", 6))
            models.append((list(places.kept), places.current, places.back, places.resumed))
            places.current = Conversation(prompt, rng)      # as after the reading and the answer
            all_.append(places.current)
            orders.append(places.current.order())
        orders.append(struct.pack("<Q", 6))
        models.append((list(places.kept), places.current, None, None))
    name = f"{count or 'no -c: 4'} places, {steps} requests at random"
    done = run(binary, [] if count is None else ["-c", count], orders)
    if done.returncode:
        case(name, False, f"status {done.returncode}")
        return 0
    reader, back = Reader(done.stderr), 0
    for i, (kept, current, came, resumed) in enumerate(models):
        model = Places(count or 4)
        model.kept, model.current = kept, current
        d = reader.dump()
        before = failures
        if came is not None:
            case(name, (d["back"], d["resumed"]) == (came, resumed), f"record {i}: park_switch says {d['back']}, "
                 f"{d['resumed']} tokens; expected {came}, {resumed}")
            back += came
        compare(f"{name}, record {i}", d, model)
        if failures > before:
            break                               # what follows is wrong as well
    return back


def head(count, gguf=0):
    return struct.pack("<8s7Q", b"q4kept01", 1, 98304, N_CK, STATE, 11 * (2 * 98304 * 1024 + 98304 // 4 * 512), gguf, count)


TRAILER = struct.pack("<8s2Q", b"q4ng0001", 0, 2166136261)
REFUSED = b"does not fit this model or build and is not used"


def files(binary, rng, tmp):
    path = tmp / "kept.bin"
    many = [Conversation([1000 + i] * rng.choice([256, 257, 299, 300]), rng) for i in range(N_PARK + 2)]
    read, dump = struct.pack("<Q", 5), struct.pack("<Q", 6)

    def reads(name, data, count, expected, says):
        path.write_bytes(data)
        done = run(binary, ["-k", path] + ([] if count is None else ["-c", count]), [read, dump])
        if done.returncode:
            case(name, False, f"status {done.returncode}")
            return
        got = [k[:2] for k in Reader(done.stderr).dump()["kept"]]
        want = [k[:2] for k in kept_of(expected)]
        case(name, got == want and says in done.stdout, f"kept are {got}, expected {want}; it says {done.stdout!r}")

    # What it writes: the kept ones, the oldest first, then the current one.
    for count, n in ((None, 5), (None, 3), (1, 2), (16, 17)):
        orders = []
        for c in many[:n]:
            orders += [struct.pack("<3Q", 2, c.n, 0) + pad(c.ids), c.order()]
        path.unlink(missing_ok=True)
        done = run(binary, ["-k", path] + ([] if count is None else ["-c", count]), orders + [struct.pack("<Q", 4)])
        want = head(n) + b"".join(c.stored() for c in many[:n]) + TRAILER
        got = path.read_bytes() if path.exists() else b""
        case(f"the file of {n} conversations, -c {count}", done.returncode == 0 and got == want
             and b"q4asm: kept %d conversations" % n in done.stdout,
             f"status {done.returncode}, {len(got)} bytes, expected {len(want)}; it says {done.stdout!r}")
        case("no other file is left", [p.name for p in tmp.glob("kept.bin*")] == ["kept.bin"], "")

    # What it reads.  Five conversations: what four places write, as the builds before -c did.
    for count, places in ((None, 4), (1, 1), (3, 3), (5, 5), (16, 16)):
        for n in (0, 1, 4, 5, N_PARK + 1):
            for end in (b"", TRAILER):
                kept = many[:n][-places:]
                reads(f"a file of {n} conversations, {places} places", head(n) + b"".join(c.stored() for c in many[:n]) + end,
                      count, kept, b"q4asm: read %d kept conversations\n" % len(kept))
    reads("more conversations than any -c writes", head(N_PARK + 2) + b"".join(c.stored() for c in many), 16, [], REFUSED)
    for count in (2 ** 32, 2 ** 63, NONE):
        reads(f"a count of {count}", head(count) + many[0].stored(), None, [], REFUSED)

    # And that what was read is what was written, when it comes back (one place and four).
    for count, places in ((None, 4), (1, 1)):
        path.write_bytes(head(5) + b"".join(c.stored() for c in many[:5]))
        model = Places(places)
        model.kept = many[5 - places:5]
        orders = [read]
        states = []
        for c in many[5 - places:5]:
            prompt = np.append(c.ids, 7).astype("<u4")
            orders += [switch_order(model, prompt), dump]
            model.switch(prompt)
            states.append((list(model.kept), model.current))
        done = run(binary, ["-k", path] + ([] if count is None else ["-c", count]), orders)
        case("coming back from a file", done.returncode == 0, f"status {done.returncode}")
        if done.returncode == 0:
            reader = Reader(done.stderr)
            for model.kept, model.current in states:
                compare(f"coming back from a file, {places} places", reader.dump(), model, ends=False)

    # Damaged files.  Cut: at the border of every part of every conversation, one byte before
    # and behind it, and at random places; with four places (the first is passed over) and 16.
    parts, borders = [head(5)], []
    for c in many[:5]:
        whole, used = c.stored(), sum(p != NONE for p in c.ck)
        cuts = [0, 8, 8 + len(pad(c.ids)), 8 + len(pad(c.ids)) + 256]
        cuts += [cuts[-1] + STATE * i for i in range(1, used + 2)]
        borders += [sum(map(len, parts)) + x for x in cuts]
        parts.append(whole)
    data = b"".join(parts)
    cuts = sorted({x + d for x in borders + [len(data)] for d in (-1, 0, 1) if x + d < len(data)}
                  | {rng.randrange(len(data)) for _ in range(20)} | {0, 1, 63})
    if len(cuts) > 70:
        cuts = sorted(rng.sample(cuts, 70))
    for cut in cuts:
        reads(f"a file cut at byte {cut}", data[:cut], rng.choice([None, 1, 16]), [], REFUSED)
    for field in range(7):
        bad = bytearray(data)
        bad[8 * field] ^= 1
        reads(f"another field {field} of the header", bytes(bad), None, [], REFUSED)
    second = 64 + len(many[0].stored())
    for at, what in ((64, "first (passed over)"), (second, "second")):
        for n in (0, MAX_CTX + 1, 2 ** 40, 2 ** 63, NONE):
            reads(f"a length of {n} in the {what} conversation", data[:at] + struct.pack("<Q", n) + data[at + 8:],
                  None, [], REFUSED)
    # (Both kinds of file above end early and would be refused for that too: that nothing was
    # read for such a length shows in the memory of the place.)
    for n in (MAX_CTX, MAX_CTX + 1, 2 ** 40):
        for count, which in ((None, 1), (16, 0)):       # passed over: place N_PARK; else place 0
            path.write_bytes(head(5) + struct.pack("<Q", n) + struct.pack("<I", 77) * (2 * MAX_CTX))
            done = run(binary, ["-k", path] + ([] if count is None else ["-c", count]), [read, struct.pack("<Q", 10)])
            got = struct.unpack("<2Q", done.stderr) if len(done.stderr) == 16 else None
            want = tuple(77 if i == which and n <= MAX_CTX else 0 for i in (0, 1))
            case(f"a length of {n}: its ids are read only up to MAX_CTX", done.returncode == 0 and got == want, f"{got}, expected {want}")
    reads("a damaged end leaves the conversations", data + TRAILER[:20], None, many[1:5], b"ignored invalid n-gram trailer")
    path.unlink()
    done = run(binary, ["-k", path], [read, dump])
    case("no file", done.returncode == 0 and not done.stdout and not Reader(done.stderr).dump()["kept"], repr(done))

    # The end of the server.
    c = many[0]
    for dirty in (0, 1):
        path.write_bytes(b"as it was")
        done = run(binary, ["-k", path], [c.order(), struct.pack("<2Q", 7, dirty)])
        same, said = path.read_bytes() == b"as it was", b"the file of kept conversations is not written" in done.stdout
        case(f"the end with keep_dirty = {dirty}", done.returncode == 0 and same == said == (not dirty), repr(done))
    done = run(binary, [], [c.order(), struct.pack("<4Q", 7, 0, 7, 1)])
    case("the end without -k", done.returncode == 0 and not done.stdout, repr(done))
    path.unlink()


def connected(objects):
    """The two routines whose callers the driver does not run: serve and hp_check need a model."""
    for name, routine in (("http.o", "keep_stop"), ("zhparam.o", "lossy_id")):
        out = subprocess.run(["objdump", "-r", str(objects / name)], capture_output=True, text=True, check=True).stdout
        case(f"{name} calls {routine}", any(routine in line for line in out.splitlines()), "no such call")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    rng = random.Random(1226)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        binary = build(Path(sys.argv[1]), tmp)
        connected(Path(sys.argv[1]))
        named(binary, rng)
        back = sum(orders_at_random(binary, rng, count, steps)
                   for count, steps in ((None, 300), (1, 150), (2, 150), (16, 400)))
        case("conversations came back at random", back > 100, f"{back} times")
        files(binary, rng, tmp)
        for lossy in (None, 4, 5, 6):
            done = run(binary, [] if lossy is None else ["-q", lossy], [struct.pack("<2Q", 8, 123456789012345)])
            want = 123456789012345 if lossy is None else (123456789012345 * 1000003 % 2 ** 64) ^ lossy
            case(f"the id of the weights with -q {lossy}", done.stderr == struct.pack("<Q", want), repr(done.stderr))
        done = run(binary, [], [struct.pack("<Q", 9)])
        case("state_save and state_restore", done.stderr == struct.pack("<Q", 1), f"status {done.returncode}, {done.stderr!r}")
    if failures:
        sys.exit(f"T-KEEP: {failures} of {cases} comparisons failed")
    print(f"T-KEEP: {cases} comparisons: which conversation gives way with 1, 2, 4 and 16 places ({back} came back in "
          "the random orders), the file written, read and damaged, the end of the server, the id with -q, the copy of the state")


if __name__ == "__main__":
    main()
