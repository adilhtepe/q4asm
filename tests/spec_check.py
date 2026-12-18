#!/usr/bin/env python3
"""T-SPEC: speculative decoding must not change the tokens.

    spec_check.py <q4asm> <split 1> <split 2> [-M <file of a draft block>] [-F <id list>]

Greedy generation after a few raw prompts, without drafts (-s 0), with up to 1, 2, 3 and 4
drafts per round, with the adaptive thresholds (-s auto) and with drafts by what they are
expected to gain (-s gain): the token ids must be the same, and drafts must have been
accepted (a run that drafted nothing would pass without testing anything), and -s gain must
have drafted differently from every other option on some prompt (a build that read the
option as another one would pass the rest).  `gen` ends with
a checksum of the logits 16 tokens further on, which depend on all state the generation
left; it must be the same too.  The last prompt is longer than 2051 tokens, where the
block-sparse attention selects from pooled keys.

With -M, every prompt runs once more with the draft block of that file and 3 drafts per
round: the token ids must be those of plain decoding, and the state that of the same block
without drafts (the checksum covers the block's own keys, which another block changes).

With -F, every prompt runs once more with the draft head on the rows of that id list (and
the block of -M, if given) with -s 3, -s 4, -s auto and -s gain: token ids and state as
without drafts.

With -M and -F, the table of -s gain that a draft block's file may bring (the key
q4asm.gain.cal, 4 x 13 float32) is checked on copies of the file of -M made under build/
(one for the whole run, a second one for two runs; removed at the end): with a table of
zeros the engine must say that the file brings the table and draft less over the prompts
than with its own table, tokens and state as without drafts; a table of 51 numbers and one
of 52 integers must be left aside.
"""
import atexit
import os
import re
import shutil
import struct
import subprocess
import sys

args = sys.argv[1:]
mtp = []
if "-M" in args:
    i = args.index("-M")
    mtp = args[i:i + 2]
    del args[i:i + 2]
ids_list = []
if "-F" in args:
    i = args.index("-F")
    ids_list = args[i:i + 2]
    del args[i:i + 2]
exe, files = args[0], args[1:3]
N = 96
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Türkiye'nin en kalabalık şehri İstanbul'dur. İkinci en kalabalık şehir",
    "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,",
    # text that comes again: copy drafts, up to 15 a round, with rounds that fail in the middle
    "".join("%s\nalpha beta %d gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron\n" % (h, i)
            for i, h in enumerate(["one", "two", "three", "four", "five", "six"])) + "seven\nalpha beta",
    # a routine that comes again while a later one has the same runs of four tokens: the latest place
    # of such a run is not the place the copy follows (-s gain: gn_find)
    "alpha:\n    mov rax, [rip+one]\n    cmp rax, [rip+two]\n    jne 1f\n    mov rcx, [rip+three]\n"
    "    add rcx, [rip+four]\n1:  ret\nbeta:\n    mov rax, [rip+five]\n    cmp rax, [rip+six]\n    jne 1f\n"
    "    mov rcx, [rip+seven]\n    add rcx, [rip+eight]\n1:  ret\nalpha:\n    mov rax, [rip+",
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "SPEC.md")).read()[:9000],
]


def with_table(src, dst, table, elem=6):
    """A copy of the GGUF file src with this table as its key q4asm.gain.cal (an array of float32, or of int32: 5)."""
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(src, "rb") as f:
        head = f.read(1 << 24)
        magic, version, n_tensors, n_kvs = struct.unpack_from("<4sIQQ", head)
        assert magic == b"GGUF" and version == 3, (magic, version)
        p, align, kvs, key = 24, 32, [], b"q4asm.gain.cal"

        def string(p):
            return p + 8 + struct.unpack_from("<Q", head, p)[0]

        def value(p, t):
            if t == 8:
                return string(p)
            if t == 9:
                t, n = struct.unpack_from("<IQ", head, p)
                p += 12
                if t == 8:
                    for _ in range(n):
                        p = string(p)
                    return p
                return p + n * size[t]
            return p + size[t]

        for _ in range(n_kvs):
            q = string(p)
            t = struct.unpack_from("<I", head, q)[0]
            if head[p + 8:q] == b"general.alignment":
                align = struct.unpack_from("<I", head, q + 4)[0]
            start, p = p, value(q + 4, t)
            if head[start + 8:q] != key:        # a table the file has already is replaced
                kvs.append(head[start:p])
        kv_end = p
        for _ in range(n_tensors):
            p = string(p)
            p += 4 + 8 * struct.unpack_from("<I", head, p)[0] + 12
        data = (p + align - 1) // align * align
        new = (head[:16] + struct.pack("<Q", len(kvs) + 1) + b"".join(kvs) + struct.pack("<Q", len(key)) + key
               + struct.pack("<IIQ", 9, elem, len(table)) + struct.pack("<%d%s" % (len(table), "f" if elem == 6 else "i"), *table)
               + head[kv_end:p])
        with open(dst, "wb") as g:
            g.write(new + b"\0" * (-len(new) % align))
            f.seek(data)
            shutil.copyfileobj(f, g, 1 << 24)


said = ""


def run(depth, text, block=()):
    global said
    out = subprocess.run([exe, "-s", str(depth)] + list(block) + ["gen", str(N), text] + files,
                         capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise SystemExit("q4asm failed: " + out.stderr[-300:])
    said = out.stderr
    lines = (out.stdout + out.stderr).split("\n")
    ids = [int(x) for x in lines[0].split()]
    m = re.search(r"drafts (\d+) accepted (\d+)", "\n".join(lines))
    st = re.search(r"^state (\d+)", "\n".join(lines), re.M)
    if not st:
        raise SystemExit("no state line in the output of q4asm")
    return ids + [int(st.group(1))], (int(m.group(1)), int(m.group(2))) if m else (0, 0)


out = subprocess.run([exe, "tokenize", PROMPTS[-1]] + files, capture_output=True, text=True, timeout=600)
if len(out.stdout.split()) < 2100:
    raise SystemExit("the long prompt has %d tokens; it must pass 2051" % len(out.stdout.split()))

bad = 0
counts = {}
TABLE = "the draft block's file brings the table of -s gain"
zero, short, fewer = [], [], [0, 0]
if mtp and ids_list:
    os.makedirs("build", exist_ok=True)
    zero, short = ["-M", "build/spec-table0.gguf"], ["-M", "build/spec-table51.gguf"]
    atexit.register(lambda: [os.remove(f) for f in (zero[1], short[1]) if os.path.exists(f)])
    with_table(mtp[1], zero[1], [0.0] * 52)
for text in PROMPTS:
    base, _ = run(0, text)
    if len(base) != N + 1:
        print("FAIL %r: %d tokens without drafts" % (text[:30], len(base)))
        bad += 1
        continue
    for depth in (1, 2, 3, 4, "auto", "gain"):
        ids, (drafts, accepted) = run(depth, text)
        counts.setdefault(depth, []).append((drafts, accepted))
        same = ids == base
        ok = same and accepted > 0
        first = next((i for i, (a, b) in enumerate(zip(ids, base)) if a != b), None)
        what = "the state differs" if first == N else "tokens differ from position %s" % first
        print("%s %r -s %s: %d of %d drafts accepted%s" % (
            "PASS" if ok else "FAIL", text[:30], depth, accepted, drafts, "" if same else ", " + what))
        bad += 0 if ok else 1
    if mtp:
        plain, _ = run(0, text, mtp)
        ids, (drafts, accepted) = run(3, text, mtp)
        ok = ids[:N] == base[:N] and ids[N] == plain[N] and accepted > 0
        print("%s %r -M -s 3: %d of %d drafts accepted%s" % (
            "PASS" if ok else "FAIL", text[:30], accepted, drafts,
            "" if ids[:N] == base[:N] else ", tokens differ from plain decoding"
            if ids[N] == plain[N] else ", the state differs"))
        bad += 0 if ok else 1
    if ids_list:
        plain = run(0, text, mtp)[0] if mtp else base
        for depth in (3, 4, "auto", "gain"):
            ids, (drafts, accepted) = run(depth, text, mtp + ids_list)
            ok = ids[:N] == base[:N] and ids[N] == plain[N] and accepted > 0
            print("%s %r -F -s %s: %d of %d drafts accepted%s" % (
                "PASS" if ok else "FAIL", text[:30], depth, accepted, drafts,
                "" if ids[:N] == base[:N] else ", tokens differ from plain decoding"
                if ids[N] == plain[N] else ", the state differs"))
            bad += 0 if ok else 1
    if zero:
        own = (drafts, accepted, TABLE in said)     # -s gain with the block of -M and the engine's own table
        ids, (drafts, accepted) = run("gain", text, zero + ids_list)
        ok = ids[:N] == base[:N] and ids[N] == plain[N] and TABLE in said
        print("%s %r -s gain, a table of zeros in the file of -M: %d drafts against %d, the engine %s" % (
            "PASS" if ok else "FAIL", text[:30], drafts, own[0], "says so" if TABLE in said else "does not say so"))
        bad += 0 if ok else 1
        fewer[0] += drafts
        fewer[1] += own[0]
        if text is PROMPTS[2]:
            zeros = drafts
            for what, table, elem in (("51 numbers", [0.0] * 51, 6), ("52 integers", [0] * 52, 5)):
                with_table(mtp[1], short[1], table, elem)
                ids, (drafts, accepted) = run("gain", text, short + ids_list)
                os.remove(short[1])
                ok = ids[:N] == base[:N] and ids[N] == plain[N] and TABLE not in said
                if not own[2]:      # -M has no table: the drafts are those of the engine's table, not of the zeros
                    ok = ok and (drafts, accepted) == own[:2] and zeros != own[0]
                print("%s %r -s gain, a table of %s in the file of -M is left aside: %d of %d drafts accepted%s" % (
                    "PASS" if ok else "FAIL", text[:30], what, accepted, drafts,
                    "" if own[2] else ", as with the engine's table"))
                bad += 0 if ok else 1
if zero:    # (a prompt whose drafts are all copies drafts the same with any table)
    print("%s -s gain drafts less with a table of zeros: %d drafts against %d over the prompts" % (
        "PASS" if fewer[0] < fewer[1] else "FAIL", fewer[0], fewer[1]))
    bad += 0 if fewer[0] < fewer[1] else 1
for other in (1, 2, 3, 4, "auto"):
    ok = "gain" in counts and counts["gain"] != counts.get(other)
    print("%s -s gain drafts differently from -s %s (drafts and accepted by prompt: %s against %s)" % (
        "PASS" if ok else "FAIL", other, counts.get("gain"), counts.get(other)))
    bad += 0 if ok else 1
print("T-SPEC: %d failed" % bad)
sys.exit(1 if bad else 0)
