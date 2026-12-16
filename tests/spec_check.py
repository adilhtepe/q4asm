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
"""
import os
import re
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


def run(depth, text, block=()):
    out = subprocess.run([exe, "-s", str(depth)] + list(block) + ["gen", str(N), text] + files,
                         capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise SystemExit("q4asm failed: " + out.stderr[-300:])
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
for other in (1, 2, 3, 4, "auto"):
    ok = "gain" in counts and counts["gain"] != counts.get(other)
    print("%s -s gain drafts differently from -s %s (drafts and accepted by prompt: %s against %s)" % (
        "PASS" if ok else "FAIL", other, counts.get("gain"), counts.get(other)))
    bad += 0 if ok else 1
print("T-SPEC: %d failed" % bad)
sys.exit(1 if bad else 0)
