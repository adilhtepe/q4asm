#!/usr/bin/env python3
"""Token ids for the draft head (q4asm -F): every id of the given texts, the most frequent
first (ties: the lower id first), 16 to a line.

usage: python3 tools/draft_ids.py <q4asm> <model files> -- <text files> > ids.txt

The draft head scores mtp_rows (65,536) rows of the output layer; with -F they are the
ids of this list and then the lowest ids not in it.  The texts should be what the server
is asked to write: its answers more than its prompts.
"""
import collections
import subprocess
import sys

CHUNK = 60000                       # characters per call: one argument may hold 128 KiB


def chunks(text):
    while text:
        if len(text) <= CHUNK:
            yield text
            return
        cut = text.rfind("\n", 0, CHUNK)
        if cut < CHUNK // 2:
            cut = text.rfind(" ", 0, CHUNK)
        if cut <= 0:
            cut = CHUNK
        yield text[:cut]
        text = text[cut:]


def main():
    if "--" not in sys.argv[2:]:
        sys.exit(__doc__)
    k = sys.argv.index("--")
    q4asm, model, texts = sys.argv[1], sys.argv[2:k], sys.argv[k + 1:]
    count = collections.Counter()
    for path in texts:
        for part in chunks(open(path, encoding="utf-8").read()):
            out = subprocess.run([q4asm, "-t", "1", "tokenize", part] + model,
                                 capture_output=True, text=True, check=True).stdout
            count.update(int(x) for x in out.split())
    ids = sorted(count, key=lambda i: (-count[i], i))
    for i in range(0, len(ids), 16):
        print(" ".join(str(x) for x in ids[i:i + 16]))
    print(f"{len(ids)} ids from {sum(count.values())} tokens", file=sys.stderr)


if __name__ == "__main__":
    main()
