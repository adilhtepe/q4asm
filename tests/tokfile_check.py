#!/usr/bin/env python3
"""T-TOKFILE: `q4asm tokenize` on a vocabulary written here, against a tokenizer in Python.

T-TOK compares the tokenizer with llama.cpp on the vocabulary of the model; it needs the
model and a llama.cpp tree. This check needs neither. It writes a GGUF file that holds
only a tokenizer: the 256 bytes in the GPT-2 byte-to-character encoding, in a shuffled
order and without two of them; the tokens of 400 merges learned here from a fixed text,
without every seventh; whole words and runs that no merge makes; a token that repeats
the bytes of an earlier one; a token of characters the encoding does not use; and the
merge list, with a line that is no merge and a merge that is listed twice. Two tokens
and two merges are chosen so that they share a slot of the engine's hash tables.

Every text is tokenized by each binary and by `encode` below, which is written from the
expression of the pre-tokenizer and the definition of byte-level BPE (merge the leftmost
pair of the lowest rank, again and again), not from the engine's code; the classes of
characters are those of src/unitab.inc, and for the characters of the texts they must
agree with the Unicode database of Python. Texts with a piece too long for that slow
definition, texts with malformed UTF-8 and texts longer than the engine's symbol table
are only compared between the binaries (with one binary: only against the checksum).

`--bits <sha256>` asks for the outputs with that checksum, the one of the x86 engine,
where that engine cannot be built; TOKFILE_BITS=1 prints it. No model needed.

Usage: tokfile_check.py [--bits <sha256>] <q4asm> [<q4asm> ...]
"""
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOW = 1500                 # bytes of the longest piece `encode` is asked for


def lcg(seed):
    """Numbers below 2^31, the same on every machine and version of Python."""
    while True:
        seed = (seed * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        yield seed >> 33


def classes():
    """ascii_cls and uni_rng of src/unitab.inc: bits 1 letter, 2 mark, 4 number,
    8 whitespace, 16 CR / LF."""
    ascii_cls, ranges, where = [], [], None
    for line in (HERE.parent / "src" / "unitab.inc").read_text().splitlines():
        line = line.strip()
        if line.endswith(":"):
            where = line[:-1]
        elif line.startswith(".byte") and where == "ascii_cls":
            ascii_cls += [int(v) for v in line[5:].split(",")]
        elif line.startswith(".long") and where == "uni_rng":
            ranges.append(tuple(int(v) for v in line[5:].split(",")))
    assert len(ascii_cls) == 128 and len(ranges) > 1000
    return ascii_cls, ranges


ASCII_CLS, RANGES = classes()


def cls(cp):
    if cp < 128:
        return ASCII_CLS[cp]
    lo, hi = 0, len(RANGES)
    while lo < hi:
        mid = (lo + hi) // 2
        if cp < RANGES[mid][0]:
            hi = mid
        elif cp <= RANGES[mid][1]:
            return RANGES[mid][2]
        else:
            lo = mid + 1
    return 0


def code(ch):
    """One character for the expression below: ASCII letters, ', blank, CR and LF as they
    are; another letter a, a mark \\x01, a number 0, other whitespace a tab, the rest #."""
    c = cls(ord(ch))
    if ch in "' \r\n":
        return ch
    assert not c & 16, ch
    if c & 8:
        return "\t"
    if c & 1:
        return ch if ord(ch) < 128 else "a"
    if c & 2:
        return "\x01"
    if c & 4:
        return "0"
    return "#"


# 'x contractions | [^\r\n L N]? [L M]+ | N | " "? [^ \s L M N]+ [\r\n]* |
# \s* [\r\n]+ | \s+ (?!\S) | \s+ ; and any character that none of them takes
PIECE = re.compile(r"'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]"
                   r"|[^\r\nA-Za-z0]?[A-Za-z\x01]+|0| ?[^\sA-Za-z\x010]+[\r\n]*"
                   r"|\s*[\r\n]+|\s+(?!\S)|\s+|.", re.S)


def pieces(text):
    coded, at, out = "".join(code(ch) for ch in text), 0, []
    while at < len(text):
        end = PIECE.match(coded, at).end()
        out.append(text[at:end].encode())
        at = end
    return out


def bpe(piece, tokens, ranks):
    if piece in tokens:
        return [tokens[piece]]
    syms = [bytes([b]) for b in piece]
    while True:
        best = None
        for i in range(len(syms) - 1):
            r = ranks.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            break
        syms[best[1]:best[1] + 2] = [syms[best[1]] + syms[best[1] + 1]]
    out = []
    for sym in syms:
        if sym in tokens:
            out.append(tokens[sym])
        else:               # not a token: its bytes one by one, those that are tokens
            out += [tokens[bytes([b])] for b in sym if bytes([b]) in tokens]
    return out


def encode(text, tokens, ranks):
    return [i for piece in pieces(text) for i in bpe(piece, tokens, ranks)]


# The byte-to-character encoding of GPT-2: the printable bytes are their own code points,
# the others 256, 257, ... in their order.
OWN = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
OTHER = [b for b in range(256) if b not in OWN]
CHAR = {b: chr(b) for b in OWN} | {b: chr(256 + n) for n, b in enumerate(OTHER)}


def mapped(raw):
    return "".join(CHAR[b] for b in raw).encode()


def learn(corpus, count):
    """`count` merges of byte-level BPE on the pieces of a text: the most frequent pair,
    of equal ones the smallest, again and again."""
    words = {}
    for piece in pieces(corpus):
        key = tuple(bytes([b]) for b in piece)
        words[key] = words.get(key, 0) + 1
    merges = []
    while len(merges) < count:
        pairs = {}
        for word, n in words.items():
            for pair in zip(word, word[1:]):
                pairs[pair] = pairs.get(pair, 0) + n
        if not pairs:
            break
        top = max(pairs.values())
        left, right = min(p for p, n in pairs.items() if n == top)
        merges.append((left, right))
        new = {}
        for word, n in words.items():
            out, i = [], 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == left and word[i + 1] == right:
                    out.append(left + right)
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + n
        words = new
    return merges


def fnv(raw, h=0xcbf29ce484222325):
    for b in raw:
        h = ((h ^ b) * 1099511628211) % (1 << 64)
    return h


def token_slot(raw):
    """Where the engine's table of tokens looks first for these bytes (tok_find)."""
    return fnv(raw) & 0xfffff


def merge_slot(left, right):
    """Where its table of merges looks first for this pair (mrg_hash)."""
    return fnv(right, ((fnv(left) ^ 0x1ff) * 1099511628211) % (1 << 64)) & 0xfffff


def collision(keys, slot):
    """The first two of `keys` that share a slot: the second is stored one place on."""
    seen = {}
    for key in keys:
        at = slot(key)
        if at in seen:
            return seen[at], key
        seen[at] = key
    raise AssertionError("no two keys share a slot")


def string(raw):
    return struct.pack("<Q", len(raw)) + raw


def strings(key, items):
    return string(key.encode()) + struct.pack("<IIQ", 9, 8, len(items)) + b"".join(string(i) for i in items)


def letters(seed, count, alphabet="abcdefghijklmnopqrstuvwxyz"):
    numbers = lcg(seed)
    return "".join(alphabet[next(numbers) % len(alphabet)] for _ in range(count))


CORPUS = (
    "The capital of France is Paris. The tokenizer of the engine reads the vocabulary of "
    "the model file and the list of merges; international internationalization, "
    "tokenization, organization. I'm sure they'll say it's fine; we've done it, I'd say. "
    "Merhaba dünya! Bugün hava çok güzel, değil mi? İstanbul'un çok güzel köşeleri; "
    "öğrenciler çalışıyorlar. def f(x):\n    return x**2 + 3.14159  # comment\n\n"
    "12345 67.89 1,000,000 3e10 0x1F 2026-12-07T19:44:00Z https://example.com/path?q=1 "
    "你好世界 こんにちは 안녕하세요 the the the and and of of to to in in is is that that "
    + " ".join(letters(7 + n, 3 + n % 9) for n in range(120))
)
# (text, why) ; bytes where the text is no UTF-8
TEXTS = [
    "The capital of France is",
    "Merhaba dünya! Bugün hava çok güzel, değil mi? Şişli'de ığdır ağacı gördüm.",
    "I'm sure they'll say it's fine; we've done it, I'd say. DON'T! He'S 'Re 'LL 'Ve 'x '",
    "def f(x):\n    return x**2 + 3.14159  # comment\n\n\nclass A:\n\tpass\n",
    "  leading spaces and   multiple   spaces  ",
    "tabs\tand\r\nwindows\r\n\r\nnewlines \n \n  \n",
    "12345 67.89 1,000,000 3e10 0x1F 2026-12-07T19:44:00Z",
    "emoji 😀🎉 and CJK 你好世界 こんにちは 안녕하세요 mixed العربية עברית",
    "==========----------__________##########!!!!!!!!!!??????????",
    "https://example.com/path?query=1&x=y#frag user@example.com C:\\dir\\file.txt",
    "e\u0301 combining a\u0308\u0304 marks; x\u00b2 \u00bd \u2167 \u0663 superscript and numerals \u0301\u0308 alone",
    "{\"json\": [1, 2.5, true, null], \"nested\": {\"k\": \"v\\n\"}}",
    "a", " ", "\n", "word'", "'", "end with space ", "~", "a~b ~~ ~",
    "\u00a0nbsp\u2003em\u3000ideographic \u2028 \u0085x",
    "x" * 300 + " " + "ab" * 200,
    "İstanbul'un ÇOK güzel KÖŞELERİ; öğrenciler, çalışıyorlar... %50 & 3<4 > 2",
    "<not_a_token> <|fake|> </s> [INST] <tool_call_like>",
    "international tokenizer Unbroken internationalization the of and €uro €",
    " ".join(letters(100 + n, n) for n in range(23, 97)),
    " ".join("a" * n + "bc" * (65 - n) for n in range(1, 65)),
    "".join(w for i in range(120) for w in ("international", "ization", "Straße", "ğüşiöç", "tokenizer", "Unbroken")[i % 6:i % 6 + 1]),
    # long pieces without a break: the merge loop works in passes per rank
    "a" * 5000,
    "ab" * 2000 + "abc" * 1500 + "x",
    letters(3, 6000),
    "".join(chr(0x4e00 + (i * 37) % 2000) for i in range(2500)),
    letters(4, 16384),
    "x" * 65536,
    "x" * 70000 + " tail",
    letters(5, 66000, "abcdefgh") + " end",
    # malformed UTF-8: a character of no class each
    b"abc\xff\xfe def \xc3 \xe4\xbd tail\xc0\x80x \xf0\x9f\x98 \xed\xa0\x80 \xf8\x88\x80\x80\x80z\xe4",
    b"\x80\x81 caf\xc3\xa9 \xc3\xa9\xc3 \xe2\x82 \xf4\x90\x80\x80 ok\xc2",
]


def main():
    args, bits = sys.argv[1:], None
    if args[:1] == ["--bits"]:
        bits, args = args[1], args[2:]
    if not args:
        sys.exit(__doc__)
    merges = learn(CORPUS, 400)
    numbers = lcg(11)
    singles = [bytes([b]) for b in range(1, 256) if b not in (ord("~"), 0xfe)]
    for i in range(len(singles) - 1, 0, -1):       # a shuffled order of the ids
        j = next(numbers) % (i + 1)
        singles[i], singles[j] = singles[j], singles[i]
    made = [left + right for n, (left, right) in enumerate(merges) if n % 7 != 3]
    words = [b" international", b"tokenizer", b" Unbroken", b"==========----------__________##########!!!!!!!!!!??????????",
             b"\n\n\n", b" the", b"'ll"]
    # Two words whose bytes share a slot of the table of tokens, and two merges that
    # share a slot of the table of merges: the engine must look past the first.  The
    # merges are (Xyz, r) for a capital X: first in the list, with (X, y) and (Xy, z)
    # before them, so that no learned merge takes their letters first.
    abc = "abcdefghijklmnopqrstuvwxyz"
    twins = collision([(a + b + c + d).encode() for a in "qz" for b in abc for c in abc for d in abc], token_slot)
    pairs = collision([((a + b + c).encode(), d.encode()) for a in "QX" for b in abc for c in abc for d in abc],
                      lambda pair: merge_slot(*pair))
    front = []
    for left, _ in pairs:
        front += [(left[:1], left[1:2]), (left[:2], left[2:])]
    front += list(pairs)
    merges = front + merges
    made = [left + right for left, right in front] + made
    texts = TEXTS + ["\n".join(t.decode() for t in twins + twins[::-1]) + " " + " ".join(t.decode() for t in twins),
                     # (not as pieces of their own: a piece that is a token is not merged)
                     "".join((left + right).decode() for left, right in pairs + pairs[::-1]) + " "
                     + " ".join((left + right).decode() * 2 for left, right in pairs)]
    # Characters of two, three and four bytes of every class, each with a blank or a
    # letter beside it as a token: such a string is a piece, and then that token, only
    # for some classes of the character, so a character that is decoded or classed
    # wrongly shows in the ids.
    probes = "é\u0663\u0301\u00a0×你\u2167\u3000€\u0e31１😀\U0001d7d9\U00010348"
    beside = [form.format(c).encode() for c in probes for form in (" {}", "x{}", "{}x", "x{}x")]
    texts += ["\n".join(b.decode() for b in beside), " ".join(b.decode() for b in beside) + probes]
    raw = singles + made + words + list(twins) + beside
    file_tokens = [mapped(t) for t in raw]
    raw.append(made[9])                             # the bytes of an earlier token again
    file_tokens.append(mapped(made[9]))
    raw.append("€uro".encode())                     # characters the encoding does not use:
    file_tokens.append("€uro".encode())             # copied as they are
    tokens = {}
    for i, t in enumerate(raw):
        tokens.setdefault(t, i)
    entries = list(merges)
    entries.insert(40, None)                        # a line that is no merge: skipped, but it has a rank
    entries.append(entries[10])                     # listed twice: the first rank counts
    lines = [b"nospace" if e is None else mapped(e[0]) + b" " + mapped(e[1]) for e in entries]
    ranks = {}
    for n, e in enumerate(entries):
        if e is not None:
            ranks.setdefault(e, n)
    # the classes of the texts' characters against Python's Unicode database
    for text in texts:
        for ch in text if isinstance(text, str) else "":
            major = unicodedata.category(ch)[0]
            if major != "C" or ord(ch) < 128:
                want = {"L": 1, "M": 2, "N": 4}.get(major, 0)
                assert cls(ord(ch)) & 7 == want, f"U+{ord(ch):04X} is {major} for Python, class {cls(ord(ch))} in unitab.inc"
    failures, referenced, outputs = 0, 0, []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tok.gguf"
        body = (struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + strings("tokenizer.ggml.tokens", file_tokens)
                + strings("tokenizer.ggml.merges", lines))
        path.write_bytes(body + bytes(-len(body) % 32))
        for n, text in enumerate(texts):
            data = text.encode() if isinstance(text, str) else text
            want = None
            if isinstance(text, str) and max(len(p) for p in pieces(text)) <= SLOW:
                want = encode(text, tokens, ranks)
                referenced += 1
                if n in (len(TEXTS), len(TEXTS) + 1):   # the texts of the keys that share a slot
                    keys = twins if n == len(TEXTS) else tuple(left + right for left, right in pairs)
                    assert all(tokens[k] in want for k in keys), "the second key of a slot is not looked up"
            first = None
            for binary in args:
                label = f"{binary}: text {n} ({data[:30]!r}, {len(data)} bytes)"
                try:
                    run = subprocess.run([binary, "-t", "1", "tokenize", data, str(path)], capture_output=True, timeout=120)
                except subprocess.TimeoutExpired:
                    failures += 1
                    print(f"T-TOKFILE: {label}: no end after 120 s")
                    continue
                if run.returncode != 0:
                    failures += 1
                    print(f"T-TOKFILE: {label}: status {run.returncode} {run.stderr[-100:]!r}")
                    continue
                got = [int(v) for v in run.stdout.split()]
                if want is not None and got != want:
                    failures += 1
                    at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                    print(f"T-TOKFILE: {label}: {len(got)} ids, expected {len(want)}; first difference at {at}: "
                          f"{got[at:at + 6]} for {want[at:at + 6]}")
                if not got and want != []:
                    failures += 1
                    print(f"T-TOKFILE: {label}: no ids")
                if first is None:
                    first = run.stdout
                    outputs.append(run.stdout)
                elif run.stdout != first:
                    failures += 1
                    print(f"T-TOKFILE: {label}: not the ids of {args[0]}")
    if failures:
        print(f"T-TOKFILE: {failures} failures")
        sys.exit(1)
    print(f"T-TOKFILE: {len(texts)} texts; {referenced} tokenized as the tokenizer in Python does"
          + (f"; all the same in {len(args)} binaries" if len(args) > 1 else ""))
    found = hashlib.sha256(b"".join(outputs)).hexdigest()
    if bits and found != bits:
        print(f"T-TOKFILE: not the ids of the x86 engine (sha256 {found})")
        sys.exit(1)
    if bits:
        print("T-TOKFILE: the ids of the x86 engine as recorded")
    elif os.environ.get("TOKFILE_BITS"):
        print("TOKFILEBITS", found)


if __name__ == "__main__":
    main()
