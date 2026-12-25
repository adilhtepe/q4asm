#!/usr/bin/env python3
"""T-TOKFILE: `q4asm tokenize` on a vocabulary written here, against a tokenizer in Python.

T-TOK compares the tokenizer with llama.cpp on the vocabulary of the model; it needs the
model and a llama.cpp tree. This check needs neither. It writes a GGUF file that holds
only a tokenizer: the 256 bytes in the GPT-2 byte-to-character encoding, in a shuffled
order; the tokens of 400 merges learned here from a fixed text, without every seventh
(such a symbol is written as its bytes); whole words and runs
that no merge makes; the contractions; runs of digits, which the pre-tokenizer never
makes; a token that repeats the bytes of an earlier one; tokens of characters the
encoding does not use, and with a sequence of it that is cut short; a token longer than
the engine's symbol table; and the merge list, with a line that is no merge and a merge
that is listed twice. Tokens and merges are chosen so that they share a slot of the
engine's hash tables: two that are both in the table, for each way two entries can
differ, and one that is not there beside one that is, with its length and its first and
last byte (see `main`).

Every text that is UTF-8 is tokenized by each binary and by `encode` below, which is
written from the expression of the pre-tokenizer and the definition of byte-level BPE
(merge the leftmost pair of the lowest rank, again and again), not from the engine's
code. One thing in it is the engine's own rule: a piece that is a token is taken whole.
A piece of any length is merged as one: the engine has tables for 65,536 symbols and
maps others for a longer piece, and the texts go up to the longest argument the system
passes (131,071 bytes), with merges over the 65,536th byte. The classes of characters
are those of src/unitab.inc; for the characters of the texts their letter, mark and
number bits must agree with the Unicode database of Python, and above ASCII their
whitespace bit with `str.isspace`.

A symbol that is no token is written as its bytes, so a vocabulary without a token for
one of the 256 bytes would lose input: the same file without the first byte, without
`~` and without the last must stop each binary with its message and status 1.

Texts that are no UTF-8 have no such reference: the binaries are compared with each
other, and the outputs of all texts with a checksum. `--bits <sha256>` asks for the
outputs with that checksum, the one recorded for the x86 engine (the Makefile passes it
always, so one binary alone is held to it too); TOKFILE_BITS=1 prints it. No model needed.

Usage: tokfile_check.py [--bits <sha256>] <q4asm> [<q4asm> ...]
"""
import hashlib
import heapq
import os
import re
import struct
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLOW = 1500                 # bytes of the longest piece merged by the definition as it stands
MAX_SYM = 65536             # symbols of the engine's own tables: a longer piece gets others
NO_BYTE = b"has no token for one of the 256 bytes"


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


def merged(part, ranks):
    """The definition as it stands: the leftmost pair of the lowest rank, again and again."""
    syms = [bytes([b]) for b in part]
    while True:
        best = None
        for i in range(len(syms) - 1):
            r = ranks.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best[0]):
                best = (r, i)
        if best is None:
            return syms
        syms[best[1]:best[1] + 2] = [syms[best[1]] + syms[best[1] + 1]]


def merged_fast(part, ranks):
    """The same for a long piece: the pairs in a heap by rank, then by place.  A pair
    that is taken out is merged if its two symbols still stand side by side."""
    n = len(part)
    syms = [bytes([b]) for b in part]           # by the place of the first byte; None once taken in
    after, before = list(range(1, n + 1)), list(range(-1, n - 1))
    heap = [(r, i) for i in range(n - 1) if (r := ranks.get((syms[i], syms[i + 1]))) is not None]
    heapq.heapify(heap)
    while heap:
        rank, i = heapq.heappop(heap)
        if syms[i] is None or after[i] == n or ranks.get((syms[i], syms[after[i]])) != rank:
            continue
        j = after[i]
        syms[i], syms[j], after[i] = syms[i] + syms[j], None, after[j]
        if after[i] < n:
            before[after[i]] = i
            if (r := ranks.get((syms[i], syms[after[i]]))) is not None:
                heapq.heappush(heap, (r, i))
        if before[i] >= 0 and (r := ranks.get((syms[before[i]], syms[i]))) is not None:
            heapq.heappush(heap, (r, before[i]))
    return [sym for sym in syms if sym is not None]


def bpe(piece, tokens, ranks):
    if piece in tokens:                         # the engine's rule: such a piece is not merged
        return [tokens[piece]]
    syms = merged_fast(piece, ranks)
    if len(piece) <= SLOW:
        assert syms == merged(piece, ranks), piece
    out = []
    for sym in syms:
        if sym in tokens:
            out.append(tokens[sym])
        else:               # not a token: its bytes one by one (every byte is a token)
            out += [tokens[bytes([b])] for b in sym]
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
    # a contraction between letters: only the first alternative makes it a piece (after
    # a blank the blank takes the apostrophe, and before a blank the second alternative
    # gives the same piece)
    "they'llbe it'sa I'dx we'veen I'mok can'tx you'rex DON'Tx YOU'REx he'Sx I'Vex he'lLy it'Mx it'Dx he'LLx "
    "we'rEx I'vEx we'Rex I'VEx he'Llx it'lx it'rx it'vx we'rax I'vax he'lax it'ex x'sx's'tx'll'l "
    "'tis 'REx 'lLy x'Sx'Tx'Mx'Dx'RE'Re'rE'VE'Ve'vE'LL'lL'Ll'm'd't he'lex we'rlx I'vlx we'rrx I'vvx he'lsx",
    "it's", "it'r", "it'l", "'v", "'re", "'l", "'lL", "''s''", "'rex", "'Vex", "'LLx",
    # numbers: one character each, though runs of them are tokens and merges here
    "12345 123 12 1,2 1234512 \u0663\u0663\u0663 \u0663\u0663 x\u00b2\u00b2",
    # a mark ends a run of other characters (one such character before it is taken into
    # its word by the second alternative)
    "a##\u0301b ##\u0301 #\u0301 ###\u0301\u0301x",
    # a number of two, three and four bytes with a contraction after it; two to five
    # CR / LF after a run of other characters, and a CR alone
    "\uff11's3\u00b2'llx\u00b2'd", "\U0001d7d9's", "x:\n\ny", "!!\n\n\n", "x;\r\n\r\n\ny", "!!\n\n\n\n",
    "!!\n\n\n\n\n", "x;\r\ny x;\ry",
    # a character of two, three and four bytes that ends the text and decides the piece
    "x\u00e9", "x\u4f60", "x\U00010348",
    # tokens of characters that the encoding does not use, of three and of two bytes
    # (the first is the last token of the file); the last merge of the list; a piece
    # that is a token, longer than the symbol table
    "a\n\u20acuro", "a\n\u015fu \u015fu\u015fu", "a\n\u0e01\u0e32", "ZZZ ZZZZZ", "w" * (MAX_SYM + 4),
    # no contractions either
    "I'vrx he'ldx we'rvx",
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
    # 65,553 bytes without a break: the 65,536th byte is the first of a character, whose
    # first two bytes are a merge, and a merge goes over the end of the last such character
    "\ud55c" * 21846 + "\uae00" * 5,
    "\ud55c" * 21845 + "\uae00" * 5,
    # pieces beyond the engine's own tables: by one byte; close to the longest argument
    # the system passes; and between short pieces, which are merged in the engine's own
    # tables before and after it
    "ab" * 32768 + "c",
    letters(6, 131000, "abcdefgh"),
    "the tokenizer " + letters(8, 70000, "etaoinsh") + " of the international tokenizer I'm",
    # malformed UTF-8: a character of no class each
    b"abc\xff\xfe def \xc3 \xe4\xbd tail\xc0\x80x \xf0\x9f\x98 \xed\xa0\x80 \xf8\x88\x80\x80\x80z\xe4",
    b"\x80\x81 caf\xc3\xa9 \xc3\xa9\xc3 \xe2\x82 \xf4\x90\x80\x80 ok\xc2",
    # the tokens of ODD below: a continuation byte is no lead; a lead above F7 is read as
    # one of four bytes (here a letter); a vocabulary string with a sequence cut short
    b"x\x83\x81x\nx\xf8\x88\x80\x80x\na#\xc4b a#\xc4!b x\x83\x81x x\xf8\x88\x80\x80x a#\xc4",
    # more of them: sequences of the right form that UTF-8 does not allow are one
    # character, of the class of their value (none below U+0085, so an overlong `A` is
    # no letter): an overlong A, a surrogate, an overlong e-acute, U+110000
    b"\xc1\x81x\n\xed\xa0\x80x\nx\xe0\x83\xa9x\n\xf4\x90\x80\x80x\n#\xc1\x81x\n\xc1\x81x",
    # and: a first byte C0, a low surrogate, a first byte F5, overlong forms of `A` of
    # three and four bytes (no letters)
    b"\xc0\x81x\n\xed\xb0\x80x\n\xf5\x80\x80\x80x\n#\xe0\x81\x81x\n#\xf0\x80\x81\x81x\n\xc0\x81x",
]
# Tokens that only bytes which are no UTF-8 can make (raw bytes, as the text holds them).
ODD = [b"x\x83\x81x", b"x\xf8\x88\x80\x80x", b"\xc1\x81x", b"\xed\xa0\x80x", b"x\xe0\x83\xa9x", b"\xf4\x90\x80\x80x",
       b"#\xc1\x81x", b"\xc0\x81x", b"\xed\xb0\x80x", b"\xf5\x80\x80\x80x", b"#\xe0\x81\x81x", b"#\xf0\x80\x81\x81x"]
# Vocabulary strings with a two-byte sequence of the encoding cut short, at the end of the
# string and before a byte that does not continue it: copied as they are.  The string
# after the first is 130 bytes long, so that the byte after its end continues a sequence.
CUT = [b"#\xc4", b"=" * 130, b"#\xc4!"]
CONTRACTIONS = ["'s", "'S", "'t", "'T", "'m", "'M", "'d", "'D", "'re", "'RE", "'Re", "'rE", "'ve", "'VE", "'Ve",
                "'vE", "'ll", "'LL", "'lL", "'Ll"]


def main():
    args, bits = sys.argv[1:], None
    if args[:1] == ["--bits"]:
        bits, args = args[1], args[2:]
    if not args:
        sys.exit(__doc__)
    merges = learn(CORPUS, 400)
    numbers = lcg(11)
    singles = [bytes([b]) for b in range(256)]
    for i in range(len(singles) - 1, 0, -1):       # a shuffled order of the ids
        j = next(numbers) % (i + 1)
        singles[i], singles[j] = singles[j], singles[i]
    made = [left + right for n, (left, right) in enumerate(merges) if n % 7 != 3]
    words = [b" international", b"tokenizer", b" Unbroken", b"==========----------__________##########!!!!!!!!!!??????????",
             b"\n\n\n", b" the", b"12", b"123", "\u0663\u0663".encode(), "\u00b2\u00b2".encode(), "##\u0301".encode()]
    words += [c.encode() for c in CONTRACTIONS]
    # no contractions: an apostrophe with the word after it is one piece
    words += [b"'lex", b"'rlx", b"'vlx", b"'rrx", b"'vvx", b"'lsx", b"'vrx", b"'ldx", b"'rvx", b";\r"]
    # Keys that share a slot of the engine's hash tables: the one stored second is found
    # only if the lookup goes past the first, whatever it is the two differ in.  A text
    # with its number in `must` has to give the tokens named there, one with its number
    # in `runs` those tokens one after the other.
    # One with its number in `never` must not give the tokens named there.
    abc, must, runs, never = "abcdefghijklmnopqrstuvwxyz", {}, {}, {}
    # Tokens: two of equal length, and a longer one stored before its beginning.
    twins = collision([(a + b + c + d).encode() for a in "qz" for b in abc for c in abc for d in abc], token_slot)
    longer = (b"ahyvb", b"ahyv")
    assert token_slot(longer[0]) == token_slot(longer[1])
    # A key that is not there, in the slot of one that is, of its length and with its
    # first and last byte: a lookup that compares none of the bytes, or only the first,
    # the last or both, finds it.  (One that compares any byte in which the two differ
    # does not.)  For the tokens two words, of which only the first is one;
    there, absent = collision([("v" + a + b + c + d + "x").encode() for a in abc for b in abc for c in abc for d in abc],
                              token_slot)
    # and a word that is not there and differs only in its first byte from one that is:
    # the two never have the same slot, but `nwiys` has the slot after that of `awiys`,
    # which `ceql` holds, so the lookup of `awiys` comes by it.
    passed_by = (b"ceql", b"nwiys", b"awiys")
    assert token_slot(passed_by[0]) == token_slot(passed_by[2]) == token_slot(passed_by[1]) - 1
    # Merges, each first in the list so that no learned merge takes its letters:
    # (Xyz, r) twice, with left parts of equal length and other bytes;
    pairs = collision([((a + b + c).encode(), d.encode()) for a in "QX" for b in abc for c in abc for d in abc],
                      lambda pair: merge_slot(*pair))
    front = []
    for left, _ in pairs:
        front += [(left[:1], left[1:2]), (left[:2], left[2:])]
    front += list(pairs)
    # (J, ABCD) twice, with the same left part and right parts of equal length (no two
    # of fewer letters share a slot);
    rights = collision(((b"J", (a + b + c + d).encode()) for a in "ABC" for b in "ABCDEF" for c in "ABCDEF" for d in "ABCDEF"),
                       lambda pair: merge_slot(*pair))
    for _, right in rights:
        front += [(right[:n], right[n:n + 1]) for n in (1, 2, 3)]
    front += list(rights)
    # (o, ddr) before (o, dd): the same left part, a longer right part that begins alike;
    # (hqz, mi) before (h, qz): a longer left part, and the same bytes where the two are
    # laid side by side.  A lookup of the second that does not compare lengths takes the
    # rank of the first, which is lower than that of (dd, q) and (qz, w) between them:
    # `oddq` is then odd + q for o + ddq, `hqzw` is hqz + w for h + qzw.  (hqz, mi) is
    # never merged: no text holds its letters, and its rank is below that of its part.
    assert merge_slot(b"o", b"ddr") == merge_slot(b"o", b"dd") and merge_slot(b"hqz", b"mi") == merge_slot(b"h", b"qz")
    front += [(b"d", b"d"), (b"dd", b"r"), (b"o", b"ddr"), (b"dd", b"q"), (b"o", b"dd"),
              (b"q", b"z"), (b"hqz", b"mi"), (b"qz", b"w"), (b"h", b"qz")]
    # (dd, q) once more: the first rank counts, or `oddq` were odd + q.
    front += [(b"dd", b"q")]
    # for the merges (VabcdO, Y) and (W, SabcdN), with a second left part and a second
    # right part of the same slot that have no merge.
    cap = "GHIKLMNOP"
    lefts = collision([(("V" + a + b + c + d + "O").encode(), b"Y") for a in cap for b in cap for c in cap for d in cap],
                      lambda pair: merge_slot(*pair))
    others = collision([(b"W", ("S" + a + b + c + d + "N").encode()) for a in cap for b in cap for c in cap for d in cap],
                       lambda pair: merge_slot(*pair))
    for part in [left for left, _ in lefts] + [right for _, right in others]:
        front += [(part[:n], part[n:n + 1]) for n in range(1, len(part))]
    front += [lefts[0], others[0]]
    # A run of digits is no piece, so these are never merged; and two merges inside and
    # over the end of the characters of the over-long text.
    front += [(b"1", b"2"), (b"12", b"3"), (b"\xed", b"\x95"), (b"\x9c", b"\xea")]
    merges = front + merges + [(b"Z", b"Z")]        # the last line of the list
    made = [left + right for left, right in front] + made + [b"ZZ", b"w" * (MAX_SYM + 4)]
    joined = [left + right for left, right in pairs + rights]
    texts = TEXTS + ["\n".join(t.decode() for t in twins + twins[::-1] + longer + longer[::-1]) + " "
                     + " ".join(t.decode() for t in twins + longer),
                     # (not as pieces of their own: a piece that is a token is not merged)
                     "".join(k.decode() for k in joined + joined[::-1]) + " " + " ".join(k.decode() * 2 for k in joined),
                     "oddodd\noddq\noddroddr\nhqzhqz\nhqzw\noddqoddhqzwhqz",
                     # the bytes of a long piece after the 65,536th are a token: only a
                     # whole piece is taken as one, so these are merged with the rest
                     "y" * MAX_SYM + twins[1].decode(),
                     "\n".join(k.decode() for k in (there, absent, absent + there, (lefts[0][0] + b"Y") * 2,
                                                    lefts[1][0] + b"Y", (b"W" + others[0][1]) * 2, b"W" + others[1][1],
                                                    passed_by[2], passed_by[1], passed_by[0]))]
    must[len(TEXTS)] = twins + longer
    must[len(TEXTS) + 1] = tuple(joined)
    must[len(TEXTS) + 2] = (b"odd", b"ddq", b"oddr", b"hqz", b"qzw")
    never[len(TEXTS) + 3] = twins[1:]
    must[len(TEXTS) + 4] = (there, lefts[0][0] + b"Y", b"W" + others[0][1], passed_by[0], passed_by[1])
    must[TEXTS.index("a\n\u0e01\u0e32")] = ("\u0e01\u0e32".encode(),)
    must[TEXTS.index("x;\r\ny x;\ry")] = (b";\r",)
    must[TEXTS.index("ZZZ ZZZZZ")] = (b"ZZ",)
    must[TEXTS.index("a\n\u015fu \u015fu\u015fu")] = ("\u015fu".encode(),)
    must[TEXTS.index("a\n\u20acuro")] = ("\u20acuro".encode(),)
    runs[len(TEXTS) + 4] = (lefts[1], others[1])
    # Characters of two, three and four bytes of every class that has them, each with a
    # blank, a letter or a `#` beside it as a token: such a string is a piece, and then
    # that token, only for some classes of the character, so a character that is decoded
    # or classed wrongly shows in the ids.  The last two have no class, and would be
    # letters if the first byte of four gave fewer bits than it does.
    probes = "é\u0663\u0301\u00a0×你\u2167\u3000€\u0e31１😀\U0001d7d9\U00010348\U000e0100\U00044e00\U00104e00"
    beside = [form.format(c).encode() for c in probes for form in (" {}", "x{}", "{}x", "x{}x", "#{}")]
    texts += ["\n".join(b.decode() for b in beside), " ".join(b.decode() for b in beside) + probes]
    # Merges over the 65,536th byte of a piece: o + ddr with the `o` there, and d + d
    # with the first `d` there (then dd + q, which comes before o + dd).  A piece merged
    # in parts of 65,536 bytes gives ddr for the first and no ddq for the second.
    texts += ["y" * (MAX_SYM - 1) + "oddr", "y" * (MAX_SYM - 2) + "oddq" + "y" * 40000 + " oddr"]
    must[len(texts) - 2] = (b"oddr",)
    must[len(texts) - 1] = (b"ddq", b"oddr")
    never[len(texts) - 2] = (b"ddr",)
    raw = singles + made + words + list(twins) + list(longer) + [there, passed_by[0], passed_by[1]] + beside + ODD
    file_tokens = [mapped(t) for t in raw]
    raw += CUT                                      # copied as they are
    file_tokens += CUT
    raw.append(b"tokenizer")                        # the bytes of an earlier token again
    file_tokens.append(mapped(b"tokenizer"))
    for word in ("\u015fu", "\u0e01\u0e32", "€uro"):   # characters the encoding does not use:
        raw.append(word.encode())                   # copied as they are
        file_tokens.append(word.encode())
    tokens = {}
    for i, t in enumerate(raw):
        tokens.setdefault(t, i)
    assert absent not in tokens and passed_by[2] not in tokens and lefts[1] not in merges and others[1] not in merges
    entries = list(merges)
    entries.insert(40, None)                        # a line that is no merge: skipped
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
            if ord(ch) >= 128:
                assert bool(cls(ord(ch)) & 8) == ch.isspace(), f"U+{ord(ch):04X}: whitespace for one of Python and unitab.inc"
    assert all(n < len(texts) for n in list(must) + list(runs) + list(never))
    assert all(len(t.encode() if isinstance(t, str) else t) < 131072 for t in texts)    # MAX_ARG_STRLEN of Linux
    failures, referenced, outputs, refused = 0, 0, [], 0
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tok.gguf"
        body = (struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + strings("tokenizer.ggml.tokens", file_tokens)
                + strings("tokenizer.ggml.merges", lines))
        path.write_bytes(body + bytes(-len(body) % 32))
        for n, text in enumerate(texts):
            data = text.encode() if isinstance(text, str) else text
            want = None
            if isinstance(text, str):
                want = encode(text, tokens, ranks)
                referenced += 1
                assert all(tokens[k] in want for k in must.get(n, ())), f"text {n} does not give the tokens it is for"
                assert not any(tokens[k] in want for k in never.get(n, ())), f"text {n} gives a token it must not"
                for run in runs.get(n, ()):
                    ids = [tokens[k] for k in run]
                    assert any(want[i:i + len(ids)] == ids for i in range(len(want))), f"text {n}: {run} do not meet"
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
        # The same vocabulary without the token of one byte: refused when it is loaded.
        for byte in (0, ord("~"), 255):
            kept = [t for t, r in zip(file_tokens, raw) if r != bytes([byte])]
            assert len(kept) == len(file_tokens) - 1
            body = (struct.pack("<4sIQQ", b"GGUF", 3, 0, 2) + strings("tokenizer.ggml.tokens", kept)
                    + strings("tokenizer.ggml.merges", lines))
            path.write_bytes(body + bytes(-len(body) % 32))
            for binary in args:
                label = f"{binary}: the vocabulary without the byte {byte}"
                try:
                    run = subprocess.run([binary, "-t", "1", "tokenize", "a b", str(path)], capture_output=True, timeout=120)
                except subprocess.TimeoutExpired:
                    failures += 1
                    print(f"T-TOKFILE: {label}: no end after 120 s")
                    continue
                if run.returncode != 1 or NO_BYTE not in run.stderr or run.stdout:
                    failures += 1
                    print(f"T-TOKFILE: {label}: status {run.returncode}, output {run.stdout[:40]!r}, "
                          f"message {run.stderr[-100:]!r}; expected status 1 and {NO_BYTE.decode()!r}")
                else:
                    refused += 1
    if failures:
        print(f"T-TOKFILE: {failures} failures")
        sys.exit(1)
    assert referenced == len(texts) - 5            # those that are no UTF-8
    assert refused == 3 * len(args)
    print(f"T-TOKFILE: {len(texts)} texts; {referenced} tokenized as the tokenizer in Python does"
          + (f"; all the same in {len(args)} binaries" if len(args) > 1 else "")
          + "; 3 vocabularies without a byte refused")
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
