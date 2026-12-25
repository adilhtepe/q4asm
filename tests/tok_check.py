#!/usr/bin/env python3
"""T-TOK: q4asm tokenize against llama.cpp (build/ref <model> tokens) on a fixed text set.

usage: tok_check.py <q4asm> <build/ref> <model file 1>
"""
import random
import subprocess
import sys

rng = random.Random(123)
TEXTS = [
    "The capital of France is",
    "Merhaba dünya! Bugün hava çok güzel, değil mi? Şişli'de ığdır ağacı gördüm.",
    "I'm sure they'll say it's fine; we've done it, I'd say. DON'T! He'S 'Re 'LL",
    "def f(x):\n    return x**2 + 3.14159  # comment\n\n\nclass A:\n\tpass\n",
    "  leading spaces and   multiple   spaces  ",
    "tabs\tand\r\nwindows\r\n\r\nnewlines \n \n  \n",
    "12345 67.89 1,000,000 3e10 0x1F 2026-12-07T19:44:00Z",
    "emoji 😀🎉 and CJK 你好世界 こんにちは 안녕하세요 mixed العربية עברית",
    "==========----------__________##########!!!!!!!!!!??????????",
    "https://example.com/path?query=1&x=y#frag user@example.com C:\\dir\\file.txt",
    "e\u0301 combining a\u0308\u0304 marks; x\u00b2 \u00bd \u2167 \u0663 superscript and numerals",
    "{\"json\": [1, 2.5, true, null], \"nested\": {\"k\": \"v\\n\"}}",
    "a",
    " ",
    "\n",
    "word'",
    "'",
    "end with space ",
    "\u00a0nbsp\u2003em\u3000ideographic",
    "x" * 300 + " " + "ab" * 200,
    "İstanbul'un ÇOK güzel KÖŞELERİ; öğrenciler, çalışıyorlar... %50 & 3<4 > 2",
    "<not_a_token> <|fake|> </s> [INST] <tool_call_like>",
    # long pieces without a break: the merge loop works in passes per rank
    "a" * 5000,
    "ab" * 2000 + "abc" * 1500 + "x",
    "".join("abcdefghijklmnopqrstuvwxyz"[(i * i * 7 + i // 3) % 26] for i in range(6000)),
    "".join(w for i in range(400) for w in ("international", "ization", "Straße", "ğüşiöç", "tokenizer", "Unbroken")[i % 6:i % 6 + 1]),
    "".join(chr(0x4e00 + (i * 37) % 2000) for i in range(2500)),
    # Sparse merges, groups of eight, scalar tails and the long-piece boundary.
    " ".join("".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=n))
             for n in range(23, 97) for _ in range(4)),
    "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=16384)),
    " ".join("a" * n + "bc" * (65 - n) for n in range(1, 65)),
    "x" * 65536,
    "x" * 70000 + " tail",
    # Pieces beyond the 65,536 symbols of the engine's own tables, with merges over the
    # 65,536th byte (it is the `t` of the 5,042nd `international`).
    "international" * 6000,
    "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=100000)) + " end",
]


def main():
    q4asm, ref, model = sys.argv[1:4]
    bad = 0
    for i, t in enumerate(TEXTS):
        a = subprocess.run([q4asm, "-t", "1", "tokenize", t, model], capture_output=True, text=True, check=True).stdout.split()
        b = subprocess.run([ref, model, "tokens", t], capture_output=True, text=True, check=True).stdout.split()
        if a != b:
            bad += 1
            print(f"FAIL text {i}: {t[:50]!r}\n  q4asm {a[:40]}\n  ref   {b[:40]}")
    print(f"{len(TEXTS) - bad} of {len(TEXTS)} texts tokenize as in llama.cpp")
    print("PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
