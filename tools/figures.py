#!/usr/bin/env python3
"""Draws the figures of the documentation into docs/img/ (plain SVG, no dependencies).

Run from the repository root:  python3 tools/figures.py
The numbers of the charts are in this file; docs/plan.md and docs/decisions.md own them.
"""
import os

INK, MUTED, LINE, CARD = "#1f2937", "#6b7280", "#cbd5e1", "#ffffff"
BLUE, ORANGE, GREEN, PURPLE, RED, GREY = "#2563eb", "#ea580c", "#059669", "#7c3aed", "#dc2626", "#94a3b8"
TINT = {BLUE: "#dbeafe", ORANGE: "#ffedd5", GREEN: "#d1fae5", PURPLE: "#ede9fe", RED: "#fee2e2", GREY: "#f1f5f9"}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h = w, h
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}" role="img" aria-label="{title}">',
            f"<title>{title}</title>",
            '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker></defs>',
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{CARD}" stroke="{LINE}"/>',
        ]

    def text(self, x, y, s, size=14, fill=INK, anchor="start", weight="normal", italic=False):
        s = s.replace("&", "&amp;").replace("<", "&lt;")
        st = ' font-style="italic"' if italic else ""
        self.out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                        f'font-weight="{weight}"{st}>{s}</text>')

    def box(self, x, y, w, h, color, head=None, lines=(), rx=8, head_size=15):
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{TINT[color]}" '
                        f'stroke="{color}" stroke-width="1.5"/>')
        cy = y + 22
        if head:
            self.text(x + w / 2, cy, head, head_size, INK, "middle", "600")
            cy += 19
        for ln in lines:
            self.text(x + w / 2, cy, ln, 12.5, MUTED, "middle")
            cy += 16

    def rect(self, x, y, w, h, fill, stroke="none", rx=0, sw=1):
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                        f'stroke="{stroke}" stroke-width="{sw}"/>')

    def line(self, x1, y1, x2, y2, color=MUTED, arrow=True, dash=None, sw=1.5):
        m = ' marker-end="url(#a)"' if arrow else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{m}{d}/>')

    def path(self, d, color=MUTED, arrow=True, dash=None, sw=1.5):
        m = ' marker-end="url(#a)"' if arrow else ""
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{m}{ds}/>')

    def save(self, name):
        os.makedirs("docs/img", exist_ok=True)
        with open(f"docs/img/{name}.svg", "w") as f:
            f.write("\n".join(self.out) + "\n</svg>\n")


def overview():
    s = Svg(960, 560, "q4asm: from a chat request to the two processor sockets")
    s.text(30, 36, "One program, no libraries: from the HTTP request down to the memory bus", 17, INK, "start", "600")
    y = 60
    cols = [(30, "Client", ["OpenAI chat API", "curl, SDKs, agents"], GREY),
            (262, "HTTP and JSON", ["http.s, json.s", "one request at a time"], BLUE),
            (494, "Chat layer", ["chat.s, tok.s", "template, tools, sampler"], BLUE),
            (726, "Generation", ["gen.s", "speculative decoding"], PURPLE)]
    for x, h, l, c in cols:
        s.box(x, y, 204, 78, c, h, l)
    for x in (234, 466, 698):
        s.line(x + 2, y + 39, x + 26, y + 39)
    s.line(828, y + 78, 828, y + 110)
    s.box(30, 172, 900, 118, PURPLE, "Forward pass (model.s)", ["a batch of tokens through 40 blocks, the output layer and the draft head"])
    chips = ["hyper-connection mix", "linear attention", "full attention", "mixture of experts", "output layer"]
    for i, c in enumerate(chips):
        x = 52 + i * 174
        s.rect(x, 236, 160, 34, CARD, PURPLE, 17)
        s.text(x + 80, 258, c, 12.5, INK, "middle")
    s.line(250, 290, 250, 322)
    s.line(710, 290, 710, 322)
    s.box(30, 324, 440, 78, ORANGE, "Kernels (qdot.s, blas.s)", ["integer dot products on the quantized rows,", "one row of a matrix at a time"])
    s.box(490, 324, 440, 78, ORANGE, "Thread pool (thread.s)", ["24 threads pinned to the 24 cores;", "a product is one job over the rows of a matrix"])
    s.line(250, 402, 250, 434)
    s.line(710, 402, 710, 434)
    s.box(30, 436, 440, 96, GREEN, "Socket 0", ["12 cores, 4 memory channels, 64 GB", "holds the first half of the rows of every matrix"])
    s.box(490, 436, 440, 96, GREEN, "Socket 1", ["12 cores, 4 memory channels, 64 GB", "holds the second half of the rows of every matrix"])
    s.text(480, 550, "The GGUF file is mapped once; its weights are copied into memory placed on the socket that will read them.", 12.5, MUTED, "middle")
    s.save("overview")


def speed():
    s = Svg(960, 400, "Generation speed: q4asm and llama.cpp")
    s.text(30, 36, "Generation speed on the same server, tokens per second", 17, INK, "start", "600")
    rows = [("A file written again with one change", 23.3, 71.4, 72.2),
            ("New code", 16.3, 36.9, 40.1),
            ("Turkish prose", 15.4, 29.5, 30.2)]
    x0, x1 = 300, 900

    def sx(v):
        return x0 + (x1 - x0) * v / 80
    for v in range(0, 81, 10):
        s.line(sx(v), 62, sx(v), 300, LINE, False, None, 1)
        s.text(sx(v), 318, str(v), 12, MUTED, "middle")
    for i, (name, a, b, c) in enumerate(rows):
        y = 78 + i * 76
        s.text(x0 - 14, y + 30, name, 13.5, INK, "end")
        s.rect(x0, y, sx(a) - x0, 22, GREY, rx=3)
        s.text(sx(a) + 8, y + 16, f"{a:.1f}", 13, MUTED)
        s.rect(x0, y + 26, sx(b) - x0, 22, BLUE, rx=3)
        s.rect(sx(b), y + 26, sx(c) - sx(b), 22, TINT[BLUE], BLUE, 3, 1)
        s.text(sx(c) + 8, y + 42, f"{b:.1f} to {c:.1f}", 13, INK, "start", "600")
    s.line(sx(41), 56, sx(41), 300, RED, False, "5 4")
    s.text(sx(41) - 8, 66, "the memory bus at 1.3 tokens a pass: 41", 12, RED, "end")
    s.rect(300, 340, 14, 14, GREY, rx=2)
    s.text(320, 352, "llama.cpp server (with its own speculative decoding)", 12.5, MUTED)
    s.rect(640, 340, 14, 14, BLUE, rx=2)
    s.text(660, 352, "q4asm; the lighter part with -s auto", 12.5, MUTED)
    s.text(30, 382, "Three requests through the HTTP endpoint, temperature 0, 24 threads. llama.cpp measured 2026-12-07, q4asm 2026-12-14.", 12, MUTED)
    s.save("speed")


def block():
    s = Svg(960, 626, "One block of the model for one token")
    s.text(30, 36, "One of the 40 blocks, for one token", 17, INK, "start", "600")
    s.rect(40, 62, 120, 470, TINT[GREEN], GREEN, 8, 1.5)
    s.text(100, 86, "Residual", 14, INK, "middle", "600")
    s.text(100, 104, "4 streams", 12.5, MUTED, "middle")
    s.text(100, 120, "of 2048", 12.5, MUTED, "middle")
    for i in range(4):
        s.line(64 + i * 24, 136, 64 + i * 24, 516, GREEN, False, None, 3)
    steps = [("Mix", ["norm of the 4 streams, 8192 -> 260 -> 8192,", "gates that blend them into one input of 2048"], BLUE, "r"),
             ("Attention half", ["30 blocks: linear attention (gated delta net, fixed-size state)", "10 blocks: full attention over the cached keys and values"], PURPLE, None),
             ("Combine", ["adds the result to every stream, each with its own weight"], BLUE, "w"),
             ("Mix", ["the same mixer with its own weights"], BLUE, "r"),
             ("Feed-forward half", ["a router picks 8 of 256 experts (512 wide each)", "plus one shared expert with its own gate"], ORANGE, None),
             ("Combine", ["adds the result to every stream"], BLUE, "w")]
    y = 62
    for head, lines, color, rw in steps:
        h = 44 + 16 * len(lines)
        s.box(230, y, 690, h, color, head, lines)
        if rw == "r":
            s.line(162, y + h / 2, 228, y + h / 2)
        if rw == "w":
            s.line(228, y + h / 2, 162, y + h / 2)
        if y + h + 8 < 520:
            s.line(575, y + h, 575, y + h + 14)
        y += h + 16
    s.text(480, 584, "After block 39: one more mixer and the output layer (248,320 rows of 2048) give the logits.", 12.5, MUTED, "middle")
    s.text(480, 604, "Block 40 is the draft head: from the same residual it proposes the token after the next one.", 12.5, MUTED, "middle")
    s.save("block")


def numa():
    s = Svg(960, 500, "How a matrix is placed and read on the two sockets")
    s.text(30, 36, "Every matrix is split between the two sockets, and every thread has its share", 17, INK, "start", "600")
    s.text(190, 74, "one weight matrix (rows)", 13, MUTED, "middle")
    for half, color, y0 in ((0, BLUE, 86), (1, ORANGE, 262)):
        for k in range(12):
            s.rect(60, y0 + k * 14, 260, 13, TINT[color], color, 2, 1)
        s.text(46, y0 + 88, "rows", 11.5, MUTED, "end")
    s.text(46, 174 + 14, "0 .. n/2", 11.5, MUTED, "end")
    s.text(46, 350 + 14, "n/2 .. n", 11.5, MUTED, "end")
    s.box(560, 86, 360, 168, BLUE, "Socket 0", ["cores 0 .. 11, one thread each", "4 channels of DDR3-1600", "", "its memory holds the first half of the rows,", "each thread reads its own slice"])
    s.box(560, 262, 360, 168, ORANGE, "Socket 1", ["cores 12 .. 23, one thread each", "4 channels of DDR3-1600", "", "its memory holds the second half of the rows,", "each thread reads its own slice"])
    s.line(322, 170, 556, 170)
    s.line(322, 346, 556, 346)
    s.text(440, 160, "local memory only", 12, MUTED, "middle")
    s.text(440, 336, "local memory only", 12, MUTED, "middle")
    s.text(480, 458, "A product y = W x is one job: the main thread prepares x once, every thread computes the rows of its slice.", 12.5, MUTED, "middle")
    s.text(480, 476, "A thread that has nothing to do asks for the weights of the next product, so the memory bus keeps working.", 12.5, MUTED, "middle")
    s.save("numa")


def budget():
    s = Svg(960, 330, "Where the time of one pass goes")
    s.text(30, 36, "One pass of the model (one new token): about 47 ms", 17, INK, "start", "600")
    parts = [("linear attention", 34.0, PURPLE), ("feed-forward", 27.5, ORANGE), ("mixers", 13.9, BLUE),
             ("output layer", 11.8, GREEN), ("full attention", 9.9, RED), ("other", 2.9, GREY)]
    x, x0, w = 40, 40, 880
    for name, p, c in parts:
        pw = w * p / 100
        s.rect(x, 62, pw - 2, 46, c, rx=3)
        if p > 8:
            s.text(x + pw / 2, 82, name, 12.5, "#ffffff", "middle", "600")
            s.text(x + pw / 2, 99, f"{p:.0f}%", 12, "#ffffff", "middle")
        x += pw
    s.text(40, 150, "The same pass, seen from the memory bus", 14, INK, "start", "600")
    bw = w * 31.7 / 47
    s.rect(x0, 164, bw, 34, TINT[GREEN], GREEN, 3, 1.5)
    s.text(x0 + bw / 2, 186, "31.7 ms: reading the 2.9 GB of weights a pass touches, at 91.5 GB/s", 12.5, INK, "middle")
    s.rect(x0 + bw, 164, w - bw, 34, TINT[RED], RED, 3, 1.5)
    s.text(x0 + bw + (w - bw) / 2, 186, "15 ms: the bus is not full", 12.5, INK, "middle")
    s.text(40, 232, "The arithmetic is not the limit: a kernel that only reads the rows is as fast as the kernel that multiplies them.", 12.5, MUTED)
    s.text(40, 252, "What is left to win is the time in which the bus waits: about 490 products per pass, each with a start and an end,", 12.5, MUTED)
    s.text(40, 270, "and the work of the main thread between them.", 12.5, MUTED)
    s.text(40, 304, "Shares from the section timers of the engine (plain decoding after a short prompt). Bus speed measured with a program that only reads memory.", 11.5, MUTED)
    s.save("budget")


def speculative():
    s = Svg(960, 420, "Speculative decoding: several tokens for one read of the weights")
    s.text(30, 36, "Speculative decoding: several tokens for one read of the weights", 17, INK, "start", "600")

    def tok(x, y, label, color, bold=False):
        s.rect(x, y, 84, 32, TINT[color], color, 6, 1.5)
        s.text(x + 42, y + 21, label, 13, INK, "middle", "600" if bold else "normal")
    s.text(40, 80, "Pass 1", 14, INK, "start", "600")
    tok(140, 60, "token 7", BLUE)
    s.line(226, 76, 300, 76)
    s.box(302, 54, 230, 44, PURPLE, "40 blocks + output layer", [], head_size=13.5)
    s.line(534, 76, 600, 76)
    tok(602, 60, "token 8", BLUE, True)
    s.box(302, 112, 230, 44, ORANGE, "draft head (block 40)", [], head_size=13.5)
    s.line(417, 98, 417, 110)
    s.line(534, 134, 600, 134)
    tok(602, 118, "draft 9", ORANGE)
    tok(700, 118, "draft 10", ORANGE)
    s.text(800, 139, "guesses, cheap", 12, MUTED)
    s.text(40, 226, "Pass 2", 14, INK, "start", "600")
    tok(140, 196, "token 8", BLUE)
    tok(140, 232, "draft 9", ORANGE)
    tok(140, 268, "draft 10", ORANGE)
    s.line(226, 248, 300, 248)
    s.box(302, 206, 230, 84, PURPLE, "the same pass, for 3 positions", ["every weight is read once"], head_size=13.5)
    s.line(534, 248, 600, 248)
    tok(602, 196, "token 9", BLUE, True)
    tok(602, 232, "token 10", BLUE, True)
    tok(602, 268, "token 11", BLUE, True)
    s.text(700, 217, "= draft 9: accepted", 12.5, GREEN)
    s.text(700, 253, "= draft 10: accepted", 12.5, GREEN)
    s.text(700, 289, "the next real token", 12.5, MUTED)
    s.text(40, 336, "The model's own choice at every position decides. A draft that differs is dropped together with everything after it,", 12.5, MUTED)
    s.text(40, 354, "and the state of the accepted positions is kept by swapping a pointer. The text is exactly that of plain decoding.", 12.5, MUTED)
    s.text(40, 384, "Copy drafts: when the last four tokens occurred before in the context, the tokens that followed them there are", 12.5, MUTED)
    s.text(40, 402, "proposed, up to 15 in one pass. This is what makes edits and rewritten files run at 45 tokens per second and more.", 12.5, MUTED)
    s.save("speculative")


def steps():
    rows = [("first correct version: f32 arithmetic, 1 thread", 0.5, 0.5),
            ("integer kernels on quantized rows, 24 threads", 7.8, 7.8),
            ("expert products as two jobs", 10.3, 10.3),
            ("vector exp, delta rule and attention heads on threads", 15.9, 15.9),
            ("row jobs per socket, private copy of the weights", 20.0, 20.0),
            ("speculative decoding with the draft head", 21.0, 26.0),
            ("attention rework, prefetching by idle threads, fixed shares", 23.9, 28.5),
            ("cheaper drafts: helper cores, state and Q8_0 rows once per pass", 25.8, 31.0),
            ("Qwen's updated draft block, from a file of its own", 25.4, 31.9),
            ("the draft head as a matrix of its own, half on each socket", 26.0, 32.6),
            ("the draft head on a list of tokens, Turkish among them", 28.3, 32.6),
            ("a third draft while first drafts are mostly right", 28.6, 33.0),
            ("the delta rule of a batch in quarters of heads", 28.9, 33.4),
            ("a further draft only after one at least 0.95 probable", 29.1, 33.4),
            ("the lookup tables in memory, the state placed at start", 29.3, 33.4),
            ("kernels by the step, one state version, a 4-bit draft head", 30.4, 38.5),
            ("thresholds for the drafts that follow the text, -s auto", 30.7, 40.6)]
    bottom = 62 + len(rows) * 35
    s = Svg(960, bottom + 58, "How the speed was reached")
    s.text(30, 36, "How the speed was reached: generation of new text, tokens per second", 17, INK, "start", "600")
    x0, x1 = 430, 900

    def sx(v):
        return x0 + (x1 - x0) * v / 45
    for v in range(0, 46, 5):
        s.line(sx(v), 56, sx(v), bottom - 2, LINE, False, None, 1)
        s.text(sx(v), bottom + 16, str(v), 12, MUTED, "middle")
    for i, (name, lo, hi) in enumerate(rows):
        y = 62 + i * 35
        s.text(x0 - 12, y + 18, name, 12.5, INK, "end")
        s.rect(x0, y, sx(lo) - x0, 26, BLUE, rx=3)
        if hi > lo:
            s.rect(sx(lo), y, sx(hi) - sx(lo), 26, TINT[BLUE], BLUE, 3, 1)
            s.text(sx(hi) + 8, y + 18, f"{lo:g} to {hi:g}", 12.5, INK)
        else:
            s.text(sx(hi) + 8, y + 18, f"{hi:g}", 12.5, INK)
    s.text(30, bottom + 42, "Each row is a state of the engine that passed the same checks. Ranges: prose to code, timed at the client. Source: docs/plan.md.", 12, MUTED)
    s.save("steps")


def cache():
    s = Svg(960, 420, "What the kernels and the thread pool know about the processor")
    s.text(30, 36, "The processor as the engine sees it (Xeon E5-2697 v2, one of two sockets)", 17, INK, "start", "600")
    s.box(40, 60, 420, 92, BLUE, "One core", ["AVX for floats (8 wide), SSE-width integers (16 bytes)", "no AVX2, no FMA, no gather; F16C for half floats"])
    s.box(40, 166, 200, 86, PURPLE, "L1 data: 32 KB", ["one activation and", "the row in flight"])
    s.box(260, 166, 200, 86, PURPLE, "L2: 256 KB", ["512 sets of 8 lines;", "a thread's next slice"])
    s.box(40, 266, 420, 76, ORANGE, "L3: 30 MB, shared by the 12 cores, inclusive", ["replaced in about a millisecond while weights stream through"])
    s.box(500, 60, 420, 92, GREEN, "Memory", ["4 channels of DDR3-1600 per socket", "91.5 GB/s for both sockets, measured"])
    notes = ["The stream prefetcher stops at every 4 KB page:",
             "   the kernels ask for the weights 1.5 KB ahead.",
             "The adjacent-line prefetcher couples lines in pairs of 128 bytes:",
             "   every word several threads write has a pair of its own.",
             "Slices 1024 bytes apart fall into 32 of the 512 sets of L2:",
             "   attention gathers them into one block first.",
             "Two hardware threads of a core share its caches:",
             "   one thread per core is faster than two (48 threads: 13 to 41% slower)."]
    y = 184
    for i, n in enumerate(notes):
        s.text(500, y, n, 12.5, INK if i % 2 == 0 else MUTED)
        y += 19 if i % 2 == 0 else 23
    s.text(40, 372, "A pass reads 2.9 GB of weights, a hundred times the L3 cache of a socket: nearly every byte comes from memory,", 12.5, MUTED)
    s.text(40, 390, "so the design goal is one sentence: keep all eight memory channels busy all the time, and waste none of what they deliver.", 12.5, MUTED)
    s.save("cache")


if __name__ == "__main__":
    for f in (overview, speed, block, numa, budget, speculative, steps, cache):
        f()
    print("wrote", ", ".join(sorted(os.listdir("docs/img"))))
