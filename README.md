# q4asm

**An inference engine and OpenAI-compatible server for one language model on one machine,
written entirely in x86-64 assembly.**

q4asm runs Qwen4-35B-A3B (a 35-billion-parameter mixture-of-experts model, GGUF
architecture `qwen4exp`) on a two-socket Xeon server from 2013. It is 30,700 lines of GNU
assembler (the port to AArch64 begun under `a64/` is 6,800 more), links to nothing, and
builds into a static binary of 340 KB. On that server it
generated text 1.4 to 2 times as fast as llama.cpp with the same model file when the two
were measured back to back (2026-12-07), it has become faster since ([Results](#results)),
and it produces text of the same quality.

The server is the machine the engine was written and measured on, and every number of
speed on this page is from it. The same build also runs elsewhere: when it starts it asks the processor
and the system what they are (AVX, AVX2 or AVX-VNNI; cores and memory nodes; memory) and
takes the kernels, the threads and the form of the weights that fit
([Machines](#machines)).

![From a chat request to the two processor sockets](docs/img/overview.svg)

## Why it exists

As the owner of an HP ProLiant DL360p Gen8 server, I wanted an engine written for exactly
this model and exactly this hardware, in assembly from the first instruction to the last,
fast above all, with an endpoint that an agent framework can connect to, and without giving
up quality
([D7](docs/decisions.md#d7)). A general engine has to serve every model on every
processor. This one may assume everything: the shapes of the matrices, the number of
cores, which half of which matrix lies on which socket, how wide a cache line pair is.

## Results

![Generation speed: q4asm and llama.cpp](docs/img/speed.svg)

| Request (generation, tokens per second) | llama.cpp server | q4asm | q4asm `-s auto` |
|---|---|---|---|
| A 430-token file written again with one name changed | 23.3 | 71.4 | 72.2 |
| New code | 16.3 | 36.9 | 40.1 |
| Turkish prose | 15.4 | 29.5 | 30.2 |
| English prose | | 29.8 | 29.6 |
| A task the server did before, in a new conversation | | 42.7 | 43.7 |
| The next answer in a conversation of 65,000 to 72,000 tokens | | 43.1 | 43.7 |
| Prompt processing | 32 to 46 | 72 to 104 | |

Same machine, 24 threads, temperature 0, through the HTTP endpoint. The q4asm columns
are the server's own timers: all tokens of an answer over the time from the end of the
prompt (2026-12-14). With `-s auto` the drafting thresholds follow the text
([D81](docs/decisions.md#d81)). A further option, `-s gain`, lets a draft join a round by the
share of such drafts that are right and what its position costs: new code 6% faster than
`-s auto` (44.5 against 42.0 on a loaded night), a routine copied out of a long context 1%
slower, copy requests as a class level ([D84](docs/decisions.md#d84)); the service runs with it since 2026-12-17, the table is without it. The file of a draft block
can bring the table of that rule for its block; a block trained on this machine for Turkish
and code makes the eight fixed prompts 5 to 7% faster on code and 7 to 8% on Turkish than
the downloaded one, the text unchanged ([D85](docs/decisions.md#d85)); its weights are not in
this repository, and the table above is without it. A draft head in two stages and kernels for
passes with drafts add about 2 to 3% on code and 1% on Turkish, measured on a disturbed night
([D86](docs/decisions.md#d86)). With `-P` (the lookup
tables in memory) no request waits for the disk, and text the server never saw runs at
these speeds too; before [D54](docs/decisions.md#d54) the first contact with such text
was 11 to 28% slower on this server (English 20.7 tokens per second against 28.1). The llama.cpp server
ran with its own speculative decoding. The two columns were not measured on the same day;
dates, conditions and every other measurement are in [docs/plan.md](docs/plan.md).

**Magnitude 0.3.41.** [Magnitude](https://github.com/magnitudedev/magnitude), release
`@magnitudedev/cli@0.3.41`, on the same machine and the same model file (2026-12-20):

| Generation, tokens per second | Code prompt | Turkish prompt |
|---|---|---|
| Magnitude 0.3.41, no drafter | 0.55 | 0.56 |
| Magnitude 0.3.41, the MTP heads in the model file (its recommended drafter) | 0.26 and 0.55 | 0.18 and 0.53 |
| q4asm `-s gain` with the block trained here ([D86](docs/decisions.md#d86)) | 47.2 | 35.4 |

The same two prompts over HTTP at temperature 0, reasoning off, from the first piece of the
answer to its end. Magnitude answered with 48 tokens, once without a drafter and in two
runs with one (both are given; its assessment of the machine was still running during the
first); q4asm with 220, the median of five rounds. The first piece came from Magnitude after 92 to 150
seconds for a prompt of 45 tokens. Magnitude has code for SSE4.2 and then for AVX2; this
processor has AVX but not AVX2, so it gets the lowest of those levels, which Magnitude's
documentation calls supported but slow, and its own estimate for this model here is
"~0 tok/s". The figures say nothing about newer processors or GPUs. Its separate DFlash2
drafter for this model was not tried.

**Quality.** The products use the same integer arithmetic on the same quantized weights as
llama.cpp. On a 2600-token text the perplexity of q4asm lies inside or next to the range
of llama.cpp's own results with two batch sizes, and q4asm agrees with llama.cpp on the
most likely token about as often as llama.cpp agrees with itself (95.6% and 96.9% against
95.5% and 98.0%). Speculative decoding does not change a single token: it is checked
against plain decoding by the test suite.

**The ceiling.** One pass of the model reads 2.9 GB of weights, and the memory of this
server delivers 91.5 GB/s. That allows 31 passes a second if the arithmetic cost
nothing, and every token beyond one a pass is a draft that was right. The 40 tokens per
second I asked for are reached on new code with `-s auto` and passed where text repeats
its context (edits, files written again) or what the server generated before; prose,
where fewer drafts are right, runs at 30. [docs/performance.md](docs/performance.md) tells that
story with its measurements.

## How it works

### One program from the socket to the memory bus

There is no layer the project does not own. `zenv.s` finds the machine at the start,
`http.s` reads the request, `json.s` parses
it, `chat.s` renders the chat template and handles tools and sampling, `gen.s` drives
speculative decoding, `model.s` is the forward pass, `qdot.s` and `blas.s` are the
kernels (`kfile.inc` holds those for AVX2 and AVX-VNNI), `thread.s` is the thread pool, `fiber.s` runs two requests at a time. The program talks to Linux through system calls
only. [docs/architecture.md](docs/architecture.md) walks through all of it.

### The model

Forty blocks. Each keeps four residual streams, blends them into one input, runs an
attention half (linear attention with a fixed-size state in 30 blocks, full attention in
10) and a feed-forward half in which a router picks 8 of 256 experts. A 41st block is a
draft head that guesses the token after the next one.
[docs/model.md](docs/model.md) explains the architecture; [SPEC.md](SPEC.md) is the
exact mathematics, read from the llama.cpp reference code.

![One block of the model](docs/img/block.svg)

### Written for one processor

The Xeon E5-2697 v2 has AVX and F16C but no AVX2: floats are 8 wide, integers 16 bytes
wide, there is no fused multiply-add and no gather. It has two sockets with their own
memory channels, an L2 cache of 512 sets, a prefetcher that stops at every page and
another that couples cache lines in pairs. Each of these facts shaped a part of the engine.
[docs/hardware.md](docs/hardware.md) goes through them one by one, and says what another
machine would need.

![How a matrix is placed and read on the two sockets](docs/img/numa.svg)

### Several tokens for one read of the weights

Since the memory bus is the limit, the way to more tokens per second is more tokens per
pass. After every pass the draft head proposes the next tokens (up to three, up to eight
with `-s auto` while its drafts are mostly right); the following pass
verifies them together with the real token, and every correct draft is a token that cost
no read of its own. When the model is repeating text that is already in its context, up
to 15 tokens are verified in one pass. The model's own choice decides at every position,
so the output is exactly that of plain decoding.

![Speculative decoding](docs/img/speculative.svg)

## Quick start

Requirements: Linux on x86-64 with AVX and F16C, GNU binutils (`as`, `ld`, `size`), `make`,
`awk`, and the two split files of the model (`...-UD-Q4_K_XL-00001-of-00002.gguf` and
`...-00002-of-00002.gguf`). The program finds the processor's instructions, the cores and
the memory when it starts and places its threads by them; `./q4asm env` prints what it
found ([Machines](#machines),
[docs/hardware.md](docs/hardware.md#running-it-on-another-machine)).

```bash
make
```

```bash
./q4asm serve 8189 /path/to/model-00001-of-00002.gguf /path/to/model-00002-of-00002.gguf
```

```bash
curl -s http://127.0.0.1:8189/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Explain what a cache line is in two sentences."}],
  "max_tokens": 120
}'
```

The server listens on 127.0.0.1 only and implements `/v1/chat/completions` (streaming,
tools, reasoning on request, the usual sampling parameters), `/v1/models` and `/health`.
It keeps the state of the current conversation and of up to four others (`-c`: up to 16; with
`-k` in a file, across restarts), so a request that continues one of them pays only for the new
tokens. LoRA adapters in GGUF form are loaded with `--lora`.
Commands, options, limits and the provider entry for an agent framework are in
[docs/usage.md](docs/usage.md). `deploy/install plan --model <file>` shows a systemd user
service fitted to the machine and the model, each choice with its reason; `apply` installs it
([D94](docs/decisions.md#d94)).

## Machines

One branch, `main`, and one build. Until 2026-12-24 there were five: `main` and `dl360p`
for the server, `laptop`, `mbp2019`, and the branch of the AArch64 port. They are merged
([D87](docs/decisions.md#d87), [D89](docs/decisions.md#d89)) and were deleted on
2026-12-25; every commit of theirs is in the history of `main`. The program now finds the
machine itself when it starts (`src/zenv.s`; `q4asm env` prints what it found):

| What it finds | What it takes |
|---|---|
| AVX | The kernels the engine was written with, on private forms of the weights (`src/qdot.s`); with too little memory for those, AVX kernels on the experts as the file holds them |
| AVX2, or AVX2 with AVX-VNNI | Kernels of 256 bits on the weights in the order of the file (`src/kfile.inc`): Q8_0 rows through `vpdpbusd` where the processor has it |
| Memory of 1.5 times the weights or more, and a use for it | A private copy of every matrix, each half on the memory node that reads it |
| Less memory | The expert stacks, nine tenths of the bytes, stay in the mapped file; where the model does not fit into memory at all, the experts a pass has chosen are read ahead |
| Cores, their hardware threads and their kind | One thread per core that is not a low-power core, each on a cpu of its own, the cores of a memory node together (`-t` sets the number) |

Every choice computes the same products, bit for bit: on files of small matrices with
every choice of kernels and of the copy, and on this model with the kernels of every level
and the experts in the file (tests T-ISA and T-KFILE). The model with a private copy of
every matrix, the server's arrangement, has not been compared with the others; the two
exceptions the model does not meet are in [docs/usage.md](docs/usage.md#the-machine). The
machines it has run on, each with its record:

| Machine | Record |
|---|---|
| HP ProLiant DL360p Gen8: 2 x Xeon E5-2697 v2 (AVX), 128 GB on two nodes. The machine the engine was written, tuned and measured on | [docs/machines/dl360p.md](docs/machines/dl360p.md): hardware as the system reports it, settings, paths, services and the rules for working next to them, every constant chosen by a measurement there; its `local.mk` and service unit are in [`deploy/dl360p/`](deploy/dl360p/) |
| A laptop: Core Ultra 5 225H (AVX2, AVX-VNNI), 32 GB, Arc 130T | [docs/machines/laptop.md](docs/machines/laptop.md): what the build chooses there, and `gpu/q4g`, a program of its own that runs prompt batches on the integrated GPU |
| MacBook Pro 13-inch 2019: Core i5-8279U (AVX2), 8 GB, macOS 10.14.6 | [docs/machines/mbp2019.md](docs/machines/mbp2019.md): a second build target, `make q4asm-macos` (made on Linux), the same engine as a static Mach-O program whose system calls go through `src/macos.s`. Not run on the MacBook yet |

The speed of the engine was worked out on the server only; what was taken into account
for it, and what the other machines get of it, is in [docs/hardware.md](docs/hardware.md).

An AArch64 port is begun under `a64/`, for an ARM server (2026-12-24; on `main` since
[D89](docs/decisions.md#d89)): 6,800 lines so far, milestones A1 to A3 and A5 of eight and
a part of A4. It reads model files, dequantizes every element type, has the vector
functions, a thread pool, the product of a matrix with a vector (with integer kernels for
the rows of the model file), LoRA adapters and the tokenizer; it does not run the model
yet. `make q4asm-a64` builds it and `make check-a64` checks it, on an x86 machine with the
cross binutils and `qemu-aarch64-static`; it has run in the emulator only, not on an ARM
processor. Plan, conventions and what is checked: [docs/arm64.md](docs/arm64.md).

## Repository layout

| Path | What is there |
|---|---|
| `src/` | The engine: 30 assembly files, their shared definitions (`defs.inc`), the kernels for weights as the file holds them (`kfile.inc`) and the character classes of the tokenizer (`unitab.inc`, generated). `zenv.s` finds the machine; the three `zk_*.s` files assemble `kfile.inc` for AVX, AVX2 and AVX-VNNI; `macos.s` is the system-call layer of the macOS build |
| `a64/` | The AArch64 port, as far as it goes: assembly for GNU as, the files named as those of `src/` they follow ([docs/arm64.md](docs/arm64.md)) |
| `tests/` | The checks, in Python and C++: reference tool for llama.cpp, comparisons, server tests; the benchmarks (`bench_requests.py`, `bench_long.py`, `bench_live.py`); `darwin_emu.s`, a stand-in for the macOS kernel |
| `data/` | `draft-ids.txt`, the tokens the draft head covers first (`-F`), and the prompts it was made from |
| `docs/` | Documentation (below) and its figures (`docs/img/`) |
| `SPEC.md` | The mathematics of the model's forward pass |
| `tools/` | `membw.c` measures what the memory of a machine delivers, `figures.py` draws the figures, `elf2macho.py` turns the macOS build into a Mach-O file, `q8_convert.py` converts the BF16 matrices of a model to Q8_0, `keep_sim.py` compares rules for kept conversations on saved requests, `draft_ids.py` makes a token list for `-F`, `replay.py` and `ids_text.py` send again and print the requests saved with `-L`, `snap.sh` packs `src/`, the documents and the tests (not `a64/`) before scripted edits |
| `deploy/` | `install`, the installer of the systemd user service; the unit as a template; `deploy/dl360p/` holds the unit and the `local.mk` of the development server |
| `gpu/` | `q4g`, a program of its own that runs the forward pass on an integrated GPU (`make q4g`); `gpu/first/` is the record of an earlier design |
| `Makefile`, `local.mk.example` | `make` builds, `make check` runs the test suite with the two paths of `local.mk`; `make q4asm-macos`, `make q4asm-a64` and `make q4g` build the other programs, `make check-a64` checks the port |

## Documentation

| Read this | To learn |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How a request becomes tokens: modules, data flow, threads, state, speculative decoding |
| [docs/model.md](docs/model.md) | What the model computes, block by block, in plain words |
| [docs/hardware.md](docs/hardware.md) | The target processor, what was taken into account for it, and what the program finds and chooses on another machine |
| [docs/machines/](docs/machines/) | The machines the engine has run on, one record each: [dl360p.md](docs/machines/dl360p.md), [laptop.md](docs/machines/laptop.md), [mbp2019.md](docs/machines/mbp2019.md) |
| [docs/performance.md](docs/performance.md) | Where the time goes, what made it faster, what did not, and the limit |
| [docs/testing.md](docs/testing.md) | How correctness is established against llama.cpp |
| [docs/usage.md](docs/usage.md) | Commands, options, routes, limits |
| [SPEC.md](SPEC.md) | The exact forward pass, section by section |
| [docs/decisions.md](docs/decisions.md) | Every decision with its reason and its measurement (D1 to D95) |
| [docs/plan.md](docs/plan.md) | Milestones, measured results, open items |
| [docs/arm64.md](docs/arm64.md) | The AArch64 port: plan, conventions, milestones A1 to A8 and what is checked |
| [docs/standards.md](docs/standards.md) | The six engineering rules of the code |
| [docs/agent-engineering.md](docs/agent-engineering.md) | The map for work on the code: code map, test identities, environment, workflow |

[docs/README.md](docs/README.md) is the full index.

## Tests

Every kernel and every layer was compared with an independent reference before other code
was built on it: gguf-py for the file format and the dequantizers, llama.cpp for the
tokenizer, for the intermediate vectors of all 40 blocks, and for the logits.

```bash
make check
```

runs the suite in two parts. The first, `make check-nomodel`, needs no model: twenty-four
checks of command lines, of 148 damaged or hostile model files, of the reader, the
dequantizers, the exponential and the functions built on it, the float kernel, the
integer kernels for rows as the file holds them, LoRA adapters and the tokenizer, each on
files the tests write; of what happens when output cannot be written; of where the code
lies; of the Mach-O file; of requests that wait and conversations that are kept, with a
stub in the place of the model; of the installer and the converter; and of the same checks through the macOS layer. The second
needs the model files: every choice of kernels the processor can run, the tokenizer and
the forward pass for one token and for five against llama.cpp, the chat template and
tool calls, batches against single tokens, two sequences in one pass, speculative
decoding against plain decoding, the server, including about 45 malformed or hostile
requests, and a request asked again. It needs Python 3 with NumPy and gguf-py,
`llvm-objdump` and, for the reference data, a llama.cpp build that knows the
architecture and `make refs` once: two paths, `MODEL` and `W`, given in `local.mk` (a
third, `MTP`, is optional). No time is on record for the suite as it is today.
`make check-a64` checks the AArch64 port and is not part of it.
[docs/testing.md](docs/testing.md) lists every test with what it proves.

## Status and limits

The engine does what it was built for and runs as a service on its target server;
[docs/plan.md](docs/plan.md) lists the milestones and what is still open. The numbers of
speed on this page are of the builds up to 2026-12-20 ([D86](docs/decisions.md#d86)). The
build of `main` since the merges of 2026-12-24 ([D87](docs/decisions.md#d87),
[D89](docs/decisions.md#d89)) was checked on the laptop only, and what was added on
2026-12-25 without the model: [D90](docs/decisions.md#d90), and the engine the service had
run since 2026-12-21, which was in no branch until then ([D91](docs/decisions.md#d91)). On
the server every check of `make check` has passed with that build (2026-12-26). What came
after it the same day, for requests that wait and for kept conversations
([D92](docs/decisions.md#d92), [D93](docs/decisions.md#d93)), has passed the checks that load
no weights and has not run with the model. A measurement against the build the service runs
is open, so that the server's speed is what it was is expected, not measured. By design it serves one model, two
requests at a time, on the loopback interface. Not implemented: `n`, `logprobs`, JSON schemas beyond the type of a value, images. The context is limited to 131,072 tokens. Details: [docs/usage.md](docs/usage.md#limits).

## How it was built

The engine was written with [Claude Code](https://claude.com/claude-code), working with
me, from 2026-12-07 on. In the first two days: a specification read from llama.cpp's
implementation of the architecture, then each layer checked against llama.cpp's own
intermediate results. In the two weeks after them: the speed work, one measured step at a
time. Then the other machines. The decisions
along the way, including the ones that were measured and rejected, are in
[docs/decisions.md](docs/decisions.md).

Thanks to the [llama.cpp](https://github.com/ggml-org/llama.cpp) project, whose code is
the reference this engine was checked against, and whose GGUF format it reads.

## License

[MIT](LICENSE), copyright 2026 Adil Hüsrev Tepe. The license covers the code and the
documents of this repository; the model file the engine reads is not part of it and has
its own terms.
